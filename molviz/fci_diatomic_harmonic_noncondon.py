"""Bounded R-dependent signed dipole integration on paired harmonic stretches."""
from pathlib import Path
import math
import json
import numpy as np
from . import fci_diatomic_harmonic_condon as fc
from . import fci_relaxed_diatomic_emission as di
from .fci_singlet_plane import Error,bad,stop,matrix
from .fci_singlet_vertical_emission import canonical,sha

SCHEMA='molviz.fci-diatomic-harmonic-noncondon/1'
INT_TARGET=6.e-4
OUT_TARGET=8.e-4
COEFF_OVERLAP=.985
QUAD_NUM=3.e-10
FP=7.e-11
MAX_CELLS=2500
MAX_N=128
POWER=15


def read(t):
    if isinstance(t,(str,Path)):
        try:
            p=Path(t)
            if p.stat().st_size>65536:bad('Non-Condon task exceeds input limit')
            t=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError,UnicodeError,RecursionError) as exc:
            bad('Cannot read finite non-Condon task: '+str(exc))
    try:
        if len(canonical(t))>65536:bad('Non-Condon task exceeds input limit')
    except (ValueError,TypeError,RecursionError) as exc:
        bad('Cannot canonicalize finite non-Condon data: '+str(exc))
    if type(t) is not dict or set(t)!={'schema','condon_task','dipole_domain_bohr'} or t['schema']!=SCHEMA:
        bad('Specify original paired harmonic task and an explicit dipole domain')
    dom=tuple(map(float,matrix(t['dipole_domain_bohr'],(2,))))
    if not .75<=dom[0]<dom[1]<=8. or not .05<=dom[1]-dom[0]<=6.:
        bad('Dipole model requires an ordered bounded bond domain in Bohr')
    return t,dom


def gaussian_prob(x,y,a,R,erfc):
    l=(x-R)*math.sqrt(a);r=(y-R)*math.sqrt(a)
    if l>=0:return .5*(erfc(l)-erfc(r))
    if r<=0:return .5*(erfc(-r)-erfc(-l))
    return 1.-.5*(erfc(-l)+erfc(r))


def hermite_products(x,n,absolute=False):
    X=np.asarray(x)
    if absolute:X=abs(X)
    p=[np.ones_like(X)]
    if n:p.append(math.sqrt(2.)*X)
    s=1 if absolute else -1
    for k in range(1,n):
        p.append(math.sqrt(2./(k+1))*X*p[-1]+s*math.sqrt(k/(k+1))*p[-2])
    return np.stack(p)


def oscillator_upper_tail(x,n,erfc):
    if x<0:return np.clip(1.-oscillator_upper_tail(-x,n,erfc),0.,1.)
    hs=hermite_products(x,n)*math.pi**-.25*math.exp(-.5*x*x)
    vals=[.5*float(erfc(x))]
    for k in range(1,n+1):vals.append(vals[-1]+float(hs[k]*hs[k-1])/math.sqrt(2*k))
    return np.clip(vals,0.,1.)


def physical_out_tail(d,au,ag,Ru,Rl,n,z,weights,prim,erfc):
    # Midpoint dipole norm, after subtracting a scalar identity. Homonuclear
    # m01=0 and s<=exp(-a_min R^2); heteronuclear 1-s^2 bounded using s(0).
    if z[0]==z[1]:
        C=1./math.sqrt(2*(min(prim)-FP));A=1.;kind='homonuclear 2e bound R+C'
    else:
        s0=sum(weights)+FP
        if not 0<s0<1.:stop('Heteronuclear all-R dipole bound cannot resolve coalescent overlap')
        A=1./(1.-s0*s0);C=0.;kind='heteronuclear 2e bound R/(1-s(0)^2)'
    U=[];L=[]
    for left,br in [(True,d[0]),(False,d[1])]:
        xu=math.sqrt(au)*(br-Ru);xl=math.sqrt(ag)*(br-Rl)
        v=-xu if left else xu
        p0=.5*float(erfc(v));p1=math.exp(-v*v)/(2*math.sqrt(math.pi))
        p2=max(0.,.5*p0+v*p1)
        # Magnify potentially negative cross term to make a smooth majorant.
        B=A*Ru+C
        pu=B*B*p0+2*abs(B)*A/math.sqrt(au)*p1+A*A/au*p2
        U.append(max(0.,pu)*(1.+FP))
        L.append(np.minimum(1.,oscillator_upper_tail(-xl if left else xl,n,erfc)+FP))
    O=np.sqrt(U[0]*L[0])+np.sqrt(U[1]*L[1])+FP
    return O,dict(domain_bohr=list(d),two_electron_dipole_envelope_kind=kind,
        envelope_A_dimensionless=A,envelope_C_e_Bohr=C,
        prepared_dipole_squared_tail_left_right_e2_Bohr2=U,
        lower_oscillator_tail_left_probability_upper=L[0].tolist(),lower_oscillator_tail_right_probability_upper=L[1].tolist(),
        interpretation='Truncated on the explicit positive-R interval. This bounds any uncomputed contribution from R>0 under any normalized orthogonal electronic continuation, even if no physical continuation is well defined there.')


class Optical:
    def __init__(self,S,i,j,domain):
        from scipy.special import erfc,roots_legendre
        self.erfc=erfc
        self.z=[1+(x=='He') for x in S['symbols']]
        self.i=i;self.j=j
        self.curve=di.Curve(self.z,i)
        self.domain=domain
        self.Ru=S['upper_relaxed']['bond_bohr'];self.Rl=S['lower_relaxed']['bond_bohr']
        self.au=S['upper_relaxed']['omega_Ha']*S['reduced_mass_in_me']
        self.ag=S['lower_relaxed']['omega_Ha']*S['reduced_mass_in_me']
        self.n=max(x['final_v'] for x in S['lines'])
        if self.n>MAX_N:stop('Too many photon-open states for the bounded non-Condon model')
        if not domain[0]<min(self.Ru,self.Rl)<=max(self.Ru,self.Rl)<domain[1]:
            stop('Dipole domain must contain both authenticated minima')
        self.axis=np.array([0.,0.,1.])
        self.ph=np.array([1.,-1.,1.])
        self.hom=self.z[0]==self.z[1]
        self.cells=[]
        self.total_boxes=0
        self.veil={}
        self.dip_cache={}
        self.max_origin_law=0.
        self.max_origin_offdiagonal=0.
        self.max_nuclear_offdiagonal=0.
        order=max(32,(self.n+1+2*POWER+2)//2)
        self.Q,self.w=roots_legendre(order)
        self.pref=(self.au*self.ag)**.25/math.sqrt(math.pi)
        self.exp_fact=float(math.factorial(POWER+1))
        self.O,self.out_scope=physical_out_tail(domain,self.au,self.ag,self.Ru,self.Rl,self.n,
           self.z,self.curve.ws[1],self.curve.alpha[1],self.erfc)
        if max(self.O)>OUT_TARGET:
            stop(f'Bounded dipole domain omits too much possible transition amplitude: max outside bound {max(self.O):.6g} e Bohr')
        self.ap(domain[0]);self.ap(domain[1])

    def centered_position_maj(self,a,b):
        C=self.curve
        alpha=C.alpha[1]; E=np.exp(-alpha*a*a)
        def derivatives(w):
            A=abs(w)*E
            return float(sum(A)),float(2*b*sum(A*alpha)),float(sum(A*(2*alpha+4*b*b*alpha*alpha)))
        s,s1,s2=derivatives(C.ws[1]);s+=FP;s1+=FP;s2+=FP
        F=1.-s*s
        if F<=0.:stop('Cannot bound the AO metric on selected optical dipole cell')
        f1=2*s*s1;f2=2*(s1*s1+s*s2)
        if self.hom:
            m=m1=m2=0.
        else:
            t,t1,t2=derivatives(C.ws[1]*(C.center[1]-.5))
            m,m1,m2=b*t,t+b*t1,2*t1+b*t2
        i,i1,i2=1./F,f1/F**2,2*f1*f1/F**3+f2/F**2
        j,j1,j2=F**-.5,.5*f1/F**1.5,.75*f1*f1/F**2.5+.5*f2/F**1.5
        v0=m*i+.5*b*j
        v1=m1*i+m*i1+.5*j+.5*b*j1
        v2=m2*i+2*m1*i1+m*i2+j1+.5*b*j2
        return np.array([2*v0,2*v1,2*v2])+FP

    def ap(self,r):
        if r not in self.veil:
            K,D,e,V,g,H=self.curve.point(r)
            gap=float(min(abs(e[self.j]-np.delete(e,self.j))))
            if gap<=di.GAP:stop('Selected lower singlet is not isolated on the optical domain')
            self.veil[r]=(D[0],e,V)
        return self.veil[r]

    def mu(self,r):
        if r not in self.dip_cache:
            d=self.curve.mu(r,self.axis,np.zeros(3))[2]
            o=np.array([.14,.24,-.31])
            q=self.curve.mu(r,self.axis,o)[2]
            # Full operator adds -Q origin_z I; remove arbitrary scalar.
            res=np.max(abs(q-d+(sum(self.z)-2)*o[2]*np.eye(3)))
            _,_,V=self.ap(r)
            v=V[:,self.i];u=V[:,self.j]
            orth=abs(float(u@v))
            off=abs(float(u@(q-d)@v))
            nuc=abs(self.z[1]*r-sum(self.z)*o[2])*orth
            if max(res,off,nuc)>9.e-10:stop('Optical curve fails charged-origin or nuclear-scalar orthogonality identity')
            self.max_origin_law=max(self.max_origin_law,float(res))
            self.max_origin_offdiagonal=max(self.max_origin_offdiagonal,off)
            self.max_nuclear_offdiagonal=max(self.max_nuclear_offdiagonal,nuc)
            d=d-np.trace(d)/3.*np.eye(3)
            self.dip_cache[r]=d
        return self.dip_cache[r]

    def cover(self,a,b,depth=0):
        self.total_boxes+=1
        if self.total_boxes>2*MAX_CELLS or depth>17:stop('Bounded optical curve interpolation exhausted its work budget')
        Rc,g,err,B=self.curve.cell(a,b)
        _,e,V=self.ap(Rc)
        gaps=[float(min(abs(e[k]-np.delete(e,k)))) for k in (self.j,self.i)]
        lows=[float(gap-2*err) for gap in gaps]
        coeff=[math.sqrt(max(0.,1.-(err/(gap-err))**2)) if err<gap else 0. for gap in gaps]
        if min(lows)>di.GAP and min(coeff)>COEFF_OVERLAP:
            derivatives=[]
            if self.hom:
                p=np.diag(V.T@(self.ph[:,None]*V))
                if np.min(abs(p))<1.-1.e-9:stop('Electronic inversion parity cannot be authenticated on optical domain')
            for k,L in zip((self.j,self.i),lows):
                if self.hom:
                    group=[z for z in range(3) if z!=k and p[z]*p[k]>0.]
                    if not group:
                        derivatives.append((0.,0.));continue
                    L=float(min(abs(e[k]-e[z]) for z in group)-2*err)
                    if L<=di.GAP:stop('Same-inversion-sector reduced resolvent bound is unresolved')
                d=B[1]/L;dd=B[2]/L+5*B[1]**2/L**2
                derivatives.append((d,dd))
            m0,m1,m2=self.centered_position_maj(a,b)
            vl,vu=derivatives
            d2=m2+2*(vl[0]+vu[0])*m1+(vl[1]+vu[1]+2*vl[0]*vu[0])*m0
            clip=(b-a)**2/8*d2+FP
            prob=max(0.,float(gaussian_prob(a,b,self.au,self.Ru,self.erfc)))+2.e-17
            budget=INT_TARGET*math.sqrt((b-a)/(self.domain[1]-self.domain[0]))
            if clip*math.sqrt(prob)<=budget:
                self.cells.append(dict(a_bohr=a,b_bohr=b,q_center_bohr=Rc,
                    both_upper_lower_gap_lower_Ha=lows,coefficient_chart_overlap_lower=coeff,
                    signed_dipole_second_derivative_abs_bound_e_per_Bohr=d2,linear_dipole_interp_abs_bound_e_Bohr=clip,
                    prepared_probability_bound=prob))
                return
        m=(a+b)*.5
        self.cover(a,m,depth+1);self.cover(m,b,depth+1)

    def stitch(self):
        a,b=self.domain
        self.cover(a,self.Ru);n_left=len(self.cells)
        self.cover(self.Ru,b)
        _,_,W=self.ap(self.Ru);anchor=W[:,[self.j,self.i]].copy()
        if anchor[:,0]@self.mu(self.Ru)@anchor[:,1]<0:
            anchor[:,1]*=-1
        anchor_mu=float(anchor[:,0]@self.mu(self.Ru)@anchor[:,1])
        if anchor_mu<fc.MIN_BRIGHT:stop('Prepared-state electronic optical phase anchor is dark')
        def side(cells,key,prev_key):
            out=[]
            prev=self.Ru;v=anchor
            for c in cells:
                Rc=c['q_center_bohr'];x=c[key]
                _,_,w=self.ap(Rc);_,_,u=self.ap(x)
                w=w[:,[self.j,self.i]].copy();u=u[:,[self.j,self.i]].copy()
                q=np.sign(np.sum(w*v,axis=0))
                if np.any(q==0):stop('Unresolved optical eigenspace chart handoff')
                w*=q[None,:]
                s=np.sign(np.sum(w*u,axis=0))
                if np.any(s==0):stop('Unresolved optical boundary phase sign')
                u*=s[None,:]
                qmin=float(min(abs(np.sum(w*v,axis=0)).min(),abs(np.sum(w*u,axis=0)).min()))
                if qmin<min(c['coefficient_chart_overlap_lower'])-1.e-9:
                    stop('Electronic chart does not realize its overlap lower bound')
                # Independent implementation diagnostic: physical rather than
                # orthonormal coefficient overlap on the inherited moving AOs.
                sv=self.ap(prev)[0];su=self.ap(x)[0]
                Q=sv[:,None]*self.curve.ideal_S_transfer(prev,x)*su[None,:]
                physical=float(np.min(np.diag(v.T@Q@u)))
                if physical<.95:stop('Actual moving-AO signed phase join failed')
                out.append((x,u))
                c['coefficient_phase_witness_min']=qmin
                c['physical_same_state_overlap_min']=physical
                c[prev_key.replace('bohr','mu_e_Bohr')]=float(v[:,0]@self.mu(prev)@v[:,1])
                c[key.replace('bohr','mu_e_Bohr')]=float(u[:,0]@self.mu(x)@u[:,1])
                prev=x;v=u
            return out
        left=side(self.cells[:n_left][::-1],'a_bohr','b_bohr')
        right=side(self.cells[n_left:],'b_bohr','a_bohr')
        curve=left[::-1]+[(self.Ru,anchor)]+right
        return anchor_mu,curve

    def quadrature(self,c):
        a=c['a_bohr'];b=c['b_bohr'];l=c['a_mu_e_Bohr'];r=c['b_mu_e_Bohr']
        half=(b-a)*.5;x0=(a+b)*.5;x=x0+half*self.Q
        p=hermite_products(math.sqrt(self.ag)*(x-self.Rl),self.n)
        ell=.5*(l+r)+.5*(r-l)*self.Q
        g=-.5*(self.au*(x-self.Ru)**2+self.ag*(x-self.Rl)**2)
        Y=half*self.pref*(p@(self.w*ell*np.exp(g)))
        Q=half*(self.au*(x0-self.Ru)+self.ag*(x0-self.Rl))
        H=.5*(self.au+self.ag)*half**2. 
        lim=abs(Q)+H
        # GL exactly integrates (linear dipole)*(polynomial Hermite)*(Taylor of
        # degree POWER in the quadratic Gaussian exponent) in real arithmetic.
        assert 2*len(self.w)-1>=self.n+1+2*POWER
        if lim>10.:stop('Finite optical cell too large for its analytic Gauss quadrature remainder')
        t=math.sqrt(self.ag)*max(abs(a-self.Rl),abs(b-self.Rl))
        P=hermite_products(t,self.n,absolute=True)
        factor=4*half*self.pref*max(abs(l),abs(r))*math.exp(-.5*(self.au*(x0-self.Ru)**2+self.ag*(x0-self.Rl)**2)+lim)
        B=factor*P*lim**(POWER+1)/self.exp_fact
        if not np.isfinite(Y).all() or not np.isfinite(B).all():
            stop('Optical oscillatory quadrature could not be bounded')
        # Parseval norm of the projected linear-dipole source. This is not
        # the unchanged prior FC ledger and controls unreported non-Condon levels.
        A=self.au
        wt=math.sqrt(A/math.pi)*math.exp(-A*(x0-self.Ru)**2)
        proj=half*math.sqrt(A/math.pi)*float(self.w@(ell*ell*np.exp(-A*(x-self.Ru)**2)))
        J=2*A*abs(x0-self.Ru)*half+A*half*half
        rem=4*half*wt*max(abs(l),abs(r))**2*math.exp(J)*J**(POWER+1)/self.exp_fact
        if not math.isfinite(proj) or not math.isfinite(rem):
            stop('Finite non-Condon squared source norm bound failed')
        return Y,B,proj,rem

    def run(self,S):
        mu,curve=self.stitch()
        if abs(mu*mu-S['fixed_electronic_Condon_dipole_strength_e2_Bohr2'])>9.e-10:
            stop('Dipole phase anchor magnitude differs from authenticated old Condon transition')
        ys,bs,ns,nbs=zip(*(self.quadrature(c) for c in self.cells))
        amplitudes=np.array([math.fsum(float(s[k]) for s in ys) for k in range(self.n+1)])
        qbounds=np.sum(bs,axis=0)+QUAD_NUM
        Ab=math.sqrt(math.fsum(c['linear_dipole_interp_abs_bound_e_Bohr']**2*c['prepared_probability_bound'] for c in self.cells))
        if Ab>INT_TARGET*(1.+1.e-8):stop('Optical interpolation remainder exceeds its declared target')
        data=[]
        for z in S['lines']:
            k=z['final_v'];a=float(amplitudes[k]);tot=Ab+qbounds[k]+self.O[k]
            counts=(max(0.,abs(a)-tot)**2,(abs(a)+tot)**2)
            data.append(dict(final_v=k,prepared_v=0,photon_model_Ha=z['photon_Ha'],photon_model_eV=z['photon_eV'],
                 signed_truncated_vibronic_dipole_model_amplitude_e_Bohr=a,
                 linear_dipole_interpolation_amplitude_error_bound_e_Bohr=Ab,
                 analytic_Gauss_and_numerical_amplitude_error_bound_e_Bohr=float(qbounds[k]),
                 positive_distance_outside_domain_amplitude_error_bound_e_Bohr=float(self.O[k]),
                 all_amplitude_error_bound_assuming_any_outside_continuation_e_Bohr=float(tot),
                 squared_truncated_model_dipole_strength_e2_Bohr2=a*a,
                 squared_dipole_model_strength_enclosure_e2_Bohr2=list(counts),
                 sign_resolved_relative_to_prepared_anchor_under_bound=bool(abs(a)>tot),
                 Condon_reference_squared_strength_e2_Bohr2=z['Condon_dipole_factor_e2_Bohr2']))
        norms=math.fsum(ns); norm_upper=norms+math.fsum(nbs)+QUAD_NUM
        reported_lower=math.fsum(max(0.,abs(float(amplitudes[z['final_v']]))-float(qbounds[z['final_v']]))**2 for z in data)
        lost=max(0.,norm_upper-reported_lower)
        outside_L2=math.sqrt(sum(self.out_scope['prepared_dipole_squared_tail_left_right_e2_Bohr2']))
        missing=(math.sqrt(lost)+Ab+outside_L2)**2
        maxv=math.floor(S['harmonic_0_0_model_bounds_Ha'][1]/S['lower_relaxed']['omega_enclosure_Ha'][0])
        reported={v['final_v'] for v in data}
        return dict(lines=data,upper_anchor_mu_e_Bohr=mu,phase_anchor_bond_bohr=self.Ru,
             non_Condon_unreported_vibrational_levels={
             'highest_possibly_photon_open_v_given_inherited_harmonic_bounds':maxv,
             'all_possibly_open_v_reported':all(k in reported for k in range(maxv+1)),
             'reported_only_prior_qualified_open_labels':True,
             'interpolant_source_total_squared_norm_e2_Bohr2':norms,
             'max_total_missing_squared_strength_all_unreported_levels_e2_Bohr2':missing,
             'interpretation':'Parseval upper bound includes all unreported harmonic labels (including photon-closed labels), not just potentially open. It is independent of the old FC probability-tail ledger.'},

             optical_domain_scope=self.out_scope,whole_joint_optical_domain_cell_count=len(self.cells),
             whole_joint_optical_domain_cells=self.cells,minimum_optical_domain_gap_lower_Ha=min(min(x['both_upper_lower_gap_lower_Ha']) for x in self.cells),
             physical_moving_AO_overlap_min=min(x['physical_same_state_overlap_min'] for x in self.cells),
             curve_signed_scalar_bond_axis_at_nodes=[[v,float(A[:,0]@self.mu(v)@A[:,1])] for v,A in curve],
             analytic_Gauss_order=len(self.w),analytic_exponential_truncation_degree=POWER,
             max_individual_outside_domain_amplitude_error_bound_e_Bohr=float(max(self.O)),
             interpolation_amplitude_error_bound_e_Bohr=Ab,
             charged_total_operator_origin_law_max_e_Bohr=self.max_origin_law,
             selected_transition_origin_shift_max_e_Bohr=self.max_origin_offdiagonal,
             selected_transition_nuclear_scalar_abs_max_e_Bohr=self.max_nuclear_offdiagonal)


def run(t):
    task,domain=read(t)
    S=fc.run(task['condon_task'])
    qual=Optical(S,S['upper_singlet_ordinal']-1,S['lower_singlet_ordinal']-1,domain).run(S)
    return dict(ok=True,schema=SCHEMA,method='bounded R-dependent length-gauge dipole integrated against paired harmonic FCI/STO-3G diatomic stretch functions',
        canonical_task_sha256=sha(task),canonical_prior_Condon_receipt_sha256=sha(S),symbols=S['symbols'],charge=S['charge'],isotopes=S['isotopes'],
        upper_singlet_ordinal=S['upper_singlet_ordinal'],lower_singlet_ordinal=S['lower_singlet_ordinal'],
        model_harmonic_0_0_Ha=S['harmonic_0_0_Ha'],model_harmonic_0_0_eV=S['harmonic_0_0_eV'],
        electronic_vertical_gap_Ha=S['emitting_geometry_electronic_vertical_gap_Ha'],
        unchanged_harmonic_Condon_open_closed_and_R_negative_basis_ledger=S['weight_ledger'],
        prior_model_positive_and_negative_diagnostics=S['diagnostics'],
        phase_convention='Real normalized states on continuous orthonormalized moving-AO eigenprojector charts; gauge fixed to positive scalar dipole at upper relaxed bond. Global electronic rephasing changes all amplitude signs together but not squared strengths; relative sign along the domain is retained.',
        integration_harmonic_model={'upper_center_bohr':S['upper_relaxed']['bond_bohr'],'lower_center_bohr':S['lower_relaxed']['bond_bohr'],
            'upper_omega_Ha':S['upper_relaxed']['omega_Ha'],'lower_omega_Ha':S['lower_relaxed']['omega_Ha'],'reduced_mass_in_me':S['reduced_mass_in_me']},
        amplitude_bound_scope='Fixed authenticated central harmonic parameters and electronic model; this is not an enclosure of force-constant uncertainty or of model errors.',
        arithmetic='Real-arithmetic spectral, interpolation and quadrature inequalities evaluated with conservative binary64 slack; not formal directed rounding.',
        interpretation='R-dependent model amplitude integrated only over the qualified positive bond interval. Analytic bounded omissions, no extrapolation/renormalization, no anharmonic, rotational, empirical, rate or lifetime prediction.',
        **qual)
