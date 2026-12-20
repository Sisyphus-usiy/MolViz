"""Resolved finite-basis electronic sticks from a guarded 2e diatomic minimum."""
from pathlib import Path
import json
import math
import numpy as np
from .fci_singlet_plane import EX,COEF,Error,bad,stop,matrix
from .fci_singlet_vertical_emission import canonical,sha

SCHEMA='molviz.fci-relaxed-diatomic-emission/1'
GAP=.001
EVAL_MARGIN=3.e-11
SLOPE_MARGIN=3.e-10
DARK=1.e-8
FACT=np.array([math.factorial(k) for k in range(5)],float)
SQ=math.sqrt(.5)
# Ordered symmetric AO products 00, (01+10)/sqrt(2), 11.
T=np.array([[1,0,0,0],[0,SQ,SQ,0],[0,0,0,1.]])
U=SQ*np.array([[1,1],[1,-1.]])
W=T@np.kron(U,U)@T.T
TDAB=np.array([[0,1],[1,2]])
PA=np.array([0,0,1])
PB=np.array([0,1,1])


def power(x,p,lower=None):
    """Taylor coefficient recurrence x y'=p x' y; optionally bound |y_n|."""
    y=np.empty(len(x))
    major=lower is not None
    u=lower if major else x[0]
    if not u>0:stop('Singlet moving AO metric is not demonstrably positive')
    y[0]=u**p
    for n in range(len(x)-1):
        plus=sum(p*(k+1)*x[k+1]*y[n-k] for k in range(n+1))
        minus=sum(x[k]*(n-k+1)*y[n-k+1] for k in range(1,n+1))
        y[n+1]=(abs(plus)+minus if major else plus-minus)/((n+1)*u)
    return y


def series_product(x,y,fn):
    return np.stack([sum(fn(x[j],y[k-j]) for j in range(k+1)) for k in range(len(x))])


def induced(x):
    # For a real symmetric matrix the infinity norm bounds its spectral norm.
    return float(np.linalg.norm(x,ord=np.inf))


class Curve:
    def __init__(self,z,n):
        try:
            from scipy.special import hyp1f1
            from scipy.optimize import brentq
        except ImportError:
            raise Error('E_ENGINE_MISSING','Diatomic Gaussian and radial root guard need optional SciPy') from None
        self.hyp=hyp1f1;self.brentq=brentq
        self.z=np.asarray(z);self.n=n
        self.Cu=int(z[0]*z[1])
        ex=EX[self.z-1]; c=COEF*(2*ex/np.pi)**.75
        ss=np.einsum('ai,aj,aij->a',c,c,(np.pi/(ex[:,:,None]+ex[:,None,:]))**1.5)
        c=c/np.sqrt(ss)[:,None]
        a,b=PA,PB
        ee=np.broadcast_to(ex[a,:,None],(3,3,3)).reshape(3,9)
        ff=np.broadcast_to(ex[b,None,:],(3,3,3)).reshape(3,9)
        w=(c[a,:,None]*c[b,None,:]).reshape(3,9)
        p=ee+ff; m=ee*ff/p
        self.alpha=m*(a-b)[:,None]**2
        self.kin0=3*m;self.kin1=-2*m*self.alpha
        self.center=(ee*a[:,None]+ff*b[:,None])/p
        self.ws=w*(np.pi/p)**1.5
        self.wv=w*2*np.pi/p
        self.betaN=[p*(self.center-i)**2 for i in range(2)]
        P=p.ravel()
        Q=self.center.ravel()
        w=w.ravel()
        self.alpha2=self.alpha.ravel()[:,None]+self.alpha.ravel()
        self.betaR=(P[:,None]*P/(P[:,None]+P))*(Q[:,None]-Q)**2
        self.wr=2*np.pi**2.5*w[:,None]*w/(P[:,None]*P*np.sqrt(P[:,None]+P))
        self.points={}
        self.cover=[]

    def Fexp(self,a,b,q,n,major):
        # kth coefficient of exp(-a q) F0(b q); derivative of F_j is -F_(j+1).
        e=np.exp(-a*q)
        w=[self.hyp(k+.5,k+1.5,-b*q)/(2*k+1) for k in range(n+1)]
        if major:
            w=[x*(1.+EVAL_MARGIN)+EVAL_MARGIN for x in w]
            e=e*(1.+EVAL_MARGIN)+EVAL_MARGIN
        s=1. if major else -1.
        return [e*sum((s*a)**(k-j)/FACT[k-j]*(s*b)**j/FACT[j]*w[j] for j in range(k+1)) for k in range(n+1)]

    def jet(self,q,n,upper=None):
        major=upper is not None; sign=1. if major else -1.
        a=self.alpha; k=np.exp(-a*q)
        if major:k=k*(1.+EVAL_MARGIN)+EVAL_MARGIN
        e=np.stack([k*(sign*a)**j/FACT[j] for j in range(n+1)])
        sj=np.sum(self.ws[None]*e,axis=2)
        if not major:
            sj[0,[0,2]]=1.0
        else:
            sj[0,[0,2]]=1.0+EVAL_MARGIN
        sj[1:,[0,2]]=0.
        if major:
            poly=np.maximum(abs(self.kin0+q*self.kin1),abs(self.kin0+upper*self.kin1))
            p1=abs(self.kin1)
        else:
            poly=self.kin0+q*self.kin1
            p1=self.kin1
        hj=np.sum(self.ws*e*poly,axis=2)
        hj[1:]+=np.sum(self.ws*e[:-1]*p1,axis=2)
        for i,z in enumerate(self.z):
            j=np.stack(self.Fexp(a,self.betaN[i],q,n,major))
            hj+=sign*z*np.sum(self.wv*j,axis=2)
        # Slots are chemist (i j | k l); row i,k and column j,l in product basis.
        def elec(v):
            H=v.reshape(3,9,3,9).sum(axis=(1,3))
            return H[TDAB[:,:,None,None],TDAB[None,None,:,:]].transpose(0,2,1,3).reshape(4,4)
        Gj=np.stack([elec(self.wr*x) for x in self.Fexp(self.alpha2,self.betaR,q,n,major)])
        sm=sj[:,TDAB];hm=hj[:,TDAB]
        K=series_product(hm,sm,np.kron)+series_product(sm,hm,np.kron)+Gj
        left=abs(W.T@T) if major else W.T@T
        A=left@K@left.T
        s=sj[:,1]
        xs=s.copy(); ys=s.copy()
        xs[0]=1.+s[0]
        if major:
            bot_s=float(np.sum(self.ws[1]*np.exp(-self.alpha[1]*upper)))-EVAL_MARGIN
            m1=1.+bot_s;m2=1.-s[0]
            pr=power(xs,-1.,m1); bu=power(ys,-1.,m2)
            co=series_product(power(xs,-.5,m1),power(ys,-.5,m2),lambda a,b:a*b)
        else:
            ys=-ys;ys[0]+=1.
            pr=power(xs,-1.);bu=power(ys,-1.)
            co=series_product(power(xs,-.5),power(ys,-.5),lambda a,b:a*b)
        D=np.column_stack((pr,co,bu))
        R=series_product(D,A,lambda d,M:d[:,None]*M)
        R=series_product(R,D,lambda M,d:M*d[None,:])
        if major:
            R=R*(1.+EVAL_MARGIN)+EVAL_MARGIN
        else:
            R=.5*(R+R.transpose(0,2,1))
        return R,D

    def point(self,r):
        if r not in self.points:
            K,D=self.jet(r*r,3)
            e,v=np.linalg.eigh(K[0])
            rK=2*r*K[1]
            sK=2*K[1]+8*r*r*K[2]
            P=v.T@rK@v; Q=v.T@sK@v
            roots=np.arange(3)!=self.n
            gaps=e[self.n]-e[roots]
            if min(abs(gaps))<=GAP:
                stop('Selected upper singlet is not isolated on the proposed bond interval')
            g=float(P[self.n,self.n]-self.Cu/(r*r))
            H=float(Q[self.n,self.n]+2*np.sum(P[roots,self.n]**2/gaps)+2*self.Cu/(r**3))
            self.points[r]=(K,D,e,v,g,H)
        return self.points[r]

    def ideal_S_transfer(self,x,y):
        # Distinct moving AO geometries, same canonically oriented nuclear labels.
        ex=EX[self.z-1]
        c=COEF*(2*ex/np.pi)**.75
        ss=np.einsum('ai,aj,aij->a',c,c,(np.pi/(ex[:,:,None]+ex[:,None,:]))**1.5)
        c=c/np.sqrt(ss)[:,None]
        ee=ex[:,None,:,None];ff=ex[None,:,None,:]
        p=ee+ff; m=ee*ff/p
        rs=(np.arange(2)*x)[:,None]-(np.arange(2)*y)[None,:]
        s=np.sum(c[:,None,:,None]*c[None,:,None,:]*(np.pi/p)**1.5*np.exp(-m*rs[:,:,None,None]**2),axis=(2,3))
        return W.T@T@np.kron(s,s)@T.T@W

    def derivatives_bound(self,a,b,K):
        raw,_=self.jet(a*a,4,upper=b*b)
        raw=raw*FACT[:,None,None]
        dq=(b*b-a*a)*.5
        m=[None]+[induced(FACT[k]*K[k])+dq*induced(raw[k+1])+EVAL_MARGIN for k in range(1,4)]
        M=[None,2*b*m[1],2*m[1]+4*b*b*m[2],12*b*m[2]+8*b**3*m[3]]
        return M

    def cell(self,a,b):
        # Center in q, not R, for the Taylor-majorized matrix jets.
        r=math.sqrt((a*a+b*b)*.5)
        P=self.point(r)
        M=self.derivatives_bound(a,b,P[0])
        rr=max(b-r,r-a)
        err=M[1]*rr+EVAL_MARGIN
        E=P[2]
        g=float(min(abs(E[self.n]-np.delete(E,self.n)))-2*err)
        return r,g,err,M

    def isolated(self,a,b,depth=0):
        if len(self.cover)>2400 or depth>19:
            stop('Whole-interval electronic isolation exceeded the declared proof budget')
        r,g,err,M=self.cell(a,b)
        if g>GAP:
            self.cover.append(dict(lo_bohr=a,hi_bohr=b,center_bohr=r,upper_gap_lower_Ha=g,operator_delta_upper_Ha=err,
                 analytic_K_first_norm_upper_Ha_per_Bohr=M[1]))
            return g
        m=(a+b)*.5
        return min(self.isolated(a,m,depth+1),self.isolated(m,b,depth+1))

    def local_min(self,seed,lo,hi):
        gl,gh=self.point(lo)[4],self.point(hi)[4]
        if not gl < -SLOPE_MARGIN or not gh > SLOPE_MARGIN:
            stop('Bond interval does not bracket a negative-to-positive upper-state stationary point')
        iso=self.isolated(lo,hi)
        r=float(self.brentq(lambda x:self.point(x)[4],lo,hi,xtol=1.e-13,rtol=1.e-14))
        rejects=[]
        for h in (1.e-3,3.e-4,1.e-4,3.e-5,1.e-5,3.e-6,1.e-6,3.e-7,1.e-7,3.e-8,1.e-8):
            a,b=r-h,r+h
            if not lo<a<b<hi:continue
            Rc,g,err,M=self.cell(a,b)
            L=self.point(Rc)[5]
            aa,bb=self.point(a)[4],self.point(b)[4]
            if g<=GAP:continue
            third=M[3]+6*M[1]*M[2]/g+12*M[1]**3/(g*g)+6*self.Cu/a**4
            curvature=L-third*max(b-Rc,Rc-a)-SLOPE_MARGIN
            if aa < -SLOPE_MARGIN and bb > SLOPE_MARGIN and curvature>0.:
                break
            rejects.append([a,b,aa,bb,curvature])
        else:
            stop('No positive-curvature bond interval encloses the stationary point with signed margins')
        es=self.point(Rc)[2]
        sep=float(min(np.diff(es))-2*err)
        if sep<=GAP:
            stop('Lower states not individually resolvable over the local minimum enclosure; no line coalescing')
        overlaps=[]
        for c in self.cover:
            p,q=c['lo_bohr'],c['hi_bohr']
            _,D1,_,V1,_,_=self.point(p)
            _,D2,_,V2,_,_=self.point(q)
            S=self.ideal_S_transfer(p,q)
            vv=(V1[:,self.n]*D1[0])@S@(V2[:,self.n]*D2[0])
            if abs(vv)<.95 or abs(vv)>1.+EVAL_MARGIN:
                stop('Moving-basis upper-state overlap diagnostic rejected an accepted cover cell')
            overlaps.append(float(abs(vv)))
            c['endpoint_moving_AO_overlap_abs']=float(abs(vv))
        if not overlaps:stop('No accepted electronic cover cells')
        return r,dict(full_qualified_bond_interval_bohr=[lo,hi],original_seed_bond_bohr=seed,
            upper_path_gap_lower_Ha=iso,nontrivial_full_interval=True,whole_path_cell_count=len(self.cover),
            full_interval_cells=self.cover,minimum_cell_endpoint_upper_moving_AO_overlap=min(overlaps),
            root_inclusion_bracket_bohr=[a,b],qualified_convexity_bracket_bohr=[a,b],all_distinct_gap_lower_Ha=sep,
            local_center_electronic_levels_Ha=es.tolist(),local_center_operator_delta_upper_Ha=err,local_center_bohr=Rc,
            outer_endpoint_signed_upper_slopes_Ha_per_Bohr=[gl,gh],
            bracket_endpoint_signed_upper_slopes_Ha_per_Bohr=[aa,bb],gradient_num_margin_Ha_per_Bohr=SLOPE_MARGIN,
            analytic_total_energy_Hessian_center_Ha_per_Bohr2=L,
            analytic_total_energy_third_abs_upper_Ha_per_Bohr3=third,local_curvature_lower_Ha_per_Bohr2=curvature,
            unqualified_wider_local_brackets=rejects,
            arithmetic='analytic Gaussian/Boys and simple-root inequalities evaluated with conservative fixed binary64 slack, not formal directed-rounding interval arithmetic')

    def mu(self,r,axis,origin):
        rs=np.exp(-self.alpha*r*r)
        probs=(self.ws*rs).sum(axis=1)
        S=probs[TDAB];np.fill_diagonal(S,1.)
        a=r*(self.ws*rs*self.center).sum(axis=1)[TDAB]
        moments=np.einsum('a,ij->aij',axis,a)-np.einsum('a,ij->aij',origin,S)
        G=T@np.kron(S,S)@T.T
        N=self.z[1]*r*axis-int(sum(self.z))*origin
        Lt=W.T@T
        D=self.point(r)[1][0]
        out=[]
        for i in range(3):
            el=-Lt@(np.kron(moments[i],S)+np.kron(S,moments[i]))@Lt.T
            el+=N[i]*(W.T@G@W)
            out.append(D[:,None]*el*D[None,:])
        return np.array(out)

    def lines(self,r,axis,c):
        from scipy import constants
        K,D,en,V,g,H=self.point(r)
        N=self.Cu/r
        A=V.T@K[0]@V-np.diag(en)
        if induced(A)>EVAL_MARGIN or induced(V.T@V-np.eye(3))>EVAL_MARGIN:
            stop('Unresolved orthogonalized electronic eigenvectors')
        m=self.mu(r,axis,np.zeros(3))
        t=np.array([.23,-.41,.19]);mshift=self.mu(r,axis,t)
        Q=int(sum(self.z))-2
        origin_law=float(np.max(abs(mshift-m+np.einsum('x,ij->xij',Q*t,np.eye(3)))))
        v=V[:,self.n]
        if origin_law>7.e-10:
            stop('Total electric dipole charged-origin law failed')
        lines=[]
        eh=constants.physical_constants['Hartree energy'][0]
        for j in range(self.n):
            Vj=V[:,j];d=np.einsum('i,xij,j->x',Vj,m,v)
            dm=np.einsum('i,xij,j->x',Vj,mshift,v)
            oerr=float(np.max(abs(d-dm)))
            axial=float(np.max(abs(d-(d@axis)*axis)))
            if max(oerr,axial)>7.e-10:stop('Resolved line violates origin or cylinder dipole symmetry')
            Dd=np.outer(d,d);power=float(d@d)
            if self.z[0]==self.z[1]:
                parity=W.T@T@np.kron(np.fliplr(np.eye(2)),np.fliplr(np.eye(2)))@T.T@W
                if induced(parity@K[0]-K[0]@parity)>7.e-10:
                    stop('Homonuclear electronic Hamiltonian violates inversion parity')
                pj=float(Vj@parity@Vj);pu=float(v@parity@v)
                if min(abs(pj-1.),abs(pj+1.))>7.e-10 or min(abs(pu-1.),abs(pu+1.))>7.e-10:
                    stop('Homonuclear singlets have unresolved inversion parity')
                if pj*pu>0 and math.sqrt(power)>DARK:
                    stop('Homonuclear same-parity electric dipole unexpectedly nonzero')
                parity_label=['g' if pj>0 else 'u','g' if pu>0 else 'u']
            else:
                parity_label=None
            de=float(en[self.n]-en[j])
            ec=c['local_center_electronic_levels_Ha'];delta=c['local_center_operator_delta_upper_Ha']
            dk=ec[self.n]-ec[j];low=dk-2*delta;hi=dk+2*delta
            if not low>GAP or not low<=de<=hi:
                stop('Resolved line lacks strictly positive photon gap in the accepted local bracket')
            lines.append(dict(lower_singlet_ordinal=j+1,upper_singlet_ordinal=self.n+1,lower_electronic_spin_S=0,upper_electronic_spin_S=0,
                lower_and_upper_homonuclear_inversion_parity=parity_label,
                each_lower_rank=1,photon_gap_Ha=de,local_minimum_bracket_photon_gap_Ha=[low,hi],
                photon_energy_eV=de*eh/constants.elementary_charge,vacuum_wavelength_nm=1.e9*constants.h*constants.c/(de*eh),
                dipole_dyad_e2_Bohr2=Dd.tolist(),electronic_dipole_strength_e2_Bohr2=power,
                electric_dipole_dark_at_model_tolerance=math.sqrt(power)<=DARK,
                transition_origin_check_max_e_Bohr=oerr,transverse_dipole_max_e_Bohr=axial))
        return dict(upper_total_stationary_energy_Ha=float(en[self.n]+N),
            all_three_total_singlet_energies_Ha=(en+N).tolist(),upper_force_derivative_Ha_per_Bohr=g,
            upper_internal_stretch_Hessian_Ha_per_Bohr2=H,full_singlet_eigen_residual_Ha=induced(A),
            total_dipole_charged_origin_law_max_e_Bohr=origin_law,dark_tol_e_Bohr=DARK,lines=lines)


def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>65536:bad('Input size exceeds diatomic emission limit')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError,UnicodeError,RecursionError) as exc:
            bad('Cannot read finite diatomic emission input: '+str(exc))
    try:
        if len(canonical(task))>65536:bad('Input size exceeds diatomic emission limit')
    except (ValueError,TypeError,RecursionError) as exc:
        bad('Cannot canonicalize finite diatomic input: '+str(exc))
    if type(task) is not dict or set(task)!={'schema','symbols','charge','seed_coordinates_bohr','bond_bracket_bohr','upper_singlet_ordinal'} or task['schema']!=SCHEMA:
        bad('Invalid diatomic relaxed emission schema; Bohr and one explicit upper ordinal are required')
    atom=task['symbols']
    if type(atom) is not list or len(atom)!=2 or any(type(x) is not str or x not in ('H','He') for x in atom):
        bad('Diatomic profile requires two H or He nuclei')
    z=[1+(x=='He') for x in atom]
    if type(task['charge']) is not int or task['charge']!=sum(z)-2:
        bad('Profile requires exactly two total electrons')
    i=task['upper_singlet_ordinal']
    if type(i) is not int or i not in (2,3):
        bad('Upper must be spin-singlet ordinal 2 or 3')
    X=matrix(task['seed_coordinates_bohr'],(2,3))
    a,b=map(float,matrix(task['bond_bracket_bohr'],(2,)))
    seed=float(np.linalg.norm(X[1]-X[0]))
    if np.max(abs(X))>100 or not .75<=a<seed<b<=10. or not .015<=b-a<=2.:
        bad('Require nonzero seed bond strictly inside an admissible bracket, all coordinates in Bohr')
    axis=(X[1]-X[0])/seed
    c=Curve(z,i-1)
    r,certificate=c.local_min(seed,a,b)
    out=c.lines(r,axis,certificate)
    return dict(ok=True,schema=SCHEMA,method='two-electron diatomic all-electron spin-singlet FCI/STO-3G at a qualified relaxed upper geometry',
        canonical_original_task_sha256=sha(task),symbols=atom,charge=task['charge'],upper_singlet_ordinal=i,
        internal_dof_count=1,rigid_dof_count=5,rotation_about_the_linear_axis_is_not_an_independent_displacement=True,
        relaxed_bond_bohr=r,relaxed_coordinates_bohr=np.array([X[0],X[0]+axis*r]).tolist(),
        one_qualified_local_stationary_minimum_not_global_or_dissociation_proof=True,
        interpretation='Resolved vertical electronic sticks at this upper-state relaxed geometry; no adiabatic 0-0, vibronic spectrum, radiative lifetime or experimental prediction',
        qualification=certificate,**out)
