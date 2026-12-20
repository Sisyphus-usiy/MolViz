"""One same-gauge, guarded nuclear descent for true 10e/7AO EOM-EE-CCSD."""
import copy
import numpy as np
from scipy.optimize import root
from .eom_ten_electron_sp_point import (Point,apply_closed,fock,fock_eval,full_fock,orbit_chart,orbital_derivatives,
    NAMES,O,V,PAD,need,nuclear,mo_direction,differentiate_metric,mx,ClosedShellState,solve,contract,
    B,inv_center,box_ao,sparse_h,stack,rhf_stability,root_box,exp_action)
from .eom_four_electron_segment import Model as WitnessAlgebra,Error
from .eom_ten_electron_selected_schur import selected_eigen,selected_root_box
from .eom_four_electron_adjoint import checked_solve,denominator_ratio
from .eom_sparse_sp_affine import Tgraph,ex
from .eom_sparse_sp_diatomic_model import lift_bound
from .eom_sparse_sp_triatomic_model import internal_basis
from .eom_four_electron_descent import path_rows
from .sparse_six_electron_trajectory import membership,compact
from .eom_six_electron_sp_step import geometry

ARM=1.e-4
MARGIN=2.e-9
MIN_CAP=.002
MAX_CAP=.010
MAX_PROOF_NODES=255

def displacement(X,F,cap):
    R,U=internal_basis(X)
    d=(U@(U.T@np.ravel(F))).reshape(3,3)
    norm=float(np.linalg.norm(d))
    need(norm>1.e-6,'No resolvable initial internal gradient for a guarded step; no stationarity or minimum asserted')
    Y=X-cap*d/np.max(np.linalg.norm(d,axis=1))
    return Y-X,norm

def internals(x,p):
    a,b=x[[j for j in range(3) if j!=p]]-x[p]
    v=np.clip(float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))),-1.,1.)
    return [float(np.linalg.norm(a)),float(np.linalg.norm(b)),float(np.arccos(v))]

def make_base(t,x):
    return Point([a['symbol'] for a in t['atoms']],t['charge'],x,t['singlet_rank'])

class Chord(WitnessAlgebra):
    def __init__(self,P,Q,d):
        self.P=P;self.Q=Q;self.p0=P.X;self.d=d;self.C0=P.C0;self.gauss=P.gauss
        self.det=P.det;self.orb=P.orb;self.rank=P.rank
        self.points={};self.certificates={};self.fails=[];self.tries=0
    def coords(self,s):return self.p0+s*self.d
    def raw(self,s,w):
        # SPGaussian accepts |half-width| <= .25. The equivalent use of 2d
        # with w/2 and the chain-rule 1/2,1/4 leaves expansions unchanged.
        a=self.gauss.evaluate(self.coords(s),2.*self.d,.5*w)
        return [a[n]*np.array([1.,.5,.25]).reshape((3,)+(1,)*(a[n].ndim-1)) for n in NAMES]
    def orbit(self,s,k,d=None,raw=None,boxed=False):
        if raw is None:
            J=self.gauss.evaluate(self.coords(s),self.d if d is None else d)
            raw=[J[n] for n in NAMES]
        Q=[B(a[0],PAD if boxed else 0.) for a in raw]
        D=[B(a[1],PAD if boxed else 0.) for a in raw]
        U,V=differentiate_metric(self.C0,Q[0],D[0],boxed)
        C=orbit_chart(k)[1]
        return mo_direction(Q[1]+Q[2],Q[3],U@C,D[1]+D[2],D[3],V@C)

    def point(self,s,raw=None):
        if s in self.points:return self.points[s]
        raw=self.raw(s,0.) if raw is None else raw
        Z=box_ao(self,raw,0.)
        need(Z is not None,'Moving Gaussian AO chart could not enclose the positive overlap metric')
        H,G=[B(a.m) for a in Z]
        if s==0.:
            k=self.P.k
            W=self.P.W
            F,K,h,g=fock_eval(H,G,k)
            J=W.jac('eom')
            need(mx(h.m-self.P.mo[0].m)<1.e-11 and mx(g.m-self.P.mo[1].m)<1.e-11 and mx(F.m)<1.e-10,
                 'Actual moving chart does not reconstruct the input fixed-point W/metric')
        else:
            seed=self.points[min(self.points,key=lambda u:abs(u-s))] if self.points else None
            k0,t=(self.P.k,self.P.W.t) if seed is None else (seed['x'],seed['t'])
            def f(k):
                F,K,*_=fock_eval(H,G,k);return F.m,K.m
            k=root(f,k0,jac=True,tol=6.e-13).x
            F,K,h,g=fock_eval(H,G,k)
            need(mx(F.m)<1.e-10,'Ten-electron on-path orbital point residual failed')
            W,_=solve(self.det,self.det.hamiltonian(h.m,g.m),t)
            J=W.jac('eom')
        result=dict(x=k,t=W.t,J=K.m,Jc=W.jac(),J1=J,raw=raw,h=h,g=g,W=W)
        self.points[s]=result
        return result

    def predictor(self,s,P):
        if 'signed' in P:return P['signed']
        G=self.det;W=P['W'];k=P['x'];J=P['Jc'];x=self.coords(s)
        h,g,hd,gd=self.orbit(s,k,raw=P['raw'])
        om,l,r,den,gap=W.pair(self.rank)[1:]
        Z,U=W.eom_adjoint(l,r,den)
        F0=fock(hd,gd).m.ravel()
        Orbit=orbital_derivatives(h,g,k)
        f=np.column_stack([fock(a,b).m.ravel() for a,b in Orbit])
        xf=np.linalg.solve(f,-F0)
        dh=self.det.hamiltonian(hd.m,gd.m)
        # Distinct scalar adjoint: explicit transpose orbital/cluster actions.
        oc=[];mats=[]
        for a,b in Orbit:
            T=G.hamiltonian(a.m,b.m);mats.append(T)
            oc.append(W.fixed_orbital_derivative(T,l,r,den,Z))
        z=np.linalg.solve(f.T,np.array(oc))
        en,dn=nuclear(x,self.gauss.Z);nd=float(np.sum(dn*self.d))
        adj=float(W.fixed_orbital_derivative(dh,l,r,den,Z)-z@F0+nd)
        for v,a in zip(xf,mats):dh=dh+v*a
        def H1(y):return exp_action(W.T,dh@exp_action(W.T,y,1.,G.degree),-1.,G.degree)
        rp=G.drop(H1(G.e0));tf=np.linalg.solve(J,-rp)
        v=G.lift(r);u=G.lift(l/den)
        primal=float(u@(H1(v)+W.dapply(v,tf))+nd)
        need(mx(f-P['J'])<1.e-9 and abs(primal-adj)<2.e-8 and
             max(mx(f@xf+F0),mx(J@tf+rp),mx(f.T@z-np.array(oc)),mx(W.vjp(Z)-U))<2.e-9,
             'Ten-electron signed predictor and implicit/adjoint derivatives disagree')
        result=dict(x=xf,t=tf,energy=float(W.energy+om+en),omega=float(om),adj=adj,primal=primal)
        P['signed']=result
        return result

    def bounds(self,pred,check,mid,R,limit,factors,label):
        eta,_=contract(mid,pred,R,R);q=None;radius=None
        for factor in factors:
            radius=max(factor*eta,2.e-9)
            if radius>limit:break
            output,Jac=check(radius)
            _,q=contract(mid,pred,R,Jac)
            if q<.85 and eta+q*radius<radius:return float(radius),float(q),float(eta),output
        raise Error('E_NOCONV',f'{label} contraction did not close (eta={eta}, q={q}, radius={radius})')

    def cell(self,a,b):
        if (a,b) in self.certificates:return self.certificates[a,b]
        s=.5*(a+b);w=.5*(b-a)
        try:
            raw=self.raw(s,w)
            P=self.point(s,raw);U=self.predictor(s,P)
            x,t=P['x'],P['t']
            xp,tp=w*U['x'],w*U['t']
            Z=box_ao(self,raw,w)
            need(Z is not None,'Positive moving AO metric enclosure failed')
            H,G=Z
            F,_,h0,g0=fock_eval(H,G,B(x,0.,xp))
            def rf(rho):
                _,J,h,g=fock_eval(H,G,B(x,rho,xp));return (h,g),J
            xr,xq,xe,(h,g)=self.bounds(F,rf,x,P['J'],.023,(1.03,1.2,1.7,3.),'RHF')
            f=full_fock(h,g);o,v=f[:O,:O],f[O:,O:]
            auf=float(np.linalg.eigvalsh((v.m+v.m.T)*.5)[0]-np.linalg.eigvalsh((o.m+o.m.T)*.5)[-1]
                      -np.linalg.norm(o.r,2)-np.linalg.norm(v.r,2)-2*PAD)
            G=self.det;lower=rhf_stability(self,sparse_h(G,h,g,False))
            need(min(lower)>.025 and auf>.015,'On-chord collinear RHF stability/Aufbau bound not resolved')
            Hop=sparse_h(G,h,g)
            tpred=B(t,0.,tp)
            def ccJac(rad):
                D=apply_closed(G,Hop,B(t,rad,tp));return D,D.J('residual')
            D0=apply_closed(G,Hop,tpred).residual()
            if a==b:  # preserve exact local proof; not the whole-cell recipe.
                tr,tq,te,D=self.bounds(D0,ccJac,t,P['Jc'],.055,(1.08,1.2,1.45,1.7,3.),'CCSD')
                coherent=None
            else:
                # Common affine nuclear variable. Keep the signed stationary orbital
                # predictor before absolute values, then bound every independent
                # unknown orbital component via the mean-value derivative on its
                # whole proved box. dR/dk is linear in dH/dk at fixed t.
                C=B(np.linalg.inv(P['Jc']))
                base=C@apply_closed(G,sparse_h(G,h0,g0),tpred).residual()
                pd=[]
                for q,r in orbital_derivatives(h,g,B(x,xr,xp)):
                    pd.append((C@apply_closed(G,sparse_h(G,q,r),tpred).residual()).a)
                grid=xr*np.sum(pd,axis=0);baseabs=base.a;pad=3.e-10
                te=float(np.max(baseabs+grid)+pad);tq=None;tr=None
                for fac in (1.08,1.2,1.45,1.7,3.):
                    tr=max(2.e-9,te*fac)
                    if tr>.055:break
                    D,J=ccJac(tr)
                    _,tq=contract(t,B(np.zeros_like(t)),P['Jc'],J)
                    if tq<.85 and te+tq*tr<tr:break
                else:raise Error('E_NOCONV',f'Coherent CCSD contraction did not close (eta={te}, q={tq}, radius={tr})')
                need(tr<=.055 and tq is not None and tq<.85 and te+tq*tr<tr,
                     f'Coherent CCSD contraction did not close (eta={te}, q={tq}, radius={tr})')
                coherent=dict(preconditioned_coherent_predicted_radius=baseabs.tolist(),
                     preconditioned_unknown_orbital_mean_value_radius=grid.tolist(),roundoff_padding=pad)
            E=selected_root_box(D.J('eom'),P['J1'],self.rank)
            if E is None:raise Error('E_NOCONV',f'Positive real simple target singlet Schur enclosure did not close (RHF radius={xr}, CCSD radius={tr}, Schur box 2-norm radius={np.linalg.norm(D.J("eom").r,2)})')
            out=dict(t0=a,t1=b,x_radius=xr,t_radius=tr,hf_q=xq,hf_eta=xe,cc_q=tq,cc_eta=te,cell=P,x_pred=xp,t_pred=tp,
                     real_collinear_orbital_hessian_min_lower=lower[0],imag_collinear_orbital_hessian_min_lower=lower[1],
                     aufbau_gap_lower_hartree=auf,coherent_CCSD_residual=coherent,**E)
            self.certificates[a,b]=out
            return out
        except Error as e:
            if e.code!='E_NOCONV':raise
            self.fails.append(dict(t0=a,t1=b,reason=str(e)))
            return None

    def cover(self,max_proof_nodes):
        todo=[(0.,1.,0)];out=[]
        while todo:
            a,b,n=todo.pop()
            if n>12 or self.tries>=max_proof_nodes:
                f=self.fails[-1] if self.fails else None
                raise Error('E_NOCONV','Whole-chord subdivision PROOF_BUDGET exhausted (%d nodes), not a geometry tolerance or crossing; last rejected cell %s'%(self.tries,f))
            self.tries+=1
            C=self.cell(a,b)
            if C is not None:
                out.append(C);continue
            m=.5*(a+b);todo.extend([(m,b,n+1),(a,m,n+1)])
        # Shared stationary point supplies simultaneous membership in both adjacent certificates.
        hits=[self.witness(0.,[(out[0],-1.)])]
        hits.extend(self.witness(a['t1'],[(a,1.),(b,-1.)]) for a,b in zip(out,out[1:]))
        hits.append(self.witness(1.,[(out[-1],1.)]))
        need(all(q is not None for q in hits),'Adjacent whole-chord proofs do not contain one common physical point/root; no crossing inferred')
        return out,hits

    def endpoint(self,s,C,with_slope):
        P=C['cell'];G=self.det
        k=B(P['x'],C['x_radius']);t=B(P['t'],C['t_radius'])
        en,dn=nuclear(self.coords(s),self.gauss.Z)
        h,g,hd,gd=self.orbit(s,k,raw=P['raw'],boxed=True)
        W=apply_closed(G,sparse_h(G,h,g,False),t)
        B0=W.r0[G.i]+B(C['center'],C['radius'])+B(en,PAD)
        V=dict(energy_center_hartree=float(B0.m),energy_radius_hartree=float(B0.r)+PAD)
        if not with_slope:return V
        O1=orbital_derivatives(h,g,k)
        F=stack([B(p.m.ravel(),p.r.ravel()) for p in [fock(a,b) for a,b in O1]])
        p=fock(hd,gd);dr=checked_solve(F,-B(p.m.ravel(),p.r.ravel()))
        for j,(a,b) in enumerate(O1):hd=hd+a*dr[j];gd=gd+b*dr[j]
        D=sparse_h(G,hd,gd,False)
        # ex from the affine degree-four kernel; matches G.degree=4.
        need(G.degree==4,'Wrong excitation degree for signed interval similarity derivative')
        def dH(v):return ex(W.T,D.apply(ex(W.T,v,1.)),-1.)
        dt=checked_solve(W.J('residual'),-W.drop(dH(G.e0)))
        Td=Tgraph(G,dt)
        _,Z,_,_=selected_eigen(P['J1'],self.rank)
        A=B(Z.T)@W.J('eom')@Z
        block=inv_center(A[1:,1:]-B(C['center'],C['radius'])*np.eye(G.size-1))
        need(block is not None,'Initial signed derivative local Schur complement not enclosed')
        l=-(A[0,1:][None,:]@block)[0,:];r=-(block@A[1:,0])
        L=B(np.r_[1.,l.m],np.r_[0.,l.r]);R=B(np.r_[1.,r.m],np.r_[0.,r.r])
        y=lift_bound(G,B(Z)@L);z=lift_bound(G,B(Z)@R)
        w=dH(z)+W.apply(Td.apply(z))-Td.apply(W.apply(z))
        grad=denominator_ratio(y@w,L@R)+B(float(np.sum(dn*self.d)),PAD)
        return dict(V,directional_center_hartree=float(grad.m),directional_radius_hartree=float(grad.r)+PAD)

    def final_grad(self,C):
        s=1.;q=C['cell'];p=copy.copy(self.P);z=self.predictor(s,q)
        p.X=self.coords(s);p.W=q['W'];p.mo=(q['h'],q['g']);p.k=q['x'];p.orb_J=q['J'];p.cc_J=q['Jc']
        p.pair=q['W'].pair(self.rank)[1:];p.total=z['energy'];p.ground=float(z['energy']-z['omega'])
        return p.gradient()

def limits(B,k):
    m=B[k+'_center_hartree'];r=B[k+'_radius_hartree'];return m-r,m+r
def inside(B,k,a):
    l,u=limits(B,k);return l<a<u

def calculate(t,x):
    P=make_base(t,x);Q=P.certify();F=P.gradient()
    d,n=displacement(x,F['cartesian_gradient_hartree_per_bohr'],t['max_atom_displacement_bohr'])
    M=Chord(P,Q,d);y=M.coords(1.)
    a,b,c=geometry(x,y)
    U=M.cell(0.,0.)
    need(U is not None,'The original point did not match an independently enclosed moving chart endpoint')
    A=M.endpoint(0.,U,True);l,u=limits(A,'directional')
    g=np.array(F['cartesian_gradient_hartree_per_bohr'])
    dot=float(np.sum(g*d));z=M.predictor(0.,U['cell'])
    need(l<dot<u<0. and abs(z['adj']-dot)<3.e-8 and inside(A,'energy',F['numerical_excited_total_energy_hartree']),
         'Whole-step initial signed slope not bounded below zero or inconsistent with exact ten-electron point')
    C,W=M.cover(t['proof_node_budget'])
    q=compact(U)
    origin=dict(rhf_state=P.k.tolist(),cc_state=P.W.t.tolist(),rhf_radius=Q['rhf']['radius'],cc_radius=Q['ccsd']['radius'],
                root_center=Q['restricted_singlet']['center'],root_radius=Q['restricted_singlet']['radius'])
    start=membership(q,path_rows(C)[0],-1.);initial=membership(origin,path_rows(C)[0],-1.)
    need(min(*start.values(),*initial.values())>0.,'Original fixed-point certificate or signed slope does not glue to first cell')
    V=M.cell(1.,1.);end=compact(V);e=membership(end,path_rows(C)[-1],1.)
    B=M.endpoint(1.,V,False);m=limits(A,'energy')[0]+ARM*l-limits(B,'energy')[1]
    need(min(e.values())>0. and m>MARGIN,'Whole-chord landed witness or strict endpoint Armijo energy bound not qualified; no movement emitted')
    H=M.final_grad(V)
    need(inside(B,'energy',H['numerical_excited_total_energy_hartree']),'Landed full gradient does not bind same-cloud-chart endpoint energy')
    p=int(np.argmax(M.gauss.Z))
    return dict(central_atom_index=p,start_geometry_bohr=x.tolist(),landed_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
            internal_radials_bohr_and_angle_rad_initial=internals(x,p),internal_radials_bohr_and_angle_rad_final=internals(y,p),
            rigid_projected_initial_gradient_norm_Ha_per_bohr=n,actual_max_cartesian_atom_step_bohr=float(max(np.linalg.norm(d,axis=1))),
            minimum_pair_clearance_lower_bohr=a,largest_pair_change_bohr=b,whole_triangle_sine_lower=c,
            initial_receipt=Q,initial_full_gradient=F,landed_full_gradient=H,initial_RHF_MO_frame=P.C0.tolist(),initial_native_RHF_Aufbau_hartree=P.reference_gap,
            path_cells_visited=M.tries,path_cells_accepted=len(C),rhf_ccsd_eom_cells=path_rows(C),retained_shared_witnesses=W,rejected_parent_cells=M.fails,
            first_point=origin,first_slope_point=q,first_point_margin=initial,first_slope_point_margin=start,
            landed_point=end,landed_point_margin=e,initial_enclosure=A,landed_enclosure=B,
            signed_point_gradient_slope_Ha=dot,signed_implicit_slope_Ha=z['adj'],signed_implicit_forward_slope_Ha=z['primal'],
            actual_native_energy_change_Ha=float(H['numerical_excited_total_energy_hartree']-F['numerical_excited_total_energy_hartree']),
            armijo_c=ARM,strict_Armijo_margin_lower_Ha=float(m),
            whole_branch_clearance_lower_Ha=min(p['separated_by'] for p in C),
            whole_normalized_left_right_lower=min(p['normalized_left_right_lower'] for p in C),
            whole_RHF_Aufbau_gap_lower_Ha=min(p['aufbau_gap_lower_hartree'] for p in C))
