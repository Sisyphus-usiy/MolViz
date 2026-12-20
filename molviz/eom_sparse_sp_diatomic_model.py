"""Stationary sparse 4e p-bearing RHF/CCSD/EOM model and analytic nuclei response."""
import math
import numpy as np
from .cartesian_sp_integrals import SPGaussian,NAMES
from .eom_four_electron_segment import Model as OldModel,Error
from .eom_four_electron_interval import B,fock,inf,ei,inv_center
from .eom_four_electron_determinants import certify_root,eigen_info,contract
from .eom_four_electron_adjoint import differentiate_metric,mo_direction,nuclear,checked_solve,denominator_ratio
from .sparse_four_electron_cc import FourElectronGraph,State,solve,expo
from .eom_sparse_sp_affine import cayley,SPAD,orb_response,fock_eval,box_ao,Enclosure,sparse_h,rhf_stability,stability_actions,stack,Tgraph,ex,root_box

class Model(OldModel):
    """A common real carried MO chart, with no inherited four-spatial restriction."""
    def __init__(self,labels,charge,x0,x1,root,seed=None):
        import pyscf
        from pyscf import scf,ao2mo
        if pyscf.__version__!='2.15.1':raise Error('E_ENGINE_MISSING','Pinned PySCF 2.15.1 basis/reference provider required')
        self.labels=labels;self.charge=charge;self.p0=x0;self.p1=x1;self.delta=x1-x0;self.root=root-1
        mid=.5*(x0+x1)
        self.mol=self.molecule(mid)
        self.mol.cart=True
        self.n=self.mol.nao_nr()
        if self.n!=6 or self.mol.nelectron!=4:raise Error('E_USAGE','Separate diatomic chart requires six real Cartesian s/p AOs and four electrons')
        self.gauss=SPGaussian.from_mol(self.mol)
        self.det=FourElectronGraph(self.n)
        self.orb=stability_actions(self.det)
        self.cache={}
        raw=self.raw(.5,0.)
        S,K,V,G=[a[0] for a in raw]
        f=scf.RHF(self.mol);f.conv_tol=2.e-13;f.conv_tol_grad=1.e-9;f.max_cycle=130
        f.get_ovlp=lambda *args:S.copy()
        f.get_hcore=lambda *args:K+V
        f._eri=ao2mo.restore(8,G,self.n)
        f.kernel()
        if not f.converged or f.mo_energy[2]-f.mo_energy[1]<=.015:
            raise Error('E_NOCONV','Native s/p short-path midpoint RHF failed a numerical or Aufbau-gap guard')
        _,_,i,e=f.stability(internal=True,external=True,return_status=True)
        if not i or not e:raise Error('E_NOCONV','Native integral RHF midpoint fails independent stock internal/external stability')
        self.C0=f.mo_coeff
        self.graph_center=f.mo_energy
    def molecule(self,x):
        from pyscf import gto
        return gto.M(atom=list(zip(self.labels,x)),charge=self.charge,spin=0,basis='STO-3G',unit='Bohr',
                     cart=True,verbose=0,symmetry=False,max_memory=256)
    def raw(self,s,w):
        j=self.gauss.evaluate(self.p0+s*self.delta,2.*self.delta,.5*w)
        return [j[n]*np.array([1.,.5,.25]).reshape((3,)+(1,)*(j[n].ndim-1)) for n in NAMES]
    def point(self,s,raw=None):
        from scipy.optimize import root
        if s in self.cache:return self.cache[s]
        if len(self.cache)>700:raise Error('E_NOCONV','Fixed sparse p-branch point budget reached')
        raw=self.raw(s,0.) if raw is None else raw
        P=box_ao(self,raw,0.)
        if P is None:raise Error('E_NOCONV','Moving p-AO metric cannot be bounded positive')
        h,g=[B(v.m) for v in P]
        V=min(self.cache,key=lambda u:abs(u-s)) if self.cache else None
        x,t=(self.cache[V]['x'],self.cache[V]['t']) if V is not None else (np.zeros(8),np.zeros(self.det.size))
        def func(k):
            r,J,*_=fock_eval(h,g,k);return r.m,J.m
        k=root(func,x,jac=True,tol=6.e-13).x
        F=fock_eval(h,g,k)
        if F is None:raise Error('E_NOCONV','No Cayley chart for the actual native p-RHF residual')
        r,J,a,z,Q=F
        if max(abs(r.m))>1.e-10:raise Error('E_NOCONV','Native p-RHF stationary orbital residual not solved')
        H=self.det.hamiltonian(a.m,z.m)
        T,count=solve(self.det,H,t)
        Jc=T.jac()
        J1=T.jac('eom')
        E=eigen_info(J1,self.root)
        if E is None or E[2]<=.0005:raise Error('E_NOCONV','Simple real native p-bearing EOM center root failed; no crossing inferred')
        y=dict(x=k,t=T.t,J=J.m,Jc=Jc,J1=J1,eigen=E,raw=raw,Q=Q.m,h=a.m,g=z.m,newton_CCSD_steps=count)
        self.cache[s]=y
        return y
    def state(self,P):
        H=self.det.hamiltonian(P['h'],P['g'])
        return State(self.det,H,P['t'])
    def direct(self,s,k,d=None,raw=None,boxed=False):
        if raw is None:
            j=self.gauss.evaluate(self.p0+s*self.delta,self.delta if d is None else d,0.)
            raw=[j[n] for n in NAMES]
        P=[B(q[0],SPAD if boxed else 0.) for q in raw]
        Pd=[B(q[1],SPAD if boxed else 0.) for q in raw]
        U,W=differentiate_metric(self.C0,P[0],Pd[0],boxed)
        lut=cayley(k,self.n)
        if lut is None:raise Error('E_NOCONV','Cannot enclose p-orbital derivative in the actual occupied–virtual Cayley chart')
        Q=lut[1]
        return mo_direction(P[1]+P[2],P[3],U@Q,Pd[1]+Pd[2],Pd[3],W@Q)
    def derivative(self,s):
        P=self.point(s)
        if 'derivative' in P:return P['derivative']
        W=self.state(P)
        J1,om,l,r,den,sep=W.pair(self.root)
        h,g,h1,g1=self.direct(s,P['x'],raw=P['raw'])
        z,pt=W.eom_adjoint(l,r,den)
        xs=[];xs_H=[];fs=[]
        orbs=orb_response(h,g,P['x'])
        for a,b in orbs:
            H=self.det.hamiltonian(a.m,b.m)
            xs.append(W.fixed_orbital_derivative(H,l,r,den,z))
            fs.append(fock(a,b).m.ravel())
            xs_H.append(H)
        K=np.column_stack(fs)
        er=np.max(abs(K-P['J']))
        if er>1.e-9:raise Error('E_NOCONV','Sparse p-geometry orbital derivative and stationary RHF chart disagree')
        z_k=np.linalg.solve(K.T,np.array(xs))
        def value(p,q):
            H=self.det.hamiltonian(p.m,q.m)
            return W.fixed_orbital_derivative(H,l,r,den,z)-z_k@fock(p,q).m.ravel()
        ep,n=nuclear(self.p0+s*self.delta,self.gauss.Z)
        # Analytic forward response for the signed interval predictor, not for
        # the six direct Z-vector nuclear derivatives.
        kp=np.linalg.solve(K,-fock(h1,g1).m.ravel())
        HH=self.det.hamiltonian(h1.m,g1.m)
        for q,a in zip(kp,xs_H):HH=HH+q*a
        G=self.det
        Rp=G.drop(expo(W.T,HH@expo(W.T,G.e0,1.),-1.))
        tp=np.linalg.solve(P['Jc'],-Rp)
        X=G.K(tp)
        a=G.lift(l/den);b=G.lift(r)
        A1=expo(W.T,HH@expo(W.T,b,1.),-1.)+W.apply(X@b)-X@W.apply(b)
        en=float(om+W.energy+ep);dz=float(np.sum(n*self.delta))
        forward=float(a@A1)+dz;adj=float(value(h1,g1))+dz
        if abs(forward-adj)>2.e-8 or max(np.max(abs(W.vjp(z)-pt)),np.max(abs(K.T@z_k-np.array(xs))))>2.e-9:
            raise Error('E_NOCONV','Actual sparse p-EOM coupled forward and transposed adjoints did not agree')
        out=dict(xp=kp,tp=tp,excited_total_hartree=en,ccsd_total_hartree=float(W.energy+ep),excitation_hartree=om,
                 excited_total_derivative_hartree=adj,forward_directional_derivative_hartree=forward,
                 cc_adjoint_residual=float(np.max(abs(W.vjp(z)-pt))),rhf_adjoint_residual=float(np.max(abs(K.T@z_k-np.array(xs)))),
                 spin_square_residual=float(np.max(abs(G.S2@G.lift(r)))),native_gap=sep,normalized_left_right=float(abs(den)),
                 cc_residual=float(np.max(abs(W.residual))),z_t=z,z_k=z_k,physical_chart=True)
        P['derivative']=out
        return out
    def gradient(self,s):
        P=self.point(s);D=self.derivative(s)
        W=self.state(P);_,om,l,r,den,_=W.pair(self.root)
        X=self.p0+s*self.delta
        npv,V=nuclear(X,self.gauss.Z)
        A=V.copy()
        for k,x in enumerate(np.eye(6).reshape((6,2,3))):
            _,_,u,g=self.direct(s,P['x'],d=x)
            H=self.det.hamiltonian(u.m,g.m)
            A.flat[k]+=W.fixed_orbital_derivative(H,l,r,den,D['z_t'])-D['z_k']@fock(u,g).m.ravel()
        direction=X[1]-X[0];direction/=np.linalg.norm(direction)
        q=float(.5*((A[1]-A[0])@direction))
        err=float(np.max(abs(A-np.outer(np.array([-q,q]),direction))))
        if err>2.e-8:raise Error('E_NOCONV','Full unprojected p-bearing diatomic gradient failed five rigid-direction invariance')
        dot=float(np.sum(A*self.delta))
        if abs(dot-D['excited_total_derivative_hartree'])>2.e-8:
            raise Error('E_NOCONV','Full Cartesian gradient-to-path derivative contraction failed')
        return dict(**{k:v for k,v in D.items() if k not in ('z_t','z_k','xp','tp')},
                    full_unprojected_gradient_hartree_per_bohr=A.tolist(),bond_gradient_hartree_per_bohr=q,
                    rotational_translational_null_residual_hartree_per_bohr=err,cartesian_dimension=6,internal_dimension=1,
                    geometry_bohr=X.tolist(),analytic_adjoint_system_dims=[8,44])
    def cell(self,a,b):
        s=.5*(a+b);w=.5*(b-a)
        raw=self.raw(s,w) if s not in self.cache or w>0 else self.cache[s]['raw']
        P=self.point(s,raw)
        V=box_ao(self,raw,w)
        if V is None:return None
        h,g=V;X,T=P['x'],P['t']
        u=self.derivative(s)
        xp,tp=u['xp']*w,u['tp']*w
        F=fock_eval(h,g,B(X,0.,xp))
        eta,_=contract(X,F[0],P['J'],F[1])
        for factor in (1.03,1.2,1.7,3.):
            rx=max(factor*eta,2.e-9)
            if rx>.023:return None
            C=fock_eval(h,g,B(X,rx,xp))
            if C is None:return None
            _,R,u,z,_=C
            _,q=contract(X,F[0],P['J'],R)
            if q<.85 and eta+q*rx<rx:break
        else:return None
        G=self.det
        H0=sparse_h(G,u,z,False)
        lower=rhf_stability(self,H0)
        if min(lower)<=.025:return None
        H=sparse_h(G,u,z)
        L=Enclosure(G,H,B(T,0.,tp)).residual()
        et,_=contract(T,L,P['Jc'],P['Jc'])
        for factor in (1.08,1.2,1.45,1.7,3.):
            rt=max(et*factor,2.e-9)
            if rt>.055:return None
            V=Enclosure(G,H,B(T,rt,tp))
            _,qt=contract(T,L,P['Jc'],V.J('residual'))
            if qt<.85 and et+qt*rt<rt:break
        else:return None
        Ee=root_box(V.J('eom'),P['J1'],self.root)
        if Ee is None:return None
        return dict(t0=a,t1=b,x_radius=rx,t_radius=rt,hf_q=q,hf_eta=eta,cc_q=qt,cc_eta=et,cell=P,x_pred=xp,t_pred=tp,
                    real_collinear_orbital_hessian_min_lower=lower[0],imag_collinear_orbital_hessian_min_lower=lower[1],**Ee)
    def whole(self,max_cells=255):
        todo=[(0.,1.,0)];rows=[];vis=0
        while todo:
            a,b,k=todo.pop();vis+=1
            if k>12 or vis>max_cells:raise Error('E_NOCONV','Fixed sparse p-branch subdivision budget exhausted; no crossing proof')
            T=self.cell(a,b)
            if T is not None:rows.append(T);continue
            m=.5*(a+b);todo.extend([(m,b,k+1),(a,m,k+1)])
        L=[self.witness(0.,[(rows[0],-1.)])]
        for a,b in zip(rows,rows[1:]):L.append(self.witness(a['t1'],[(a,1.),(b,-1.)]))
        L.append(self.witness(1.,[(rows[-1],1.)]))
        if any(x is None for x in L):raise Error('E_NOCONV','Common sparse p-branch RHF, amplitude and eigenvalue witnesses failed to glue')
        return vis,rows,L

def endpoint(M,s,P,d=None):
    if P is None:raise Error('E_NOCONV','No sparse p chart point witness')
    C=P['cell'];G=M.det
    k=B(C['x'],P['x_radius']);t=B(C['t'],P['t_radius'])
    X=M.p0+s*M.delta
    v=nuclear(X,M.gauss.Z)
    if d is None:
        a,z,_,_=M.direct(s,k,raw=C['raw'],boxed=True)
    else:
        a,z,h1,g1=M.direct(s,k,d,boxed=True)
    H=sparse_h(G,a,z,False)
    E=Enclosure(G,H,t)
    Q=E.r0[G.i]+B(P['center'],P['radius'])+B(v[0],SPAD)
    val=dict(energy_center_hartree=float(Q.m),energy_radius_hartree=float(Q.r)+SPAD)
    if d is None:return val
    # Endpoint exact derivative inverse ranges in the same actual local boxes.
    O=orb_response(a,z,k)
    F=stack([B(p.m.ravel(),p.r.ravel()) for p in [fock(h,g) for h,g in O]])
    Hd=fock(h1,g1);xp=checked_solve(F,-B(Hd.m.ravel(),Hd.r.ravel()))
    for j,(h,g) in enumerate(O):h1=h1+h*xp[j];g1=g1+g*xp[j]
    H1=sparse_h(G,h1,g1,False)
    def HP(v):return ex(E.T,H1.apply(ex(E.T,v,1.)),-1.)
    dR=E.drop(HP(G.e0))
    yp=checked_solve(E.J('residual'),-dR)
    V=Tgraph(G,yp)
    J=E.J('eom')
    _,Z,_=eigen_info(C['J1'],M.root)
    A=B(Z.T)@J@Z
    n=G.size
    P1=inv_center(A[1:,1:]-B(P['center'],P['radius'])*np.eye(n-1))
    if P1 is None:raise Error('E_NOCONV','Endpoint p-root adjoint Schur complement cannot be enclosed')
    l=-(A[0,1:][None,:]@P1)[0,:];r=-(P1@A[1:,0])
    b=B(np.r_[1.,l.m],np.r_[0.,l.r]);c=B(np.r_[1.,r.m],np.r_[0.,r.r])
    def lift(p):return lift_bound(G,p)
    u=lift(B(Z)@b);w=lift(B(Z)@c)
    A1=HP(w)+E.apply(V.apply(w))-V.apply(E.apply(w))
    D=denominator_ratio(u@A1,b@c)+B(float(np.sum(v[1]*d)),SPAD)
    return dict(**val,directional_center_hartree=float(D.m),directional_radius_hartree=float(D.r)+SPAD)

def lift_bound(G,p):
    r=np.zeros(G.nd);r[G.sd]=abs(G.U)@p.e
    return B(G.lift(p.m),r,G.lift(p.d))
