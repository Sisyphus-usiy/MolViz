"""Isolated worker implementation of endpoint-projected RHF/TDA derivatives."""
import math
from threading import Lock,current_thread,main_thread
from types import SimpleNamespace
import numpy as np

if __package__:
    from . import tdopt_curvature as p
else:
    import tdopt_curvature as p

A=p.anchor
_LOCK=Lock()

def _z(t,root,ctx,no,nv):
    from scipy import linalg
    from pyscf.scf import cphf
    from pyscf.grad import tdrhf
    dim=no*nv
    # The native RHF gradient response packs j as (virtual,occupied).
    ids=np.arange(dim).reshape(no,nv).T.ravel()
    a,*_=ctx
    b=t.get_ab()[1].reshape(dim,dim)
    L=(a+b)[np.ix_(ids,ids)]
    grad=t.nuc_grad_method()
    p.need(type(grad) is tdrhf.Gradients and grad.base is t and current_thread() is main_thread()
           and tdrhf.cphf is cphf and _LOCK.acquire(blocking=False),
           'projected curvature needs isolated native singlet-gradient worker')
    trace=[]
    def solve(fvind,mo_energy,mo_occ,h1,s1=None,max_cycle=50,tol=1e-9,hermi=False,
              verbose=2,level_shift=0):
        p.need(not trace and s1 is None and not hermi and level_shift==0
               and np.asarray(h1).shape==(nv,no) and np.isfinite(h1).all()
               and np.array_equal(mo_energy,t._scf.mo_energy) and np.array_equal(mo_occ,t._scf.mo_occ),
               'native orbital-response packing changed')
        de=(mo_energy[mo_occ==0,None]-mo_energy[None,mo_occ>0]).reshape(dim)
        K=np.diag(de)+np.column_stack([np.asarray(fvind(v)).reshape(dim) for v in np.eye(dim)])
        p.need(np.isfinite(K).all(),'nonfinite native Z operator')
        diff=p.mx(K-L);asym=p.mx(K-K.T)
        H=(K+K.T)/2
        lam=np.linalg.eigvalsh(H)
        p.need(diff<=3e-8 and asym<=3e-8 and lam[0]>1e-5 and lam[-1]/lam[0]<=1e6,
               'native and independent A+B response operators disagree or are not positive well-conditioned')
        z=linalg.cho_solve(linalg.cho_factor(H),-h1.ravel())
        p.need(np.isfinite(z).all(),'nonfinite native Z solution')
        out=dict(native_operator_difference=diff,asymmetry=asym,response_min=float(lam[0]),response_max=float(lam[-1]),
                 ao_residual=p.mx(K@z+h1.ravel()),independent_residual=p.mx(L@z+h1.ravel()))
        p.check_z(out);trace.append(out)
        return z.reshape(nv,no),None
    try:
        # Do not alter the global cphf.solve implementation. Only tdrhf's
        # module reference in this isolated worker, and only in this scope.
        tdrhf.cphf=SimpleNamespace(solve=solve)
        g=np.asarray(grad.kernel(state=root+1,singlet=True,atmlst=list(range(t.mol.natm))))
    finally:
        tdrhf.cphf=cphf
        _LOCK.release()
    p.need(len(trace)==1,'native gradient did not consume a verified response')
    return g,trace[0]

def _native(m,root,prev=None):
    from pyscf import scf,tdscf
    no,nv=A.dimensions(m)
    f=scf.RHF(m)
    f.chkfile=None;f.conv_tol=1e-13;f.conv_tol_grad=1e-10;f.max_cycle=120
    E=f.kernel()
    p.need(f.converged and p.finite(float(E)),'curvature native RHF did not converge')
    gn=float(np.linalg.norm(f.get_grad(f.mo_coeff,f.mo_occ)))
    p.need(p.finite(gn,0,1e-8),'native stationary orbital residual')
    t=tdscf.rhf.TDA(f)
    t.nstates=min(root+3,no*nv);t.conv_tol=1e-11
    ctx=A.solve(f,t,m,root)
    p.need(len(t.converged)==t.nstates and np.all(t.converged),'native TDA root convergence failed at curvature point')
    resp=[np.asarray(x)*math.sqrt(2) for x,_ in t.xy]
    o,v=f.mo_coeff[:,:no],f.mo_coeff[:,no:]
    proof=A.certify(ctx,t,t.e,resp,root,prev,m,o,v)
    if prev is not None:
        p.need(p.isolated(proof['previous_overlap'],proof['competing_subspace_norm']),
               'curvature perturbation changed electronic root')
    g,z=_z(t,root,ctx,no,nv)
    state=(m,o,v,resp[root],None)
    return state,ctx,dict(geometry_bohr=m.atom_coords().tolist(),scf_energy=float(E),energy=float(E+t.e[root]),
                          gradient=g.tolist(),scf_orbital_gradient_norm=gn,tdopt_anchor=proof,z_response=z)

def _separate_scf(m):
    """Original explicit AO restricted fixed point; no PySCF SCF/TD calls."""
    from scipy import linalg
    H=m.intor_symmetric('int1e_kin')+m.intor_symmetric('int1e_nuc')
    S=m.intor_symmetric('int1e_ovlp')
    v,U=np.linalg.eigh(S)
    p.need(v[0]>1e-7,'separate RHF AO metric singular')
    W=(U/v**.5)@U.T
    eri=m.intor('int2e',aosym='s1')
    no=m.nelectron//2
    def eig(F):
        e,c=np.linalg.eigh(W.T@F@W)
        C=W@c
        return e,C,2*C[:,:no]@C[:,:no].T
    D=eig(H)[2]
    mats=[];resids=[]
    for _ in range(180):
        J=np.einsum('ijkl,kl->ij',eri,D)
        K=np.einsum('ikjl,kl->ij',eri,D)
        G=J-.5*K
        F=H+G;err=F@D@S-S@D@F
        e,C,N=eig(F)
        em=p.mx(err)
        if em<1e-12 and p.mx(N-D)<5e-11:
            return m.energy_nuc()+np.sum((H+.5*G)*D),e,C,eri,em
        mats=(mats+[F])[-8:]
        resids=(resids+[err.ravel()])[-8:]
        if len(resids)>1:
            b=np.array(resids);u=linalg.lstsq((b[:-1]-b[-1]).T,-b[-1],cond=1e-12)[0]
            if np.sum(abs(u))<=70:
                N=eig(mats[-1]+np.einsum('i,ijk->jk',u,np.array(mats[:-1])-mats[-1]))[2]
        D=N
    raise p.CurvatureError('separate explicit AO RHF fixed point failed')

def _scalar(m,root):
    no,nv=A.dimensions(m)
    E,e,C,I,com=_separate_scf(m)
    mo=np.einsum('up,vq,wr,xs,uvwx->pqrs',C,C,C,C,I,optimize=True)
    aa=2*mo[:no,no:,:no,no:]-mo[:no,:no,no:,no:].transpose(0,2,1,3)
    H=aa.reshape(no*nv,-1)+np.diag((e[no:]-e[:no,None]).ravel())
    p.need(p.mx(H-H.T)<5e-12,'separate AO-CIS matrix asymmetric')
    omega,X=np.linalg.eigh(H)
    p.need(omega[0]>1e-4 and min(abs(np.delete(omega,root)-omega[root]),default=1.)>1e-4,
           'separate AO-CIS target not isolated')
    return m,C,no,omega,X,float(E+omega[root]),com

def _refmatch(a,b,root):
    """Full singlet determinant minors in independently generated orbital bases."""
    from pyscf import gto
    m,C,no,_,M,_,_=a
    n,D,_,_,N,_,_=b
    S=C.T@gto.intor_cross('int1e_ovlp',m,n)@D
    q=list(range(no))
    excit=[q[:i]+[j]+q[i+1:] for i in q for j in range(no,len(C))]
    def det(i,j):
        return np.linalg.det(S[np.ix_(i,j)])
    Z=det(q,q)*np.array([[det(i,j) for j in excit] for i in excit])
    Z+=np.outer([det(i,q) for i in excit],[det(q,j) for j in excit])
    k=abs(M[:,root]@Z@N)
    x,y=float(k[root]),float(np.linalg.norm(np.delete(k,root)))
    p.need(p.isolated(x,y),'separate sampled AO-CIS root localization failed')
    return x,y

def compute(prev,end,state,basis,cart):
    import pyscf
    m=prev[0]
    p.need(pyscf.__version__==p.VERSION and pyscf.lib.num_threads()==1
           and not m.has_ecp() and not m.symmetry and m.charge==0 and m.spin==0
           and type(m.basis) is str and m.basis.lower()==basis.strip().lower() and m.cart is cart,
           'curvature requires pinned one-thread, conventional built-in gas RHF basis')
    p.scope(basis,[m.atom_pure_symbol(i) for i in range(m.natm)],m.charge)
    x=m.atom_coords(unit='Bohr')
    B,T,R,r=p.frame(x)
    root=state-1;no,nv=A.dimensions(m)
    native,ctx,c0=_native(m,root)
    # Same electronic state as the last accepted optimizer frame, not just
    # the same root index or a nearby excitation energy.
    match,comp=A._track(prev,m,native[1],native[2],ctx[2],root)
    optimizer_match=dict(match=match,competitors=comp)
    p.check_optimizer_match(optimizer_match)
    p.need(match>=.999999 and comp<=1e-5,'optimizer endpoint and curvature center electronic states disagree')
    g=np.array(c0['gradient'])
    p.need(p.mx(g)<=p.GMAX and np.linalg.norm(B.T@g.ravel())<=p.GP_NORM,
           'optimized endpoint too far from numerical stationarity for positive-curvature gate')
    def moved(y):
        return m.set_geom_(y,unit='Bohr',inplace=False)
    nr=[_native(moved(x+sign*h*B[:,i].reshape(x.shape)),root,native)[2]
        for h in p.NATIVE_STEPS for i in range(B.shape[1]) for sign in (-1,1)]
    ref=_scalar(m,root)
    m0,C,_,_,X,ee,comm=ref
    z,w=A._track(native,m0,C[:,:no],C[:,no:],X,root)
    r0=dict(energy=ee,commutator=comm,match=z,competitors=w)
    rr=[]
    for shift in p.scalar_plan(B.shape[1]):
        d=_scalar(moved(x+(B@shift).reshape(x.shape)),root)
        match,competitor=_refmatch(ref,d,root)
        rr.append(dict(shift_bohr=shift,energy=d[-2],commutator=d[-1],match=match,competitors=competitor))
    out=dict(p.header(end,state,basis,cart),geometry_bohr=x.tolist(),internal_basis=B.tolist(),rigid_rank=r,
             center_native=c0,optimizer_center_overlap=optimizer_match,native_points=nr,scalar_center=r0,scalar_points=rr)
    out['verification']=p.reconstruct(out,B,T,R,x,end,state,no+nv,no)
    return p.verify(out,end,state,basis,cart,no+nv,no)
