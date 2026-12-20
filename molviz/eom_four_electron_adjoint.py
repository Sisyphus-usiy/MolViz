"""Analytic all-Cartesian adjoint on the genuine stationary four-electron CCSD/EOM chart."""
from .eom_four_electron_interval import B,SLACK,ao_jets,cayley,fock,mo_transform,ei,inf,norm2,inv_center,half_inv
from .eom_four_electron_determinants import eigen_info
from .eom_four_electron_segment import Error
import numpy as np

PAD=2.e-11
MIN_GAP=.0005

def nuclear(x,z):
    energy=0.;g=np.zeros_like(x)
    for i in range(len(x)):
        for j in range(i):
            d=x[i]-x[j];r=float(np.linalg.norm(d));c=z[i]*z[j]
            energy+=c/r
            u=-c*d/r**3
            g[i]+=u;g[j]-=u
    return float(energy),g

def mo_direction(h,g,U,h1,g1,V):
    a,z=mo_transform(h,g,U);d,w=mo_transform(h1,g1,U)
    d=d+V.T@h@U+U.T@h@V
    c='pqrs,pa,qb,rc,sd->abcd'
    w=w+ei(c,g,V,U,U,U)+ei(c,g,U,V,U,U)+ei(c,g,U,U,V,U)+ei(c,g,U,U,U,V)
    return a,z,d,w

def orbital_derivatives(h,g,x):
    """All four derivatives at fixed nuclei, including the Cayley tangent gauge."""
    M=cayley(x)
    if M is None:raise Error('E_NOCONV','Four-electron occupied/virtual chart inverse could not be enclosed')
    _,L,Q=M
    C=[]
    for k in range(4):
        X=np.zeros((4,4));i,j=divmod(k,2);X[2+i,j]=1;X[j,2+i]=-1
        O=Q.T@(2.*(L@X@L))
        hp=O.T@h+h@O
        gp=ei('pa,pbcd->abcd',O,g)+ei('pb,apcd->abcd',O,g)+ei('pc,abpd->abcd',O,g)+ei('pd,abcp->abcd',O,g)
        C.append((hp,gp))
    return C

def differentiate_metric(C0,S,Sd,boxed):
    """Fréchet derivative of inverse square root and analytic derivative remainder."""
    Q=B(C0)
    m=Q.T@S@Q
    md=Q.T@Sd@Q
    P=half_inv(m) if boxed else None
    lam,U=np.linalg.eigh((m.m+m.m.T)*.5)
    t=np.sqrt(lam)
    D=1./(t[:,None]*t[None,:]*(t[:,None]+t[None,:]))
    Pd=-U@(D*(U.T@md.m@U))@U.T
    if not boxed:return Q@B((U/t)@U.T),Q@B(Pd)
    if P is None:raise Error('E_NOCONV','AO inverse-square-root derivative metric could not be enclosed')
    ml=norm2(m.r)+SLACK;nl=norm2(md.r)+SLACK
    lo=float(min(lam)-ml-SLACK)
    # Resolvent derivative: one bound for Sd uncertainty, two resolvent differences for S.
    ed=.5*nl/(lo**1.5)+.75*ml*norm2(md.m)/(lo**2.5)+PAD
    return Q@P,Q@B(Pd,ed)

def fixed_nuclear(model,x,d,k,boxed=False):
    A=ao_jets(model.gauss,x,d,0.)
    p=[B(v.v,PAD if boxed else 0.) for v in A]
    v=[B(a.g,PAD if boxed else 0.) for a in A]
    W,V=differentiate_metric(model.C0,p[0],v[0],boxed)
    C=cayley(k)
    if C is None:raise Error('E_NOCONV','No bounded Cayley inverse for local derivative')
    Q=C[2]
    return mo_direction(p[1],p[2],W@Q,v[1],v[2],V@Q)

def dipoint(model,s):
    """Actual CC/EOM objects used by both the adjoint and path checker at this gauge."""
    from scipy.linalg import eig
    P=model.point(s)
    det=model.det;j=det.i
    Hg=det.shift(P['H0']);t=P['t']
    A=det.state(Hg,t);J=det.project(A,False).m
    e,L,R=eig(J,left=True,right=True)
    i=np.argsort(e.real)[model.root]
    l,r=L[:,i].real,R[:,i].real
    lam=float(e[i].real);den=float(l@r)
    if abs(e[i].imag)>1.e-9 or abs(den)<.12 or min(abs(np.delete(e,i)-lam))<MIN_GAP:
        raise Error('E_NOCONV','Cartesian adjoint requires a simple biorthogonal real singlet EOM pair')
    d=det.W.shape[1]
    return P,A,t,l,r,den,lam,d

def ccsd_left_gradient(model,s=0.):
    """Two coupled transposed solves, followed by direct AO derivatives for all 12 components."""
    P,A,t,l,r,lr,lam,n=dipoint(model,s)
    D=model.det;W=D.W
    q=W@l/lr;u=W@r
    # Objective E_CC+omega: the reference-energy part cancels identically.
    def cost(A1):
        return float(q@A1.m@u)
    gt=np.array([cost(A@X-B(X)@A) for X in D.G])
    zt=np.linalg.solve(P['Jc'].T,gt)
    xyz=model.p0+s*model.delta
    h,g,_,_=fixed_nuclear(model,xyz,np.zeros_like(xyz),P['x'])
    rw=[];gx=[]
    for a,b in orbital_derivatives(h,g,P['x']):
        Ap=D.state(D.H(a,b),t)
        rw.append(D.project(Ap)[0].m)
        gx.append(cost(Ap))
    Rk=np.column_stack(rw)
    aR=np.asarray(gx)-Rk.T@zt
    zk=np.linalg.solve(P['J'].T,aR)
    # Adjoint and primal residual checks; these are numerical metrics, not a relative blessing for near-zero forces.
    er_t=float(max(abs(P['Jc'].T@zt-gt)))
    er_k=float(max(abs(P['J'].T@zk-aR)))
    if max(er_t,er_k)>2.e-9 or max(np.linalg.norm(zt),np.linalg.norm(zk))>1.e3:
        raise Error('E_NOCONV','Stationary four-electron Cartesian adjoint linear solves are unresolved')
    ep,V=nuclear(xyz,model.gauss.Z)
    Q=D.K(t)
    L=D.em(-Q).m;R=D.em(Q).m
    e=np.eye(len(D.D))[:,D.i]
    density=np.outer(L.T@q,R@u)-np.outer(L.T@(W@zt),R@e)
    hbar=(D.Hlin.T@density.ravel())
    Dh=hbar[:16].reshape(4,4).copy();Dg=hbar[16:].reshape(4,4,4,4).copy()
    for i,a in enumerate((2,3)):
        for k,b in enumerate((0,1)):
            z=zk.reshape(2,2)[i,k]
            Dh[a,b]-=z
            for j in (0,1):
                Dg[a,b,j,j]-=2*z
                Dg[a,j,j,b]+=z
    M=V.copy()
    # Density is a dual functional, not a normalized excited-state 1RDM.
    for k,r in enumerate(np.eye(xyz.size).reshape((xyz.size,)+xyz.shape)):
        _,_,h1,g1=fixed_nuclear(model,xyz,r,P['x'])
        M.flat[k]+=float(np.sum(Dh*h1.m)+np.sum(Dg*g1.m))
    N=P['H0'].m[D.i,D.i]
    en=ep+N+A.m[D.i,D.i]
    v=np.r_[M.sum(axis=0),np.cross(xyz-xyz.mean(axis=0),M).sum(axis=0)]
    if max(abs(v))>1.e-7:
        raise Error('E_NOCONV','Unprojected analytic Cartesian gradient fails rigid force/torque identities')
    return dict(total_energy=float(en+lam),CCSD_total_energy=float(en),singlet_excitation_hartree=lam,
                gradient=M,rigid_residual=v,adjoint_CCSD_transpose_residual=er_t,adjoint_RHF_transpose_residual=er_k,
                max_abs_RHF_multiplier=float(max(abs(zk))),max_abs_CCSD_multiplier=float(max(abs(zt))),
                left_right=float(abs(lr)),spin_square_error=float(np.max(abs(D.S2@u))))

def flatten(C):
    return B(np.array([v.m.ravel() for v in C]).T,np.array([v.r.ravel() for v in C]).T)

def checked_solve(A,b):
    """Enclose the exact solution of every linear system in a local interval."""
    C=np.linalg.inv(A.m)
    z=C@b.m
    G=abs(np.eye(len(C))-C@A.m)+abs(C)@A.r+PAD
    if inf(G)>=.9:raise Error('E_NOCONV','Endpoint directional response inverse norm cannot be verified')
    m=b-A@z
    out=np.linalg.solve(np.eye(len(C))-G,abs(C)@m.a+PAD)
    if np.any(out<=0):raise Error('E_NOCONV','Endpoint response matrix majorant failed')
    return B(z,out)

def denominator_ratio(A,B0):
    q=float(B0.m);r=float(B0.r);d=abs(q)-r
    if d<=.12:raise Error('E_NOCONV','Endpoint exact root-vector response denominator cannot be bounded from zero')
    inv=B(1./q,r/(abs(q)*d)+PAD)
    return A*inv

def endpoint(model,s,C,d=None):
    """True localized energy box, and optionally signed directional derivative box.

    d is the physical coordinate derivative (bohr per unit segment parameter).
    The branch conditions themselves come from the same exact whole-chord engine.
    """
    D=model.det
    if C is None:raise Error('E_NOCONV','Endpoint lacks a separate local CCSD/EOM continuum witness')
    P=C['cell'];X=model.p0+s*model.delta
    k=B(P['x'],C['x_radius']);t=B(P['t'],C['t_radius'])
    if d is None:d=np.zeros_like(X); diff=False
    else:diff=True
    a,z,h1,g1=fixed_nuclear(model,X,d,k,True)
    H=D.H(a,z)
    A=D.state(H,t)
    N,V=nuclear(X,model.gauss.Z)
    E=A[D.i,D.i]+B(C['center'],C['radius'])+B(N,PAD)
    # Numerical arithmetic margin is deliberately wider than the local integral rounding pad.
    out=dict(energy_center_hartree=float(E.m),energy_radius_hartree=float(E.r)+PAD)
    if not diff:return out
    # a,z are already in the rotated frame. Compute DkF by differentiating
    # the rotation *in that frame*, never apply the Cayley once more.
    orbs=orbital_derivatives(a,z,k)
    J=flatten([fock(h,g) for h,g in orbs])
    F=fock(h1,g1)
    kd=checked_solve(J,-B(F.m.ravel(),F.r.ravel()))
    for i,(h,g) in enumerate(orbs):h1=h1+h*kd[i];g1=g1+g*kd[i]
    Hd=D.H(h1,g1)
    A1=D.state(Hd,t)
    _,T=D.project(A)
    rp=D.project(A1)[0]
    td=checked_solve(T,-rp)
    K=D.K(td)
    A1=A1+A@K-K@A
    J=D.project(A,False)
    _,Q,_=eigen_info(P['J1'],model.root)
    F=B(Q.T)@J@Q
    G=F[1:,1:]-B(C['center'],C['radius'])*np.eye(len(J.m)-1)
    I=inv_center(G)
    if I is None:raise Error('E_NOCONV','Endpoint conditioned singlet complement could not be enclosed')
    b=-(F[0,1:][None,:]@I)[0,:]
    c=-(I@F[1:,0])
    l=B(np.r_[1.,b.m],np.r_[0.,b.r]);r=B(np.r_[1.,c.m],np.r_[0.,c.r])
    W=D.W@Q
    deriv=denominator_ratio(l@(B(W.T)@A1@W)@r,l@r)+B(float(np.sum(V*d)),PAD)
    out.update(directional_center_hartree=float(deriv.m),directional_radius_hartree=float(deriv.r)+PAD)
    return out
