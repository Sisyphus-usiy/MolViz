"""Dirichlet product Galerkin on a disk x breathing interval (one equal-mass root)."""
import math
import numpy as np
from . import fci_singlet_plane as core
from . import fci_singlet_vertical_emission as vert
from . import fci_singlet_anharmonic_e as old

class Surface:
    def __init__(self):
        from scipy.linalg import eigh
        self.s=core.Surface([1,1,1])
        self.diag=eigh
    def fields(self,R):
        A,B=self.s.ints(R,None)
        try:e,V=self.diag(A,B,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):core.stop('Bad generalized electronic metric on the 3D chart')
        gap=float(e[5]-e[4]);v=V[:,5]
        if gap<=0 or abs(v@B@v-1)>1e-8 or not np.isfinite(e).all():core.stop('The selected singlet is not normalizable or isolated at a quadrature point')
        return float(e[5]+self.s.enuc(R)),self.s.z@R+np.array([v@u@v for u in vert.dipole_operators(self.s,R)]),gap

def basis_set(radius,breath,mesh):
    from scipy.special import jn_zeros,jv,roots_legendre
    M,N,NB,NR,NT,NX=mesh
    if NT%6:raise ValueError('Need an angular grid with exact D3 actions')
    u,w=roots_legendre(NR);r=.5*radius*(u+1);rw=w*r*.5*radius
    theta=2*math.pi/NT*np.arange(NT)
    L=breath[1]-breath[0];x=breath[0]+L*np.arange(1,NX+1)/(NX+1);xw=np.full(NX,L/(NX+1))
    n=np.arange(1,NB+1)
    Z=np.sqrt(xw)[:,None]*math.sqrt(2/L)*np.sin(np.pi*(x-breath[0])[:,None]*n[None,:]/L)
    if np.linalg.norm(Z.T@Z-np.eye(NB),np.inf)>2e-8:
        core.stop('Breathing sine quadrature does not normalize the basis')
    Lz=(np.pi*n/L)**2
    az=np.arange(NT)
    data={}
    for group in ('A1','A2','Eeven','Eodd'):
        ls=range(M+1) if group in ('A1','A2') else range(1,M+1)
        cols=[];kin=[]
        for ell in ls:
            if group in ('A1','A2') and ell%3:continue
            if group[0]=='E' and ell%3==0:continue
            if ell==0 and group=='A2':continue
            a=jn_zeros(ell,N);v=jv(ell,r[:,None]*a[None,:]/radius)*math.sqrt(2)/(radius*abs(jv(ell+1,a)))
            if ell==0:q=np.ones(NT)/math.sqrt(2*math.pi)
            else:q=(np.sin(ell*theta) if group in ('A2','Eodd') else np.cos(ell*theta))/math.sqrt(math.pi)
            cols.append(((v*np.sqrt(rw)[:,None])[:,None,:]*(q*math.sqrt(2*math.pi/NT))[None,:,None]).reshape(-1,N))
            kin.extend((a/radius)**2)
        W=np.column_stack(cols)
        if np.linalg.norm(W.T@W-np.eye(len(kin)),np.inf)>2e-8:core.stop('Disk Bessel quadrature does not normalize the basis')
        data[group]=(W,np.array(kin))
    return r,theta,x,Z,Lz,data

def fields(side,r,theta,b,body=None):
    # Use exact D3 copies, not interpolation from a coarse angular mesh.
    X,E=old.shape(side)
    F=X/np.linalg.norm(X)
    P=Surface() if body is None else body
    e0=P.fields(X)[0]
    NR,NT,NB=len(r),len(theta),len(b)
    w=NT//3
    conf=[]
    for a in range(NT):
        k=a%w
        if k<=w//2:rep=k;sign=1;krot=a//w
        else:rep=w-k;sign=-1;krot=a//w+1
        p=-2*math.pi*krot/3
        Q=np.array([[math.cos(p),-math.sin(p),0.],[math.sin(p),math.cos(p),0.],[0.,0.,1.]])
        if sign<0:Q=Q@np.diag([-1.,1.,1.])
        conf.append((rep,Q))
    ell=np.empty((NB,NR,NT));dip=np.empty((NB,NR,NT,3));gaps=np.empty((NB,NR,NT));mingap=math.inf
    for j,bb in enumerate(b):
        for k,rr in enumerate(r):
            series=[]
            for rep in range(w//2+1):
                g=theta[rep]
                R=X+bb*F+rr*(math.cos(g)*E[0]+math.sin(g)*E[1])
                e,d,gap=P.fields(R);mingap=min(mingap,gap)
                series.append((e-e0,d,gap))
            for i,(a,T) in enumerate(conf):
                v,d,g=series[a];ell[j,k,i]=v;dip[j,k,i]=T@d;gaps[j,k,i]=g
    return ell.reshape(NB,-1),dip.reshape(NB,-1,3),e0,mingap,gaps.reshape(NB,-1)

def nuclear(r,theta,b,Z,Lz,data,V,mu,m,frame,domain,sinecheck=True,gap_grid=None):
    from scipy.linalg import eigh
    R,bb=domain
    NT=len(theta)
    def diagonal(group,k):
        W,Lr=data[group]
        pot=np.array([(W.T*u)@W for u in V])
        # Contract all true potential layers with actual z-basis products.
        # One Hilbert tensor index on each side; matrix is dense but capped.
        T=np.einsum('zij,zp,zq->ipjq',pot,Z,Z,optimize=True).reshape(len(Lr)*len(Lz),-1)
        T+=np.diag(((Lr[:,None]+Lz[None,:])/(2*m)).ravel())
        e,U=eigh((T+T.T)*.5,subset_by_index=[0,k-1],overwrite_a=True,driver='evr')
        psi=np.stack([Z@A.reshape(len(Lr),len(Lz)).T@W.T for A in U.T],axis=-1)
        return e,psi,U
    ground,G0,C0=diagonal('A1',4)
    E,P,C=diagonal('Eeven',3)
    Eodd,Podd,_=diagonal('Eodd',3) if sinecheck else (E,None,None)
    a2,_,_=diagonal('A2',2)
    rrot=P[:,:,0].reshape(len(b),len(r),NT)
    rp=(2/math.sqrt(3))*(np.roll(rrot,NT//3,axis=2)+rrot*.5)
    left=G0[:,:,0];q=P[:,:,0];qodd=rp.reshape(q.shape)
    if (abs(np.sum(qodd*q))>2e-8 or abs(np.sum(qodd*qodd)-1)>2e-8 or
        np.max(abs(E-Eodd))>4e-9 or (sinecheck and abs(np.sum(Podd[:,:,0]*qodd))<1-2e-7)):
        core.stop('Independent even/odd solution or rotational E-doublet reconstruction failed')
    W=np.stack([left,q,qodd],axis=-1)
    z=mu.reshape(-1,3)
    d0=(left.reshape(-1,1)*z).T@W[:,:,1:].reshape(-1,2)
    d=frame.T@d0
    dyad=d@d.T
    energy=float(E[0]-ground[0])
    if energy<=0 or E[1]-E[0]<.0004 or a2[0]<=E[0] or min(abs(ground-E[0]))<.0001:
        core.stop('The first E transition is not an isolated level group in the chosen reduced model')
    rr=np.repeat(r,NT)
    qi=[]
    for i,A in enumerate((left,q,qodd)):
        e=A*A;z=b[:,None]+np.zeros((1,len(rr)));x=rr[None,:]+np.zeros((len(b),1))
        probL=float(e[b<bb[0]+.15*(bb[1]-bb[0]),:].sum())
        probR=float(e[b>bb[1]-.15*(bb[1]-bb[0]),:].sum())
        probE=float(e[:,rr>R*.85].sum())
        mean=float(np.sum(e*z));rms=float(np.sqrt(np.sum(e*(z-mean)**2)))
        var=float(np.sum(e*(z-mean)*(x*x-np.sum(e*x*x))))
        qi.append(dict(state=('ground','E_even','E_odd_rotated')[i],left_breathing_outer_probability=probL,
              right_breathing_outer_probability=probR,outer_disk_probability=probE,
              mean_breathing_displacement_bohr=mean,breathing_rms_fluctuation_bohr=rms,
              breathing_radial_square_covariance_bohr3=var))
        if gap_grid is not None:qi[-1]['quadrature_probability_at_local_gap_below_5e_minus_4_hartree']=float(e[gap_grid<5.e-4].sum())
    return {'ground_A1_levels_hartree':ground.tolist(),'E_even_levels_hartree':E.tolist(),
      'E_odd_levels_hartree':Eodd.tolist(),'A2_levels_hartree':a2.tolist(),
      'transition_hartree':energy,'group_dipole_dyad_e2_bohr2':dyad.tolist(),
      'group_dipole_strength_e2_bohr2':float(np.trace(dyad)),
      'group_oscillator_strength':float(2*energy*np.trace(dyad)/3),
      'numerical_even_odd_isolation_check_executed':sinecheck,
      'independent_basis_odd_to_rotated_overlap':float(abs(np.sum(Podd[:,:,0]*qodd))) if sinecheck else None,
      'reduced_state_properties':qi}
