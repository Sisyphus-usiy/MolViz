"""Generic contracted s-AO two-electron pencils and signed 1D step enclosures."""
import math
import numpy as np
from . import eom_cartesian as limits
from .fci_breath_cubic_guard import boys0123

NEAR=limits.MIN_EOM_SEPARATION
ARITH=2.e-10

class Jet:
    """Signed value/first derivative plus absolute 0th..2nd bounds."""
    def __init__(self,v,g,m):
        self.v=v;self.g=g;self.m=m
    def linear(self,f):
        return Jet(f(self.v),f(self.g),[f(i) for i in self.m])
    def scale(self,w):
        return Jet(self.v*w,self.g*w,[i*abs(w) for i in self.m])
    def add(self,b):
        return Jet(self.v+b.v,self.g+b.g,[a+b for a,b in zip(self.m,b.m)])
    def __mul__(self,b):
        A,B=self.m,b.m
        return Jet(self.v*b.v,self.g*b.v+self.v*b.g,
                   [A[0]*B[0],A[1]*B[0]+A[0]*B[1],A[2]*B[0]+2*A[1]*B[1]+A[0]*B[2]])


def sym_basis(n):
    i,j=np.triu_indices(n)
    T=np.zeros((len(i),n*n))
    T[np.arange(len(i)),i*n+j]=T[np.arange(len(i)),j*n+i]=np.where(i==j,1.,math.sqrt(.5))
    return T


def product(a,b,n):
    a=a.linear(lambda x:x.reshape(n,1,n,1));b=b.linear(lambda x:x.reshape(1,n,1,n))
    return (a*b).linear(lambda x:x.reshape(n*n,n*n))


def sq(R,D,w):
    v=np.sum(R*R,axis=-1);g=2*np.sum(R*D,axis=-1);k=np.sum(D*D,axis=-1)
    r=w*abs(g)+w*w*k+1.e-12
    return v,g,np.maximum(0.,v-r),v+r,abs(g)+2*w*k,2*k


def boys(R,D,w,P):
    v,g,l,hi,d1,d2=sq(R,D,w)
    a,b,c,_=boys0123(P*v);x,y,z,_=boys0123(P*l)
    return Jet(a,-P*b*g,[x+1.e-12,(y+1.e-12)*P*d1,(z+1.e-12)*P**2*d1*d1+(y+1.e-12)*P*d2])


class Gaussian:
    """Reads immutable basis primitives; evaluates its own all-electron s integrals."""
    def __init__(self,mol):
        self.n=mol.nao_nr();self.Z=mol.atom_charges()
        if mol.nbas!=self.n or not all(mol.bas_angular(k)==0 and mol.bas_nctr(k)==1 for k in range(mol.nbas)):
            raise limits.EOMCartesianError("E_USAGE","Continuous two-electron pencil needs scalar singly contracted s orbitals")
        self.site=np.array([mol.bas_atom(k) for k in range(self.n)])
        exs=[mol.bas_exp(k) for k in range(self.n)]
        npr=max(map(len,exs))
        ex=np.ones((self.n,npr));c=np.zeros_like(ex)
        for k,p in enumerate(exs):
            q=np.asarray(mol.bas_ctr_coeff(k))[:,0]
            ex[k,:len(p)]=p;c[k,:len(p)]=q*(2*p/np.pi)**.75
        a,b=np.triu_indices(self.n)
        self.a,self.b=a,b
        ix=np.empty((self.n,self.n),int);ix[a,b]=ix[b,a]=np.arange(len(a));self.ix=ix
        N=len(a);K=npr*npr;self.K=K
        def table(v):return np.broadcast_to(v,(N,npr,npr)).reshape(N,K)
        ea=table(ex[a,:,None]);eb=table(ex[b,None,:])
        P=ea+eb;self.P=P;self.u=ea/P;self.v=eb/P;self.mu=ea*eb/P
        c=table(c[a,:,None])*table(c[b,None,:])
        self.ws=c*(np.pi/P)**1.5;self.wv=c*2*np.pi/P
        p=P.ravel();z=c.ravel();pq=p[:,None]+p
        self.PQ=p[:,None]*p/pq
        self.wr=2*np.pi**2.5*(z[:,None]*z)/(p[:,None]*p*np.sqrt(pq))
        self.T=sym_basis(self.n)

    def matrices(self,xyz,delta,w=0.):
        a,b=self.a,self.b
        X=xyz[self.site];d=delta[self.site]
        u,v=self.u[:,:,None],self.v[:,:,None]
        x,g,lo,hi,d1,d2=sq(X[a,None,:]-X[b,None,:],d[a,None,:]-d[b,None,:],w)
        mu=self.mu
        g0=np.exp(-mu*x);L=np.exp(-mu*lo)
        D=Jet(g0,-mu*g0*g,[L,mu*L*d1,L*(mu*mu*d1*d1+mu*d2)])
        K=(3-2*mu*x)*g0
        m1=mu*np.maximum(abs(5-2*mu*lo),abs(5-2*mu*hi))*L
        m2=mu*mu*np.maximum(abs(7-2*mu*lo),abs(7-2*mu*hi))*L
        kin=Jet(K,mu*(2*mu*x-5)*g0*g,
                [np.maximum(abs(3-2*mu*lo),abs(3-2*mu*hi))*L,m1*d1,m2*d1*d1+m1*d2])
        sums=lambda z:z.sum(axis=-1)
        h=kin.scale(self.ws*mu).linear(sums)
        S=D.scale(self.ws).linear(sums)
        P=u*X[a,None,:]+v*X[b,None,:]
        dP=u*d[a,None,:]+v*d[b,None,:]
        for z,r,t in zip(self.Z,xyz,delta):
            J=boys(P-r,dP-t,w,self.P)
            h=h.add((D*J).scale(-z*self.wv).linear(sums))
        Rp=P.reshape(-1,3);V=dP.reshape(-1,3)
        R=boys(Rp[:,None,:]-Rp[None,:,:],V[:,None,:]-V[None,:,:],w,self.PQ)
        V=D.linear(lambda x:x.reshape(-1,1))*D.linear(lambda x:x.reshape(1,-1))
        def ERI(y):
            a=y.reshape(len(self.a),self.K,len(self.a),self.K).sum(axis=(1,3));z=self.ix
            return a[z[:,:,None,None],z[None,None,:,:]].transpose(0,2,1,3).reshape(self.n**2,self.n**2)
        rep=(V*R).scale(self.wr).linear(ERI)
        S=S.linear(lambda x:x[self.ix]);h=h.linear(lambda x:x[self.ix])
        H=product(h,S,self.n).add(product(S,h,self.n)).add(rep)
        B=product(S,S,self.n)
        Q=self.T
        A=H.linear(lambda x:Q@x@Q.T)
        B=B.linear(lambda x:Q@x@Q.T)
        return A,B,S

    def cross_ao(self,L,R):
        X=L[self.site];Y=R[self.site];r=np.sum((X[:,None,:]-Y[None,:,:])**2,axis=-1)
        ix=self.ix
        return np.sum(self.ws[ix]*np.exp(-self.mu[ix]*r[:,:,None]),axis=-1)

    def point(self,x,d=None):
        from scipy.linalg import eigh
        A,B,S=self.matrices(x,np.zeros_like(x) if d is None else d)
        e,U=eigh(A.v,B.v)
        return e,U,A,B,S

    def cell(self,X,D,w,indices,occ,target=None):
        from scipy.linalg import eigh
        A,B,S=self.matrices(X,D,w)
        try:e,V=eigh(A.v,B.v,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):return None
        W=abs(V)
        Am=V.T@A.v@V;Bm=V.T@B.v@V
        A1=V.T@A.g@V;B1=V.T@B.g@V
        rA=(W.T@A.m[2]@W)*(.5*w*w)+ARITH
        rB=(W.T@B.m[2]@W)*(.5*w*w)+ARITH
        Db=w*abs(B1)+rB
        dp=float(np.linalg.norm(Db,np.inf)+np.linalg.norm(Bm-np.eye(len(e)),np.inf))
        if dp>=.45:return None
        L={}
        for k in indices:
            h=e[k+1]-e[k]
            if h<=NEAR:
                raise limits.EOMCartesianError("E_NOCONV","Actual within-step center singlet separation below inherited 0.0005-Ha floor")
            alpha=.5*((A1[k,k]-e[k]*B1[k,k])+(A1[k+1,k+1]-e[k+1]*B1[k+1,k+1]))
            z=.5*(e[k]+e[k+1]-NEAR)
            def test(t,i,sign):
                mid=(Am-t*Bm)[i,i];lin=(A1-t*B1-alpha*Bm)[i,i]
                R=(rA+abs(t)*rB+abs(alpha)*w*Db)[i,i]
                return min(np.linalg.eigvalsh(sign*(mid+c*w*lin))[0] for c in (-1,1))-np.linalg.norm(R,np.inf)
            l,r=test(z,slice(0,k+1),-1.),test(z+NEAR,slice(k+1,len(e)),+1.)
            if min(l,r)<=0:return None
            L[k]=float(NEAR+(l+r)/(1+dp))
        # For the transported determinant, c0 is an AO coefficient vector
        # carried continuously with the basis. Vref uses c0 tensor c0;
        # the generalized denominator exactly normalizes its two electrons.
        rho=self.T@np.outer(occ,occ).ravel()
        eu=(rho@A.v@rho)/(rho@B.v@rho)
        den=rho@B.v@rho-w*abs(rho@B.g@rho)-(.5*w*w)*(abs(rho)@B.m[2]@abs(rho))-ARITH
        if den<=0:return None
        Eu=float(eu+(w*abs(rho@(A.g-eu*B.g)@rho)+(.5*w*w)*(abs(rho)@(A.m[2]+abs(eu)*B.m[2])@abs(rho))+ARITH)/den)
        E0=float(e[0]-(np.linalg.norm(Am-e[0]*Bm-np.diag(e-e[0]),np.inf)
                      +w*np.linalg.norm(A1-e[0]*B1,np.inf)+np.linalg.norm(rA+abs(e[0])*rB,np.inf))/(1-dp))
        lower_p=1.-max(0.,Eu-E0)/L[0]
        if lower_p<=.81:return None
        slope_ceiling=None
        if target is not None:
            ec=e[target]
            f0=A1-ec*B1
            mc=Am-ec*Bm
            beta=1./math.sqrt(1.-dp)
            discrepancy=max(beta-1.,1.-1./math.sqrt(1.+dp))
            spectral_bound=beta**2*(np.linalg.norm(mc-np.diag(e-ec),np.inf)+
                              w*np.linalg.norm(f0,np.inf)+np.linalg.norm(rA+abs(ec)*rB,np.inf))
            spectral_bound+=discrepancy*(beta+1.)*max(abs(e-ec))
            gap=min(abs(np.delete(e,target)-ec))
            if spectral_bound>=.40*gap:return None
            sine=spectral_bound/(gap-spectral_bound)
            av=(W.T@A.m[2]@W)
            bv=(W.T@B.m[2]@W)
            dr=w*np.linalg.norm(av+abs(ec)*bv,np.inf)+spectral_bound*(np.linalg.norm(B1,np.inf)+w*np.linalg.norm(bv,np.inf))
            spill=beta**2*dr+(discrepancy*(beta+1.)+2.*sine)*np.linalg.norm(f0,np.inf)
            dn=0.;ddn=0.
            for i in range(len(X)):
                for j in range(i):
                    x=X[i]-X[j];d=D[i]-D[j];z=self.Z[i]*self.Z[j]
                    radius=np.linalg.norm(x);lo=radius-w*np.linalg.norm(d)-1.e-12
                    if lo<=0:return None
                    dn-=z*(x@d)/radius**3
                    ddn+=2.*z*(d@d)/lo**3
            slope_ceiling=float(f0[target,target]+dn+spill+w*ddn+2.e-9)
            if slope_ceiling>=0:return None
        return L,float(lower_p),slope_ceiling

    def whole(self,X,Y,root,c):
        # root = native EOM one-based rank, hence the physical excited
        # eigenvalue's zero-based ordinal including the ground singlet.
        links=sorted({j for j in (0,root-1,root) if 0<=j<self.T.shape[0]-1})
        best={k:math.inf for k in links}
        count=0;leaves=0;P=1.;worst=-math.inf
        W=Y-X
        stack=[(0.,1.,0)]
        while stack:
            a,b,n=stack.pop()
            count+=1
            if count>1400 or n>18:
                raise limits.EOMCartesianError("E_NOCONV","Continuous singlet eigenvalue/reference/negative-slope bounds never closed within cell budget")
            mid=(a+b)*.5
            g=self.cell(X+mid*W,W,(b-a)*.5,links,c,root)
            if g is None:stack.extend([(a,mid,n+1),(mid,b,n+1)]);continue
            u,v,ceiling=g;P=min(P,v);worst=max(worst,ceiling);leaves+=1
            for k,t in u.items():best[k]=min(best[k],t)
        s=min(best[j] for j in (root-1,root) if j in best)
        # The two-electron triangular CCSD similarity has mapped EOM
        # eigenbasis proportional to M^-1(U_Q−t U_0). Its inverse norm
        # before M is <=1. One sqrt(2) for restricted packed amplitudes.
        quality=math.sqrt(2.)*(1.+math.sqrt(2.*(1-P)/P))**2/math.sqrt(P)
        if quality>=1/limits.MIN_LEFT_RIGHT:
            raise limits.EOMCartesianError("E_NOCONV","Continuous exact transported EOM biorthogonal bound too weak")
        return dict(analytic_continuum_not_grid_samples=True,full_interval_parameter=[0.,1.],
              visited_cells=count,accepted_cells=leaves,ground_nearest_gap_lower_hartree=best[0],
              target_nearest_gap_lower_hartree=s,exact_transport_reference_weight_lower=P,
              exact_packed_eigenbasis_condition_upper=quality,
              exact_normalized_left_right_overlap_lower=1./quality,
              exact_excited_total_energy_derivative_continuum_upper_hartree_per_step_parameter=worst,
              analytic_total_descent_includes_nuclear_repulsion=True,
              scope="full two-electron singlet EOM on an analytic carried determinant; not a PySCF stationary RHF path certificate",
              precision="real-arithmetic enclosures evaluated with binary64 residual margins; not formal outward rounding")
