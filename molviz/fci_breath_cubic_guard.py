"""Cubic AO remainder and signed quadratic/Bernstein electronic gap proof."""
import itertools,math
import numpy as np
from . import fci_singlet_plane as base
from .fci_breath_3d_guard import Cylinder,FLOOR

N3=np.array(list(itertools.product(range(3),repeat=3)))
L0=np.array([-1.,0.,1.])[N3]
S0=np.array([1.,-1.,1.])[N3]
BIN=(1,3,3,1)

class J:
    def __init__(self,v,g,h,b):
        self.v=v;self.g=g;self.h=h;self.b=tuple(b)
    def linear(self,f):
        return J(f(self.v),f(self.g),f(self.h),[f(x) for x in self.b])
    def weight(self,w):
        return J(self.v*w,self.g*w,self.h*w,[x*abs(w) for x in self.b])
    def add(self,z):
        return J(self.v+z.v,self.g+z.g,self.h+z.h,[a+b for a,b in zip(self.b,z.b)])
    def multiply(self,z):
        v=self.v*z.v
        g=self.g*z.v+self.v*z.g
        p=self.g[:,None]*z.g[None,:]
        h=self.h*z.v+self.v*z.h+p+np.swapaxes(p,0,1)
        b=[self.b[0]*z.b[0],self.b[1]*z.b[0]+self.b[0]*z.b[1],
           self.b[2]*z.b[0]+2*self.b[1]*z.b[1]+self.b[0]*z.b[2],
           self.b[3]*z.b[0]+3*self.b[2]*z.b[1]+3*self.b[1]*z.b[2]+self.b[0]*z.b[3]]
        return J(v,g,h,b)

def transform(x,T):
    return x.linear(lambda v:T@v@T.T)

def product(a,b):
    x=a.linear(lambda p:p.reshape(p.shape[:-2]+(3,1,3,1)))
    y=b.linear(lambda p:p.reshape(p.shape[:-2]+(1,3,1,3)))
    return x.multiply(y).linear(lambda p:p.reshape(p.shape[:-4]+(9,9)))

def boys0123(t):
    f0=base.boys(t)
    a=np.exp(-t);den=2*np.maximum(.3,t)
    f1=(f0-a)/den;f2=(3*f1-a)/den;f3=(5*f2-a)/den
    mask=t<.3
    if np.any(mask):
        u=-t[mask]
        # |remainder| <= .3^12/(12! (2n+25)) for n=1,2,3,
        # below the arithmetic allowance retained in all majorants.
        for n,f in [(1,f1),(2,f2),(3,f3)]:
            poly=np.array([1/(math.factorial(k)*(2*(k+n)+1)) for k in range(12)])
            f[mask]=np.polynomial.polynomial.polyval(u,poly)
    return f0,f1,f2,f3

class CubicCylinder(Cylinder):
    def coeffs(self,Y):
        x,y,z=np.moveaxis(Y,-1,0);O=np.zeros_like(x)
        C=np.stack([np.stack([x,-y,O],axis=-1),np.stack([y,x,O],axis=-1),np.stack([x,y,O],axis=-1)])/self.s
        const=2*np.sum(C[:,None]*C[None,:],axis=-1)
        return Y,C,(x*x+y*y)/self.s**2,const
    def dn(self,arr,q,w):
        Y,C,k,H=arr;t=Y+np.einsum('i,i...k->...k',q,C)
        d=np.sum(t*t,axis=-1);g=2*np.sum(t*C,axis=-1)
        ell=np.einsum('i,i...->...',w,abs(g))
        hi=d+ell+(w[2]+math.hypot(w[0],w[1]))**2*k+2.e-12
        lo=np.maximum(0.,d-ell-2.e-12)
        return d,lo,hi,g,H,2*np.sqrt(np.maximum(0.,2*k*hi)),4*k
    @staticmethod
    def combine(value,first,second,L,g,H,v,a):
        return J(value,first*g,second*g[:,None]*g[None,:]+first*H,
         [L[0],L[1]*v,L[2]*v*v+L[1]*a,L[3]*v**3+3*L[2]*v*a])
    def boy(self,C,P,q,w):
        d,lo,hi,g,H,v,a=self.dn(C,q,w)
        x,f,k,l=boys0123(P*d);xx,ff,kk,ll=boys0123(P*lo)
        return self.combine(x,-f*P,k*P*P,[(xx+1.e-12),(ff+1.e-12)*P,(kk+1.e-12)*P**2,(ll+1.e-12)*P**3],g,H,v,a)
    def integrals3(self,q,w):
        S=self.S;m=S.mu
        d,lo,hi,g,H,v,a=self.dn(self.D,q,w)
        K=np.exp(-m*d);F=np.exp(-m*lo)
        C=self.combine(K,-m*K,m*m*K,[F,F*m,F*m*m,F*m**3],g,H,v,a)
        coeff=S.ws*m
        y=(3-2*m*d)*K
        y1=(2*m*d-5)*m*K;y2=(7-2*m*d)*m*m*K
        low=[F*np.maximum(abs(k-2*m*lo),abs(k-2*m*hi))*m**i for i,k in enumerate((3,5,7,9))]
        # Kinetic derivative signs are immaterial inside its derivative majorant.
        T=self.combine(y,y1,y2,low,g,H,v,a).weight(coeff).linear(lambda z:z.sum(axis=-1))
        S2=C.weight(S.ws).linear(lambda z:z.sum(axis=-1))
        for z,b in zip(S.z,self.N):
            Y=C.multiply(self.boy(b,S.p,q,w)).weight(-z*S.wv).linear(lambda j:j.sum(axis=-1))
            T=T.add(Y)
        V=C.linear(lambda j:j.reshape(j.shape[:-2]+(54,1)))
        W=C.linear(lambda j:j.reshape(j.shape[:-2]+(1,54)))
        B=V.multiply(W).multiply(self.boy(self.C,S.rho,q,w)).weight(S.wr)
        ix=S.qid
        def ERI(z):
            P=z.shape[:-2];n=len(P)
            t=z.reshape(P+(6,9,6,9)).sum(axis=(-3,-1))
            u=t[...,ix[:,:,None,None],ix[None,None,:,:]]
            return u.transpose(tuple(range(n))+(n,n+2,n+1,n+3)).reshape(P+(9,9))
        B=B.linear(ERI)
        T=T.linear(lambda z:z[...,ix]);S2=S2.linear(lambda z:z[...,ix])
        A=transform(product(T,S2).add(product(S2,T)).add(B),S.T)
        G=transform(product(S2,S2),S.T)
        return A,G
    def cell(self,q,w):
        A,B=self.integrals3(q,w)
        try:e,V=self.eigh(A.v,B.v,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):base.stop('Unresolved AO metric in the quadratic/cubic box enclosure')
        gap=e[5]-e[4]
        self.midgap=min(self.midgap,float(gap))
        if gap<=FLOOR:return -math.inf
        Vp=abs(V)
        size=(w@w)**1.5/6
        AE=V.T@A.v@V;BE=V.T@B.v@V
        a,b=V.T@A.g@V,V.T@B.g@V
        A2,B2=V.T@A.h@V,V.T@B.h@V
        ra=Vp.T@A.b[3]@Vp*size+2e-10
        rb=Vp.T@B.b[3]@Vp*size+2e-10
        b1=np.einsum('k,kij->ij',w,abs(b))
        b2=.5*np.einsum('a,b,abij->ij',w,w,abs(B2))
        metric=np.linalg.norm(BE-np.eye(6),np.inf)+np.linalg.norm(b1+b2+rb,np.inf)
        if metric>.5:return -math.inf
        slope=.5*((a[:,5,5]-e[5]*b[:,5,5])+(a[:,4,4]-e[4]*b[:,4,4]))
        def t(p):
            x=b[:,p,p]
            return A2[:,:,p,p]-e[p]*B2[:,:,p,p]-np.outer(slope,x)-np.outer(x,slope)
        curve=.5*(t(5)+t(4))
        scale1=w@abs(slope);scale2=.5*w@abs(curve)@w
        L=L0*w[None,:]
        Q=L[:,:,None]*L[:,None,:]
        for i in range(3):Q[:,i,i]=S0[:,i]*w[i]**2
        def coeff(c):
            M=AE-c*BE
            H1=a-c*b-slope[:,None,None]*BE
            S=slope[:,None,None,None]*b[None,:,:,:]
            H2=A2-c*B2-S-S.swapaxes(0,1)-curve[:,:,None,None]*BE
            rem=ra+abs(c)*rb+scale1*(b2+rb)+scale2*(b1+b2+rb)
            return M,H1,H2,rem
        mid=e[4]+.55*(gap-FLOOR)
        z,v,h,r=coeff(mid+FLOOR)
        R=z[5,5]+L@v[:,5,5]+.5*np.einsum('kab,ab->k',Q,h[:,:,5,5])
        right=R.min()-r[5,5]
        if right<=0:return -math.inf
        z,v,h,r=coeff(mid)
        mat=z[None,:5,:5]+np.einsum('ki,iab->kab',L,v[:,:5,:5])+.5*np.einsum('kij,ijab->kab',Q,h[:,:,:5,:5])
        left=-np.linalg.eigvalsh(mat)[:,-1].max()-np.linalg.norm(r[:5,:5],np.inf)
        if left<=0:return -math.inf
        return float(FLOOR+(left+right)/(1+metric))
    def verify(self,R,breathing,max_boxes=120000):
        c=super().verify(R,breathing,max_boxes)
        c['method']='Closed 60-degree sector extended via exact D3; signed quadratic electronic pencils with common quadratic shift, analytic cubic remainder, and 27 tensor degree-two Bernstein coefficient inequalities.'
        return c
