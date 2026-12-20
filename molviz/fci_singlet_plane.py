"""Adiabatic excited singlet local minima in two fixed-ray bond distances.

Three non-collinear H/He atoms, two electrons, all-s STO-3G.  A whole-segment
Rayleigh/min-max gap guard covers every accepted displacement and derivative
stencil. This is finite-basis FCI, not EOM-CC or a free Cartesian optimizer.
"""
from __future__ import annotations
from pathlib import Path
import math,json,time
import numpy as np

SCHEMA="molviz.excited-fci-two-bond/1"
IDS=["H","He"]
EX=np.array([[3.42525091,.62391373,.1688554],[6.36242139,1.158923,.31364979]])
COEF=np.array([.15432897,.53532814,.44463454])
class Error(Exception):
    def __init__(self,code,msg): super().__init__(msg);self.code=code
def bad(msg): raise Error("E_INPUT",msg)
def stop(msg): raise Error("E_NOCONV",msg)
def matrix(x,shape):
    try: a=np.array(x,dtype=float)
    except (ValueError,TypeError,OverflowError):bad("Non-numeric input")
    if a.shape!=shape or not np.isfinite(a).all():bad("Wrong shape or non-finite values")
    # Prevent silently treating strings and booleans as scientific numbers.
    def valid(t): return type(t) in (int,float) or (type(t) in (tuple,list) and all(valid(v) for v in t))
    if not valid(x):bad("Expected JSON numbers, not strings or booleans")
    return a
def boys(x):
    from scipy.special import erf
    y=np.sqrt(np.maximum(x,1.e-16))
    return np.where(x<1.e-7,1-x/3+x*x/10-x*x*x/42,.5*np.sqrt(np.pi)*erf(y)/y)
def dist(x,dx):
    x0=(x*x).sum(axis=-1); rad=2*abs((x*dx).sum(axis=-1))+(dx*dx).sum(axis=-1)
    return x0,np.maximum(0,x0-rad),x0+rad,rad
def bf(x,lo,rad):
    # |F0'| <= min(1/3, sqrt(pi)/(4*x^(3/2))).
    return boys(x),boys(lo),np.minimum(1./3,.25*math.sqrt(math.pi)/np.maximum(lo,1e-10)**1.5)*rad
class Surface:
    def __init__(self,z):
        self.z=np.array(z); ex=EX[self.z-1]; c=COEF*(2*ex/np.pi)**.75
        ss=np.einsum('ai,aj,aij->a',c,c,(np.pi/(ex[:,:,None]+ex[:,None,:]))**1.5)
        c=c/np.sqrt(ss)[:,None]
        a,b=np.triu_indices(3); self.a=a; self.b=b
        qid=np.empty((3,3),int); qid[a,b]=qid[b,a]=np.arange(6); self.qid=qid
        def tab(v):return np.broadcast_to(v,(6,3,3)).reshape(6,9)
        ee=tab(ex[a,:,None]); ff=tab(ex[b,None,:])
        self.p=p=ee+ff; self.mu=ee*ff/p; self.u=ee/p; self.v=ff/p
        w=self.w=tab(c[a,:,None])*tab(c[b,None,:])
        self.ws=w*(np.pi/p)**1.5; self.wv=w*2*np.pi/p
        p=p.ravel();w=w.ravel()
        self.rho=p[:,None]*p/(p[:,None]+p)
        self.wr=2*np.pi**2.5*w[:,None]*w/(p[:,None]*p*np.sqrt(p[:,None]+p))
        T=np.zeros((6,9));T[np.arange(6),a*3+b]=T[np.arange(6),b*3+a]=np.where(a==b,1.,np.sqrt(.5));self.T=T
    def ints(self,r,dr):
        a,b,p,m,u,v=self.a,self.b,self.p,self.mu,self.u[:,:,None],self.v[:,:,None]
        ds=dr is not None
        if not ds: dr=np.zeros((3,3))
        d,lo,hi,rr=dist(r[a]-r[b],dr[a]-dr[b]);d,lo,hi,rr=[t[:,None] for t in (d,lo,hi,rr)]
        k=np.exp(-m*d); km=np.exp(-m*lo); dk=m*km*rr
        kin=self.ws*m*(3-2*m*d)*k
        s=(self.ws*k).sum(axis=1); h=kin.sum(axis=1)
        sd=(self.ws*dk).sum(axis=1);hd=(self.ws*m*m*km*np.maximum(abs(2*m*lo-5),abs(2*m*hi-5))*rr).sum(axis=1)
        P=u*r[a,None,:]+v*r[b,None,:]; dP=u*dr[a,None,:]+v*dr[b,None,:]
        for i,charge in enumerate(self.z):
            t,l,_,dt=dist(P-r[i],dP-dr[i])
            if ds: f,mf,df=bf(p*t,p*l,p*dt)
            else: f=boys(p*t)
            h-=charge*(self.wv*k*f).sum(axis=1)
            if ds:hd+=charge*(self.wv*(dk*mf+km*df)).sum(axis=1)
        P=P.reshape(-1,3);dP=dP.reshape(-1,3)
        D=P[:,None,:]-P
        if ds: t,l,_,dt=dist(D,dP[:,None,:]-dP);f,mf,df=bf(t*self.rho,l*self.rho,dt*self.rho)
        else: f=boys(self.rho*(D*D).sum(axis=-1))
        k=k.ravel(); kk=k[:,None]*k
        ij=self.qid
        def eri(x):
            ar=x.reshape(6,9,6,9).sum(axis=(1,3))
            return ar[ij[:,:,None,None],ij[None,None,:,:]].transpose(0,2,1,3).reshape(9,9)
        R=eri(self.wr*kk*f)
        s=s[ij];h=h[ij];T=self.T
        G=T@np.kron(s,s)@T.T; A=T@(np.kron(h,s)+np.kron(s,h)+R)@T.T
        if not ds:return A,G
        dk=dk.ravel();km=km.ravel()
        rd=eri(self.wr*((dk[:,None]*km+km[:,None]*dk)*mf+(km[:,None]*km)*df))
        sd=sd[ij];hd=hd[ij]
        def kp(x,dx,y,dy):return np.kron(abs(x),dy)+np.kron(dx,abs(y))+np.kron(dx,dy)
        dG=T@kp(s,sd,s,sd)@T.T;dA=T@(kp(h,hd,s,sd)+kp(s,sd,h,hd)+rd)@T.T
        return A,G,dA,dG
    def enuc(self,r):
        return sum(self.z[i]*self.z[j]/np.linalg.norm(r[i]-r[j]) for i in range(3) for j in range(i))
class Run:
    def __init__(self,t):
        try: from scipy.linalg import eigh
        except ImportError: raise Error("E_ENGINE_MISSING","Requires optional scipy (linalg and special)") from None
        self.eigh=eigh
        if not isinstance(t,dict) or set(t)!={"schema","symbols","coordinates_bohr","charge","singlet_ordinal","bounds_bohr"} or t["schema"]!=SCHEMA:bad("Invalid schema/fields; geometry is in bohr")
        sym=t["symbols"]
        if type(sym) is not list or len(sym)!=3 or not all(x in IDS for x in sym):bad("Requires three H/He atoms, pivot first")
        z=[IDS.index(e)+1 for e in sym]
        if type(t["charge"]) is not int or t["charge"]!=sum(z)-2:bad("Requires precisely two electrons")
        root=t["singlet_ordinal"]
        if type(root) is not int or root not in range(2,7):bad("Excited singlet ordinal must be 2..6")
        self.i=root-1;self.sym=sym;self.t=t;self.eng=Surface(z)
        xyz=matrix(t["coordinates_bohr"],(3,3));self.pivot=xyz[0]
        if np.max(abs(xyz))>1000:bad("Coordinates exceed numerical domain")
        v=xyz[1:]-xyz[0];self.x=np.linalg.norm(v,axis=1)
        if min(self.x)<.7:bad("Bonds too short")
        self.ax=v/self.x[:,None]; cs=self.ax[0]@self.ax[1]
        if abs(cs)>.996:bad("Requires a noncollinear triatomic")
        self.bounds=matrix(t["bounds_bohr"],(2,2))
        if (self.bounds[:,0]<.7).any() or (self.bounds[:,1]>12).any() or (self.bounds[:,1]-self.bounds[:,0]<.01).any():bad("Invalid constrained search rectangle (.7..12 bohr)")
        if np.any(self.x<=self.bounds[:,0]+.002) or np.any(self.x>=self.bounds[:,1]-.002):bad("Seed requires interior finite difference stencil")
        self.values={};self.guards={};self.nleaf=0;self.nbox=0;self.low=math.inf;self.trace=[]
    def pos(self,x):return np.vstack(([0.,0.,0.],self.ax*x[:,None]))
    def solve(self,A,G):
        try:
            if np.linalg.eigvalsh(G)[0]<1e-8:stop("Singlet AO product basis too ill-conditioned")
            e,V=self.eigh(A,G,check_finite=True)
        except (ValueError,np.linalg.LinAlgError) as exc:stop("Generalized electronic eigensolver: "+str(exc))
        return e,V
    def energy(self,x):
        k=tuple(x)
        if k not in self.values:
            r=self.pos(x); A,G=self.eng.ints(r,None);e,_=self.solve(A,G)
            self.values[k]=float(e[self.i]+self.eng.enuc(r))
        return self.values[k]
    def bound(self,x,y,depth=0):
        key=(tuple(x),tuple(y))
        if key in self.guards:return self.guards[key]
        self.nbox+=1
        if self.nbox>9000:stop("Whole-step gap evaluation budget exhausted")
        r=self.pos((x+y)*.5);dr=self.pos((y-x)*.5)
        # exclude atom collisions everywhere, not only at nodes
        for j in range(3):
            for h in range(j):
                d=r[j]-r[h];v=dr[j]-dr[h];u=np.clip(-d@v/max(v@v,1e-30),-1,1)
                if np.linalg.norm(d+u*v)<.65:stop("Atom contact along proposed path")
        A,G,dA,dG=self.eng.ints(r,dr);e,V=self.solve(A,G);W=abs(V)
        ra=np.linalg.norm(W.T@dA@W,ord=np.inf)+np.linalg.norm(V.T@A@V-np.diag(e),ord=np.inf)+1e-10
        rb=np.linalg.norm(W.T@dG@W,ord=np.inf)+np.linalg.norm(V.T@G@V-np.eye(6),ord=np.inf)+1e-10
        i=self.i; gap=min(e[i]-e[i-1],e[i+1]-e[i] if i<5 else np.inf)
        if gap<=.001:stop("Selected singlet gap <= 0.001 Ha on step")
        if rb<1:
            w=(ra+abs(e)*rb)/(1-rb)
            g=min(e[i]-w[i]-e[i-1]-w[i-1],e[i+1]-w[i+1]-e[i]-w[i] if i<5 else np.inf)
            if g>.001:
                self.guards[key]=float(g);self.nleaf+=1;self.low=min(self.low,float(g));return g
        if depth>=12:stop("Whole-segment simple-singlet guard unresolved")
        mid=(x+y)*.5;g=min(self.bound(x,mid,depth+1),self.bound(mid,y,depth+1));self.guards[key]=g;return g
    def differences(self,x,h):
        z=self.energy(x);u,v=np.eye(2)*h
        def ev(d):
            y=x+d
            if np.any(y<=self.bounds[:,0]) or np.any(y>=self.bounds[:,1]):stop("Finite difference stencil touches search boundary")
            self.bound(x,y);return self.energy(y)
        pu,mu,pv,mv=ev(u),ev(-u),ev(v),ev(-v)
        g=np.array([pu-mu,pv-mv])/(2*h);diag=np.array([pu+mu-2*z,pv+mv-2*z])/h**2
        cross=(ev(u+v)-ev(u-v)-ev(-u+v)+ev(-u-v))/(4*h**2)
        return g,np.array([[diag[0],cross],[cross,diag[1]]])
    def optimize(self):
        x=self.x.copy();self.bound(x,x)
        for it in range(31):
            f=self.energy(x);g,H=self.differences(x,.0006);ev=np.linalg.eigvalsh(H)
            self.trace.append({"bond_lengths_bohr":x.tolist(),"energy_hartree":f,"gradient_hartree_per_bohr":g.tolist()})
            if np.linalg.norm(g,np.inf)<5e-7:
                g2,H2=self.differences(x,.0003);ev2=np.linalg.eigvalsh(H2)
                if min(ev2)<.0005 or min(ev)<.0005:stop("Not an isolated positive-curvature constrained minimum")
                if max(abs(g2))>9e-7 or max(abs(g2-g))>6e-7 or np.linalg.norm(H-H2,np.inf)>1e-4:stop("Finite-difference stability test failed")
                return {"ok":True,"schema":SCHEMA,"method":"nonrelativistic spin-singlet FCI/STO-3G; all-electron, fixed rays and angle","constraints":"two lengths free, pivot and ray directions fixed; local in this plane only","singlet_ordinal":self.i+1,"symbols":self.sym,"charge":self.t['charge'],"initial_bonds_bohr":self.x.tolist(),"final_bonds_bohr":x.tolist(),"final_coordinates_bohr":(self.pos(x)+self.pivot).tolist(),"final_energy_hartree":f,"final_gradient_hartree_per_bohr":g2.tolist(),"restricted_hessian_hartree_per_bohr2":H2.tolist(),"restricted_hessian_eigenvalues":ev2.tolist(),"gap_guard":{"all_accepted_steps_and_stencils":True,"electronic_gap_lower_hartree":self.low,"certified_subsegments":self.nleaf,"evaluated_boxes":self.nbox,"floating_point":"analytic norm bounds evaluated in binary64 with additive margins; not directed-rounding interval arithmetic"},"history":self.trace}
            Hsafe=H+np.eye(2)*max(0,.002-ev[0]);d=np.linalg.solve(Hsafe,-g)
            d*=min(1.,.15/max(np.linalg.norm(d),1e-300))
            for j in range(18):
                y=x+d*2**(-j)
                if np.any(y<=self.bounds[:,0]+.0013) or np.any(y>=self.bounds[:,1]-.0013): continue
                if self.energy(y)<=f+1e-4*g@(y-x):
                    self.bound(x,y);x=y;break
            else:stop("No accepted interior descent step; not a stationary minimum")
        stop("Two-bond search did not converge in 30 steps")
def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>65536:bad("Input too large")
            task=json.loads(p.read_text(encoding="utf-8"))
        except (OSError,UnicodeError,ValueError) as exc:bad("Cannot load input: "+str(exc))
    return Run(task).optimize()
