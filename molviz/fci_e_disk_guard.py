"""Continuous electronic isolation for affine equilateral E-motion (D3 sector)."""
import math
import numpy as np
from . import fci_singlet_plane as core

# Deliberately quantitative; not the time/amplitude cutoff of the older IR path.
GAP_FLOOR=.00075
ROOT3=math.sqrt(3)

class DiskGuard:
    """Interval variation of the microscopic one/two-electron integrals.

    For y(q)=y0+(q1 B1+q2 B2)y0/s, |y(q)|² is a separable quadratic.
    This works for all primitive relative centers, not just nuclear edges.
    """
    def __init__(self,S,eigh,base,index):
        self.S=S
        self.eigh=eigh
        self.R0=np.asarray(base)
        self.s=np.linalg.norm(base)
        self.i=index
        a,b=S.a,S.b
        ra,rb=base[a],base[b]
        self.D=self.coeffs((ra-rb)[:,None,:])
        P=S.u[:,:,None]*ra[:,None,:]+S.v[:,:,None]*rb[:,None,:]
        self.N=[self.coeffs(P-R) for R in base]
        F=P.reshape(-1,3);self.C=self.coeffs(F[:,None,:]-F[None,:,:])
        self.count=0
        self.leaves=0
        self.tightest=math.inf
        self.midgap=math.inf
        self.central_diagnostics_max=0.
    def coeffs(self,Y):
        x,y,z=np.moveaxis(Y,-1,0);C=x*x+y*y
        return C+z*z,2*(x*x-y*y)/self.s,4*x*y/self.s,C/self.s**2
    def sq_bounds(self,arr,x,y,h):
        t,l,m,k=arr
        val=t+l*x+m*y+k*(x*x+y*y)
        # In each centered interval, gamma>=0; lower convex vertex and upper
        # endpoint for a*delta+gamma*delta². Zero quadratic has zero slope.
        def a(e):
            v=np.clip(-e/np.maximum(2*k,1.e-60),-h,h)
            return e*v+k*v*v,abs(e)*h+k*h*h
        x0,x1=a(l+2*k*x);y0,y1=a(m+2*k*y)
        lower=np.maximum(0.,val+x0+y0-2.e-12)
        upper=val+x1+y1+2.e-12
        return val,lower,upper
    @staticmethod
    def boys123(t):
        from scipy.special import hyp1f1
        f0=core.boys(t)
        # Stable around zero without subtracting nearly equal exponentials.
        g=np.exp(-t);s=np.maximum(.2,t)
        f1=(f0-g)/(2*s)
        f2=(3*f1-g)/(2*s)
        mask=t<.2
        f1[mask]=hyp1f1(1.5,2.5,-t[mask])/3
        f2[mask]=hyp1f1(2.5,3.5,-t[mask])/5
        return f0,f1,f2
    def distance_terms(self,arr,x,y,h):
        d,lo,hi=self.sq_bounds(arr,x,y,h)
        _,l,m,k=arr
        g=np.stack([l+2*k*x,m+2*k*y])
        # Unit vector in the E plane maps a given y0 orthogonally with
        # scale |y0_in_plane|/s. Therefore |d'| <= 2 sqrt(d*k), d''=2k.
        velocity=2*np.sqrt(np.maximum(0.,hi*k))
        return d,lo,hi,g,velocity,2*k
    @staticmethod
    def kinetic(S,d,lo,hi,gd,dv,dd):
        m=S.mu
        K=np.exp(-m*d);U=np.exp(-m*lo)
        i=K*(-m)
        j=U*m
        k=U*m*m
        H=S.ws*m*(3-2*m*d)
        Hd=S.ws*m*m*(2*m*d-5)*K
        Hd0=S.ws*m*m*np.maximum(abs(2*m*lo-5),abs(2*m*hi-5))*U
        Hdd0=S.ws*m**3*np.maximum(abs(7-2*m*lo),abs(7-2*m*hi))*U
        s=(S.ws*K).sum(axis=1)
        h=(H*K).sum(axis=1)
        sg=(S.ws*i*gd).sum(axis=-1)
        hg=(Hd*gd).sum(axis=-1)
        sd2=(S.ws*(k*dv**2+j*dd)).sum(axis=1)
        hd2=(Hdd0*dv**2+Hd0*dd).sum(axis=1)
        return K,i*gd,U,j*dv,k*dv**2+j*dd,s,h,sg,hg,sd2,hd2
    def boys_terms(self,coeff,scale,x,y,h):
        d,lo,hi,dg,dv,dd=self.distance_terms(coeff,x,y,h)
        f,f1,_=self.boys123(scale*d)
        F,F1,F2=self.boys123(scale*lo)
        return f,-f1*scale*dg,F+1.e-12,(F1+1.e-12)*scale*dv,(F2+1.e-12)*(scale*dv)**2+(F1+1.e-12)*scale*dd
    def integrals(self,x,y,h):
        S=self.S;P,m=S.p,S.mu
        d,lo,hi,dg,dv,dd=self.distance_terms(self.D,x,y,h)
        K,Kg,Ku,Kv,Kd2,su,hu,sg,hg,sd2,hd2=self.kinetic(S,d,lo,hi,dg,dv,dd)
        # The first derivative is kept signed until after assembling A and B.
        # Bounds on |h| and |h'| across the box for product-space tensors:
        s0=(S.ws*Ku).sum(axis=1)
        s1=(S.ws*Kv).sum(axis=1)
        h0=(S.ws*m*np.maximum(abs(3-2*m*lo),abs(3-2*m*hi))*Ku).sum(axis=1)
        h1=(S.ws*m*m*np.maximum(abs(2*m*lo-5),abs(2*m*hi-5))*Ku*dv).sum(axis=1)
        for Z,j in zip(S.z,self.N):
            F,Fg,Fu,Fv,Fd2=self.boys_terms(j,P,x,y,h)
            hu-=Z*(S.wv*K*F).sum(axis=1)
            hg-=Z*(S.wv*(Kg*F+K*Fg)).sum(axis=-1)
            h0+=Z*(S.wv*Ku*Fu).sum(axis=1)
            h1+=Z*(S.wv*(Kv*Fu+Ku*Fv)).sum(axis=1)
            hd2+=Z*(S.wv*(Kd2*Fu+2*Kv*Fv+Ku*Fd2)).sum(axis=1)
        f,fg,fu,fv,f2=self.boys_terms(self.C,S.rho,x,y,h)
        ij=S.qid
        def ERI(x):
            z=x.reshape(6,9,6,9).sum(axis=(1,3))
            return z[ij[:,:,None,None],ij[None,None,:,:]].transpose(0,2,1,3).reshape(9,9)
        K=K.ravel();K0=Ku.ravel();K1=Kv.ravel();K2=Kd2.ravel();Kgrad=Kg.reshape(2,-1)
        o=lambda a,b:np.outer(a,b)
        KK=o(K,K)
        R=ERI(S.wr*KK*f)
        Rg=[ERI(S.wr*((o(d,K)+o(K,d))*f+KK*j)) for d,j in zip(Kgrad,fg)]
        r0=o(K0,K0);r1=o(K1,K0)+o(K0,K1);r2=o(K2,K0)+2*o(K1,K1)+o(K0,K2)
        R2=ERI(S.wr*(r2*fu+2*r1*fv+r0*f2))
        s=su[ij];u=hu[ij];a=sg[:,ij];b=hg[:,ij];T=S.T
        o2=np.kron
        A=T@(o2(u,s)+o2(s,u)+R)@T.T
        G=T@o2(s,s)@T.T
        Ag=[T@(o2(m,s)+o2(u,n)+o2(n,u)+o2(s,m)+v)@T.T for m,n,v in zip(b,a,Rg)]
        Gg=[T@(o2(m,s)+o2(s,m))@T.T for m in a]
        s0,s1,s2=s0[ij],s1[ij],sd2[ij]
        h0,h1,h2=h0[ij],h1[ij],hd2[ij]
        def d2(a,b,c,d,e,f):
            return o2(c,d)+2*o2(b,e)+o2(a,f)
        G2=T@d2(s0,s1,s2,s0,s1,s2)@T.T
        A2=T@(d2(h0,h1,h2,s0,s1,s2)+d2(s0,s1,s2,h0,h1,h2)+R2)@T.T
        return A,G,np.asarray(Ag),np.asarray(Gg),A2,G2
    def cell(self,x,y,h):
        if self.i!=5:core.stop('This reduced-model guard is available for the highest singlet only')
        A,G,Ag,Gg,A2,G2=self.integrals(x,y,h)
        try:e,V=self.eigh(A,G,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):core.stop('Generalized electronic eigensolve in the disk guard failed')
        gap=e[5]-e[4];self.midgap=min(self.midgap,float(gap))
        B=np.abs(V)
        # Delta size sqrt(2)h: .5*d² <= h². Addition covers ordinary
        # evaluation/residual error but is not formal directed FP rounding.
        DA=V.T@A@V-np.diag(e)
        DB=V.T@G@V-np.eye(6)
        ga=V.T@Ag@V
        gb=V.T@Gg@V
        Rg=B.T@G2@B*h*h+2.e-10
        q=np.linalg.norm(DB,np.inf)+h*sum(np.linalg.norm(g,np.inf) for g in gb)+np.linalg.norm(Rg,np.inf)
        if q>=.5 or gap<=GAP_FLOOR:return -math.inf
        Ra=B.T@A2@B*h*h+2.e-10
        # Numerical attempt is only a way to choose thresholds. The two
        # signed tests below establish them over every point in the cell.
        τ=e[4]+.58*(gap-GAP_FLOOR)
        σ=τ+GAP_FLOOR
        up_center=e[5]-σ+DA[5,5]-σ*DB[5,5]
        low_err=h*np.sum(abs(ga[:,5,5]-σ*gb[:,5,5]))+Ra[5,5]+abs(σ)*Rg[5,5]
        if up_center<=low_err:return -math.inf
        R=Ra[:5,:5]+abs(τ)*Rg[:5,:5]
        C=np.diag(e[:5]-τ)+DA[:5,:5]-τ*DB[:5,:5]
        d=ga[:,:5,:5]-τ*gb[:,:5,:5]
        far=h*np.array([d[0]+d[1],d[0]-d[1],-d[0]+d[1],-d[0]-d[1]])
        # lambda_max is convex on the 2D affine component. Bound all four
        # corners; the remainder is uniformly bounded in operator norm.
        slack=-np.linalg.eigvalsh(C+far)[:,-1].max()-np.linalg.norm(R,np.inf)
        if slack<=0:return -math.inf
        # B has norm <=1+q in this chart, so both strict signed margins
        # translate to conservative additional spacings in Rayleigh quotients.
        return float(GAP_FLOOR+(up_center-low_err+slack)/(1+q))
    def guard(self,R,max_boxes=230000):
        todo=[(R/2,R/2,R/2,0)]
        while todo:
            x,y,h,d=todo.pop()
            # Every skipped test is a sufficient condition for empty
            # intersection with the closed sixty-degree sector of the disk.
            if (max(x-h,0)**2+max(y-h,0)**2>R*R+1.e-12 or
                y-h>ROOT3*(x+h)+1.e-12):
                continue
            self.count+=1
            if self.count>max_boxes:core.stop('Disk electronic isolation exhausted its guarded cell budget; no spectral claim')
            b=self.cell(x,y,h)
            if b>GAP_FLOOR:
                self.tightest=min(self.tightest,b);self.leaves+=1
            elif d>=13:
                core.stop('Could not enclose a positive simple electronic gap throughout a disk cell')
            else:
                k=h*.5
                todo.extend((x+i*k,y+j*k,k,d+1) for i in (-1,1) for j in (-1,1))
        if not self.leaves:core.stop('No qualified continuous disk partition')
        return {'whole_disk_isolation_lower_bound_hartree':self.tightest,
         'target_lower_bound_hartree':GAP_FLOOR,
         'domain_maximum_radius_bohr':R,'sector_angle_degrees':60,
         'evaluated_square_boxes':self.count,'accepted_square_boxes':self.leaves,
         'smallest_box_center_gap_hartree':self.midgap,
         'coverage':'Euclidean disk covered by conservative square boxes in one closed D3 fundamental sector, then extended by exact permutation/rotation invariance of identical nuclei/AO basis.',
         'precision':'Real-arithmetic integral interval and generalized min-max enclosures; implemented with binary64 margins, not directed-rounding interval arithmetic.',
         'not_sampled_endpoint_certification':True}
