"""Signed Taylor/min-max enclosure for 3D affine breathing plus E strain."""
import itertools,math
import numpy as np
from . import fci_singlet_plane as core
from . import fci_e_disk_guard as prior

# Independent numerical specification for this model. A 50 microhartree
# continuous enclosure exceeds the absolute electronic arithmetic margin
# by orders of magnitude and supports the target microhartree-scale
# reduced-model comparisons. Not an adiabatic/nonadiabatic separator.
FLOOR=5.e-5
SIGNS=np.array(list(itertools.product([-1.,1.],repeat=3)))

class Cylinder(prior.DiskGuard):
    def coeffs(self,Y):
        x,y,z=np.moveaxis(Y,-1,0)
        O=np.zeros_like(x)
        C=np.stack([np.stack([x,-y,O],axis=-1),np.stack([y,x,O],axis=-1),np.stack([x,y,O],axis=-1)])/self.s
        return Y,C,(x*x+y*y)/self.s**2
    def distance_terms(self,arr,q,unused,w):
        Y,C,k=arr
        t=Y+np.einsum('i,i...k->...k',q,C)
        d=np.sum(t*t,axis=-1)
        g=2*np.sum(t*C,axis=-1)
        linear=np.einsum('i,i...->...',w,abs(g))
        bound=(w[2]+math.hypot(w[0],w[1]))**2*k
        lo=np.maximum(0.,d-linear-2.e-12)
        hi=d+linear+bound+2.e-12
        # B1 y0 and B2 y0 form a perpendicular equal-length pair;
        # third column y0 lies in their span. Maximal singular value
        # squared is 2*|y0_parallel|²/s². Hence d''<=4*k.
        return d,lo,hi,g,2*np.sqrt(np.maximum(0.,2*k*hi)),4*k
    def integrals(self,q,unused,w):
        # Same product rules as the 2D enclosure, now with a length-3
        # signed gradient at each primitive. Taylor remainders remain
        # nonnegative entry-wise directional second derivative bounds.
        S=self.S;P=S.p
        d,lo,hi,dg,dv,dd=self.distance_terms(self.D,q,None,w)
        K,Kg,Ku,Kv,Kd2,su,hu,sg,hg,sd2,hd2=self.kinetic(S,d,lo,hi,dg,dv,dd)
        m=S.mu
        s0=(S.ws*Ku).sum(axis=1);s1=(S.ws*Kv).sum(axis=1)
        h0=(S.ws*m*np.maximum(abs(3-2*m*lo),abs(3-2*m*hi))*Ku).sum(axis=1)
        h1=(S.ws*m*m*np.maximum(abs(2*m*lo-5),abs(2*m*hi-5))*Ku*dv).sum(axis=1)
        for Z,j in zip(S.z,self.N):
            F,Fg,Fu,Fv,Fd2=self.boys_terms(j,P,q,None,w)
            hu-=Z*(S.wv*K*F).sum(axis=1)
            hg-=Z*(S.wv*(Kg*F+K*Fg)).sum(axis=-1)
            h0+=Z*(S.wv*Ku*Fu).sum(axis=1)
            h1+=Z*(S.wv*(Kv*Fu+Ku*Fv)).sum(axis=1)
            hd2+=Z*(S.wv*(Kd2*Fu+2*Kv*Fv+Ku*Fd2)).sum(axis=1)
        f,fg,fu,fv,f2=self.boys_terms(self.C,S.rho,q,None,w)
        ij=S.qid
        def ERI(x):
            z=x.reshape(6,9,6,9).sum(axis=(1,3))
            return z[ij[:,:,None,None],ij[None,None,:,:]].transpose(0,2,1,3).reshape(9,9)
        K=K.ravel();K0=Ku.ravel();K1=Kv.ravel();K2=Kd2.ravel();Kgrad=Kg.reshape(3,-1)
        o=np.outer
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
        def d2(a,b,c,d,e,f):return o2(c,d)+2*o2(b,e)+o2(a,f)
        G2=T@d2(s0,s1,s2,s0,s1,s2)@T.T
        A2=T@(d2(h0,h1,h2,s0,s1,s2)+d2(s0,s1,s2,h0,h1,h2)+R2)@T.T
        return A,G,np.asarray(Ag),np.asarray(Gg),A2,G2
    def cell(self,q,w):
        A,G,Ag,Gg,A2,G2=self.integrals(q,None,w)
        try:e,V=self.eigh(A,G,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):core.stop('The breathing-box electronic Gram matrix cannot be resolved')
        gap=e[5]-e[4]
        self.midgap=min(self.midgap,float(gap))
        if gap<=FLOOR:return -math.inf
        B=abs(V);xs=.5*(w@w)
        Gc=V.T@G@V
        Ba=V.T@A@V
        G1=V.T@Gg@V;A1=V.T@Ag@V
        rG=(B.T@G2@B)*xs+2.e-10
        rA=(B.T@A2@B)*xs+2.e-10
        dG=np.einsum('i,ijk->jk',w,abs(G1))+rG
        metric=np.linalg.norm(Gc-np.eye(6),np.inf)+np.linalg.norm(dG,np.inf)
        if metric>=.5:return -math.inf
        # Choose a common AFFINE threshold centered on both electronic
        # roots' signed slopes. The physical gap is invariant to this
        # scalar shift, avoiding refinement just for common drift.
        slope=.5*((A1[:,5,5]-e[5]*G1[:,5,5])+(A1[:,4,4]-e[4]*G1[:,4,4]))
        height=w@abs(slope)
        base=e[4]+.58*(gap-FLOOR)
        upper=base+FLOOR
        def threshold(c):
            mid=Ba-c*Gc
            lin=A1-c*G1-slope[:,None,None]*Gc
            rem=rA+abs(c)*rG+height*dG
            return mid,lin,rem
        A0,L,E=threshold(upper)
        right=A0[5,5]-w@abs(L[:,5,5])-E[5,5]
        if right<=0:return -math.inf
        A0,L,E=threshold(base)
        left=-np.linalg.eigvalsh(A0[None,:5,:5]+np.einsum('ai,ibc->abc',SIGNS*w,L[:,:5,:5]))[:,-1].max()-np.linalg.norm(E[:5,:5],np.inf)
        if left<=0:return -math.inf
        return float(FLOOR+(left+right)/(1+metric))
    def verify(self,R,breathing,max_boxes=190000):
        half=np.array([R/2,R/2,(breathing[1]-breathing[0])/2])
        start=np.array([R/2,R/2,sum(breathing)/2])
        queue=[(start,half,0)]
        while queue:
            q,w,depth=queue.pop()
            l=q-w;h=q+w
            if max(0.,l[0])**2+max(0.,l[1])**2>R*R+2.e-12 or l[1]>math.sqrt(3)*h[0]+2.e-12:
                continue
            self.count+=1
            if self.count>max_boxes:core.stop('Continuous breathing-coupled electronic guard exhausted its predefined box budget')
            b=self.cell(q,w)
            if b>FLOOR:
                self.tightest=min(self.tightest,b);self.leaves+=1
            elif depth>=39:
                core.stop('Continuous breathing-coupled electronic gap failed in a bounded three-dimensional interval')
            else:
                # Split the longest physical side only. This controls shell
                # volume near the weak-gap corner without shrinking all axes.
                j=int(np.argmax(w))
                x=w.copy();x[j]*=.5
                d=np.zeros(3);d[j]=x[j]
                queue.extend([(q-d,x,depth+1),(q+d,x,depth+1)])
        if self.leaves==0:core.stop('Electronic sector has no accepted boxes')
        return {'entire_cylinder_C3v_sector_enclosure':True,'outer_E_radius_bohr':R,'breathing_interval_bohr':list(breathing),
            'electronic_gap_lower_bound_hartree':self.tightest,'electronic_certification_floor_hartree':FLOOR,
            'accepted_boxes':self.leaves,'visited_boxes':self.count,'minimum_box_center_gap_hartree':self.midgap,
            'method':'Exact D3 extension of a closed 60-degree sector; signed full 3D AO Taylor bounds, common affine scalar shift, generalized min-max and 8 affine corners per box.',
            'precision':'Conservative real-arithmetic formulas with binary64 residual margins; no outward rounding, not endpoint sampling. This bound is not a nonadiabatic validity criterion.'}
