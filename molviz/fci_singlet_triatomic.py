"""Three-side, angle-free excited singlet FCI/STO-3G optimization.

2e, noncollinear H/He triangles. Product scope is finite-basis clamped-nuclei.
All independent internal coordinates are relaxed, modulo free translation and
rotation. Whole accepted Cartesian segments are checked in the moving AO basis.
"""
from pathlib import Path
import json, math
import numpy as np
from . import fci_singlet_plane as base

SCHEMA='molviz.excited-fci-triatomic-opt/1'
Error=base.Error
bad=base.bad
stop=base.stop
SIDES=np.array([[0,1],[0,2],[1,2]])
HSTEP=(.0006,.0003)
class Optimize:
    def __init__(self,task,*,allow_ground=False):
        try:from scipy.linalg import eigh
        except ImportError:raise Error('E_ENGINE_MISSING','The excited singlet FCI geometry solver requires SciPy') from None
        self.eigh=eigh
        if type(task) is not dict or set(task)!={'schema','symbols','coordinates_bohr','charge','singlet_ordinal','distance_bounds_bohr'} or task['schema']!=SCHEMA:
            bad('Invalid triatomic schema; geometry and bounds must be in bohr')
        sym=task['symbols']
        if type(sym) is not list or len(sym)!=3 or any(type(s) is not str or s not in ('H','He') for s in sym):
            bad('Requires exactly three H/He nuclei')
        Z=[1+(s=='He') for s in sym]
        if type(task['charge']) is not int or task['charge']!=sum(Z)-2:bad('Requires exactly two electrons')
        first=1 if allow_ground else 2
        if type(task['singlet_ordinal']) is not int or task['singlet_ordinal'] not in range(first,7):
            bad('Singlet ordinal must be 1..6' if allow_ground else 'Excited singlet ordinal must be 2..6')
        self.info=task;self.eng=base.Surface(Z);self.i=task['singlet_ordinal']-1
        xyz=base.matrix(task['coordinates_bohr'],(3,3))
        if np.max(abs(xyz))>1000:bad('Coordinates exceed the supported numerical domain')
        self.origin=xyz[0].copy()
        self.x=np.linalg.norm(xyz[SIDES[:,0]]-xyz[SIDES[:,1]],axis=1)
        self.lim=base.matrix(task['distance_bounds_bohr'],(3,2))
        if np.min(self.lim[:,0])<.7 or np.max(self.lim[:,1])>12 or min(self.lim[:,1]-self.lim[:,0])<.015:bad('Each ordered distance 01, 02, 12 requires bounds in [0.7,12] bohr')
        if not self.allowed(self.x,pad=.002):bad('Seed not strictly inside the allowed noncollinear chart and requested distance box')
        e1=(xyz[1]-xyz[0])/self.x[0]; p=xyz[2]-xyz[0]; p=p-(e1@p)*e1
        self.frame=np.array([e1,p/np.linalg.norm(p),np.cross(e1,p)/np.linalg.norm(p)])
        self.values={};self.interval_cache={};self.boxes=0;self.leaves=0;self.lowest=math.inf;self.moves=[]
    def allowed(self,x,pad=0.):
        if min(x-self.lim[:,0])<=pad or min(self.lim[:,1]-x)<=pad:return False
        if min(x.sum()-2*x)<.005:return False
        a,b,c=x
        return abs((a*a+b*b-c*c)/(2*a*b))<.996
    @staticmethod
    def cart(x):
        a,b,c=x;co=(a*a+b*b-c*c)/(2*a*b)
        return np.array([[0.,0.,0.],[a,0.,0.],[b*co,b*math.sqrt(max(0,1-co*co)),0.]])
    def angle(self,x):
        a,b,c=x;return math.degrees(math.acos(np.clip((a*a+b*b-c*c)/(2*a*b),-1,1)))
    def eigen(self,A,B):
        try:
            if np.linalg.eigvalsh(B)[0]<1e-8:stop('AO product Gram matrix is too ill-conditioned')
            return self.eigh(A,B,check_finite=True)
        except (ValueError,np.linalg.LinAlgError) as e:stop('Generalized eigensolver: '+str(e))
    def value(self,x):
        k=tuple(x)
        if k not in self.values:
            r=self.cart(x);A,B=self.eng.ints(r,None);e,_=self.eigen(A,B)
            self.values[k]=float(e[self.i]+self.eng.enuc(r))
        return self.values[k]
    def interval(self,x,y):
        u=self.cart(x);v=self.cart(y);r=u[SIDES[:,0]]-u[SIDES[:,1]];d=(v-u)[SIDES[:,0]]-(v-u)[SIDES[:,1]]
        # Each Cartesian chord remains in the same noncollinear wedge. Its
        # norm upper bounds follow from convexity; check lower bounds explicitly.
        tau=np.clip(-np.sum(r*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1.e-30),0.,1.)
        if np.any(np.linalg.norm(r+tau[:,None]*d,axis=1)<= self.lim[:,0]):stop('A whole-step internuclear distance leaves its declared lower bound')
        return self.gap(u,v,0)
    def gap(self,x,y,depth):
        key=(x.tobytes(),y.tobytes())
        if key in self.interval_cache:return self.interval_cache[key]
        self.boxes+=1
        if self.boxes>14000:stop('Whole-path electronic isolation budget exhausted')
        A,B,dA,dB=self.eng.ints((x+y)*.5,(y-x)*.5);e,V=self.eigen(A,B);Z=abs(V);i=self.i
        g0=min(e[i]-e[i-1] if i>0 else np.inf, e[i+1]-e[i] if i<5 else np.inf)
        if g0<=.001:stop('Selected singlet is separated by at most 0.001 Ha somewhere on the proposed path')
        rA=np.linalg.norm(Z.T@dA@Z,np.inf)+np.linalg.norm(V.T@A@V-np.diag(e),np.inf)+1.e-10
        rB=np.linalg.norm(Z.T@dB@Z,np.inf)+np.linalg.norm(V.T@B@V-np.eye(6),np.inf)+1.e-10
        if rB<1:
            w=(rA+abs(e)*rB)/(1-rB)
            g=min(e[i]-w[i]-e[i-1]-w[i-1] if i>0 else np.inf,e[i+1]-w[i+1]-e[i]-w[i] if i<5 else np.inf)
            if g>.001:
                self.leaves+=1;self.lowest=min(self.lowest,float(g));self.interval_cache[key]=float(g)
                return float(g)
        if depth==13:stop('Could not enclose the selected singlet over an entire proposed segment')
        mid=(x+y)*.5;g=min(self.gap(x,mid,depth+1),self.gap(mid,y,depth+1));self.interval_cache[key]=g
        return g
    def derivatives(self,x,h):
        z=self.value(x);B=np.eye(3)*h;g=np.empty(3);K=np.empty((3,3))
        def value(d):
            y=x+d
            if not self.allowed(y):stop('Derivative stencil reaches the search or chart boundary')
            self.interval(x,y)
            return self.value(y)
        for i,d in enumerate(B):
            p,m=value(d),value(-d);g[i]=(p-m)/(2*h);K[i,i]=(p+m-2*z)/h**2
            for j in range(i):
                f=B[j];K[i,j]=K[j,i]=(value(d+f)-value(d-f)-value(-d+f)+value(-d-f))/(4*h*h)
        return g,K
    def search(self):
        x=self.x.copy();self.interval(x,x)
        for it in range(37):
            f=self.value(x);g,K=self.derivatives(x,HSTEP[0]);u=np.linalg.eigvalsh(K)
            self.moves.append(dict(side_lengths_bohr=x.tolist(),angle_deg=self.angle(x),energy_hartree=f,gradient_hartree_per_bohr=g.tolist()))
            if max(abs(g))<4e-7:
                v,L=self.derivatives(x,HSTEP[1]);b=np.linalg.eigvalsh(L)
                if min(u)<.0005 or min(b)<.0005:stop('Stationary point does not have a positive definite three-side internal Hessian')
                if max(abs(v))>6e-7 or max(abs(g-v))>4e-7 or np.linalg.norm(K-L,np.inf)>1e-4:stop('Numerical three-side derivatives did not pass the step-size stability check')
                return dict(ok=True,schema=SCHEMA,method='nonrelativistic all-electron two-electron singlet FCI/STO-3G',symbols=self.info['symbols'],charge=self.info['charge'],singlet_ordinal=self.i+1,
                    internal_chart=['distance_01','distance_02','distance_12'],initial_lengths_bohr=self.x.tolist(),initial_angle_deg=self.angle(self.x),final_lengths_bohr=x.tolist(),final_angle_deg=self.angle(x),
                    final_coordinates_bohr=(self.cart(x)@self.frame+self.origin).tolist(),final_energy_hartree=f,final_gradient_hartree_per_bohr=v.tolist(),internal_hessian_hartree_per_bohr2=L.tolist(),
                    internal_hessian_eigenvalues_hartree_per_bohr2=b.tolist(),differencing_steps_bohr=list(HSTEP),whole_path=dict(certified_singlet_gap_lower_hartree=self.lowest,
                    accepted_subsegments=self.leaves,evaluated_boxes=self.boxes,finite_difference_stencils_included=True,cartesian_chords_in_moving_ao_metric=True,
                    precision='analytic real-arithmetic enclosures, evaluated with residual and binary64 margins; not formal outward-rounded interval arithmetic'),
                    numerical_local_minimum_only=True,trajectory=self.moves)
            K=K+np.eye(3)*max(0.,.002-u[0]);direction=np.linalg.solve(K,-g)
            direction*=min(1.,.12/max(np.linalg.norm(direction),1.e-200))
            for j in range(16):
                y=x+2.**(-j)*direction
                if not self.allowed(y,pad=.0012):continue
                if self.value(y)<=f+1.e-4*g@(y-x):
                    # Abort rather than skipping across a suspected root switch.
                    self.interval(x,y);x=y;break
            else:stop('No interior descent step; no qualified three-coordinate local minimum found')
        stop('Three-coordinate minimizer did not converge inside its bounded search')
def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>65536:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError) as e:bad('Cannot load input: '+str(e))
    return Optimize(task).search()
