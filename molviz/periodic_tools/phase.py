"""Exact input, cyclic Fourier pair conventions; NumPy-only analysis, no stock backend."""
import hashlib,json,math
from pathlib import Path
import numpy as np
BOHR=.52917721092
AMU=1822.888486209
AU_TO_CM=219474.63136320
TASK="molviz.periodic-third-q-phase-pairs/1"
CORE={"H":1,"He":2,"C":4,"N":5,"O":6,"F":7,"Ne":8,"Si":4,"Ar":8}
H=.008
SE=.010
KEYS={"task_code","method","basis","pseudopotentials","charge","dimension","multiplicity","atoms","mass_amu",
      "mesh","cell_vectors_angstrom","schema","repeat_axis","phase_numerator","repeat_count"}
KEYS.remove("task_code")
class Refusal(RuntimeError):
    def __init__(self,why,code="E_NOCONV"):
        self.code=code; super().__init__(why)
def ck(c,w,k="E_NOCONV"):
    if not c:raise Refusal(w,k)
def arr(a):return np.asarray(a,dtype=float)
def mx(a):return float(np.max(np.abs(a)))
def dig(b):return hashlib.sha256(b).hexdigest()
def norm(t):return json.dumps(t,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);f=p.with_suffix(".tmp")
    f.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n");f.replace(p)
def nums(x,n):return type(x) in (list,tuple) and len(x)==n and all(type(v) in (int,float) and math.isfinite(v) for v in x)
def model(t):
    ck(type(t) is dict and set(t)==KEYS and t["schema"]==TASK,"require exact third-q task object","E_USAGE")
    ax=t["repeat_axis"];sg=t["phase_numerator"]
    ck(type(ax) is int and 0<=ax<=2 and type(sg) is int and abs(sg)==1 and type(t["repeat_count"]) is int and t["repeat_count"]==3,
       "only signed ±b_j/3 and one threefold row; Γ, half-q and generic q have different workflows","E_USAGE")
    ck(t["method"]=="PBE" and type(t["dimension"]) is int and t["dimension"]==3 and type(t["charge"]) is int and t["charge"]==0
       and type(t["multiplicity"]) is int and t["multiplicity"]==1,"only neutral 3D closed-shell PBE in this workflow","E_USAGE")
    g=t["mesh"];l=t["cell_vectors_angstrom"]
    ck(type(l) is list and len(l)==3 and all(nums(r,3) for r in l) and isinstance(g,list) and len(g)==3
       and all(type(v) is int and v%2==1 and 15<=v<=25 for v in g) and math.prod(g)<=15625,
       "require explicit small odd primitive FFT mesh and finite row lattice","E_USAGE")
    a=arr(l);ev=np.linalg.svd(a,compute_uv=False)
    ck(np.linalg.det(a)>10 and ev[-1]>=1.6 and ev[0]/ev[-1]<=5 and 2.1<=np.linalg.norm(a,axis=1).min()
       and np.linalg.norm(a,axis=1).max()<=8. and max(np.linalg.norm(a,axis=1)/g)<.32,"unsupported small right-handed cell/FFT spacing","E_USAGE")
    a/=BOHR
    s=t["atoms"];m=t["mass_amu"]
    ck(type(s) is list and len(s)==2 and all(type(x) is dict and set(x)=={"symbol","fractional"} and
           isinstance(x["symbol"],str) and x["symbol"] in CORE and nums(x["fractional"],3) and
           all(0<=v<1 for v in x["fractional"]) for x in s),"require two explicit supported neutral valence atoms","E_INPUT")
    species=[x["symbol"] for x in s];nc=sum(CORE[k] for k in species)
    ck(nc%2==0 and t["basis"]=={k:"gth-szv" for k in species} and t["pseudopotentials"]=={k:f"gth-pbe-q{CORE[k]}" for k in species},
       "explicit GTH-SZV/GTH-PBE matching even valence count required","E_USAGE")
    ck(nums(m,2) and all(.5<=v<=300. for v in m),"provide finite masses in [0.5,300] amu","E_INPUT")
    f=arr([r["fractional"] for r in s]);x=f@a
    mind=min(np.linalg.norm((f[1]-f[0]+z)@a) for z in ((i,j,k) for i in range(-2,3) for j in range(-2,3) for k in range(-2,3)))
    ck(mind>.72/BOHR,"too near a periodic image contact","E_USAGE")
    return a,x,ax,sg,species,nc
def superpos(x,a,j,n=3):
    return np.vstack([x+d*a[j] for d in range(n)])
def pairbases(sg):
    n=np.arange(3);t=sg*2*np.pi*n/3.
    eye=np.eye(6)
    C=np.vstack([math.sqrt(2/3)*r*eye for r in np.cos(t)])
    S=np.vstack([math.sqrt(2/3)*r*eye for r in np.sin(t)])
    N=np.vstack([eye/math.sqrt(3)]*3)
    row=np.r_[np.arange(12,18),np.arange(12)]
    ck(mx(np.column_stack((C,S,N)).T@np.column_stack((C,S,N))-np.eye(18))<2e-15,"invalid exact cyclic basis")
    return C,S,N,row
def phase_algebra(A,B,m,C,S):
    # A = C^T H C; B = S^T H C. T H = H T with T rotating C,S by θ.
    As=(A+A.T)/2; Bs=(B-B.T)/2
    W=1/np.sqrt(np.repeat(arr(m),3)*AMU)
    K=(As-1j*Bs);D=W[:,None]*K*W[None,:]
    l,u=np.linalg.eigh(D)
    for i in range(6):
        j=int(np.argmax(np.abs(u[:,i])));p=u[j,i]
        u[:,i]*=np.conj(p)/abs(p)
    N=u*W[:,None]
    first=C@N.real-S@N.imag;second=C@N.imag+S@N.real
    den=np.linalg.norm(first,axis=0);den2=np.linalg.norm(second,axis=0)
    ck(min(den)>0 and close(den,den2,1e-11),"invalid real phase-partner normalization")
    r=np.diag(np.tile(np.repeat(arr(m),3)*AMU,3))
    ck(mx(first.T@r@first-np.eye(6))<1e-10 and mx(second.T@r@second-np.eye(6))<1e-10 and
       mx(first.T@r@second)<1e-10,"complex eigenvectors failed real displacements mass-orthogonality")
    phase=np.block([[As,-Bs],[Bs,As]]);w2=np.tile(W,2)
    real_d=w2[:,None]*phase*w2[None,:]
    pair_res=mx(np.repeat(l,2)-np.linalg.eigvalsh(real_d))
    block_res=mx(D@u-u*l)
    ck(pair_res<3e-13 and block_res<3e-13,"conjugate pair eigenvalue/complex solver residual")
    return dict(l=l,U=u,first=first,second=second,c0=first/den,c1=second/den2,A=As,B=Bs,K=K,D=D,
        real_pair_eigenvalue_residual=pair_res,complex_eigen_residual=block_res,
        dropped_phase_eigenvalue_delta=mx(np.linalg.eigvalsh(W[:,None]*As*W[None,:])-l))
def close(a,b,tol):
    a=arr(a);b=arr(b)
    return a.shape==b.shape and np.isfinite(a).all() and mx(a-b)<=tol
def gradient(r):return arr(r["gradient_Ha_per_bohr"]).ravel()
def ener(r):return float(r["total_cell_energy_Ha"])
