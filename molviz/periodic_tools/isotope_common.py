"""No PySCF here: exact prior anchor, geometry, force assembly and harmonic mode algebra."""
import hashlib,io,json,math,os,zipfile
from pathlib import Path, PurePosixPath
import numpy as np
ROOT=Path(__file__).resolve().parent/"fourk_reference"
PRIOR_HASH="e9e237ca76205870709bb15d3f926640ad79f9f123b49673fc0424d5711064c9"
PRIOR=ROOT/"inputs/prior-sampling-audit.zip"
RAW=ROOT/"raw"
MASS_U=1822.888486209
CONV=219474.63136320
H=.008
SE=.010
class Refusal(RuntimeError):
    pass
def ck(x,n):
    if not x:raise Refusal(n)
def digest(b):return hashlib.sha256(b).hexdigest()
def mx(x):return float(np.max(np.abs(x)))
def arr(x):return np.asarray(x,dtype=float)
def js(b):return json.loads(b)
def raw(n):return js((RAW/(n+".json")).read_bytes())
def write(n,j):
    raise RuntimeError("bundled four-k reference is read-only")
    RAW.mkdir(parents=True,exist_ok=True)
    p=RAW/(n+".json");t=p.with_suffix(".tmp")
    t.write_text(json.dumps(j,indent=2,sort_keys=True,allow_nan=False)+"\n");t.replace(p)
def outer(p):
    zf=p.read_bytes()
    ck(digest(zf)==PRIOR_HASH,"previous exact science archive SHA mismatch")
    with zipfile.ZipFile(io.BytesIO(zf)) as z:
        ns=z.namelist()
        ck(z.testzip() is None and len(set(ns))==len(ns) and all(not PurePosixPath(n).is_absolute()
            and ".." not in PurePosixPath(n).parts for n in ns),"invalid previous receipt ZIP or unsafe names")
        x={n:z.read(n) for n in ns}
    ck(set(x)=={line.split("  ",1)[1] for line in x["SHA256SUMS"].decode().splitlines()}|{"SHA256SUMS"} and
       all(digest(x[n])==h for h,n in (w.split("  ",1) for w in x["SHA256SUMS"].decode().splitlines())),
       "previous receipt manifest inconsistent")
    return x
PR=outer(PRIOR)
def prev(n):return js(PR["raw/"+n+".json"])
T=js(PR["inputs/original-case.json"])
O=js(PR["inputs/original-primary-cli.json"])
A=arr(T["cell_vectors_angstrom"])/.52917721092
R=arr(prev("primitive_state")["x_bohr"])
V=np.vstack((np.eye(6),-np.eye(6)))/math.sqrt(2)
U=np.vstack((np.eye(6),np.eye(6)))/math.sqrt(2)
P=np.r_[np.arange(6,12),np.arange(6)]
M=arr(T["mass_amu"])
S=np.column_stack([r["normalized_mass_weighted_primitive_mode"] for r in O["signed_modes"] if r["is_imaginary"]])
B=[S[:,0],S[:,1]]
for x in np.eye(6):
    q=x.copy()
    for b in B:q-=float(b@q)*b
    n=np.linalg.norm(q)
    if n>1.e-8:B.append(q/n)
    if len(B)==6:break
Q=np.column_stack(B)
ck(Q.shape==(6,6) and mx(Q.T@Q-np.eye(6))<1e-10 and mx(Q[:,:2]-S)<1e-14,"fixed odd basis completion failed")
E=V@Q
def repeat(x,n,interval=1):return np.vstack([x+j*interval*A[0] for j in range(n)])
def gradient(r):return arr(r["gradient_Ha_per_bohr"]).ravel()
def en(r):return float(r["total_cell_energy_Ha"])
def pair(i):
    return tuple(prev(f"native_relaxed_h{i}{sign}") if i<2 else raw(f"complement_h{i}{sign}") for sign in ("p","m"))
def operator():
    F=np.column_stack([(gradient(p)-gradient(m))/(2*H) for p,m in (pair(i) for i in range(6))])
    HQ=E.T@F
    K=V.T@F@Q.T
    return F,HQ,K,(K+K.T)/2
def modes(Hs,m):
    w=1/np.sqrt(np.repeat(arr(m),3)*MASS_U)
    D=w[:,None]*Hs*w[None,:]
    l,u=np.linalg.eigh(D)
    for j in range(6):
        i=int(np.argmax(np.abs(u[:,j])))
        if u[i,j]<0:u[:,j]*=-1
    dx=w[:,None]*u
    normalized=dx/np.linalg.norm(dx,axis=0)
    ck(mx(D@u-u*l)<2e-12 and mx(u.T@u-np.eye(6))<1e-10,"harmonic re-diagonalization failed")
    return l,u,dx,normalized
def selected(l):return list(dict.fromkeys((int(np.argmin(np.abs(l))),int(np.argmax(np.abs(l))))))
def scalar_directions(n):
    p={f"u{j}":n[:,j] for j in range(6)}
    for i,j in ((0,3),(1,4),(2,5)):
        x=n[:,i]+n[:,j];p[f"v{i}{j}"]=x/np.linalg.norm(x)
    return p
