"""Isolated Linux analytic Cartesian gradient of a state-specific singlet CASSCF energy."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT="molviz.casscf-analytic-gradient/1"
RESULT="molviz.casscf-analytic-gradient-result/1"
INPUT4="molviz.casscf4-analytic-gradient/1"
RESULT4="molviz.casscf4-analytic-gradient-result/1"
METHOD="CASSCF"
PYSCF_VERSION="2.15.1"
BOHR=0.529177210903
HESS_STEPS=(.001,.0005)
BASES=("STO-3G","6-31G")
Z={"H":1,"He":2,"C":6,"N":7,"O":8}
ORBITAL_LIMIT=32
AO_LIMIT=16
MAX_BYTES=384*1024
ROOT_GAP=1e-4
MIN_OVERLAP=.85
MIN_RELAXED_ORBITAL_CURVATURE=2e-5

if __package__:
    from . import casscf_sp
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import casscf_sp


class Error(ValueError):
    def __init__(self,code,message):
        super().__init__(message); self.code=code


def _need(ok,message,code="E_COMPUTE"):
    if not ok:
        raise Error(code,message)


def _num(x):
    return type(x) in (int,float) and abs(x)<1e8


def _canonical(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"),ensure_ascii=True).encode("ascii")


def _digest(x):
    return hashlib.sha256(_canonical(x)).hexdigest()


def _pairs(rows):
    out={}
    for k,v in rows:
        if k in out: raise ValueError("duplicate JSON key "+k)
        out[k]=v
    return out


def _read(p):
    with open(p,"rb") as f:
        raw=f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES: raise ValueError("CASSCF gradient JSON exceeds byte limit")
    return json.loads(raw,object_pairs_hook=_pairs)


def _dims(t):
    n=sum(Z[a["symbol"]] for a in t["atoms"])
    k=len(t["active_rhf_orbitals"])
    small=1 if t["basis"]=="STO-3G" else 2
    large=5 if t["basis"]=="STO-3G" else 9
    nao=sum(small if a["symbol"] in {"H","He"} else large for a in t["atoms"])
    o=n//2
    active=t["active_electrons"]//2
    c=o-active
    v=nao-c-k
    p=[(i,j) for i in range(nao) for j in range(i+1,nao)
       if (0 if i<c else 1 if i<c+k else 2)!=(0 if j<c else 1 if j<c+k else 2)]
    _need(n%2==0 and 0<o<nao<=AO_LIMIT and 0<=v and len(p)<=ORBITAL_LIMIT and
          t["active_rhf_orbitals"][-1]<=nao and sum(i<=o for i in t["active_rhf_orbitals"])==active,
          ("need two occupied and 1–2 virtual RHF orbitals, ≤16 spherical AO and ≤32 independent interspace rotations" if active==2 else
           "need one occupied and 1–2 virtual RHF orbitals, ≤16 spherical AO and ≤32 independent interspace rotations"),
          "E_USAGE")
    return n,nao,c,k,p


def normalize(t,*,four=False):
    keys={"schema","method","basis","atoms","charge","multiplicity","active_electrons","active_rhf_orbitals"}
    _need(type(t) is dict and set(t)==keys and t.get("schema")== (INPUT4 if four else INPUT) and t.get("method")==METHOD,
          "CASSCF gradient requires its explicit state-specific fixed-geometry schema","E_USAGE")
    _need(t["basis"] in BASES and type(t["charge"]) is int and t["charge"]==0 and
          type(t["multiplicity"]) is int and t["multiplicity"]==1 and
          type(t["active_electrons"]) is int and t["active_electrons"]==(4 if four else 2),
          "need neutral conventional all-electron singlet "+("CAS(4,3) or CAS(4,4)" if four else "CAS(2,2) or CAS(2,3)")+
          ", STO-3G or spherical 6-31G","E_USAGE")
    ids=t["active_rhf_orbitals"]
    _need(type(ids) is list and len(ids) in ((3,4) if four else (2,3)) and all(type(i) is int and 1<=i<=AO_LIMIT for i in ids) and
          ids==sorted(set(ids)),"expected sorted distinct 1-based RHF orbital indices","E_USAGE")
    _need(type(t["atoms"]) is list and 2<=len(t["atoms"])<=(6 if four else 4),"expected 2–6 atoms" if four else "expected 2–4 atoms","E_USAGE")
    atoms=[]
    for a in t["atoms"]:
        _need(type(a) is dict and set(a)=={"symbol","xyz_angstrom"} and type(a["symbol"]) is str and a["symbol"] in Z and
              type(a["xyz_angstrom"]) is list and len(a["xyz_angstrom"])==3 and
              all(_num(x) and abs(x)<25 for x in a["xyz_angstrom"]),
              "expected H/He/C/N/O with explicit Cartesian Å coordinates","E_USAGE")
        xyz=[float(x) for x in a["xyz_angstrom"]]
        _need(all(.55<math.dist(xyz,b["xyz_angstrom"])<6.0 for b in atoms),
              "all QM nuclear separations must be in (0.55,6) Å","E_USAGE")
        atoms.append(dict(symbol=a["symbol"],xyz_angstrom=xyz))
    saved=dict(t,atoms=atoms)
    _dims(saved)
    return saved


def _center(t):
    return [[r/BOHR for r in a["xyz_angstrom"]] for a in t["atoms"]]


def _opts(t):
    return {"casscf_active_electrons":t["active_electrons"],"casscf_active_orbitals":t["active_rhf_orbitals"],"df":False}


def _old_receipt(n,energy,basis):
    return dict(energy=energy,nao=n,job_type="sp",device="cpu",method="CASSCF",scf_method="RHF",scf_converged=True,
                ecp={},ecp_core={},charge=0,mult=1,scf_integral_model={"kind":"conventional"},basis_name=basis)


def _array(x,shape):
    import numpy as np
    def go(a,s):
        if not s:
            _need(_num(a),"non-numeric scalar in CASSCF derivative receipt")
            return a
        _need(type(a) is list and len(a)==s[0],"wrong array shape in CASSCF derivative receipt")
        return [go(b,s[1:]) for b in a]
    return np.asarray(go(x,shape),dtype=float).reshape(shape)


def _singlet_basis(k):
    import numpy as np
    n=k*(k+1)//2
    T=np.zeros((k*k,n))
    for s,(i,j) in enumerate((i,j) for i in range(k) for j in range(i,k)):
        T[i*k+j,s]=1. if i==j else 2**-.5
        if i!=j: T[j*k+i,s]=2**-.5
    return T


def _four_spin_sector(k):
    """Unpenalized singlet nullspace of S² in the full (2 alpha,2 beta) determinant space."""
    import numpy as np
    from pyscf.fci.spin_op import contract_ss
    q=math.comb(k,2)
    spin=np.column_stack([contract_ss(v.reshape(q,q),k,(2,2)).ravel() for v in np.eye(q*q)])
    _need(np.isfinite(spin).all() and np.max(abs(spin-spin.T))<1e-10,"invalid true four-electron S² operator")
    vals,vecs=np.linalg.eigh(spin)
    dim={3:6,4:20}[k]
    T=vecs[:,abs(vals)<1e-9]
    _need(T.shape==(q*q,dim) and np.max(abs(spin@T))<1e-9,
          "unexpected exact four-electron singlet subspace dimension")
    return spin,T


def _surface(h,g,en,c,k,spin=None):
    """Independently assemble the relaxed-in-CI singlet scalar from MO integrals."""
    import numpy as np
    a=slice(c,c+k)
    w=h[a,a].copy()
    core=en
    for i in range(c):
        w += 2*g[a,a,i,i]-g[a,i,i,a]
        core+=2*h[i,i]
        for j in range(c): core+=2*g[i,i,j,j]-g[i,j,j,i]
    if spin is not None:
        from pyscf.fci.direct_spin1 import pspace
        S,T=spin
        ix,H=pspace(np.ascontiguousarray(w),np.ascontiguousarray(g[a,a,a,a]),k,(2,2),np=len(S))
        _need(np.array_equal(ix,np.arange(len(S))) and H.shape==S.shape and np.isfinite(H).all()
              and np.max(abs(H-H.T))<1e-10 and np.max(abs(H@S-S@H))<1e-9,
              "four-electron determinant Hamiltonian does not preserve spin")
        eig=np.linalg.eigvalsh(T.T@H@T)
        return float(core+eig[0]),float(eig[1]-eig[0])
    eye=np.eye(k)
    H=(np.einsum("pr,qs->pqrs",w,eye)+np.einsum("pr,qs->pqrs",eye,w)
       +g[a,a,a,a].transpose(0,2,1,3)).reshape(k*k,k*k)
    T=_singlet_basis(k)
    eig=np.linalg.eigvalsh(T.T@H@T)
    return float(core+eig[0]),float(eig[1]-eig[0])


def _min_overlap(A,S,B):
    import numpy as np
    return min(np.linalg.svd(A.T@S@B,compute_uv=False),default=1.)


def _curvature(mol,mo,c,k,p,spin=None):
    """Two independently sampled step lengths of the full CI-relaxed orbital Hessian."""
    import numpy as np
    from scipy.linalg import expm
    from pyscf import ao2mo
    n=len(mo); d=len(p)
    h=mo.T@(mol.intor_symmetric("int1e_kin")+mol.intor_symmetric("int1e_nuc"))@mo
    g=np.asarray(ao2mo.kernel(mol,mo,compact=False)).reshape((n,)*4)
    nuc=mol.energy_nuc()
    e0,gap=_surface(h,g,nuc,c,k,spin)
    gaps=[gap]
    i,j=zip(*p) if p else ([],[])
    def sc(x):
        A=np.zeros((n,n)); A[i,j]=x; A[j,i]=-x
        U=expm(A)[:,:c+k]
        gg=np.einsum("pqrs,pi,qj,rk,sl->ijkl",g,U,U,U,U,optimize=True)
        e,b=_surface(U.T@h@U,gg,nuc,c,k,spin); gaps.append(b)
        return e
    Hs=[]; gs=[]
    for s in HESS_STEPS:
        H=np.zeros((d,d)); grad=np.zeros(d); vec=s*np.eye(d)
        for a in range(d):
            Eplus,Eminus=sc(vec[a]),sc(-vec[a])
            H[a,a]=(Eplus-2*e0+Eminus)/(s*s)
            grad[a]=(Eplus-Eminus)/(2*s)
            for b in range(a):
                u,v=vec[a],vec[b]
                H[a,b]=H[b,a]=(sc(u+v)+sc(-u-v)-sc(u-v)-sc(-u+v))/(4*s*s)
        Hs.append(H.tolist()); gs.append(grad.tolist())
    data=dict(orbital_pair_indices_zero_based=[list(x) for x in p],step_radians=list(HESS_STEPS),
                dense_total_energy_hartree=e0,dense_center_singlet_gap_hartree=gap,
                dense_probe_min_singlet_gap_hartree=min(gaps),
                dense_scalar_energy_evaluations=len(gaps),
                relaxed_orbital_hessian_hartree_per_radian_squared=Hs,
                relaxed_orbital_gradient_hartree_per_radian=gs)
    if spin is not None:
        data.update(det_space_ms0=int(spin[1].shape[0]),det_space_exact_singlet=int(spin[1].shape[1]))
    return data


def _summary(t,raw):
    import numpy as np
    ne,n,c,k,p=_dims(t); d=len(p)
    z=raw.get("energy_hartree")
    _need(_num(z),"missing verified CASSCF gradient energy")
    try:
        casscf_sp.verify(raw["casscf_reference"],_opts(t),_old_receipt(n,z,t["basis"]))
    except (ValueError,TypeError,KeyError) as e:
        raise Error("E_COMPUTE","invalid underlying CASSCF receipt: "+str(e)) from e
    ref=raw["casscf_reference"]
    _need(ref["total_electrons"]==ne and ref["orbital_gradient_norm"]<=1e-7 and ref["first_ms0_gap_hartree"]>=ROOT_GAP and
          ref.get("ci_rediagonalized_at_final_orbitals") is True and
          _num(ref.get("ci_rediagonalization_energy_shift_hartree")) and
          0<=ref["ci_rediagonalization_energy_shift_hartree"]<=1e-9 and
          _num(ref.get("ci_rediagonalization_overlap")) and .9999<=ref["ci_rediagonalization_overlap"]<=1+1e-9,
          "unresolved CASSCF orbital gradient or same-geometry spin-state separation","E_NOCONV")
    r=_array(raw["xyz_bohr"],(len(t["atoms"]),3))
    _need(np.max(abs(r-np.asarray(_center(t))))<=1e-12,"CASSCF derivative geometry does not match task")
    S=_array(raw["ao_overlap"],(n,n))
    R=_array(raw["rhf_canonical_coefficients"],(n,n))
    C0=_array(raw["initial_partitioned_coefficients"],(n,n))
    C=_array(raw["optimized_coefficients"],(n,n))
    eps=_array(raw["rhf_orbital_energies_hartree"],(n,))
    ids=[a-1 for a in t["active_rhf_orbitals"]]
    others=[i for i in range(n) if i not in ids]
    ix=others[:c]+ids+others[c:]
    _need(np.max(abs(S-S.T))<=1e-10 and min(np.linalg.eigvalsh(S))>1e-8 and
          all(np.max(abs(Q.T@S@Q-np.eye(n)))<1e-8 for Q in (R,C0,C)) and
          np.max(abs(C0-R[:,ix]))<=1e-10 and np.min(np.diff(eps))>=-1e-10,
          "CASSCF AO metric or explicit canonical-RHF orbital permutation failed")
    active=float(_min_overlap(C0[:,c:c+k],S,C[:,c:c+k]))
    core=float(_min_overlap(C0[:,:c],S,C[:,:c]))
    _need(min(active,core)>=MIN_OVERLAP,"optimized active/core character changed beyond the allowed overlap","E_NOCONV")
    before=raw["fixed_rhf_orbital_casci_energy_hartree"]
    _need(_num(before) and z<=before+1e-9,"orbital-optimized CASSCF energy above its fixed-orbital CASCI reference","E_NOCONV")
    q=raw["curvature"]
    _need(q["orbital_pair_indices_zero_based"]==[list(x) for x in p] and q["step_radians"]==list(HESS_STEPS) and
          type(q["dense_scalar_energy_evaluations"]) is int and q["dense_scalar_energy_evaluations"]==1+4*d*d and
          all(_num(q[f]) for f in ("dense_total_energy_hartree","dense_center_singlet_gap_hartree","dense_probe_min_singlet_gap_hartree")) and
          abs(q["dense_total_energy_hartree"]-z)<=1e-9 and
          ROOT_GAP<=q["dense_probe_min_singlet_gap_hartree"]<=q["dense_center_singlet_gap_hartree"],
          "CASSCF dense singlet-energy or branch provenance failed","E_NOCONV")
    if t["active_electrons"]==4:
        n_ms0=math.comb(k,2)**2
        n_singlet={3:6,4:20}[k]
        _need(type(q.get("det_space_ms0")) is int and q["det_space_ms0"]==n_ms0 and
              type(q.get("det_space_exact_singlet")) is int and q["det_space_exact_singlet"]==n_singlet,
              "four-electron determinant-space dimensions are inconsistent")
    h0,h1=_array(q["relaxed_orbital_hessian_hartree_per_radian_squared"],(2,d,d))
    g0,g1=_array(q["relaxed_orbital_gradient_hartree_per_radian"],(2,d))
    if d:
        drift=float(np.linalg.norm(h1-h0,ord=2)); eig=[float(w[0]) for w in map(np.linalg.eigvalsh,(h0,h1))]
        _need(max(np.max(abs(h.T-h)) for h in (h0,h1))<=1e-10 and
              max(np.linalg.norm(g0),np.linalg.norm(g1))<=5e-6 and min(eig)>=max(MIN_RELAXED_ORBITAL_CURVATURE,2*drift),
              "CI-relaxed interspace orbital curvature is unstable or unresolved: minimum eigenvalues "+str(eig)+
              ", step drift "+str(drift),"E_NOCONV")
    else:
        eig=None; drift=None
    a=_array(raw["native_gradient_hartree_per_bohr"],(len(r),3))
    force=-a
    trans=a.sum(axis=0)
    torque=np.cross(r-r.mean(axis=0),a).sum(axis=0)
    _need(np.max(abs(trans))<=2e-7 and np.max(abs(torque))<=2e-7,
          "analytic CASSCF Cartesian gradient fails force/torque closure")
    return dict(energy_hartree=z,method=METHOD,gradient_hartree_per_bohr=a.tolist(),force_hartree_per_bohr=force.tolist(),
                convergence_model="local single-state CASSCF in the selected and optimized active space",
                active_electrons=t["active_electrons"],active_orbitals=k,all_orbitals_active=(d==0),orbital_rotations=d,
                active_overlap_min=active,inactive_overlap_min=core,relaxation_vs_fixed_casci_hartree=float(z-before),
                hessian_scope="two-step numerical electronic orbital Hessian, not a molecular Hessian",
                orbital_hessian_minima_hartree_per_radian_squared=eig,hessian_step_difference_spectral_norm=drift,
                total_gradient_hartree_per_bohr=trans.tolist(),torque_hartree=torque.tolist(),
                analytic_cartesian_gradient=True,geometry_optimization=False,pulay_included=True,
                spin_state="separated lowest M_s=0 singlet within the active Hamiltonian at its optimized orbitals")


def _equivalent(a,b):
    # Independent front and worker BLAS threads may round tiny reductions differently.
    if type(a) is dict:
        return type(b) is dict and set(a)==set(b) and all(_equivalent(v,b[k]) for k,v in a.items())
    if type(a) is list:
        return type(b) is list and len(a)==len(b) and all(_equivalent(x,y) for x,y in zip(a,b))
    if type(a) is float:
        return _num(b) and math.isclose(a,b,abs_tol=2e-11,rel_tol=0.)
    return type(a) is type(b) and a==b


def verify(t,data):
    _need(type(data) is dict and set(data)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"} and
          data["ok"] is True and data["schema"]==(RESULT4 if t["schema"]==INPUT4 else RESULT) and data["request"]==t and
          data["request_sha256"]==_digest(t) and data["pyscf_version"]==PYSCF_VERSION,
          "CASSCF gradient result does not bind the task or pinned backend")
    _need(_equivalent(_summary(t,data["native"]),data["summary"]),
          "CASSCF summary is inconsistent with native analytic gradient, state or force sign")
    return data


def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    _need(pyscf.__version__==PYSCF_VERSION,"CASSCF gradient requires PySCF "+PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p=_dims(t)
    mol=gto.M(atom=[(a["symbol"],r) for a,r in zip(t["atoms"],_center(t))],unit="Bohr",charge=0,spin=0,
              basis=t["basis"],symmetry=False,cart=False,verbose=0,max_memory=600,parse_arg=False)
    _need(mol.nelectron==ne and mol.nao_nr()==n and not mol.ecp and not mol.cart,"CASSCF actual AO/basis mismatch")
    ref,_,hf,mc,C0,C,ci=casscf_sp.solve(mol,_opts(t),gradient_state=True)
    active=t["active_electrons"]//2
    _need(mc.ncore==c and mc.ncas==k and tuple(mc.nelecas)==(active,active),"actual CASSCF partition mismatch")
    spin=_four_spin_sector(k) if active==2 else None
    fixed=_curvature(mol,np.asarray(C0),c,k,[],spin)["dense_total_energy_hartree"]
    curv=_curvature(mol,C,c,k,p,spin)
    g=mc.nuc_grad_method()
    _need(g.base is mc and g.__class__.__module__=="pyscf.grad.casscf","expected native state-specific analytic CASSCF gradient")
    grad=g.kernel(mo_coeff=C,ci=ci)
    _need(np.isrealobj(grad) and np.isfinite(grad).all(),"CASSCF gradient must be finite and real")
    raw=dict(energy_hartree=ref["energy_hartree"],casscf_reference=ref,xyz_bohr=mol.atom_coords().tolist(),
             ao_overlap=np.asarray(hf.get_ovlp()).tolist(),rhf_canonical_coefficients=np.asarray(hf.mo_coeff).tolist(),
             initial_partitioned_coefficients=np.asarray(C0).tolist(),optimized_coefficients=C.tolist(),
             rhf_orbital_energies_hartree=np.asarray(hf.mo_energy).tolist(),curvature=curv,
             fixed_rhf_orbital_casci_energy_hartree=fixed,native_gradient_hartree_per_bohr=grad.tolist())
    return dict(ok=True,schema=RESULT4 if active==2 else RESULT,request=t,request_sha256=_digest(t),pyscf_version=PYSCF_VERSION,
                native=raw,summary=_summary(t,raw))


def _work(inp,out,*,four=False):
    try:
        val=_compute(normalize(_read(inp),four=four))
    except Error as e:
        val=dict(ok=False,error=dict(code=e.code,message=str(e)[:650]))
    except ImportError:
        val=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="the selected worker lacks PySCF or SciPy"))
    except ArithmeticError as e:
        val=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:650]))
    except Exception as e:
        val=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:650]))
    Path(out).write_bytes(_canonical(val))
    return int(not val["ok"])


def run(task,*,pyscf_python=None,timeout=120):
    return _run(task,pyscf_python=pyscf_python,timeout=timeout,four=False)


def run4(task,*,pyscf_python=None,timeout=180):
    """Distinct opt-in four-electron restricted active spaces; no silent conversions."""
    return _run(task,pyscf_python=pyscf_python,timeout=timeout,four=True)


def _run(task,*,pyscf_python,timeout,four):
    _need(sys.platform.startswith(("linux", "win")) and _num(timeout) and 1<=timeout<=300,
          "CASSCF analytic gradient supports Linux/Windows CPU and 1–300 seconds","E_USAGE")
    try:
        t=normalize(_read(task) if isinstance(task,(str,os.PathLike)) else task,four=four)
    except Error:
        raise
    except (OSError,ValueError,TypeError,RecursionError) as e:
        raise Error("E_INPUT",str(e)) from e
    py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-casscf-gradient-") as d:
        i,o,f=(Path(d)/x for x in ("task.json","result.json","pyscf_config.py"))
        i.write_bytes(_canonical(t)); f.write_text("# Use stock pinned PySCF settings.\n",encoding="utf-8")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(f),PYSCF_TMPDIR=d,TMPDIR=d,
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            r=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker4" if four else "--worker",str(i),str(o)],
                             cwd=d,env=env,capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise Error("E_TIMEOUT","CASSCF analytic gradient worker timed out") from e
        except OSError as e:
            raise Error("E_ENGINE_MISSING","could not execute the chosen PySCF interpreter") from e
        try:
            out=_read(o)
            _need(type(out) is dict and type(out.get("ok")) is bool and out["ok"] is (r.returncode==0),
                  "invalid CASSCF gradient worker status")
            if out["ok"]: return verify(t,out)
            e=out["error"]
            _need(type(e) is dict and set(e)=={"code","message"} and type(e["message"]) is str and
                  e["code"] in {"E_USAGE","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE"},"invalid CASSCF gradient failure receipt")
            raise Error(e["code"],e["message"])
        except Error:
            raise
        except (OSError,ValueError,TypeError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid CASSCF gradient receipt: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1] not in {"--worker","--worker4"}:
        raise SystemExit("internal CASSCF analytic-gradient worker requires --worker INPUT OUTPUT")
    raise SystemExit(_work(*sys.argv[2:],four=sys.argv[1]=="--worker4"))
