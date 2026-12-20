"""Isolated, numerically state-tracked RHF singlet EOM-EE-CCSD Cartesian derivatives."""

from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = "molviz.rhf-eom-ee-cartesian/1"
RESULT = "molviz.rhf-eom-ee-cartesian-result/1"
METHOD = "EOM-EE-CCSD"
PYSCF_VERSION = "2.15.1"
BOHR_ANG = 0.52917721092
BASES = ("STO-3G", "6-31G", "cc-pVDZ")
ELEMENTS = dict(zip("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split(), range(1, 19)))
STEPS = (.002, .001)
MAX_PAIR = 16
MAX_BYTES = 512 * 1024
SCF_ORBITAL_GRADIENT = 5e-8
CCSD_AMPLITUDE_RESIDUAL = 5e-9
MIN_SCF_GAP = .03
MIN_EOM_GAP = 1e-4
MIN_EOM_SEPARATION = .0005
MAX_EIGEN_CONDITION = 1e4
MIN_LEFT_RIGHT = .12
MIN_MO_TRANSPORT = .995
MIN_ROOT_OVERLAP = .97
MIN_ROOT_MARGIN = .035
MAX_ROOT_WINDOW_FRACTION = .3
MAX_SIGNED_STEP_DRIFT = 1e-5
MAX_RIGID_RESIDUAL = 2e-6


class EOMCartesianError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _need(ok, msg, code="E_COMPUTE"):
    if not ok:
        raise EOMCartesianError(code, msg)


def _number(x):
    return type(x) in (int, float) and abs(x) < 1e12


def _list(x, count):
    return type(x) is list and len(x) == count and all(_number(y) for y in x)


def _canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def _digest(x):
    return hashlib.sha256(_canonical(x)).hexdigest()


def _same(a,b):
    return _canonical(a) == _canonical(b)


def _pairs(xs):
    out = {}
    for key, val in xs:
        if key in out:
            raise ValueError("duplicate field: " + key)
        out[key] = val
    return out


def _read(path):
    with open(path, "rb") as f:
        raw = f.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES:
        raise ValueError("EOM Cartesian JSON size limit exceeded")
    return json.loads(raw, object_pairs_hook=_pairs)


def normalize(x):
    fields={"schema","method","basis","charge","multiplicity","atoms","root"}
    _need(type(x) is dict and set(x)==fields and x["schema"]==INPUT and x["method"]==METHOD,
          "EOM derivative requires its explicit fixed-geometry request schema","E_USAGE")
    _need(x["basis"] in BASES and type(x["charge"]) is int and x["charge"]==0 and
          type(x["multiplicity"]) is int and x["multiplicity"]==1 and
          type(x["root"]) is int and 1<=x["root"]<=5,
          "expected a neutral all-electron singlet, declared built-in basis, and root 1..5","E_USAGE")
    atoms=x["atoms"]
    _need(type(atoms) is list and 2<=len(atoms)<=3,
          "EOM derivative accepts 2..3 atoms","E_USAGE")
    ref=[]
    for row in atoms:
        _need(type(row) is dict and set(row)=={"symbol","xyz_angstrom"} and
              type(row["symbol"]) is str and row["symbol"] in ELEMENTS and
              _list(row["xyz_angstrom"],3) and all(abs(z)<100 for z in row["xyz_angstrom"]),
              "expected element and three explicit Cartesian Å coordinates","E_USAGE")
        pos=[float(u) for u in row["xyz_angstrom"]]
        _need(all(.55 < math.dist(pos,p["xyz_angstrom"]) < 12. for p in ref),
              "EOM derivative requires baseline nuclear separations in (0.55,12) Å","E_USAGE")
        ref.append(dict(symbol=row["symbol"],xyz_angstrom=pos))
    nt=sum(ELEMENTS[p["symbol"]] for p in ref)
    _need(nt%2==0,"neutral closed-shell EOM reference requires an even electron count","E_USAGE")
    return dict(x,atoms=ref)


def _center(task):
    return [[v / BOHR_ANG for v in row["xyz_angstrom"]] for row in task["atoms"]]


def _stencil(center):
    for h in STEPS:
        for i in range(len(center)):
            for j in range(3):
                for s in (-1,1):
                    q=[r.copy() for r in center]
                    q[i][j] += s*h
                    yield [h,i,j,s],q


def _finite_native(task,mol):
    nt=int(mol.nelectron)
    d=int(mol.nao_nr())
    n=nt//2
    p=n*(d-n)
    length=p+p*(p+1)//2
    _need(nt==sum(ELEMENTS[a["symbol"]] for a in task["atoms"]) and nt%2==0 and
          1<=p<=MAX_PAIR and task["root"]<=length,
          "requested EOM root outside the supported full-space model, or more than 16 occupied-virtual pairs",
          "E_USAGE")
    return nt,d,n, p,length


def _build(task,x):
    from pyscf import gto
    mol=gto.M(atom=[(r["symbol"],q) for r,q in zip(task["atoms"],x)],
              unit="Bohr",basis=task["basis"],charge=0,spin=0,symmetry=False,cart=False,
              verbose=0,max_memory=600)
    dims=_finite_native(task,mol)
    return mol,dims


def _frame(q):
    from numpy import linalg
    u,s,v=linalg.svd(q,full_matrices=False)
    return u@v,min(float(x) for x in s)


def _full_amplitudes(x,eom):
    import numpy as np
    a,b=eom.vector_to_amplitudes(x)
    return np.r_[a.ravel(),b.ravel()]


def _overlay(center,mol,C,eom,rights,n):
    import numpy as np
    from pyscf import gto
    CM,CC,unit,gap0=center
    S=gto.intor_cross("int1e_ovlp",CM,mol)
    ox,os=_frame(CC[:,:n].T@S@C[:,:n])
    vx,vs=_frame(CC[:,n:].T@S@C[:,n:])
    _need(os>=MIN_MO_TRANSPORT and vs>=MIN_MO_TRANSPORT,
          "displacement did not retain occupied and virtual molecular orbital spaces","E_NOCONV")
    amplitudes=[]
    for x in rights.T:
        a,b=eom.vector_to_amplitudes(x)
        v1=ox@a@vx.T
        v2=np.einsum("ik,jl,ac,bd,klcd->ijab",ox,ox,vx,vx,b,optimize=True)
        f=np.r_[v1.ravel(),v2.ravel()]
        amplitudes.append(float(abs(unit@f)/np.linalg.norm(f)))
    return amplitudes,os,vs


def _surface(task,xyz,center=None):
    import numpy as np
    from scipy.linalg import eig
    import pyscf
    from pyscf import cc,scf
    from pyscf.cc import ccsd,eom_rccsd
    _need(pyscf.__version__ == PYSCF_VERSION,"EOM Cartesian derivative requires pinned PySCF 2.15.1","E_ENGINE_MISSING")
    mol,(nt,d,n,p,dim)=_build(task,xyz)
    mf=scf.RHF(mol)
    _need(type(mf) is scf.hf.RHF and getattr(mf,"with_df",None) is None,
          "unsupported RHF integral representation")
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle,mf.level_shift=1e-12,1e-9,100,0.
    mf.chkfile=None
    eh=float(mf.kernel())
    _need(mf.converged and _number(eh),"EOM Cartesian RHF did not converge","E_NOCONV")
    C=np.asarray(mf.mo_coeff)
    eps=np.asarray(mf.mo_energy)
    occ=np.asarray(mf.mo_occ)
    mo_gap=float(np.min(eps[n:])-np.max(eps[:n]))
    orbital_res=float(np.linalg.norm(mf.get_grad(C,occ)))
    _need(C.shape==(d,d) and np.isrealobj(C) and np.isfinite(C).all() and
          np.array_equal(occ,np.r_[np.full(n,2),np.zeros(d-n)]) and
          np.max(abs(C.T@mf.get_ovlp()@C-np.eye(d)))<1e-8 and
          orbital_res<=SCF_ORBITAL_GRADIENT and mo_gap>=MIN_SCF_GAP,
          "EOM Cartesian RHF branch failed the molecular orbital certificate","E_NOCONV")
    stable=None
    if center is None:
        _,_,si,se=mf.stability(internal=True,external=True,return_status=True)
        _need(bool(si) and bool(se),"central RHF reference has orbital instability","E_NOCONV")
        stable=True
    c=cc.RCCSD(mf,frozen=0)
    _need(type(c) is ccsd.CCSD and c.nocc==n and c.nmo==d,"expected optimized full-space restricted CCSD")
    c.diis_file=None
    c.chkfile=None
    c.conv_tol,c.conv_tol_normt,c.max_cycle=1e-12,2e-10,80
    c.level_shift,c.cc2,c.iterative_damping=0.,False,1.
    eris=c.ao2mo()
    corr,t1,t2=c.kernel(eris=eris)
    corr=float(corr)
    ccenergy=float(c.e_tot)
    ar=float(np.linalg.norm(c.amplitudes_to_vector(*c.update_amps(t1,t2,eris))-c.amplitudes_to_vector(t1,t2)))
    _need(c.converged and all(np.isrealobj(t) and np.isfinite(t).all() for t in (t1,t2)) and
          _number(corr) and corr<=1e-8 and abs(ccenergy-eh-corr)<1e-9 and
          abs(float(c.energy(t1,t2,eris))-corr)<1e-9 and ar<=CCSD_AMPLITUDE_RESIDUAL,
          "ground RCCSD lost tight energy/amplitude convergence","E_NOCONV")
    c1=float(np.linalg.norm(t1))
    c2=float(np.linalg.norm(t2))
    _need(c1<.22 and c2<.80,"RCCSD amplitudes outside derivative admission","E_NOCONV")
    eom=eom_rccsd.EOMEESinglet(c)
    _need(eom.vector_size()==dim,"native singlet EOM Jacobian dimension changed")
    im=eom.make_imds(eris)
    J=np.column_stack([eom.matvec(v.copy(),im) for v in np.eye(dim)])
    _need(J.shape==(dim,dim) and np.isrealobj(J) and np.isfinite(J).all(),"invalid native EOM matrix")
    e,L,R=eig(J,left=True,right=True)
    idx=np.argsort(e.real)
    e,L,R=e[idx],L[:,idx],R[:,idx]
    imag=float(np.max(abs(e.imag)))
    cx=float(np.linalg.cond(R))
    _need(imag<1e-9 and cx<=MAX_EIGEN_CONDITION and e[0].real>=MIN_EOM_GAP,
          "EOM Jacobian lost a real, positive, resolved singlet spectrum","E_NOCONV")
    e=e.real
    k=task["root"]-1
    def real_direction(v):
        phase=v[np.argmax(abs(v))]
        rr=v*np.conj(phase/abs(phase))
        _need(np.max(abs(rr.imag))<1e-8,"requested EOM vector is not numerically real","E_NOCONV")
        return rr.real.copy()
    vr,vl=real_direction(R[:,k]),real_direction(L[:,k])
    gap=float(e[k])
    rr=float(np.linalg.norm(eom.matvec(vr.copy(),im)-gap*vr))
    lr=float(np.linalg.norm(J.T@vl-gap*vl))
    bi=float(abs(vl@vr)/(np.linalg.norm(vl)*np.linalg.norm(vr)))
    sep=float(np.min(abs(np.delete(e,k)-gap)))
    _need(rr<=1e-8 and lr<=1e-8 and bi>=MIN_LEFT_RIGHT and sep>=MIN_EOM_SEPARATION,
           "requested singlet EOM root is near-degenerate or ill-conditioned","E_NOCONV")
    overlaps=mnocc=mnvir=None
    if center is not None:
        overlaps,mnocc,mnvir=_overlay(center,mol,C,eom,R,n)
        i=int(np.argmax(overlaps))
        _need(i==k and overlaps[k]>=MIN_ROOT_OVERLAP and overlaps[k]-max(v for j,v in enumerate(overlaps) if j!=k)>=MIN_ROOT_MARGIN
              and abs(gap-center[3][0])<=MAX_ROOT_WINDOW_FRACTION*center[3][1],
              "EOM root rank, transported state or isolated energy window changed on displacement","E_NOCONV")
        anchor=None
    else:
        ri=_full_amplitudes(vr,eom)
        anchor=(mol,C.copy(),ri/np.linalg.norm(ri),(gap,sep))
    result=dict(geometry_bohr=xyz,ao=d,nelectrons=nt,occupied=n,dimension=dim,
        occupation_gap_hartree=mo_gap,rhf_orbital_residual=orbital_res,central_rhf_stability=stable,
        rhf_energy_hartree=eh,correlation_energy_hartree=corr,ccsd_ground_energy_hartree=ccenergy,
        ccsd_fixed_point_residual=ar,ccsd_t1_norm=c1,ccsd_t2_norm=c2,eigenvalues_hartree=e.tolist(),
        eigenvector_condition=cx,eigenvalue_imag_max_hartree=imag,eom_right_residual_hartree=rr,
        eom_left_residual_hartree=lr,eom_left_right_overlap=bi,
        transported_right_overlaps=overlaps,minimum_occupied_transport=mnocc,minimum_virtual_transport=mnvir)
    return result,anchor


_NATIVE_KEYS={
    "geometry_bohr","ao","nelectrons","occupied","dimension","occupation_gap_hartree",
    "rhf_orbital_residual","central_rhf_stability","rhf_energy_hartree","correlation_energy_hartree",
    "ccsd_ground_energy_hartree","ccsd_fixed_point_residual","ccsd_t1_norm","ccsd_t2_norm",
    "eigenvalues_hartree","eigenvector_condition","eigenvalue_imag_max_hartree",
    "eom_right_residual_hartree","eom_left_residual_hartree","eom_left_right_overlap",
    "transported_right_overlaps","minimum_occupied_transport","minimum_virtual_transport",
}


def _audit_native(task,ref,x,center):
    _need(type(ref) is dict and set(ref)==_NATIVE_KEYS and ref["geometry_bohr"]==x,
          "Cartesian EOM receipt has wrong coordinate or method witnesses")
    d,n,N,D=(ref[k] for k in ("ao","occupied","nelectrons","dimension"))
    _need(all(type(y) is int for y in (d,n,N,D)) and N==sum(ELEMENTS[r["symbol"]] for r in task["atoms"])
          and N==2*n and 1<=n*(d-n)<=MAX_PAIR and
          D==n*(d-n)*(n*(d-n)+3)//2 and task["root"]<=D,
          "Cartesian EOM receipt does not match complete singles+doubles dimensions")
    for name,lo,hi in (
        ("occupation_gap_hartree",MIN_SCF_GAP,1e4),("rhf_orbital_residual",0,SCF_ORBITAL_GRADIENT),
        ("ccsd_fixed_point_residual",0,CCSD_AMPLITUDE_RESIDUAL),("ccsd_t1_norm",0,.22),("ccsd_t2_norm",0,.80),
        ("eigenvector_condition",1.-1e-12,MAX_EIGEN_CONDITION),("eigenvalue_imag_max_hartree",0,1e-9),
        ("eom_right_residual_hartree",0,1e-8),("eom_left_residual_hartree",0,1e-8),
        ("eom_left_right_overlap",MIN_LEFT_RIGHT,1+1e-8)):
        y=ref[name]
        _need(_number(y) and lo<=y<=hi,"invalid EOM numerical witness: "+name,"E_NOCONV")
    v=ref["eigenvalues_hartree"]
    k=task["root"]-1
    _need(_list(v,D) and v[0]>=MIN_EOM_GAP and all(a<=b for a,b in zip(v,v[1:])),
          "unordered or nonpositive EOM spectrum","E_NOCONV")
    omg=v[k]
    se=min(abs(z-omg) for i,z in enumerate(v) if i!=k)
    _need(se>=MIN_EOM_SEPARATION,"unresolved EOM spectral branch","E_NOCONV")
    eh,ec,eg=(ref[k0] for k0 in ("rhf_energy_hartree","correlation_energy_hartree","ccsd_ground_energy_hartree"))
    _need(all(_number(z) for z in (eh,ec,eg)) and ec<=1e-8 and abs(sum((eh,ec,-eg)))<=1e-9,
          "unclosed RHF plus correlation energy")
    w=[ref[k0] for k0 in ("minimum_occupied_transport","minimum_virtual_transport")]
    o=ref["transported_right_overlaps"]
    if center is None:
        _need(ref["central_rhf_stability"] is True and o is None and w==[None,None],
              "missing central stability or unexpected displaced-frame evidence")
    else:
        _need(ref["central_rhf_stability"] is None and d==center["ao"] and n==center["occupied"] and
              _list(w,2) and min(w)>=MIN_MO_TRANSPORT and max(w)<=1+1e-8 and
              _list(o,D) and min(o)>=0 and max(o)<=1+1e-8 and
              o[k]>=MIN_ROOT_OVERLAP and o[k]-max(z for i,z in enumerate(o) if i!=k)>=MIN_ROOT_MARGIN,
              "displaced occupied/virtual transport or root overlap failed","E_NOCONV")
        e0=center["eigenvalues_hartree"]
        gap0=e0[k]
        sep0=min(abs(z-gap0) for i,z in enumerate(e0) if i!=k)
        _need(abs(omg-gap0)<=MAX_ROOT_WINDOW_FRACTION*sep0,
              "sample changed isolated EOM energy window","E_NOCONV")
    return (eg,omg,eg+omg),se


def _rigid(center,x):
    import numpy as np
    G=np.asarray(x)
    A=np.asarray(center)
    net=G.sum(axis=0)
    torque=np.cross(A-A.mean(axis=0),G).sum(axis=0)
    return net.tolist(),torque.tolist()


def _summary(task,data):
    _need(type(data) is dict and set(data)=={"center","samples"},"missing bound native EOM geometry data")
    center=_center(task)
    e0,sep=_audit_native(task,data["center"],center,None)
    plan=list(_stencil(center))
    rows=data["samples"]
    _need(type(rows) is list and len(rows)==len(plan),"wrong number of signed EOM finite-difference samples")
    values={}
    for r,(key,x) in zip(rows,plan):
        _need(type(r) is dict and set(r)=={"key","native"} and _same(r["key"],key),
              "missing, duplicated or incorrectly signed EOM Cartesian sample")
        values[tuple(key)]=_audit_native(task,r["native"],x,data["center"])[0]
    n=len(center)
    def deriv(h,k):
        return [[(values[h,i,j,1][k]-values[h,i,j,-1][k])/(2*h) for j in range(3)] for i in range(n)]
    def join(a,b):
        return [[(4*y-x)/3 for x,y in zip(o,p)] for o,p in zip(a,b)]
    dat=[(deriv(STEPS[0],i),deriv(STEPS[1],i)) for i in range(3)]
    drift=max(abs(x-y) for a,b in dat for c,d in zip(a,b) for x,y in zip(c,d))
    _need(drift<=MAX_SIGNED_STEP_DRIFT,
          "tracked Cartesian EOM derivatives disagree between signed steps","E_NOCONV")
    g,s,t=[join(a,b) for a,b in dat]
    closure=max(abs(x+y-z) for A,B,C in zip(g,s,t) for x,y,z in zip(A,B,C))
    _need(closure<=1e-10,"EOM Cartesian total gradient does not equal ground plus gap gradient")
    net,torque=_rigid(center,t)
    nr,tr=_rigid(center,g)
    _need(max(map(abs,[*net,*torque,*nr,*tr]))<=MAX_RIGID_RESIDUAL,
          "finite-difference EOM Cartesian derivatives failed rigid translation/rotation checks","E_NOCONV")
    k=task["root"]-1
    mn=min(r["native"]["transported_right_overlaps"][k] for r in rows)
    return dict(method=METHOD,spin_sector="singlet",basis=task["basis"],ao_representation="spherical",
        basis_model="all-electron full-space conventional RHF/RCCSD (no frozen orbitals, DF, solvent or field)",
        kind="numerical fixed-geometry tracked-state Cartesian derivative",
        reference_ccsd_ground_energy_hartree=e0[0],excitation_gap_hartree=e0[1],excited_total_energy_hartree=e0[2],
        ground_gradient_hartree_per_bohr=g,gap_gradient_hartree_per_bohr=s,
        excited_total_gradient_hartree_per_bohr=t,excited_total_force_hartree_per_bohr=[[-q for q in r] for r in t],
        raw_excited_net_gradient_hartree_per_bohr=net,raw_excited_gradient_torque_hartree=torque,
        raw_ground_net_gradient_hartree_per_bohr=nr,raw_ground_gradient_torque_hartree=tr,
        requested_state_at_center=task["root"],min_transport_root_overlap=mn,
        central_nearest_root_separation_hartree=sep,
        central_signed_steps_bohr=list(STEPS),maximum_signed_step_drift_hartree_per_bohr=drift,
        analytic_gradient_or_geometry_optimization=False,transition_observables=False,
        rigid_projection_or_net_subtraction_applied=False)


def verify(task,d):
    _need(type(d) is dict and set(d)=={"ok","schema","request","request_sha256","native",
          "pyscf_version","summary"} and d["ok"] is True and d["schema"]==RESULT and
          d["pyscf_version"]==PYSCF_VERSION and d["request"]==task and d["request_sha256"]==_digest(task),
          "EOM Cartesian result does not bind its normalized request or the pinned version")
    _need(_same(_summary(task,d["native"]),d["summary"]),"reported excited-state Cartesian derivative is not reproducible from signed samples")
    return d


def _compute(task):
    xyz=_center(task)
    cent,anchor=_surface(task,xyz)
    rows=[dict(key=k,native=_surface(task,q,anchor)[0]) for k,q in _stencil(xyz)]
    e=dict(center=cent,samples=rows)
    return dict(ok=True,schema=RESULT,request=task,request_sha256=_digest(task),
                pyscf_version=PYSCF_VERSION,native=e,summary=_summary(task,e))


def _on_worker(ip,op):
    try:
        out=_compute(normalize(_read(ip)))
    except ImportError:
        out=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected interpreter lacks pinned PySCF dependencies"))
    except EOMCartesianError as exc:
        out=dict(ok=False,error=dict(code=exc.code,message=str(exc)))
    except Exception as exc:
        out=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(exc).__name__+": "+str(exc))[:420]))
    Path(op).write_bytes(_canonical(out))
    return int(not out["ok"])


def run(task,*,pyscf_python=None,timeout=240):
    _need(sys.platform.startswith(("linux", "win")) and _number(timeout) and 1<=timeout<=360,
          "EOM Cartesian derivative supports Linux/Windows CPU and 1..360 seconds","E_USAGE")
    try:
        normalized=normalize(_read(task) if isinstance(task,(str,os.PathLike)) else task)
    except EOMCartesianError:
        raise
    except (ValueError,OSError,UnicodeError,TypeError) as exc:
        raise EOMCartesianError("E_INPUT",str(exc)) from exc
    backend=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-eom-cartesian-") as d:
        ip,op,conf=(Path(d)/n for n in ("task.json","receipt.json","pyscf_config.py"))
        ip.write_bytes(_canonical(normalized))
        conf.write_text("# Stock PySCF settings for isolated EOM Cartesian derivative.\n",encoding="utf-8")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=d,TMPDIR=d,
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            r=subprocess.run([backend,"-I","-B",str(Path(__file__).absolute()),"--worker",str(ip),str(op)],
                             cwd=d,env=env,capture_output=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired as exc:
            raise EOMCartesianError("E_TIMEOUT","EOM Cartesian derivative worker exceeded its time limit") from exc
        except OSError as exc:
            raise EOMCartesianError("E_ENGINE_MISSING","could not execute the selected backend Python") from exc
        try:
            out=_read(op)
            _need(type(out) is dict and type(out.get("ok")) is bool and out["ok"] is (r.returncode==0),
                  "missing or inconsistent EOM Cartesian worker completion")
            if out["ok"]:
                return verify(normalized,out)
            e=out["error"]
            _need(type(e) is dict and set(e)=={"code","message"} and type(e["message"]) is str and
                  e["code"] in {"E_INPUT","E_USAGE","E_NOCONV","E_COMPUTE","E_ENGINE_MISSING"},"invalid worker failure receipt")
            raise EOMCartesianError(e["code"],e["message"][:480])
        except EOMCartesianError:
            raise
        except (OSError,ValueError,TypeError,KeyError,UnicodeError,OverflowError,RecursionError) as exc:
            raise EOMCartesianError("E_COMPUTE","invalid EOM Cartesian worker receipt") from exc


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal EOM Cartesian worker requires --worker INPUT OUTPUT")
    raise SystemExit(_on_worker(sys.argv[2],sys.argv[3]))

