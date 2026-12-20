"""All-electron molecular RHF London-orbital shielding, using libcint AO integrals."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile

TASK = "molviz.rhf-giao-shielding-task/1"
RESULT = "molviz.rhf-giao-shielding-result/1"
CAP_AO = 44
BASES = ("sto-3g", "6-31g", "6-31g*")
ELEMENTS = {"H":1, "He":2, "Li":3, "Be":4, "B":5, "C":6, "N":7, "O":8, "F":9, "Ne":10}
BOHR_TO_ANG = 0.529177210903
HESSIAN_FLOOR = 1.0e-4
OVLP_FLOOR = 1.e-7
MAX_CONDITION = 1.e7


class ShieldingError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def fail(message, code="E_NOCONV"):
    raise ShieldingError(code, message)


def _fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _task(raw):
    if isinstance(raw, (str, Path)):
        try:
            with Path(raw).open("rb") as f:
                data=f.read(32769)
            if len(data)>32768:
                fail("shielding task exceeds 32 KiB", "E_INPUT")
            raw = json.loads(data)
        except (ValueError, OSError) as exc:
            raise ShieldingError("E_INPUT", f"cannot read shielding task: {exc}") from None
    if not isinstance(raw, dict) or set(raw)-{"schema","basis","atoms","nuclei","charge","multiplicity","units","method","gauge"}:
        fail("unknown task fields or not a JSON object", "E_INPUT")
    if raw.get("schema") != TASK:
        fail("wrong task schema", "E_INPUT")
    if raw.get("method","RHF") != "RHF" or raw.get("gauge","GIAO") != "GIAO":
        fail("only all-electron closed-shell RHF London/GIAO is supported; no CGO fallback", "E_USAGE")
    charge,multiplicity=raw.get("charge",0),raw.get("multiplicity",1)
    if type(charge) is not int or type(multiplicity) is not int or charge != 0 or multiplicity != 1:
        fail("only neutral closed-shell singlets (charge=0, multiplicity=1)", "E_USAGE")
    basis=raw.get("basis")
    if basis not in BASES:
        fail("unsupported basis: use spherical sto-3g, 6-31g, or 6-31g*", "E_USAGE")
    unit=raw.get("units","angstrom")
    if unit not in ("angstrom","bohr"):
        fail("units must be angstrom or bohr", "E_INPUT")
    atoms=raw.get("atoms")
    if not isinstance(atoms,list) or not 1<=len(atoms)<=12:
        fail("provide 1–12 atoms in order, each as [element,x,y,z]", "E_INPUT")
    zz=[];x=[]
    for record in atoms:
        if (not isinstance(record,list) or len(record)!=4 or type(record[0]) is not str or
            record[0] not in ELEMENTS or any(type(v) not in (int,float) for v in record[1:])):
            fail("each atom needs a supported explicit H–Ne label and numeric coordinates", "E_INPUT")
        try: q=[float(v) for v in record[1:]]
        except (ValueError, OverflowError): fail("unrepresentable atomic coordinates", "E_INPUT")
        if any(not math.isfinite(v) or abs(v)>1.e3 for v in q):
            fail("nonfinite or out-of-range coordinates", "E_INPUT")
        zz.append(record[0]); x.append(q)
    if sum(ELEMENTS[z] for z in zz)%2:
        fail("neutral odd-electron systems are outside closed-shell RHF shielding", "E_USAGE")
    nuclei=raw.get("nuclei",list(range(1,len(atoms)+1)))
    if (not isinstance(nuclei,list) or not nuclei or any(type(a) is not int or not 1<=a<=len(atoms) for a in nuclei)
        or len(set(nuclei))!=len(nuclei)):
        fail("nuclei must be distinct 1-based input atom indexes", "E_INPUT")
    return dict(schema=TASK,method="RHF",gauge="GIAO",basis=basis,units=unit,atoms=[[z,*q] for z,q in zip(zz,x)],
                charge=0,multiplicity=1,nuclei=list(nuclei))


def _backend():
    try:
        import numpy as np
        import pyscf
        from pyscf import gto, scf, lib
        from pyscf.data import nist
    except ImportError as exc:
        fail(f"pinned PySCF 2.15.1 CPU backend unavailable: {exc}", "E_ENGINE_MISSING")
    if pyscf.__version__ != "2.15.1":
        fail("this qualification requires exact PySCF 2.15.1", "E_ENGINE_MISSING")
    lib.num_threads(1)
    return np, gto, scf, lib, nist


def _integrals(np, mol, D, *, diagnostic_cgo_origin=None):
    """
    The CGO branch is a private reference falsification control, never public.
    Returns true imaginary AO partial F_B, S_B (real representations).
    """
    if diagnostic_cgo_origin is not None:
        with mol.with_common_origin(tuple(diagnostic_cgo_origin)):
            L=mol.intor("int1e_cg_irxp", comp=3)
        return -0.5*L, np.zeros_like(L), 0.0
    I=mol.intor("int2e_ig1", comp=3, aosym="s1")
    # Integral differentiates the first AO pair; the separate exchange contribution from
    # the second pair is its transpose with opposite sign.
    J=-np.einsum("xpqrs,rs->xpq", I,D,optimize=True)
    K=np.einsum("xpqrs,qr->xps",I,D,optimize=True)
    V=J+0.5*(K-K.transpose(0,2,1))
    H=-0.5*mol.intor("int1e_giao_irjxp",comp=3)
    H-=mol.intor("int1e_ignuc",comp=3)
    H-=mol.intor("int1e_igkin",comp=3)
    S=-mol.intor("int1e_igovlp",comp=3)
    scale=max(float(np.max(np.abs(V))),1e-30)
    return H+V,S,scale


def _electronic_mixed_response(np, mol, hf, *, diagnostic_cgo_origin=None, diagnostic_uncoupled=False):
    e=np.asarray(hf.mo_energy,dtype=float)
    C=np.asarray(hf.mo_coeff,dtype=float)
    n=C.shape[1]
    nocc=mol.nelectron//2
    O=C[:,:nocc]
    D=2.*(O@O.T)
    nj=n-nocc
    if nj<1:
        fail("no virtual orbitals: empty magnetic-response basis outside this route", "E_USAGE")
    W=mol.intor("int2e",aosym="s1")
    mo=np.einsum("uvwx,up,vq,wr,xs->pqrs",W,C,C,C,C,optimize=True)
    I=slice(0,nocc); A=slice(nocc,None)
    g0=(e[A,None]-e[None,I]).reshape(-1)
    if g0.min() <= HESSIAN_FLOOR:
        fail("RHF virtual–occupied gap below guarded floor")
    dg=np.diag(g0)
    K1=mo[A,A,I,I].transpose(0,3,1,2).reshape(len(g0),-1)
    K2=mo[A,I,A,I].transpose(0,3,2,1).reshape(len(g0),-1)
    J=mo[A,I,A,I].reshape(len(g0),-1)
    M=dg+K2-K1
    Rt=dg-K1-K2
    Rs=Rt+4.*J
    sym=max(float(np.max(np.abs(H-H.T))) for H in (M,Rt,Rs))
    if not np.isfinite(sym) or sym>3.e-10:
        fail("orbital stability/magnetic Hessian fails symmetry")
    eig=[np.linalg.eigvalsh((H+H.T)*.5) for H in (M,Rs,Rt)]
    if any(not np.isfinite(ev).all() or ev[0] <= HESSIAN_FLOOR or ev[-1]/ev[0]>MAX_CONDITION for ev in eig):
        fail("RHF magnetic, real singlet or RHF→UHF triplet stability/conditioning floor")
    H,S,giao_2e=_integrals(np,mol,D,diagnostic_cgo_origin=diagnostic_cgo_origin)
    gauge_check=0.
    if diagnostic_cgo_origin is None:
        # Diagnostic common origin offset in bohr. London AO formulas may not
        # depend on this slot. Reject instead of replacing a failed London solve.
        with mol.with_common_origin((2.125,-1.375,3.625)):
            H2,S2,_=_integrals(np,mol,D)
        gauge_check=max(float(np.max(np.abs(H2-H))),float(np.max(np.abs(S2-S))))
        if not math.isfinite(gauge_check) or gauge_check>2.e-9:
            fail("London AO magnetic integrals depend on arbitrary common origin")
    def am(X):return float(np.max(np.abs(X+X.transpose(0,2,1))))
    skew=max(am(H),am(S))
    if not np.isfinite(skew) or skew>4.e-10:
        fail("magnetic AO Fock or overlap derivative not antisymmetric")
    Sp=np.einsum("xpq,pa,qi->xai",S,C,O,optimize=True)
    Hp=np.einsum("xpq,pa,qi->xai",H,C,O,optimize=True)
    U=np.zeros((3,n,nocc))
    U[:,I,:]=-.5*Sp[:,I,:] # first-order orthonormality, not an unrelaxed density.
    def density(V):
        X=2.*np.einsum("pa,xai,qi->xpq",C,V,O,optimize=True)
        return X-X.transpose(0,2,1)
    def contract(P):
        return -.5*np.einsum("pqrs,xqr->xps",W,P,optimize=True)
    induced_O=contract(density(U))
    b=Hp[:,A,:]-Sp[:,A,:]*e[None,None,I]
    if not diagnostic_uncoupled:
        b+=np.einsum("xpq,pa,qi->xai",induced_O,C[:,A],O,optimize=True)
        Aresp=((M+M.T)*.5)
    else:Aresp=dg
    U[:,A,:]=np.linalg.solve(Aresp,-b.reshape(3,-1).T).T.reshape(3,nj,nocc)
    P=density(U)
    # Independent stationarity check in the AO metric: do not judge just the
    # residual of the factorization. Recontract induced exchange of the full density.
    Fp=np.einsum("xpq,pa,qi->xai",H+contract(P),C[:,A],O,optimize=True)
    residual=float(np.max(np.abs(Fp-Sp[:,A,:]*e[None,None,I]+g0.reshape(nj,nocc)*U[:,A,:])))
    metricI=U[:,I,:]-U[:,I,:].transpose(0,2,1)+Sp[:,I,:]
    ort=float(np.max(np.abs(metricI)))
    if not diagnostic_uncoupled and (not np.isfinite(residual) or residual>1.e-9 or not np.isfinite(ort) or ort>3.e-10):
        fail("true fully coupled AO-contracted magnetic CPHF residual too large")
    return D,P,dict(min_gap_Ha=float(g0.min()),magnetic_hessian_min_Ha=float(eig[0][0]),
                    real_singlet_hessian_min_Ha=float(eig[1][0]),real_triplet_hessian_min_Ha=float(eig[2][0]),
                    magnetic_hessian_condition=float(eig[0][-1]/eig[0][0]),
                    ao_exchange_recontracted_CPHF_residual_max=residual,
                    metric_orthogonality_residual_max=ort,orbital_hessian_asymmetry_max=sym,
                    F_S_magnetic_antisymmetry_residual_max=skew,explicit_GIAO_two_electron_Fock_max=giao_2e,
                    London_common_origin_slot_difference_max=gauge_check)


def calculate_tensors(np,mol,D,P,nuclei,unit_ppm,*, diagnostic_cgo_origin=None):
    rows=[]
    for a in nuclei:
        with mol.with_rinv_origin(mol.atom_coord(a)):
            if diagnostic_cgo_origin is None:
                M=mol.intor("int1e_giao_a11part",comp=9)
                G=mol.intor("int1e_a01gp",comp=9)
                phase=np.einsum("xpq,pq->x",G,D,optimize=True).reshape(3,3)
            else:
                with mol.with_common_origin(tuple(diagnostic_cgo_origin)):
                    M=mol.intor("int1e_cg_a11part",comp=9)
                phase=np.zeros((3,3))
            v=np.einsum("xpq,pq->x",M,D,optimize=True).reshape(3,3)
            magnetic=mol.intor("int1e_prinvxp",comp=3)
        dia=v-np.trace(v)*np.eye(3)+phase
        para=np.einsum("xpq,yqp->xy",P,magnetic,optimize=True)
        rows.append(unit_ppm*(dia+para))
    out=np.stack(rows)
    if not np.isfinite(out).all() or np.max(np.abs(out))>1.e6:
        fail("nonfinite or unphysical-size shielding response")
    return out


def solve(raw, *, _diagnostic_cgo_origin=None, _diagnostic_uncoupled=False, _diagnostic_common_origin=None):
    t=_task(raw)
    np,gto,scf,lib,nist=_backend()
    ints=[(z,xyz) for z,*xyz in t["atoms"]]
    co=np.asarray([xyz for z,xyz in ints],dtype=float) * (1.0 if t["units"]=="bohr" else 1./BOHR_TO_ANG)
    n=len(co)
    ps=np.linalg.norm(co[:,None,:]-co[None,:,:],axis=2)
    if n>1 and (np.min(ps[np.triu_indices(n,1)])<0.45 or np.max(ps)>45.0):
        fail("coincident/clashing nuclei or out-of-scope separated clusters", "E_INPUT")
    try:
        mol=gto.M(atom=list(zip([z for z,_ in ints],co)),basis=t["basis"],unit="bohr",charge=0,spin=0,
                  cart=False,verbose=0,max_memory=320,symmetry=False)
    except Exception as exc:
        raise ShieldingError("E_INPUT",f"cannot build requested all-electron basis: {exc}") from None
    nao=mol.nao_nr()
    if nao>CAP_AO or mol.has_ecp() or mol.cart:
        fail("too many atomic orbitals, ECP or non-spherical basis not supported", "E_USAGE")
    if _diagnostic_common_origin is not None:
        mol.set_common_origin(tuple(_diagnostic_common_origin))
    eigen=np.linalg.eigvalsh(mol.intor("int1e_ovlp"))
    if not np.isfinite(eigen).all() or eigen[0] < OVLP_FLOOR or eigen[-1]/eigen[0]>MAX_CONDITION:
        fail("AO overlap is singular/ill-conditioned")
    mfp=scf.RHF(mol)
    mfp.chkfile=None
    mfp.conv_tol=3.e-13
    mfp.conv_tol_grad=3.e-9
    mfp.max_cycle=100
    E=float(mfp.kernel())
    if not mfp.converged or not np.isfinite(E) or np.iscomplexobj(mfp.mo_coeff):
        fail("real closed-shell RHF has not converged")
    occ=mfp.mo_occ
    no=mol.nelectron//2
    if not (np.all(occ[:no]==2) and np.all(occ[no:]==0)):
        fail("SCF occupations are not strictly closed shell")
    r=float(np.linalg.norm(mfp.get_grad(mfp.mo_coeff,occ)))
    if not np.isfinite(r) or r>1.e-7:
        fail("RHF true occupied–virtual orbital gradient residual too large")
    D,P,cert=_electronic_mixed_response(np,mol,mfp,diagnostic_cgo_origin=_diagnostic_cgo_origin,
                                       diagnostic_uncoupled=_diagnostic_uncoupled)
    ppm=float(nist.ALPHA**2 * 1e6)
    K=calculate_tensors(np,mol,D,P,[a-1 for a in t["nuclei"]],ppm,diagnostic_cgo_origin=_diagnostic_cgo_origin)
    out=[]
    for a,y in zip(t["nuclei"],K):
        sy=(y+y.T)*.5
        av=float(np.trace(y)/3.)
        out.append(dict(atom_index=a,element=t["atoms"][a-1][0],tensor_ppm=y.tolist(),isotropic_ppm=av,
             symmetric_principal_values_ppm=np.linalg.eigvalsh(sy).tolist(),antisymmetric_frobenius_norm_ppm=float(np.linalg.norm((y-y.T)*.5))))
    return dict(schema=RESULT,ok=True,method="all-electron RHF",gauge="GIAO" if _diagnostic_cgo_origin is None else "CGO-private-control",
          response="coupled orbital magnetic response" if not _diagnostic_uncoupled else "uncoupled-private-control",
          basis=t["basis"],basis_coordinates="real spherical",tensor_axes=["external_magnetic_field","nuclear_magnetic_dipole"],
          tensor_axis_order="xyz",unit="ppm absolute shielding (not chemical shift)",
          shielding_sign="energy mixed derivative; B_effective=(I-sigma^T) B for column B and displayed rows external field",
          conversion_ppm_per_au_program=ppm,solution_frame="input Cartesian",source_task_sha256=_fingerprint(t),
          nuclei=out,reference=dict(total_RHF_energy_Ha=E,orbital_gradient_L2=r,AO_min_overlap_eigenvalue=float(eigen[0]),
                                nao=int(nao),nocc=int(no),nvir=int(nao-no),integral_backend="libcint via PySCF 2.15.1"),certificate=cert)


def _verify(t,r):
    def checked(v,desc):
        if not v:fail(desc,"E_COMPUTE")
    def finite(x):
        return type(x) in (int,float) and math.isfinite(x)
    def sym_det(a):
        return (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
                +a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))
    try:
        checked(type(r) is dict and r["ok"] is True and r["schema"]==RESULT and r["method"]=="all-electron RHF"
                and r["gauge"]=="GIAO" and r["response"]=="coupled orbital magnetic response" and r["basis"]==t["basis"]
                and r["source_task_sha256"]==_fingerprint(t) and r["basis_coordinates"]=="real spherical"
                and r["tensor_axes"]==["external_magnetic_field","nuclear_magnetic_dipole"] and r["tensor_axis_order"]=="xyz"
                and r["unit"]=="ppm absolute shielding (not chemical shift)" and r["solution_frame"]=="input Cartesian"
                and r["shielding_sign"]=="energy mixed derivative; B_effective=(I-sigma^T) B for column B and displayed rows external field"
                and finite(r["conversion_ppm_per_au_program"]) and math.isclose(r["conversion_ppm_per_au_program"],53.251354478344666,abs_tol=1.e-10,rel_tol=0),
                "unverified method, London gauge, atom frame or input identity in shielding receipt")
        X=r["reference"]; C=r["certificate"]
        checked(type(X["nao"]) is int and 1<=X["nao"]<=CAP_AO and type(X["nocc"]) is int and type(X["nvir"]) is int
                and X["nocc"]==sum(ELEMENTS[x[0]] for x in t["atoms"])//2 and X["nvir"]>=1 and X["nao"]==X["nocc"]+X["nvir"]
                and X["integral_backend"]=="libcint via PySCF 2.15.1"
                and finite(X["total_RHF_energy_Ha"]) and X["total_RHF_energy_Ha"]<0
                and finite(X["AO_min_overlap_eigenvalue"]) and X["AO_min_overlap_eigenvalue"]>=OVLP_FLOOR
                and finite(X["orbital_gradient_L2"]) and 0<=X["orbital_gradient_L2"]<=1.e-7,"invalid RHF reference receipt")
        for n in ("min_gap_Ha","magnetic_hessian_min_Ha","real_singlet_hessian_min_Ha","real_triplet_hessian_min_Ha"):
            checked(finite(C[n]) and C[n]>HESSIAN_FLOOR,"unverified magnetic or nonmagnetic orbital stability")
        caps={"magnetic_hessian_condition":MAX_CONDITION,"ao_exchange_recontracted_CPHF_residual_max":1.e-9,
              "metric_orthogonality_residual_max":3.e-10,"orbital_hessian_asymmetry_max":3.e-10,
              "F_S_magnetic_antisymmetry_residual_max":4.e-10,"London_common_origin_slot_difference_max":2.e-9,
              "explicit_GIAO_two_electron_Fock_max":1.e10}
        for n,m in caps.items():
            checked(finite(C[n]) and 0<=C[n]<=m,"unverified magnetic response or London-origin guard")
        rows=r["nuclei"]
        checked(type(rows) is list and len(rows)==len(t["nuclei"]),"shielding receipt has wrong number of nuclei")
        for a,row in zip(t["nuclei"],rows):
            checked(type(row["atom_index"]) is int and row["atom_index"]==a and row["element"]==t["atoms"][a-1][0],
                    "shielding receipt reordered or silently dropped nuclei")
            y=row["tensor_ppm"]
            checked(type(y) is list and len(y)==3 and all(type(u) is list and len(u)==3 and all(finite(v) and abs(v)<1.e6 for v in u) for u in y),
                    "nonfinite or malformed shielding tensor receipt")
            sy=[[(y[i][j]+y[j][i])*.5 for j in range(3)] for i in range(3)]
            tr=sum(y[i][i] for i in range(3));x=row["isotropic_ppm"];v=row["symmetric_principal_values_ppm"]
            checked(finite(x) and abs(tr-3*x)<1.e-8 and type(v) is list and len(v)==3 and all(finite(q) for q in v) and v==sorted(v),
                    "invalid isotropic or principal shielding values")
            checked(math.isclose(tr,sum(v),abs_tol=1.e-8,rel_tol=1.e-10)
              and math.isclose(sum(q*q for q in v),sum(q*q for u in sy for q in u),abs_tol=1.e-8,rel_tol=1.e-10)
              and math.isclose(math.prod(v),sym_det(sy),abs_tol=1.e-6,rel_tol=1.e-9),
              "principal shielding values do not reproduce symmetric tensor invariants")
            a0=row["antisymmetric_frobenius_norm_ppm"]
            checked(finite(a0) and abs(a0-math.sqrt(sum(((y[i][j]-y[j][i])*.5)**2 for i in range(3) for j in range(3))))<1.e-8,
                  "antisymmetric shielding receipt inconsistent with its tensor")
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        raise ShieldingError("E_COMPUTE","malformed standalone shielding receipt") from None
    return r


def _encode(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def _worker(request,result):
    try:
        result_value=solve(request)
        r=dict(ok=True,data=result_value)
    except ShieldingError as e:
        r=dict(ok=False,error=dict(code=e.code,message=str(e)[:400]))
    except (ValueError, RuntimeError, OSError, ArithmeticError, MemoryError, TypeError) as e:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=("shielding worker refused: "+type(e).__name__)[:400]))
    with Path(result).open("xb") as f:f.write(_encode(r))
    return 0 if r["ok"] else 1


def run(task, *, pyscf_python=None, timeout=90):
    from .standalone_backend import pyscf_executable
    if not sys.platform.startswith("linux") or type(timeout) not in (int,float) or not math.isfinite(timeout) or not 1<=timeout<=240:
        fail("standalone RHF GIAO shielding is Linux CPU only; timeout 1–240 seconds","E_USAGE")
    t=_task(task)
    try: py=pyscf_executable(pyscf_python)
    except (ValueError, OSError, TypeError):
        raise ShieldingError("E_ENGINE_MISSING","cannot use selected PySCF interpreter") from None
    with tempfile.TemporaryDirectory(prefix="molviz-giao-rhf-") as d:
        work=Path(d);req=work/"input.json";out=work/"worker.json";conf=work/"pyscf_config.py"
        req.write_bytes(_encode(t));conf.write_text("# stock PySCF",encoding="ascii")
        env=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(conf),
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:
            p=subprocess.run([py,"-I","-B",str(Path(__file__).resolve()),"--worker",str(req),str(out)],
                             timeout=timeout,env=env,cwd=work,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ShieldingError("E_TIMEOUT","standalone magnetic worker timed out") from None
        except OSError:
            raise ShieldingError("E_ENGINE_MISSING","cannot launch selected PySCF interpreter") from None
        try:
            with out.open("rb") as f:b=f.read(65537)
            if len(b)>65536:fail("standalone shielding receipt is oversized","E_COMPUTE")
            r=json.loads(b)
            if p.returncode==0 and set(r)=={"ok","data"} and r["ok"] is True:return _verify(t,r["data"])
            if p.returncode==1 and set(r)=={"ok","error"} and r["ok"] is False and set(r["error"])=={"code","message"}:
                er=r["error"]
                if er["code"] in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE") and type(er["message"]) is str and 0<len(er["message"])<=400:
                    raise ShieldingError(er["code"],er["message"])
            fail("standalone shielding receipt not committed by exact backend","E_COMPUTE")
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            raise ShieldingError("E_COMPUTE","standalone shielding receipt failed validation") from None


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit(2)
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
