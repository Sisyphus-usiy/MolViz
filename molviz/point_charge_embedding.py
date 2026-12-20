"""Small neutral RHF frozen point-charge electrostatic embedding, not full QM/MM."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = "molviz.rhf-point-charge-embedding/1"
RESULT = "molviz.rhf-point-charge-embedding-result/1"
PYSCF_VERSION = "2.15.1"
BOHR_A = .529177210903
Z = {"H":1,"He":2,"C":6,"N":7,"O":8,"F":9,"Ne":10}
KEYS = {"schema","method","basis","charge","multiplicity","atoms","point_charges"}
MIN_PC_QM_DISTANCE = 1.0  # Angstrom
MIN_PC_PC_DISTANCE = .1
MAX_BYTES = 96*1024
GENERAL_MAX_RECEIPT_BYTES = 384*1024
SCF_TOL = 1e-11
ANGULAR_REPRESENTATION = "spherical"


class EmbeddingError(ValueError):
    def __init__(self,code,message):
        super().__init__(message)
        self.code=code


def _num(x,limit=1e10):
    return type(x) in (int,float) and abs(x)<=limit


def _vec(x):
    return isinstance(x,list) and len(x)==3 and all(_num(v,25.) for v in x)


def _json(value):
    return json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(",",":"),
                      allow_nan=False).encode("ascii")


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _pairs(items):
    d={}
    for k,v in items:
        if k in d:
            raise ValueError("duplicate JSON key: "+k)
        d[k]=v
    return d


def _read(path, *, max_bytes=MAX_BYTES):
    with open(path,"rb") as f:
        data=f.read(max_bytes+1)
    if len(data)>max_bytes:
        raise ValueError("embedding JSON exceeds size limit")
    return json.loads(data,object_pairs_hook=_pairs)


def _gradient_contract():
    if __package__:
        from . import embedding_gradients
        return embedding_gradients
    # External PySCF interpreter is invoked with -I and need not install MolViz.
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location("_molviz_embedding_gradients",Path(__file__).with_name("embedding_gradients.py"))
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize(obj):
    if not isinstance(obj,dict) or set(obj) not in (KEYS,KEYS|{"gradients"},KEYS|{"gradients","gradient_solver"}):
        raise EmbeddingError("E_USAGE","embedding requires "+", ".join(sorted(KEYS))+"; optional gradients boolean")
    wants_grad=obj.get("gradients",False)
    if type(wants_grad) is not bool:
        raise EmbeddingError("E_USAGE","embedding gradients must be a boolean")
    if "gradient_solver" in obj and (not wants_grad or type(obj["gradient_solver"]) is not str or
                                     obj["gradient_solver"]!=_gradient_contract().GENERAL_SOLVER):
        raise EmbeddingError("E_USAGE","general gradient_solver requires gradients=true and exact supported selector")
    if (obj["schema"]!=INPUT or obj["method"] not in ("HF","RHF")
            or type(obj["charge"]) is not int or obj["charge"]!=0
            or type(obj["multiplicity"]) is not int or obj["multiplicity"]!=1):
        raise EmbeddingError("E_USAGE","embedding requires explicitly neutral conventional RHF singlet")
    if not isinstance(obj["basis"],str) or obj["basis"].lower() not in ("sto-3g","6-31g(d)"):
        raise EmbeddingError("E_USAGE","embedding basis must be STO-3G or 6-31G(d)")
    atoms,pc=obj["atoms"],obj["point_charges"]
    if not isinstance(atoms,list) or not 1<=len(atoms)<=8 or not isinstance(pc,list) or not 1<=len(pc)<=16:
        raise EmbeddingError("E_USAGE","embedding requires 1..8 atoms and 1..16 point charges")
    molecule=[]
    for a in atoms:
        if (not isinstance(a,dict) or set(a)!={"symbol","position_angstrom"}
                or not isinstance(a["symbol"],str) or a["symbol"] not in Z or not _vec(a["position_angstrom"])):
            raise EmbeddingError("E_USAGE","each supported atom requires a position in Angstrom")
        r=[float(x) for x in a["position_angstrom"]]
        if any(math.dist(r,t["position_angstrom"])<.5 for t in molecule):
            raise EmbeddingError("E_USAGE","QM nuclei must be separated by at least 0.5 Angstrom")
        molecule.append(dict(symbol=a["symbol"],position_angstrom=r))
    if sum(Z[r["symbol"]] for r in molecule)%2:
        raise EmbeddingError("E_USAGE","odd neutral electron count cannot be used with restricted singlet RHF")
    sites=[]
    for p in pc:
        if (not isinstance(p,dict) or set(p)!={"position_angstrom","charge_e"}
                or not _vec(p["position_angstrom"]) or not _num(p["charge_e"],1.)
                or p["charge_e"]==0):
            raise EmbeddingError("E_USAGE","each point requires position_angstrom and nonzero charge_e in [-1,1]")
        r=[float(x) for x in p["position_angstrom"]]
        if any(math.dist(r,t["position_angstrom"])<MIN_PC_QM_DISTANCE for t in molecule):
            raise EmbeddingError("E_USAGE","point charges must be at least 1.0 Angstrom from every QM nucleus")
        if any(math.dist(r,t["position_angstrom"])<MIN_PC_PC_DISTANCE for t in sites):
            raise EmbeddingError("E_USAGE","duplicate or closer than 0.1 Angstrom point charges")
        sites.append(dict(position_angstrom=r,charge_e=float(p["charge_e"])))
    if sum(abs(p["charge_e"]) for p in sites)>6.:
        raise EmbeddingError("E_USAGE","total absolute external charge exceeds 6 e")
    spec=dict(obj,method="RHF",basis=obj["basis"].lower(),atoms=molecule,point_charges=sites)
    if wants_grad:
        try:
            _gradient_contract().scope(spec)
        except ValueError as exc:
            raise EmbeddingError("E_USAGE",str(exc)) from None
    else:
        spec.pop("gradients",None)
    return spec


def nuclear_external(spec):
    """Compute +sum ZA*qj/RAj in Hartree using stated input Angstrom/Bohr conversion."""
    return math.fsum(Z[a["symbol"]]*p["charge_e"]*BOHR_A /
                     math.dist(a["position_angstrom"],p["position_angstrom"])
                     for a in spec["atoms"] for p in spec["point_charges"])


def _near(a,b,tol=2e-9):
    return _num(a) and math.isclose(a,b,rel_tol=0,abs_tol=tol)


def verify(spec,data):
    required=dict(schema=RESULT,ok=True,request_sha256=_digest(spec),request=spec,
                  pyscf_version=PYSCF_VERSION,model="conventional-RHF-frozen-point-charge-electrostatic-only",
                  device="cpu",charge_model="point",density_fitting=False,all_electron=True,
                  angular_representation=ANGULAR_REPRESENTATION,
                  mm_charge_charge_included=False,mm_mechanics_included=False,bohr_angstrom=BOHR_A,
                  scf_conv_tol_hartree=SCF_TOL,electron_count=sum(Z[a["symbol"]] for a in spec["atoms"]))
    if not isinstance(data,dict) or any(data.get(k)!=v for k,v in required.items()):
        raise ValueError("wrong embedding model, request, energies or unit receipt")
    nao=data.get("ao_count")
    if type(nao) is not int or not required["electron_count"]//2 < nao <= 50:
        raise ValueError("embedding AO scope invalid")
    seen=data.get("actual_point_charges")
    if not isinstance(seen,list) or len(seen)!=len(spec["point_charges"]):
        raise ValueError("embedding point sources are missing")
    for got,p in zip(seen,spec["point_charges"]):
        if (not isinstance(got,dict) or not _vec(got.get("position_angstrom"))
                or not _near(got.get("charge_e"),p["charge_e"],1e-12)
                or any(not _near(x,y,1e-9) for x,y in zip(got["position_angstrom"],p["position_angstrom"]))):
            raise ValueError("actual point charges differ from request")
    for name in ("vacuum_scf","embedded_scf"):
        scf=data.get(name)
        if not (isinstance(scf,dict) and scf.get("converged") is True
                and _num(scf.get("orbital_residual")) and 0<=scf["orbital_residual"]<=1e-7
                and _num(scf.get("homo_lumo_gap_hartree")) and scf["homo_lumo_gap_hartree"]>=.02
                and _near(scf.get("ao_density_electrons"),required["electron_count"],1e-6)):
            raise ValueError("embedding reference orbitals or SCF convergence were not verified")
    overlap=data.get("vacuum_embedded_occupied_overlap_min")
    matrix=data.get("native_vs_explicit_ao_potential_max_hartree")
    if not (_num(overlap) and .9<=overlap<=1+1e-10 and _num(matrix) and 0<=matrix<=1e-9):
        raise ValueError("point-charge AO potential or RHF branch was not verified")
    vals=[data.get(k) for k in (
        "vacuum_rhf_energy_hartree","embedded_qm_plus_external_electrostatic_energy_hartree",
        "embedded_internal_qm_energy_hartree","electron_point_charge_interaction_hartree",
        "nuclear_point_charge_interaction_hartree","native_nuclear_shift_hartree",
        "embedded_minus_vacuum_hartree")]
    if not all(_num(x) for x in vals):
        raise ValueError("missing finite embedding energy components")
    ev,et,base,elec,nuc,native,delta=vals
    vac_elec=data.get("vacuum_density_electron_point_charge_interaction_hartree")
    frozen=data.get("frozen_vacuum_density_energy_with_external_hartree")
    relax=data.get("relaxation_from_frozen_density_hartree")
    if (not _near(nuc,nuclear_external(spec)) or not _near(native,nuc)
            or not _near(et,math.fsum([base,elec,nuc])) or not _near(delta,et-ev)
            or not _num(vac_elec) or not _near(frozen,math.fsum([ev,vac_elec,nuc]))
            or not _near(relax,et-frozen) or relax>2e-8 or base<ev-2e-8):
        raise ValueError("embedding energy components do not reconstruct the declared total")
    if spec.get("gradients",False):
        contract=_gradient_contract()
        contract.verify(spec,data,data.get(contract.FIELD))
    elif "analytic_gradients" in data:
        raise ValueError("unrequested analytic point-charge gradient receipt")
    return data


def _physical(spec, *, return_state=False):
    """Optionally give internal drivers the actual converged occupied state; never publish it here."""
    import numpy as np
    import pyscf
    from pyscf import gto,qmmm,scf
    from pyscf.qmmm.itrf import QMMMSCF
    from pyscf.scf.hf import RHF

    if pyscf.__version__!=PYSCF_VERSION:
        raise EmbeddingError("E_ENGINE_MISSING","this embedding candidate requires PySCF "+PYSCF_VERSION)
    pyscf.lib.num_threads(1)
    xyz=np.array([a["position_angstrom"] for a in spec["atoms"]])/BOHR_A
    mol=gto.M(atom=list(zip([a["symbol"] for a in spec["atoms"]],xyz.tolist())),
              basis=spec["basis"],unit="Bohr",spin=0,charge=0,symmetry=False,cart=False,
              verbose=0,max_memory=550,parse_arg=False)
    ne=sum(Z[a["symbol"]] for a in spec["atoms"]); nao=mol.nao_nr()
    if (mol.cart is not False or mol.ecp or mol.nelectron!=ne or not ne//2<nao<=50
            or not np.allclose(mol.atom_coords(),xyz,rtol=0,atol=1e-10)
            or [mol.atom_pure_symbol(i) for i in range(mol.natm)]!=[a["symbol"] for a in spec["atoms"]]):
        raise EmbeddingError("E_USAGE","incorrect all-electron AO model or geometry")
    def conventional():
        mf=scf.RHF(mol)
        if (type(mf) is not RHF or getattr(mf,"with_df",None) is not None
                or mf.mol is not mol or mf.mol.cart is not False):
            raise EmbeddingError("E_COMPUTE","native conventional spherical RHF not selected")
        mf.chkfile=None
        mf.conv_tol=SCF_TOL
        mf.conv_tol_grad=1e-8
        mf.max_cycle=100
        return mf
    def verify_reference(mf,label):
        e=mf.kernel()
        if not mf.converged or not np.isfinite(e):
            raise EmbeddingError("E_NOCONV","embedding "+label+" RHF did not converge")
        occ=np.asarray(mf.mo_occ); eps=np.asarray(mf.mo_energy)
        if (occ.shape!=(nao,) or eps.shape!=(nao,) or np.iscomplexobj(eps)
                or not np.isfinite(eps).all() or not np.isin(occ,[0,2]).all() or occ.sum()!=ne):
            raise EmbeddingError("E_NOCONV","invalid embedding restricted occupations")
        p=mf.make_rdm1()
        gap=float(eps[occ==0].min()-eps[occ==2].max())
        g=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        if not (gap>=.02 and g<=1e-7):
            raise EmbeddingError("E_NOCONV","embedding RHF residual or gap rejected")
        if np.iscomplexobj(p):
            raise EmbeddingError("E_COMPUTE","unexpected complex density in conventional RHF")
        return float(e),p,mf.mo_coeff[:,occ==2],dict(converged=True,orbital_residual=g,
                    homo_lumo_gap_hartree=gap,ao_density_electrons=float(np.trace(p@mf.get_ovlp())))

    vac=conventional()
    ev,p0,c0,receipt0=verify_reference(vac,"vacuum")
    centers=np.array([p["position_angstrom"] for p in spec["point_charges"]])/BOHR_A
    q=np.array([p["charge_e"] for p in spec["point_charges"]])
    em=qmmm.mm_charge(conventional(),centers,q,unit="Bohr",radii=None)
    if (not isinstance(em,QMMMSCF) or not isinstance(em,RHF) or em.mm_mol.charge_model!="point"
            or em.mol is not mol or em.mol.cart is not False):
        raise EmbeddingError("E_COMPUTE","native unsmeared spherical point-charge embedding not selected")
    h0=vac.get_hcore()
    v=np.zeros((nao,nao))
    for center,charge in zip(centers,q):
        with mol.with_rinv_orig(center):
            v -= charge*mol.intor_symmetric("int1e_rinv")
    diff=float(np.max(abs((em.get_hcore()-h0)-v)))
    en0=float(mol.energy_nuc())
    nuc=nuclear_external(spec)
    native_nuc=float(em.energy_nuc()-en0)
    if not (_near(native_nuc,nuc) and diff<=1e-9):
        raise EmbeddingError("E_COMPUTE","native electrostatic terms disagree with explicit Coulomb integrals")
    et,p,C,receipt=verify_reference(em,"embedded")
    align=float(np.min(np.linalg.svd(c0.T@vac.get_ovlp()@C,compute_uv=False)))
    ee=float(np.trace(p@v))
    evpc=float(np.trace(p0@v))
    frozen=math.fsum([ev,evpc,nuc])
    internal=en0+float(np.trace(p@h0)+.5*np.trace(p@vac.get_veff(mol,p)))
    observed=[dict(position_angstrom=pos.tolist(),charge_e=float(ch))
              for pos,ch in zip(em.mm_mol.atom_coords()*BOHR_A,em.mm_mol.atom_charges())]
    data=dict(schema=RESULT,ok=True,request=spec,request_sha256=_digest(spec),pyscf_version=PYSCF_VERSION,
              model="conventional-RHF-frozen-point-charge-electrostatic-only",device="cpu",
              charge_model=em.mm_mol.charge_model,density_fitting=False,all_electron=True,
              angular_representation=ANGULAR_REPRESENTATION,
              mm_charge_charge_included=False,mm_mechanics_included=False,bohr_angstrom=BOHR_A,
              scf_conv_tol_hartree=SCF_TOL,electron_count=ne,ao_count=int(nao),
              actual_point_charges=observed,vacuum_scf=receipt0,embedded_scf=receipt,
              vacuum_embedded_occupied_overlap_min=align,native_vs_explicit_ao_potential_max_hartree=diff,
              vacuum_rhf_energy_hartree=ev,embedded_qm_plus_external_electrostatic_energy_hartree=et,
              embedded_internal_qm_energy_hartree=internal,electron_point_charge_interaction_hartree=ee,
              nuclear_point_charge_interaction_hartree=nuc,native_nuclear_shift_hartree=native_nuc,
              embedded_minus_vacuum_hartree=et-ev,
              vacuum_density_electron_point_charge_interaction_hartree=evpc,
              frozen_vacuum_density_energy_with_external_hartree=frozen,
              relaxation_from_frozen_density_hartree=et-frozen)
    try:
        if spec.get("gradients",False):
            contract=_gradient_contract()
            data[contract.FIELD]=contract.compute(spec,vac,em,p,data)
        verified=verify(spec,data)
        return (verified,mol,C) if return_state else verified
    except ValueError as exc:
        if spec.get("gradient_solver") and ("orbital curvature" in str(exc) or "occupied vacuum/embedded overlap" in str(exc)):
            raise EmbeddingError("E_NOCONV",str(exc)) from exc
        raise EmbeddingError("E_COMPUTE",str(exc)) from exc


def _worker(source,result):
    try:
        envelope={"ok":True,"data":_physical(normalize(_read(source)))}
    except ImportError:
        envelope={"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"PySCF point-charge backend is unavailable"}}
    except EmbeddingError as exc:
        envelope={"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        envelope={"ok":False,"error":{"code":"E_COMPUTE",
                    "message":("point-charge worker failed: "+type(exc).__name__+": "+str(exc))[:500]}}
    Path(result).write_bytes(_json(envelope))
    return 0 if envelope["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    if not sys.platform.startswith(("linux", "win")):
        raise EmbeddingError("E_USAGE","point-charge embedding is CPU only")
    if not _num(timeout) or not 1<=timeout<=180:
        raise EmbeddingError("E_USAGE","embedding timeout must be 1..180 seconds")
    try:
        spec=normalize(_read(task) if isinstance(task,(str,os.PathLike)) else task)
    except EmbeddingError:
        raise
    except (OSError,UnicodeError,ValueError) as exc:
        raise EmbeddingError("E_INPUT",str(exc)) from exc
    py=os.path.abspath(os.path.expanduser(os.fspath(
        pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    script=str(Path(__file__).absolute())
    with tempfile.TemporaryDirectory(prefix="molviz-embedding-") as folder:
        source,result,conf=(Path(folder)/name for name in ("request.json","worker.json","pyscf_config.py"))
        source.write_bytes(_json(spec))
        conf.write_text("# Use stock PySCF settings.\n",encoding="utf-8")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=folder,TMPDIR=folder,
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            proc=subprocess.run([py,"-I","-B",script,"--worker",str(source),str(result)],
                                cwd=folder,env=env,capture_output=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired as exc:
            raise EmbeddingError("E_TIMEOUT","embedding worker timed out") from exc
        except OSError as exc:
            raise EmbeddingError("E_ENGINE_MISSING","cannot execute selected PySCF Python") from exc
        try:
            envelope=_read(result,max_bytes=GENERAL_MAX_RECEIPT_BYTES if "gradient_solver" in spec else MAX_BYTES)
            if (not isinstance(envelope,dict) or type(envelope.get("ok")) is not bool
                    or (proc.returncode==0) is not envelope["ok"]):
                raise ValueError("embedding result and worker status conflict")
            if envelope["ok"]:
                return verify(spec,envelope.get("data"))
            err=envelope.get("error")
            if not isinstance(err,dict) or not isinstance(err.get("message"),str):
                raise ValueError("invalid embedding worker error receipt")
            code=err.get("code")
            raise EmbeddingError(code if code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE")
                                 else "E_COMPUTE",err["message"][:500])
        except EmbeddingError:
            raise
        except (OSError,UnicodeError,ValueError,TypeError) as exc:
            raise EmbeddingError("E_COMPUTE","embedding worker receipt refused: "+str(exc)) from exc


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal embedding worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
