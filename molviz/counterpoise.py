"""Explicit two-fragment Boys--Bernardi fixed-geometry RHF counterpoise."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = "molviz.rhf-counterpoise/1"
OUTPUT = "molviz.rhf-counterpoise-result/1"
VERSION = "2.15.1"
BOHR_A = 0.529177210903
TOL = 1e-11
Z = {"H": 1, "He": 2}
ROLES = ("dimer_AB", "monomer_A_own", "monomer_B_own",
         "monomer_A_dimer_basis", "monomer_B_dimer_basis")
# (number of primitives, single s contraction) for each shell of these families.
PRIMITIVES = {"sto-3g": (3,), "6-31g": (3, 1)}
MAX_JSON = 64 * 1024


class CounterpoiseError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _finite(x, cap=1e8):
    return type(x) in (float, int) and abs(x) <= cap


def _near(x, y, tol=2e-9):
    return _finite(x) and abs(x-y) <= tol


def _fail(message, code="E_USAGE"):
    raise CounterpoiseError(code, message)


def _unique(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError("duplicate counterpoise JSON key: " + k)
        obj[k] = v
    return obj


def _read(path):
    with open(path, "rb") as stream:
        raw = stream.read(MAX_JSON+1)
    if len(raw) > MAX_JSON:
        raise ValueError("counterpoise JSON exceeds 64 KiB")
    return json.loads(raw, object_pairs_hook=_unique)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def normalize(obj):
    if (not isinstance(obj, dict) or set(obj) != {"schema", "basis", "atoms", "fragments"}
            or obj["schema"] != INPUT or not isinstance(obj["basis"], str)
            or obj["basis"].lower() not in PRIMITIVES):
        _fail("counterpoise requires schema, built-in STO-3G/6-31G basis, atoms and fragments")
    fs = obj["fragments"]
    atoms = obj["atoms"]
    if not isinstance(atoms, list) or len(atoms) not in (2, 4):
        _fail("counterpoise currently requires He2 or two H2 fragments")
    if not isinstance(fs, dict) or set(fs) != {"A", "B"}:
        _fail("fragments requires A and B arrays of zero-based atom indices")
    if any(not isinstance(ids, list) or len(ids) != len(atoms)//2
           or any(type(i) is not int for i in ids) for ids in fs.values()):
        _fail("A and B must give exactly one He or two H indices each")
    if sorted(fs["A"]+fs["B"]) != list(range(len(atoms))):
        _fail("fragments must partition atom indices without repetition")
    symbol = "He" if len(atoms) == 2 else "H"
    coords = []
    for a in atoms:
        if (not isinstance(a, dict) or set(a) != {"symbol", "position_angstrom"}
                or a["symbol"] != symbol or not isinstance(a["position_angstrom"], list)
                or len(a["position_angstrom"]) != 3
                or not all(_finite(x, 25.) for x in a["position_angstrom"])):
            _fail("only explicit real He2 or H4 atom coordinates in Angstrom are supported")
        coords.append(dict(symbol=symbol, position_angstrom=[float(x) for x in a["position_angstrom"]]))
    for ids in fs.values():
        if len(ids) == 2 and not .55 <= math.dist(*(coords[i]["position_angstrom"] for i in ids)) <= 1.20:
            _fail("each H2 bond length must be 0.55..1.20 Angstrom")
    if any(not 1.4 <= math.dist(coords[i]["position_angstrom"],coords[j]["position_angstrom"]) <= 30.
           for i in fs["A"] for j in fs["B"]):
        _fail("interfragment pair distances must be 1.4..30 Angstrom")
    return dict(schema=INPUT, basis=obj["basis"].lower(), atoms=coords,
                fragments={k: sorted(v) for k, v in fs.items()})


def _plans(spec):
    all_ids = list(range(len(spec["atoms"])))
    a, b = spec["fragments"]["A"], spec["fragments"]["B"]
    return dict(zip(ROLES, ((all_ids, all_ids), (a, a), (b, b), (all_ids, a), (all_ids, b))))


def _nuclear(spec, ids):
    return math.fsum(BOHR_A * Z[spec["atoms"][i]["symbol"]]*Z[spec["atoms"][j]["symbol"]]
                     / math.dist(spec["atoms"][i]["position_angstrom"],
                                 spec["atoms"][j]["position_angstrom"])
                     for n, i in enumerate(ids) for j in ids[:n])


def _derived(e):
    bare = math.fsum([e["dimer_AB"], -e["monomer_A_own"], -e["monomer_B_own"]])
    corr = math.fsum([e["monomer_A_own"], e["monomer_B_own"],
                      -e["monomer_A_dimer_basis"], -e["monomer_B_dimer_basis"]])
    cp = math.fsum([e["dimer_AB"], -e["monomer_A_dimer_basis"], -e["monomer_B_dimer_basis"]])
    return dict(uncorrected_interaction_hartree=bare,
                bsse_correction_hartree=corr, counterpoise_interaction_hartree=cp)


def _header(spec):
    return dict(schema=OUTPUT, ok=True, request=spec,
                request_sha256=hashlib.sha256(_json(spec)).hexdigest(),
                pyscf_version=VERSION, device="cpu", method="conventional-all-electron-RHF",
                angular_representation="spherical", density_fitting=False, bohr_angstrom=BOHR_A,
                scf_conv_tol_hartree=TOL, energy_units="hartree",
                convention="Boys-Bernardi-fixed-unrelaxed-dyad-geometry",
                ghost_convention="basis-functions-only; exactly zero nuclear charge and no electrons added",
                gradients=False, optimized_geometry=False, dispersion_correction=False)


def verify(spec, data):
    if not isinstance(data, dict) or any(data.get(k) != v for k,v in _header(spec).items()):
        raise ValueError("counterpoise method, request, or unit receipt does not match")
    energies, audit = data.get("energies_hartree"), data.get("calculation_audits")
    if (not isinstance(energies, dict) or set(energies) != set(ROLES)
            or not isinstance(audit, dict) or set(audit) != set(ROLES)
            or not all(_finite(e) for e in energies.values())):
        raise ValueError("all five finite RHF energies and their audits are required")
    shells = {}
    n_shells = len(PRIMITIVES[spec["basis"]])
    for name, (active, real) in _plans(spec).items():
        r = audit[name]
        ne = sum(Z[spec["atoms"][i]["symbol"]] for i in real)
        refs = [Z[spec["atoms"][i]["symbol"]] if i in real else 0 for i in active]
        nao = len(active)*n_shells
        if (not isinstance(r, dict) or r.get("converged") is not True or r.get("electron_count") != ne
                or r.get("ao_count") != nao or r.get("nuclear_charges") != refs
                or r.get("real_atom_ids") != real or r.get("ao_centre_ids") != active
                or not _near(r.get("density_trace_electrons"), ne, 1e-7)
                or not _near(r.get("nuclear_repulsion_hartree"), _nuclear(spec, real), 2e-11)
                or not _finite(r.get("electronic_energy_hartree"))
                or not _near(energies[name],r["electronic_energy_hartree"]+r["nuclear_repulsion_hartree"])
                or r.get("n_occupied") != ne//2
                or not _finite(r.get("overlap_min_eigenvalue"))
                or r["overlap_min_eigenvalue"] < 1e-6):
            raise ValueError("counterpoise real nuclei, electrons, or energy audit missing: " + name)
        for key,tol in (("ao_overlap_vs_full_block_max",2e-10),
                        ("ao_kinetic_vs_full_block_max_hartree",2e-10),
                        ("hcore_vs_real_nuclei_max_hartree",3e-9),
                        ("frobenius_orbital_gradient",1e-7),
                        ("density_metric_idempotency_max",2e-8)):
            if not _finite(r.get(key)) or not 0 <= r[key] <= tol:
                raise ValueError("counterpoise invalid residual for " + name + ": " + key)
        gap = r.get("homo_lumo_gap_hartree")
        if ((nao == ne//2 and gap is not None)
                or (nao != ne//2 and (not _finite(gap) or gap < .03))):
            raise ValueError("counterpoise unsupported or undocumented RHF occupation gap: " + name)
        centre_audits = r.get("centres")
        if not isinstance(centre_audits, list) or len(centre_audits) != len(active):
            raise ValueError("counterpoise AO centre audit incomplete")
        for i, centre in zip(active, centre_audits):
            atom = spec["atoms"][i]
            xyz = centre.get("coordinates_bohr") if isinstance(centre, dict) else None
            if (not isinstance(xyz, list) or len(xyz)!=3 or centre.get("id")!=i
                    or centre.get("symbol") != atom["symbol"] or centre.get("ghost") is not (i not in real)
                    or type(centre.get("ghost")) is not bool
                    or any(not _near(x, y/BOHR_A, 1e-10) for x,y in zip(xyz,atom["position_angstrom"]))):
                raise ValueError("counterpoise centre geometry, element or ghost flag differs")
            found = centre.get("shells")
            if not isinstance(found,list) or len(found)!=n_shells:
                raise ValueError("counterpoise AO shell count differs")
            for sh,p in zip(found,PRIMITIVES[spec["basis"]]):
                if (not isinstance(sh,dict) or sh.get("angular")!=0 or sh.get("kappa")!=0
                        or not isinstance(sh.get("exponents"),list) or len(sh["exponents"])!=p
                        or not all(_finite(x) and x>0 for x in sh["exponents"])
                        or not isinstance(sh.get("coefficients"),list) or len(sh["coefficients"])!=p
                        or not all(_finite(x) for x in sh["coefficients"])):
                    raise ValueError("counterpoise recorded unsupported AO shell structure")
            if name == ROLES[0]:
                shells[i] = found
            elif found != shells[i]:
                raise ValueError("counterpoise ghost/monomer shell exponents or contractions differ from dimer")
    for fragment in ("A","B"):
        if energies["monomer_"+fragment+"_dimer_basis"] > energies["monomer_"+fragment+"_own"]+2e-8:
            raise ValueError("ghost extension raises the monomer energy; variational branch rejected")
    vals = _derived(energies)
    if (any(not _near(data.get(k),v,2e-11) for k,v in vals.items())
            or not _near(vals["counterpoise_interaction_hartree"],
                         vals["uncorrected_interaction_hartree"] + vals["bsse_correction_hartree"],2e-11)):
        raise ValueError("counterpoise interaction/BSSE energy arithmetic mismatch")
    return data


def _models(spec, gto):
    """Build five fixed geometries and independently verify actual AO operators (no SCF)."""
    import numpy as np
    pos = np.array([a["position_angstrom"] for a in spec["atoms"]])/BOHR_A
    identity = [a["symbol"] for a in spec["atoms"]]
    # Pass separate explicit, equal built-in basis definitions for real and ghost labels.
    basis = {label: gto.basis.load(spec["basis"],s)
             for s in set(identity) for label in (s, "ghost-"+s)}
    ref = None
    for name, (active,real) in _plans(spec).items():
        labels = [identity[i] if i in real else "ghost-"+identity[i] for i in active]
        mol = gto.M(atom=list(zip(labels,pos[active].tolist())), basis=basis, unit="Bohr",
                    spin=0, charge=0, symmetry=False, cart=False, max_memory=400,
                    verbose=0, parse_arg=False)
        nuclear = [Z[identity[i]] if i in real else 0 for i in active]
        if (mol.cart is not False or mol.ecp or mol.pseudo or mol.nelectron!=sum(nuclear)
                or mol.atom_charges().tolist() != nuclear or mol.natm!=len(active)
                or not np.allclose(mol.atom_coords(),pos[active],rtol=0,atol=1e-10)
                or not _near(float(mol.energy_nuc()),_nuclear(spec,real),2e-11)):
            _fail("native nuclear/basis model is not the requested counterpoise model", "E_COMPUTE")
        centre_audits = [dict(id=i,symbol=identity[i],ghost=i not in real,
                              coordinates_bohr=mol.atom_coord(k).tolist(),shells=[])
                         for k,i in enumerate(active)]
        # Verify libcint's spatial basis-owner table, not only atom strings.
        for sh in range(mol.nbas):
            k = mol.bas_atom(sh)
            if not 0<=k<len(active) or mol.bas_nctr(sh)!=1:
                _fail("invalid counterpoise shell owner/contraction", "E_COMPUTE")
            centre_audits[k]["shells"].append(dict(angular=mol.bas_angular(sh),kappa=mol.bas_kappa(sh),
                exponents=mol.bas_exp(sh).tolist(),coefficients=mol.bas_ctr_coeff(sh)[:,0].tolist()))
        ov = mol.intor_symmetric("int1e_ovlp")
        kin = mol.intor_symmetric("int1e_kin")
        if ref is None:
            ref = (ov,kin)
        n_shells = len(PRIMITIVES[spec["basis"]])
        inds = [i*n_shells+s for i in active for s in range(n_shells)]
        if mol.nao_nr()!=len(inds):
            _fail("unexpected number of counterpoise AOs", "E_COMPUTE")
        expected_v = np.zeros_like(ov)
        for i in real:
            with mol.with_rinv_origin(pos[i]):
                expected_v -= Z[identity[i]]*mol.intor_symmetric("int1e_rinv")
        native_v = mol.intor_symmetric("int1e_nuc")
        take = np.ix_(inds,inds)
        diff = lambda a,b: float(np.max(np.abs(a-b)))
        low = float(np.linalg.eigvalsh(ov)[0])
        errors = (diff(ov,ref[0][take]),diff(kin,ref[1][take]),diff(native_v,expected_v))
        if not (low>=1e-6 and errors[0]<=2e-10 and errors[1]<=2e-10 and errors[2]<=3e-9):
            _fail("ghost overlap/kinetic or real-only nuclear attraction did not verify", "E_COMPUTE")
        report = dict(centres=centre_audits,nuclear_charges=nuclear,real_atom_ids=real,
                      ao_centre_ids=active,electron_count=mol.nelectron,ao_count=mol.nao_nr(),
                      nuclear_repulsion_hartree=float(mol.energy_nuc()),overlap_min_eigenvalue=low,
                      ao_overlap_vs_full_block_max=errors[0],
                      ao_kinetic_vs_full_block_max_hartree=errors[1],
                      hcore_vs_real_nuclei_max_hartree=errors[2])
        yield name,mol,ov,kin+expected_v,report


def _physical(spec):
    import numpy as np
    import pyscf
    from pyscf import gto, scf
    from pyscf.scf.hf import RHF
    if pyscf.__version__ != VERSION:
        _fail("counterpoise requires PySCF "+VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    energies, audits = {}, {}
    for name,mol,ov,h,receipt in _models(spec,gto):
        mf = scf.RHF(mol)
        if type(mf) is not RHF or getattr(mf,"with_df",None) is not None:
            _fail("conventional RHF backend was not selected","E_COMPUTE")
        mf.chkfile = None
        mf.conv_tol,mf.conv_tol_grad,mf.max_cycle = TOL,1e-8,100
        # One-electron core guess avoids SAD semantics for basis-only atoms.
        mf.init_guess = "1e"
        native = float(mf.kernel())
        occ,eps = np.asarray(mf.mo_occ),np.asarray(mf.mo_energy)
        if (not mf.converged or not np.isfinite(native) or occ.shape!=eps.shape
                or occ.shape!=(mol.nao_nr(),) or np.iscomplexobj(eps) or not np.isfinite(eps).all()
                or not np.isin(occ,[0,2]).all() or occ.sum()!=mol.nelectron):
            _fail("counterpoise restricted SCF failed at "+name,"E_NOCONV")
        p = mf.make_rdm1()
        if np.iscomplexobj(p) or not np.isfinite(p).all():
            _fail("invalid density at "+name,"E_NOCONV")
        j,k = mf.get_jk(mol,p)
        e = float(np.einsum("ij,ji->",p,h+.5*(j-.5*k)))
        residual = float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        gap = float(eps[occ==0].min()-eps[occ==2].max()) if np.any(occ==0) else None
        err = float(np.max(np.abs(p@ov@p-2*p)))
        if (not _near(native,e+receipt["nuclear_repulsion_hartree"])
                or not 0<=residual<=1e-7 or not 0<=err<=2e-8
                or (gap is not None and gap<.03)):
            _fail("counterpoise RHF energy, occupations or stability guard failed at "+name,"E_NOCONV")
        receipt.update(converged=True,electronic_energy_hartree=e,n_occupied=int((occ==2).sum()),
                       density_trace_electrons=float(np.trace(p@ov)),
                       density_metric_idempotency_max=err,frobenius_orbital_gradient=residual,
                       homo_lumo_gap_hartree=gap)
        energies[name],audits[name] = native,receipt
    return verify(spec,dict(_header(spec),energies_hartree=energies,calculation_audits=audits,
                            **_derived(energies)))


def _worker(source, output):
    try:
        envelope = dict(ok=True,data=_physical(normalize(_read(source))))
    except ImportError:
        envelope = dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="PySCF counterpoise backend unavailable"))
    except CounterpoiseError as exc:
        envelope = dict(ok=False,error=dict(code=exc.code,message=str(exc)[:500]))
    except Exception as exc:
        envelope = dict(ok=False,error=dict(code="E_COMPUTE",
            message=("counterpoise computation failed: "+type(exc).__name__+": "+str(exc))[:500]))
    Path(output).write_bytes(_json(envelope))
    return 0 if envelope["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    if not sys.platform.startswith(("linux", "win")) or not _finite(timeout) or not 1<=timeout<=180:
        _fail("counterpoise requires CPU with a timeout in 1..180 seconds")
    try:
        spec = normalize(_read(task) if isinstance(task,(str,os.PathLike)) else task)
    except CounterpoiseError:
        raise
    except (OSError,ValueError,TypeError) as exc:
        _fail(str(exc),"E_INPUT")
    from .standalone_backend import pyscf_executable
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, ValueError, TypeError):
        _fail("cannot execute selected counterpoise PySCF interpreter","E_ENGINE_MISSING")
    with tempfile.TemporaryDirectory(prefix="molviz-counterpoise-") as td:
        directory = Path(td)
        source,output,conf = [directory/n for n in ("request.json","worker.json","pyscf_config.py")]
        source.write_bytes(_json(spec))
        conf.write_text("# stock PySCF settings\n",encoding="ascii")
        env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                   PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=td,TMPDIR=td)
        try:
            worker = subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),
                                     "--worker",str(source),str(output)],
                                    cwd=td,env=env,timeout=timeout,capture_output=True,check=False)
        except subprocess.TimeoutExpired:
            _fail("counterpoise worker timed out","E_TIMEOUT")
        except OSError:
            _fail("cannot execute selected counterpoise PySCF interpreter","E_ENGINE_MISSING")
        try:
            envelope = _read(output)
            if (not isinstance(envelope,dict) or type(envelope.get("ok")) is not bool
                    or envelope["ok"] != (worker.returncode==0)):
                raise ValueError("counterpoise worker status and receipt conflict")
            if envelope["ok"]:
                return verify(spec,envelope.get("data"))
            error = envelope.get("error")
            if not isinstance(error,dict) or not isinstance(error.get("message"),str):
                raise ValueError("unreadable counterpoise worker error receipt")
            code = error.get("code")
            _fail(error["message"][:500],code if code in
                  ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE") else "E_COMPUTE")
        except CounterpoiseError:
            raise
        except (OSError,ValueError,TypeError) as exc:
            _fail("counterpoise worker receipt refused: "+str(exc),"E_COMPUTE")


if __name__ == "__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal counterpoise worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
