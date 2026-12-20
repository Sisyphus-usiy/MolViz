"""Narrow, opt-in Linux periodic PBE SP, isolated from molecular job semantics.

The outer API owns validation and process lifetime. This same file also runs as
the standalone worker under an explicitly selected PySCF Python (-I -B).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT_SCHEMA = "molviz.pbc-pbe-sp/1"
RESULT_SCHEMA = "molviz.pbc-pbe-sp-result/1"
CORE = {"H": 1, "He": 2, "C": 4, "N": 5, "O": 6, "F": 7, "Ne": 8, "Si": 4, "Ar": 8}
BASIS = "gth-dzvp"
PYSCF_VERSION = "2.15.1"
PRECISION = 1e-8
SCF_TOL = 1e-9
SCF_GRAD_TOL = 1e-6
BOHR_ANGSTROM = 0.52917721092
MAX_BYTES = 128 * 1024
_MESH_LIMIT = 200_000
_ARGB = frozenset(("schema", "cell_angstrom", "atoms", "mesh", "basis", "pseudopotentials",
                   "dimension", "method", "charge", "multiplicity", "kpoint"))


class PBCError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _finite(x, limit=1e12):
    return type(x) in (int, float) and abs(x) <= limit


def _numbers(xs, count):
    return isinstance(xs,list) and len(xs) == count and all(_finite(x) for x in xs)


def _canonical(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(",",":")).encode("ascii")


def _digest(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _read_json(path):
    with open(path,"rb") as stream:
        payload = stream.read(MAX_BYTES+1)
    if len(payload) > MAX_BYTES:
        raise ValueError("PBC JSON exceeds size limit")
    return json.loads(payload, object_pairs_hook=_unique_pairs)


def normalize(obj):
    """Strict small, declared Gamma-point RKS/PBE/GTH model; no inferred inputs."""
    if not isinstance(obj, dict) or set(obj) != _ARGB:
        raise PBCError("E_USAGE", "PBC task requires exactly these keys: " + ", ".join(sorted(_ARGB)))
    if (obj["schema"] != INPUT_SCHEMA or obj["method"] != "PBE"
            or type(obj["dimension"]) is not int or obj["dimension"] != 3
            or type(obj["charge"]) is not int or obj["charge"] != 0
            or type(obj["multiplicity"]) is not int or obj["multiplicity"] != 1
            or not _numbers(obj["kpoint"],3) or obj["kpoint"] != [0,0,0]):
        raise PBCError("E_USAGE", "PBC SP accepts only explicit neutral singlet 3D PBE at Gamma")
    abc = obj["cell_angstrom"]
    mesh = obj["mesh"]
    if not (_numbers(abc,3) and all(3. <= x <= 24. for x in abc)):
        raise PBCError("E_USAGE", "cell_angstrom must be three orthorhombic lengths in [3,24]")
    if not (isinstance(mesh,list) and len(mesh) == 3
            and all(type(n) is int and 11 <= n <= 63 and n % 2 == 1 for n in mesh)
            and math.prod(mesh) <= _MESH_LIMIT):
        raise PBCError("E_USAGE", "specify an odd 11..63 FFT/XC mesh for all axes (at most 200000 points)")
    atoms = obj["atoms"]
    if not isinstance(atoms,list) or not 1 <= len(atoms) <= 8:
        raise PBCError("E_USAGE", "PBC SP accepts 1..8 atoms")
    positions, symbols = [], []
    for row in atoms:
        if (not isinstance(row,dict) or set(row) != {"symbol","fractional"}
                or not isinstance(row["symbol"],str) or row["symbol"] not in CORE
                or not _numbers(row["fractional"],3) or not all(0 <= x < 1 for x in row["fractional"])):
            raise PBCError("E_USAGE", "supported element symbol and three fractional coordinates in [0,1) required")
        symbols.append(row["symbol"])
        pos = [float(x) for x in row["fractional"]]
        if any(math.hypot(*(min(abs(u-v),1-abs(u-v))*a for u,v,a in zip(pos,old,abc))) < .5
               for old in positions):
            raise PBCError("E_USAGE", "atoms within 0.5 Å including minimum-image overlap")
        positions.append(pos)
    basis, pp = obj["basis"], obj["pseudopotentials"]
    species = set(symbols)
    if (not isinstance(basis,dict) or set(basis) != species
            or any(basis[s] != BASIS for s in species)):
        raise PBCError("E_USAGE", "explicit per-species gth-dzvp basis required")
    if (not isinstance(pp,dict) or set(pp) != species
            or any(pp[s] != "gth-pbe-q%d" % CORE[s] for s in species)):
        raise PBCError("E_USAGE", "explicit per-species gth-pbe-qN pseudopotential with pinned valence required")
    if sum(CORE[s] for s in symbols) % 2:
        raise PBCError("E_USAGE", "the neutral periodic cell has an odd valence-electron count")
    return dict(obj,cell_angstrom=[float(x) for x in abc],
                atoms=[dict(symbol=s,fractional=r) for s,r in zip(symbols,positions)],
                mesh=list(mesh),basis=dict(basis),pseudopotentials=dict(pp),kpoint=[0.,0.,0.])


def _table_ao_count(shells):
    if not isinstance(shells,list) or not shells:
        raise ValueError("missing declared basis shells")
    count = 0
    for sh in shells:
        if (not isinstance(sh,list) or len(sh) < 2 or type(sh[0]) is not int
                or not 0 <= sh[0] <= 5 or not isinstance(sh[1],list) or len(sh[1]) < 2):
            raise ValueError("invalid GTH basis shell evidence")
        contractions = len(sh[1])-1
        if any(not _numbers(prim,contractions+1) or prim[0] <= 0 for prim in sh[1:]):
            raise ValueError("invalid GTH basis primitive evidence")
        count += (2*sh[0]+1)*contractions
    return count


def verify(spec, data, python_version=PYSCF_VERSION):
    """Check electronic/model provenance before showing any periodic energy."""
    if (not isinstance(data,dict) or data.get("schema") != RESULT_SCHEMA or data.get("ok") is not True
            or data.get("request_sha256") != _digest(spec) or data.get("request") != spec
            or data.get("pyscf_version") != python_version
            or data.get("converged") is not True or data.get("device") != "cpu"
            or data.get("solver") != "periodic-single-kpoint-RKS"
            or data.get("xc") != "PBE" or data.get("df") != "FFTDF"
            or data.get("xc_grid") != "UniformGrids"
            or data.get("cell_dimension") != 3 or data.get("cell_charge") != 0
            or data.get("cell_spin") != 0 or data.get("kpoint_scaled") != [0.,0.,0.]
            or data.get("cell_precision") != PRECISION or data.get("scf_conv_tol") != SCF_TOL
            or any(data.get(k) != spec["mesh"] for k in ("cell_mesh","fft_mesh","xc_mesh"))):
        raise ValueError("missing or incompatible Gamma PBE worker provenance")
    abc = spec["cell_angstrom"]
    lattice = data.get("cell_vectors_angstrom")
    atoms = data.get("atom_positions_angstrom")
    symbols = [row["symbol"] for row in spec["atoms"]]
    if (not isinstance(lattice,list) or len(lattice) != 3
            or any(not _numbers(row,3) or any(abs(x-(abc[i] if i == j else 0.)) > 2e-8
                    for j,x in enumerate(row)) for i,row in enumerate(lattice))
            or data.get("atom_symbols") != symbols or not isinstance(atoms,list) or len(atoms) != len(symbols)
            or any(not _numbers(row,3) or any(abs(x-t*a) > 2e-8
                    for x,t,a in zip(row,spec_row["fractional"],abc))
                    for row,spec_row in zip(atoms,spec["atoms"]))):
        raise ValueError("actual periodic geometry differs from requested cell")
    tables = data.get("resolved_gth_tables")
    if not isinstance(tables,dict) or set(tables) != set(symbols):
        raise ValueError("missing per-species verified GTH tables")
    nbas = {}
    for sym, record in tables.items():
        if (not isinstance(record,dict)
                or record.get("basis_name") != BASIS or record.get("pseudo_name") != spec["pseudopotentials"][sym]):
            raise ValueError("resolved periodic basis or pseudopotential has wrong label")
        shells, pp = record.get("basis_shells"), record.get("pseudo_parameters")
        nbas[sym] = _table_ao_count(shells)
        if (not isinstance(pp,list) or len(pp) < 5 or not isinstance(pp[0],list)
                or not pp[0] or any(type(x) is not int or x < 0 for x in pp[0])
                or sum(pp[0]) != CORE[sym]
                or record.get("table_sha256") != _digest([shells,pp])):
            raise ValueError("resolved GTH pseudopotential valence or table digest is invalid")
    valence = [CORE[s] for s in symbols]
    ne = sum(valence)
    nao = data.get("nao")
    if (type(nao) is not int or not ne//2 < nao <= 60 or nao != sum(nbas[s] for s in symbols)
            or type(data.get("valence_electrons")) is not int or data["valence_electrons"] != ne
            or data.get("ionic_valence_charges") != valence or data.get("occupation_sum") != ne):
        raise ValueError("invalid periodic AO/electron/occupation receipt")
    trace = data.get("ao_density_electrons")
    integrated = data.get("uniform_grid_electrons")
    grad = data.get("orbital_gradient_norm")
    gap = data.get("gamma_homo_lumo_hartree")
    overlap = data.get("ao_overlap_min_eigenvalue")
    if (not all(_finite(x) for x in (trace,integrated,grad,gap,overlap))
            or abs(trace-ne) > 1e-6 or abs(integrated-ne) > 2e-3*max(1,ne)
            or not 0 <= grad <= 1e-5 or gap <= 1e-5 or overlap <= 1e-8):
        raise ValueError("periodic SCF/grid quality failed; inspect cell and refine mesh")
    e = data.get("energy_hartree_per_cell")
    comp = data.get("energy_components_hartree")
    if (not _finite(e) or not isinstance(comp,dict)
            or set(comp) != {"one_electron","hartree_coulomb","pbe_xc","ionic_ewald"}
            or not all(_finite(x) for x in comp.values())
            or not math.isclose(e,math.fsum(comp.values()),abs_tol=2e-8,rel_tol=0)):
        raise ValueError("periodic energy terms do not reconstruct the total")
    return data


def _plain(obj):
    """Copy only sequence/scalar parameters from PySCF's known table types."""
    if isinstance(obj,(list,tuple)):
        return [_plain(x) for x in obj]
    if type(obj) in (str,int,float,bool) or obj is None:
        return obj
    return _plain(obj.tolist())


def _physical(spec):
    import numpy as np
    import pyscf
    from pyscf.pbc import df, dft, gto
    from pyscf.pbc.dft.gen_grid import UniformGrids
    from pyscf.pbc.dft.rks import RKS
    from pyscf.pbc.gto import basis, pseudo
    from pyscf.lib import param

    if pyscf.__version__ != PYSCF_VERSION:
        raise PBCError("E_ENGINE_MISSING", "this PBC candidate requires PySCF " + PYSCF_VERSION)
    pyscf.lib.num_threads(1)
    lattice = np.diag(spec["cell_angstrom"])
    syms = [row["symbol"] for row in spec["atoms"]]
    pos = np.asarray([row["fractional"] for row in spec["atoms"]]) @ lattice
    shells, ion = {}, {}
    for sym in sorted(set(syms)):
        shells[sym] = basis.load(spec["basis"][sym],sym)
        ion[sym] = pseudo.load(spec["pseudopotentials"][sym],sym)
        if sum(ion[sym][0]) != CORE[sym]:
            raise PBCError("E_INPUT", "pseudopotential valence mismatch for " + sym)
    cell = gto.Cell()
    cell.unit = "Angstrom"
    cell.a = lattice
    cell.atom = [(sym,row.tolist()) for sym,row in zip(syms,pos)]
    cell.basis = shells
    cell.pseudo = ion
    cell.dimension, cell.charge, cell.spin = 3,0,0
    cell.mesh = np.asarray(spec["mesh"],dtype=int)
    cell.cart = cell.symmetry = False
    cell.exp_to_discard = None
    cell.precision, cell.max_memory, cell.verbose = PRECISION, 550, 0
    cell.build()
    ne, nao = int(cell.nelectron), int(cell.nao_nr())
    if not 0 < ne//2 < nao <= 60:
        raise PBCError("E_USAGE", "PBC requires occupied and virtual orbitals in at most 60 spherical AOs")

    mf = dft.RKS(cell,kpt=np.zeros(3),xc="PBE",exxdiv=None)
    if type(mf) is not RKS:
        raise PBCError("E_COMPUTE", "periodic restricted single-k-point solver was not selected")
    mf.with_df = df.FFTDF(cell,kpts=np.zeros((1,3)))
    mf.with_df.mesh = cell.mesh.copy()
    mf.grids = UniformGrids(cell)
    mf.grids.mesh = cell.mesh.copy()
    mf.small_rho_cutoff = 0.
    mf.nlc = ""
    mf.chkfile = None
    mf.max_cycle = 100
    mf.conv_tol, mf.conv_tol_grad = SCF_TOL,SCF_GRAD_TOL
    e = mf.kernel()
    if not mf.converged or not np.isfinite(e):
        raise PBCError("E_NOCONV", "periodic PBE SCF did not converge")
    occ = np.asarray(mf.mo_occ)
    eps = np.asarray(mf.mo_energy)
    if (occ.shape != (nao,) or eps.shape != (nao,) or np.iscomplexobj(eps) or not np.isfinite(eps).all()
            or not np.isin(occ,[0,2]).all() or not (occ==0).any() or not (occ==2).any()):
        raise PBCError("E_NOCONV", "periodic restricted occupations or orbital energies were not verified")
    dm = np.asarray(mf.make_rdm1())
    s = np.asarray(mf.get_ovlp())
    density_charge = np.trace(dm @ s)
    rho = np.asarray(mf.get_rho(dm=dm))
    charge_grid = np.dot(rho, mf.grids.weights)
    if (abs(density_charge.imag) > 1e-9 or abs(charge_grid.imag) > 1e-9
            or not np.isfinite(rho).all() or rho.shape != (math.prod(spec["mesh"]),)):
        raise PBCError("E_COMPUTE", "periodic charge density did not match the explicit grid")
    summary = mf.scf_summary
    comp = {"one_electron":float(summary["e1"]),"hartree_coulomb":float(summary["coul"]),
            "pbe_xc":float(summary["exc"]),"ionic_ewald":float(summary["nuc"])}
    tables = {}
    for sym in sorted(set(syms)):
        basis_raw = _plain(cell._basis[sym])
        pseudo_raw = _plain(cell._pseudo[sym])
        tables[sym] = dict(basis_name=spec["basis"][sym],pseudo_name=spec["pseudopotentials"][sym],
                           basis_shells=basis_raw,pseudo_parameters=pseudo_raw,
                           table_sha256=_digest([basis_raw,pseudo_raw]))
    record = dict(schema=RESULT_SCHEMA, ok=True, request=spec, request_sha256=_digest(spec),
                  pyscf_version=pyscf.__version__, converged=bool(mf.converged), device="cpu",
                  solver="periodic-single-kpoint-RKS", xc=mf.xc,
                  df=type(mf.with_df).__name__, xc_grid=type(mf.grids).__name__,
                  cell_dimension=int(cell.dimension),cell_charge=int(cell.charge),cell_spin=int(cell.spin),
                  cell_vectors_angstrom=(cell.lattice_vectors()*param.BOHR).tolist(),
                  atom_positions_angstrom=(cell.atom_coords()*param.BOHR).tolist(),
                  atom_symbols=[cell.atom_pure_symbol(i) for i in range(cell.natm)],
                  cell_mesh=cell.mesh.tolist(),fft_mesh=mf.with_df.mesh.tolist(),
                  xc_mesh=mf.grids.mesh.tolist(),kpoint_scaled=cell.get_scaled_kpts(mf.kpt).tolist(),
                  cell_precision=float(cell.precision),scf_conv_tol=float(mf.conv_tol),
                  nao=nao,valence_electrons=ne,ionic_valence_charges=cell.atom_charges().astype(int).tolist(),
                  occupation_sum=float(occ.sum()),ao_density_electrons=float(density_charge.real),
                  uniform_grid_electrons=float(charge_grid.real),
                  orbital_gradient_norm=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ))),
                  gamma_homo_lumo_hartree=float(eps[occ==0].min()-eps[occ==2].max()),
                  ao_overlap_min_eigenvalue=float(np.linalg.eigvalsh(s).min()),
                  energy_hartree_per_cell=float(e),energy_components_hartree=comp,resolved_gth_tables=tables)
    try:
        return verify(spec,record)
    except ValueError as exc:
        raise PBCError("E_COMPUTE", str(exc)) from exc


def _worker(request_path, output_path):
    try:
        record = _physical(normalize(_read_json(request_path)))
        envelope = {"ok":True,"data":record}
    except ImportError:
        envelope = {"ok":False,"error":{"code":"E_ENGINE_MISSING",
                    "message":"selected Python lacks PySCF PBC dependencies"}}
    except PBCError as exc:
        envelope = {"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        envelope = {"ok":False,"error":{"code":"E_COMPUTE",
                    "message":("periodic PySCF worker failed: "+type(exc).__name__+": "+str(exc))[:500]}}
    Path(output_path).write_bytes(_canonical(envelope))
    return 0 if envelope["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    if not sys.platform.startswith(("linux", "win")):
        raise PBCError("E_USAGE", "this PBC SP feature is CPU only")
    if not _finite(timeout) or not 1 <= timeout <= 180:
        raise PBCError("E_USAGE", "PBC SP timeout must be 1..180 seconds")
    try:
        if isinstance(task,(str,os.PathLike)):
            task = _read_json(task)
        spec = normalize(task)
    except (OSError,UnicodeError,ValueError) as exc:
        if isinstance(exc,PBCError):
            raise
        raise PBCError("E_INPUT", str(exc)) from exc
    # Preserve venv interpreter identity (do not resolve symlinks).
    interpreter = os.path.abspath(os.path.expanduser(os.fspath(
        pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    script = str(Path(__file__).absolute())
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="molviz-pbc-sp-") as root:
        source, result = Path(root)/"request.json", Path(root)/"worker.json"
        source.write_bytes(_canonical(spec))
        config = Path(root)/"pyscf_config.py"
        config.write_text("# Pin this standalone worker to stock PySCF defaults.\n",encoding="utf-8")
        env.update(PYSCF_CONFIG_FILE=str(config),PYSCF_TMPDIR=root,TMPDIR=root)
        try:
            proc = subprocess.run([interpreter,"-I","-B",script,"--worker",str(source),str(result)],
                                  capture_output=True, cwd=root, env=env, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise PBCError("E_TIMEOUT", "periodic worker exceeded timeout") from exc
        except OSError as exc:
            raise PBCError("E_ENGINE_MISSING", "cannot execute the selected PySCF Python") from exc
        try:
            envelope = _read_json(result)
            if (not isinstance(envelope,dict) or type(envelope.get("ok")) is not bool
                    or (proc.returncode == 0) is not envelope["ok"]):
                raise ValueError("worker exit and success receipt are inconsistent")
            if envelope["ok"]:
                return verify(spec,envelope.get("data"))
            error = envelope.get("error")
            if not isinstance(error,dict) or not isinstance(error.get("message"),str):
                raise ValueError("invalid periodic worker error receipt")
            code = error.get("code")
            raise PBCError(code if code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE")
                           else "E_COMPUTE",error["message"][:500])
        except PBCError:
            raise
        except (OSError,UnicodeError,ValueError,TypeError) as exc:
            raise PBCError("E_COMPUTE", "invalid periodic worker response: " + str(exc)) from exc


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("internal PBC worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
