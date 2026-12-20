"""Bounded real below-first-pole clamped-nuclei RHF/TDHF polarizability."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

if __package__:
    from .pyscf_source_id import source_sha256
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pyscf_source_id import source_sha256

INPUT = "molviz.rhf-tdhf-dynamic-polarizability-task/1"
OUTPUT = "molviz.rhf-tdhf-dynamic-polarizability-result/1"
PIN = "2.15.1"
BOHR_A = 0.529177210903
RHF_SHA = "2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738"
MAX_ATOMS, MAX_AO, MAX_DIM = 6, 36, 180
POLE_FRACTION = .8
CURV_MIN, GAP_MIN, COND_MAX = 1e-4, .02, 1e6
OP_TOL, ORB_TOL = 1e-9, 3e-8
Z = {s: i for i, s in enumerate("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split(), 1)}
SIZES = {"sto-3g": (1,)*2+(5,)*8+(9,)*8, "6-31g": (2,)*2+(9,)*8+(13,)*8,
         "cc-pvdz": (5,)*2+(14,)*8+(18,)*8}
ERR_CODES = ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING", "E_COMPUTE", "E_NOCONV", "E_TIMEOUT")


class DynamicPolarizabilityError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def require(valid, message, code="E_COMPUTE"):
    if not valid:
        raise DynamicPolarizabilityError(code, message)


def _finite(x):
    return type(x) in (int, float) and abs(x) <= 1e100 and math.isfinite(x)


def _keys(x, keys):
    return type(x) is dict and set(x) == set(keys)


def _vector(x, n):
    return type(x) is list and len(x) == n and all(map(_finite, x))


def _json(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False, sort_keys=True).encode("utf-8")


def _digest(x):
    return hashlib.sha256(_json(x)).hexdigest()


def _read(path, nmax, *, private=False):
    flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
             | (getattr(os, "O_NOFOLLOW", 0) if private else 0))
    with os.fdopen(os.open(path, flags), "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > nmax:
            raise ValueError("JSON must be a bounded regular file")
        raw = f.read(nmax+1)
    if len(raw) > nmax:
        raise ValueError("JSON exceeds allowed size")
    # Depth is capped before the recursive decoder. Quoted brackets are data.
    depth = 0
    quoted = escaped = False
    for c in raw:
        if quoted:
            if escaped:
                escaped = False
            elif c == 92:
                escaped = True
            elif c == 34:
                quoted = False
        elif c == 34:
            quoted = True
        elif c in (91, 123):
            depth += 1
            if depth > 24:
                raise ValueError("JSON nesting exceeds allowed size")
        elif c in (93, 125):
            depth -= 1
    def pairs(xs):
        d = dict(xs)
        if len(d) != len(xs):
            raise ValueError("duplicate JSON keys")
        return d
    def number(t):
        if len(t) > 80:
            raise ValueError("number literal too long")
        v = float(t)
        if not _finite(v):
            raise ValueError("nonfinite or oversized number")
        return v
    def integer(t):
        if len(t) > 80:
            raise ValueError("integer literal too long")
        return int(t)
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=number,
                      parse_float=number, parse_int=integer)


def _counts(spec):
    z = [Z[row["symbol"]] for row in spec["atoms"]]
    ao = [SIZES[spec["basis"]][i-1] for i in z]
    n, ne = sum(ao), sum(z)
    return z, ao, n, ne, (ne//2)*(n-ne//2)


def normalize(value):
    require(_keys(value, ("schema", "basis", "atoms", "photon_energies_hartree"))
            and value["schema"] == INPUT and type(value["basis"]) is str
            and value["basis"].strip().lower() in SIZES,
            "expected dynamic-polarizability schema, real RHF basis and photon energies in hartree", "E_USAGE")
    atoms = value["atoms"]
    require(type(atoms) is list and 1 <= len(atoms) <= MAX_ATOMS,
            "supply 1–6 all-electron H–Ar centres", "E_USAGE")
    cleaned = []
    for row in atoms:
        require(_keys(row, ("symbol", "position_angstrom")) and type(row["symbol"]) is str
                and row["symbol"] in Z and _vector(row["position_angstrom"], 3)
                and max(map(abs, row["position_angstrom"])) <= 25,
                "supply genuine H–Ar symbols and finite positions within ±25 Å", "E_USAGE")
        cleaned.append({"symbol": row["symbol"], "position_angstrom": list(map(float, row["position_angstrom"]))})
    r = [row["position_angstrom"] for row in cleaned]
    require(all(math.dist(u, v) >= .45 for i, u in enumerate(r) for v in r[:i]),
            "nuclear centres must be at least 0.45 Å apart", "E_USAGE")
    omega = value["photon_energies_hartree"]
    require(type(omega) is list and 1 <= len(omega) <= 8 and all(_finite(x) and 0 <= x <= 1 for x in omega)
            and all(a < b for a, b in zip(omega, omega[1:])),
            "supply 1–8 strictly increasing photon energies in [0,1] hartree", "E_USAGE")
    spec = dict(schema=INPUT, basis=value["basis"].strip().lower(),
                atoms=cleaned, photon_energies_hartree=[0. if x == 0 else float(x) for x in omega])
    _, _, n, ne, d = _counts(spec)
    require(0 < ne//2 < n <= MAX_AO and ne % 2 == 0 and 0 < d <= MAX_DIM,
            "neutral RHF singlet requires occupied and virtual orbitals, ≤36 spherical AOs and ≤180 rotations",
            "E_USAGE")
    return spec


def _header(spec):
    _, _, n, ne, d = _counts(spec)
    return dict(schema=OUTPUT, ok=True, request=spec, request_sha256=_digest(spec),
                pyscf_version=PIN, native_rhf_source_sha256=RHF_SHA,
                device="cpu", method="conventional-all-electron-neutral-singlet-RHF/full-singlet-TDHF",
                angular_representation="spherical", fixed_nuclei=True, real_undamped=True,
                tensor_units="e^2*bohr^2/hartree", photon_energy_units="hartree (hbar*angular-frequency)",
                bohr_angstrom=BOHR_A, maximum_fraction_of_first_pole=POLE_FRACTION,
                n_ao=n, n_electrons=ne, n_occupied=ne//2, dimension=d)


def _spectrum_tensor(energies, residues, w):
    den = [(p-w)*(p+w) for p in energies]
    return [[4*math.fsum(r[a]*r[b]/q for r, q in zip(residues, den)) for b in range(3)] for a in range(3)]


def _diff(A, B):
    return max(abs(u-v) for a, b in zip(A, B) for u, v in zip(a, b))


def verify(spec, data):
    spec = normalize(spec)
    header = _header(spec)
    require(_keys(data, (*header, "reference", "response", "tensors")), "incomplete dynamic response")
    for k, v in header.items():
        require(type(data[k]) is type(v) and _json(data[k]) == _json(v),
                "result differs from the normalized method, units or task: "+k)
    ref = data["reference"]
    caps = dict(canonical_metric_orthogonality_max=ORB_TOL, density_metric_idempotency_max=ORB_TOL,
                density_electron_error=ORB_TOL, canonical_fock_residual_hartree=ORB_TOL,
                coordinate_dipole_translation_error=ORB_TOL)
    require(_keys(ref, (*caps, "converged", "energy_hartree", "overlap_min_eigenvalue",
                       "canonical_gap_hartree", "origin_bohr")), "incomplete canonical RHF receipt")
    require(ref["converged"] is True and _finite(ref["energy_hartree"])
            and all(_finite(ref[k]) and 0 <= ref[k] <= v for k, v in caps.items())
            and _finite(ref["overlap_min_eigenvalue"]) and 1e-6 <= ref["overlap_min_eigenvalue"] <= 1+2e-10
            and _finite(ref["canonical_gap_hartree"]) and ref["canonical_gap_hartree"] >= GAP_MIN
            and _vector(ref["origin_bohr"], 3), "closed-shell RHF orbitals do not satisfy scope")
    expected = [math.fsum(r["position_angstrom"][k] for r in spec["atoms"])/len(spec["atoms"])/BOHR_A
                for k in range(3)]
    require(math.dist(ref["origin_bohr"], expected) < 5e-10, "dipole origin does not match the model")
    audit = data["response"]
    ops = ("singlet_A_plus_B", "A_minus_B", "triplet_A_plus_B")
    require(_keys(audit, ("operator_bounds_hartree", "max_raw_operator_asymmetry_hartree",
                          "singlet_poles_hartree", "casida_dipole_projections", "first_pole_hartree",
                          "photon_energy_ceiling_hartree", "casida_spectral_residual_hartree_squared",
                          "max_casida_condition_number")), "incomplete response operator evidence")
    require(_keys(audit["operator_bounds_hartree"], ops), "missing singlet/triplet stability sectors")
    for v in audit["operator_bounds_hartree"].values():
        require(_vector(v, 2) and CURV_MIN <= v[0] <= v[1] and v[1]/v[0] <= COND_MAX,
                "unqualified RHF curvature operator")
    for k, cap in (("max_raw_operator_asymmetry_hartree", OP_TOL),
                   ("casida_spectral_residual_hartree_squared", 1e-8)):
        require(_finite(audit[k]) and 0 <= audit[k] <= cap, "invalid operator/spectrum residual")
    d = header["dimension"]
    p, v = audit["singlet_poles_hartree"], audit["casida_dipole_projections"]
    require(_vector(p, d) and p[0] >= CURV_MIN and p == sorted(p)
            and type(v) is list and len(v) == d and all(_vector(row, 3) for row in v),
            "incomplete full singlet pole/transition list")
    require(audit["first_pole_hartree"] == p[0] and
            audit["photon_energy_ceiling_hartree"] == POLE_FRACTION*p[0],
            "inconsistent first pole/detuning")
    ws = spec["photon_energies_hartree"]
    require(ws[-1] <= POLE_FRACTION*p[0], "the requested photon energy is too close to or above the first TDHF pole")
    cond = (p[-1]**2-ws[-1]**2)/(p[0]**2-ws[-1]**2)
    require(_finite(audit["max_casida_condition_number"]) and 1 <= cond <= COND_MAX
            and abs(audit["max_casida_condition_number"]-cond) <= 2e-11*cond,
            "near-singular shifted Casida response")
    require(type(data["tensors"]) is list and len(data["tensors"]) == len(ws), "wrong frequency sequence")
    for w, row in zip(ws, data["tensors"]):
        require(_keys(row, ("photon_energy_hartree", "alpha_au", "mean_alpha_au",
                            "linear_residual_max", "block_equation_residual_max"))
                and type(row["photon_energy_hartree"]) is float and row["photon_energy_hartree"] == w
                and type(row["alpha_au"]) is list and len(row["alpha_au"]) == 3
                and all(_vector(x, 3) for x in row["alpha_au"]), "invalid Cartesian response tensor")
        T = row["alpha_au"]
        expect = _spectrum_tensor(p, v, w)
        scale = max(1., max(abs(t) for rr in expect for t in rr))
        require(_diff(T, expect) <= 3e-9+3e-11*scale and
                _finite(row["mean_alpha_au"]) and abs(row["mean_alpha_au"]-math.fsum(T[i][i] for i in range(3))/3) < 2e-10
                and all(_finite(row[k]) and 0 <= row[k] <= 2e-9
                        for k in ("linear_residual_max", "block_equation_residual_max")),
                "Cartesian tensor spectral closure or solve residual failed")
    return data


def solve(spec):
    import numpy as np
    import pyscf
    from pyscf import ao2mo, gto, lib, scf
    from scipy import linalg
    source = Path(scf.hf.__spec__.origin)
    require(pyscf.__version__ == PIN and source_sha256(source) == RHF_SHA,
            "the pinned PySCF 2.15.1 RHF source is unavailable", "E_ENGINE_MISSING")
    lib.num_threads(1)
    z, ao, n, ne, d = _counts(spec)
    occ = ne//2
    v = n-occ
    coords = np.asarray([r["position_angstrom"] for r in spec["atoms"]])/BOHR_A
    labels = [r["symbol"] for r in spec["atoms"]]
    mol = gto.M(atom=list(zip(labels, coords.tolist())), unit="Bohr", basis=spec["basis"],
                cart=False, symmetry=False, charge=0, spin=0, verbose=0, max_memory=360, parse_arg=False)
    ao_ranges = mol.aoslice_by_atom()[:, 2:]
    require(mol.nao_nr() == n and mol.nelectron == ne and mol.spin == 0 and mol.charge == 0
            and not mol.ecp and not mol.pseudo and mol.cart is False and mol.atom_charges().tolist() == z
            and (ao_ranges[:, 1]-ao_ranges[:, 0]).tolist() == ao
            and np.max(abs(mol.atom_coords()-coords)) < 1e-11,
            "RHF backend changed the declared geometry, valence charges or spherical basis")
    def ma(x):
        return float(np.max(abs(x)))
    S = mol.intor_symmetric("int1e_ovlp")
    slo = float(linalg.eigvalsh(S)[0])
    require(slo >= 1e-6, "AO overlap is ill-conditioned", "E_NOCONV")
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9, 120
    mf.kernel()
    C = np.asarray(mf.mo_coeff)
    eps = np.asarray(mf.mo_energy)
    require(mf.converged and _finite(float(mf.e_tot)) and C.shape == (n, n) and eps.shape == (n,)
            and not np.iscomplexobj(C) and not np.iscomplexobj(eps) and np.isfinite(C).all()
            and np.isfinite(eps).all() and mf.mo_occ.tolist() == [2.]*occ+[0.]*v
            and getattr(mf, "with_df", None) is None,
            "neutral conventional closed-shell RHF failed", "E_NOCONV")
    co, cv = C[:, :occ], C[:, occ:]
    P = 2*co@co.T
    F = mf.get_hcore()+mf.get_veff(mol=mol, dm=P)
    gap = float(eps[occ:].min()-eps[:occ].max())
    origin = coords.mean(axis=0)
    with mol.with_common_orig(origin):
        r = mol.intor_symmetric("int1e_r", comp=3)
    with mol.with_common_orig(origin+np.array([.2, -.35, .5])):
        r2 = mol.intor_symmetric("int1e_r", comp=3)
    transform = lambda a: np.einsum("pi,xpq,qj->xij", cv, a, co, optimize=True).reshape(3, d).T
    mu = transform(r)
    ref = dict(converged=True, energy_hartree=float(mf.e_tot), overlap_min_eigenvalue=slo,
               origin_bohr=origin.tolist(), canonical_gap_hartree=gap,
               canonical_metric_orthogonality_max=ma(C.T@S@C-np.eye(n)),
               density_metric_idempotency_max=ma(P@S@P-2*P),
               density_electron_error=abs(float(np.trace(P@S))-ne),
               canonical_fock_residual_hartree=ma(C.T@F@C-np.diag(eps)),
               coordinate_dipole_translation_error=ma(transform(r2)-mu))
    require(gap >= GAP_MIN and max(ref[k] for k in ("canonical_metric_orthogonality_max",
                "density_metric_idempotency_max", "density_electron_error", "canonical_fock_residual_hartree",
                "coordinate_dipole_translation_error")) <= ORB_TOL,
            "unqualified canonical RHF reference or dipole translation", "E_NOCONV")
    eri = mf._eri if mf._eri is not None else mol.intor("int2e", aosym="s8")
    J = ao2mo.incore.general(eri, (cv, co, cv, co), compact=False).reshape(v, occ, v, occ)
    X = ao2mo.incore.general(eri, (cv, cv, co, co), compact=False).reshape(v, v, occ, occ).transpose(0, 2, 1, 3)
    Y = J.transpose(0, 3, 2, 1)
    D = np.diag((eps[occ:, None]-eps[None, :occ]).ravel())
    M = D+(4*J-X-Y).reshape(d, d)   # spin singlet A+B: real electric perturbation
    N = D+(-X+Y).reshape(d, d)     # A-B: real orbital current conjugate
    Trip = D+(-X-Y).reshape(d, d)  # spin triplet A+B: opposite-spin real variations
    asy = max(ma(T-T.T) for T in (M, N, Trip))
    M, N, Trip = ((T+T.T)*.5 for T in (M, N, Trip))
    bounds = {}
    for name, T in zip(("singlet_A_plus_B", "A_minus_B", "triplet_A_plus_B"), (M, N, Trip)):
        eig = linalg.eigvalsh(T)
        lo, hi = float(eig[0]), float(eig[-1])
        require(asy <= OP_TOL and CURV_MIN <= lo <= hi and hi/lo <= COND_MAX,
                "reference is unstable or ill-conditioned in "+name, "E_NOCONV")
        bounds[name] = [lo, hi]
    LN = linalg.cholesky(N, lower=True)
    C2 = LN.T@M@LN
    C2 = (C2+C2.T)*.5
    eig, U = linalg.eigh(C2)
    require(eig[0] >= CURV_MIN**2, "the finite-basis lowest TDHF pole is numerically unresolved", "E_NOCONV")
    pole = np.sqrt(eig)
    rhs = LN.T@mu
    res = U.T@rhs
    ws = spec["photon_energies_hartree"]
    require(ws[-1] <= POLE_FRACTION*float(pole[0]),
            ("request exceeds 80%% of the lowest singlet TDHF pole (%.12g Ha); no resonant/damped response"
             % pole[0]), "E_USAGE")
    cond = float((pole[-1]**2-ws[-1]**2)/(pole[0]**2-ws[-1]**2))
    require(cond <= COND_MAX, "shifted Casida equation exceeds response conditioning limit", "E_NOCONV")
    sr = ma(C2@U-U*eig[None, :])
    rows = []
    for w in ws:
        op = C2-w*w*np.eye(d)
        t = linalg.cho_solve(linalg.cho_factor(op), rhs)
        q = LN@t
        y = linalg.cho_solve((LN, True), q)
        raw = 4*rhs.T@t
        require(ma(raw-raw.T) <= 2e-9, "reciprocity failed", "E_NOCONV")
        tensor = (raw+raw.T)*.5
        rows.append(dict(photon_energy_hartree=w, alpha_au=tensor.tolist(), mean_alpha_au=float(np.trace(tensor)/3),
                         linear_residual_max=ma(op@t-rhs),
                         block_equation_residual_max=max(ma(M@q-w*w*y-mu), ma(N@y-q))))
    return verify(spec, dict(_header(spec), reference=ref, tensors=rows,
        response=dict(operator_bounds_hartree=bounds, max_raw_operator_asymmetry_hartree=asy,
                      singlet_poles_hartree=pole.tolist(), casida_dipole_projections=res.tolist(),
                      first_pole_hartree=float(pole[0]), photon_energy_ceiling_hartree=POLE_FRACTION*float(pole[0]),
                      casida_spectral_residual_hartree_squared=sr, max_casida_condition_number=cond)))


def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except DynamicPolarizabilityError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("TDHF worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith(("linux", "win")) and _finite(timeout) and 1 <= timeout <= 180,
            "dynamic RHF response is CPU only, timeout 1–180 s", "E_USAGE")
    try:
        spec = normalize(_read(task, 32*1024) if isinstance(task, (str, os.PathLike)) else task)
    except DynamicPolarizabilityError:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise DynamicPolarizabilityError("E_INPUT", str(exc)[:450]) from None
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, TypeError, ValueError):
        raise DynamicPolarizabilityError("E_ENGINE_MISSING", "cannot execute selected PySCF backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-tdhf-alpha-") as work:
        root = Path(work)
        inp, out, conf = (root/x for x in ("request.json", "result.json", "pyscf_config.py"))
        inp.write_bytes(_json(spec))
        conf.write_text("# stock PySCF", encoding="ascii")
        env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=work, TMPDIR=work, PYSCF_TMPDIR=work,
                   PYSCF_CONFIG_FILE=str(conf), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        try:
            p = subprocess.run([py, "-I", "-B", str(Path(__file__).resolve()), "--worker",
                                str(inp), str(out)], env=env, cwd=work, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise DynamicPolarizabilityError("E_TIMEOUT", "dynamic RHF response worker timed out") from None
        except OSError:
            raise DynamicPolarizabilityError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 128*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed TDHF result")
            raise DynamicPolarizabilityError(r["error"]["code"], r["error"]["message"])
        except DynamicPolarizabilityError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise DynamicPolarizabilityError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz tdhf-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
