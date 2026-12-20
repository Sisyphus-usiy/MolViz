"""Audited two-valence-electron LANL2DZ RCCSD(T) single-point contract."""
from __future__ import annotations

import hashlib
import json
import math
import re

OPTION = "ccsd_t_ecp_audit"
FIELD = "ccsd_t_ecp"
SCHEMA = "molviz.ccsd-t-lanl2dz-two-electron/1"
MODEL = "LANL2DZ built-in spin-free molecular effective-core Hamiltonian"
BNAME = "LANL2DZ"
BACKEND_NAME = "lanl2dz"
SCF_TOL = 1e-13
CC_TOL = 1e-13
CC_NORM = 1e-9
MAX_CYCLE = 150
FCI_E_TOL = 2e-8  # Numerical cross-check threshold, not an error bar.
FCI_RESIDUAL = 1e-8
TRIPLES_TOL = 1e-12
GAP_MIN = 1e-5
AO_TOL = 2e-10
BOHR_ANGSTROM = 0.52917721092
ALLOWED = {OPTION, "frozen_core", "device", "df", "gradient", "freq", "reference",
           "allow_cpu_fallback", "allow_large"}
# Pinned canonical loader payloads, not a comparison with isolated-atom spectra.
# Element: nuclear Z, removed core e-, spherical AO count, basis SHA, ECP SHA.
PINNED = {
    "H": (1, 0, 2, "876184aa59e331b9aacb87d9a99d681299482e7fdbff873c2c816d1f15ad539a", None),
    "Na": (11, 10, 8, "0b7d27ef872e67e56cdac6349540246db846b27851146ea2cba7c388816cc56b",
           "0f06c11d8e547579af57833fa468ed6e3d109936ba874cebceff649d0379ab11"),
    "Mg": (12, 10, 8, "551857431f93c5495c9029edea547a3fe99ca6c306eb19188f41d0a5b7ca3cf2",
           "a628bd4d2629267c1a6c69dcf296db34f955e07cd002badc0a4651b7d7d69aea"),
}


def requested(options, engine, job, method):
    value = options.get(OPTION, False)
    if type(value) is not bool:
        raise ValueError("options.ccsd_t_ecp_audit must be boolean")
    if value and (engine != "pyscf" or job != "sp"
                  or str(method or "").strip().upper() not in ("CCSD(T)", "CCSD-T")):
        raise ValueError("ccsd_t_ecp_audit requires PySCF CCSD(T) sp")
    return value


def _n(value):
    return type(value) in (int, float) and math.isfinite(value)


def _hash(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, separators=(",", ":"))
                          .encode("ascii")).hexdigest()


def expect(options, platform, device, solvent, charge, mult, basis, atoms, *, raw=True):
    """Check explicit task scope; return normalized expected atomic/basis receipt."""
    if not platform.startswith(("linux", "win")) or device != "cpu" or solvent:
        raise ValueError("audited CCSD(T)/LANL2DZ requires gas-phase CPU")
    if type(charge) is not int or charge != 0 or type(mult) is not int or mult != 1:
        raise ValueError("audited CCSD(T)/LANL2DZ requires a neutral singlet")
    if str(basis or "").strip().lower() != BACKEND_NAME:
        raise ValueError("audited CCSD(T) supports only explicit built-in LANL2DZ")
    if raw:
        unknown = set(options) - ALLOWED
    else:
        controls = dict(conv_tol=SCF_TOL, max_cycle=MAX_CYCLE)
        unknown = set(options) - ALLOWED - set(controls) - {"max_memory"}
        if (any(options.get(k, v) != v or type(options.get(k, v)) is not type(v)
                for k, v in controls.items()) or
                ("max_memory" in options and (not _n(options["max_memory"])
                                              or options["max_memory"] < 32))):
            raise ValueError("invalid audited CCSD(T)/LANL2DZ native numeric controls")
    if unknown:
        raise ValueError("unsupported audited CCSD(T)/LANL2DZ options: " + ", ".join(sorted(unknown)))
    if type(options.get("frozen_core")) is not int or options["frozen_core"] != 0:
        raise ValueError("audited CCSD(T)/LANL2DZ requires explicit frozen_core=0; the ECP removes core electrons")
    if any(options.get(k, False) is not False
           for k in ("gradient", "freq", "df", "allow_cpu_fallback", "allow_large")):
        raise ValueError("audited CCSD(T)/LANL2DZ supports energy only, exact integrals and no fallback")
    if (str(options.get("reference", "RHF")).strip().upper() != "RHF"
            or str(options.get("device", "cpu")).strip().lower() != "cpu"):
        raise ValueError("audited CCSD(T)/LANL2DZ only supports RHF on CPU")
    rows = []
    if not isinstance(atoms, (list, tuple)) or not 1 <= len(atoms) <= 2:
        raise ValueError("audited CCSD(T)/LANL2DZ requires NaH, Na2 or Mg")
    for atom in atoms:
        if (not isinstance(atom, (list, tuple)) or len(atom) != 4
                or not isinstance(atom[0], str) or atom[0] not in PINNED
                or not all(_n(x) and abs(x) <= 100 for x in atom[1:])):
            raise ValueError("audited CCSD(T)/LANL2DZ requires valid NaH, Na2 or Mg geometry in Å")
        z, core_e, _, _, _ = PINNED[atom[0]]
        rows.append({"symbol": atom[0], "nuclear_charge": z, "removed_core_electrons": core_e,
                     "effective_nuclear_charge": z-core_e,
                     "coordinates_angstrom": list(map(float, atom[1:]))})
    if len(rows) == 2 and not 0.6 <= math.dist(rows[0]["coordinates_angstrom"],
                                             rows[1]["coordinates_angstrom"]) <= 5:
        raise ValueError("audited CCSD(T)/LANL2DZ diatomic distances must be 0.6–5 Å")
    syms = {row["symbol"] for row in rows}
    if (sum(row["effective_nuclear_charge"] for row in rows) != 2
            or not any(row["removed_core_electrons"] for row in rows)):
        raise ValueError("audited CCSD(T)/LANL2DZ requires NaH, Na2 or Mg with exactly two valence electrons")
    return dict(atoms=rows, spherical_ao_count=sum(PINNED[row["symbol"]][2] for row in rows),
                basis_sha256={s: PINNED[s][3] for s in sorted(syms)},
                ecp_sha256={s: PINNED[s][4] for s in sorted(syms) if PINNED[s][4]})


def native_options():
    return {OPTION: True, "frozen_core": 0, "df": False, "gradient": False,
            "conv_tol": SCF_TOL, "max_cycle": MAX_CYCLE}


def molecule_receipt(mol, expect):
    """Validate built Mole payload and actual AO ECP term before any RHF."""
    import numpy as np
    atoms = expect["atoms"]
    nao = expect["spherical_ao_count"]
    ecps = {s: BACKEND_NAME for s in expect["ecp_sha256"]}
    xyz = np.asarray(mol.atom_coords(unit="Angstrom"))
    expected_xyz = np.asarray([r["coordinates_angstrom"] for r in atoms])
    if (mol.natm != len(atoms) or mol.nao_nr() != nao or mol.cart is not False
            or mol.spin != 0 or mol.charge != 0 or mol.nelectron != 2 or not mol.has_ecp()
            or mol.ecp != ecps or getattr(mol, "_pseudo", None)
            or xyz.shape != expected_xyz.shape or not np.isfinite(xyz).all()
            or np.max(abs(xyz - expected_xyz)) > 1e-10):
        raise ValueError("native ECP model/geometry/AO count differs from audited request")
    for i, row in enumerate(atoms):
        if (mol.atom_pure_symbol(i) != row["symbol"]
                or mol.atom_nelec_core(i) != row["removed_core_electrons"]
                or mol.atom_charge(i) != row["effective_nuclear_charge"]):
            raise ValueError("inconsistent per-atom native ECP core/effective charge")
    got_basis = {s: _hash(p) for s, p in mol._basis.items()}
    got_ecp = {s: _hash(p) for s, p in mol._ecp.items()}
    if got_basis != expect["basis_sha256"] or got_ecp != expect["ecp_sha256"]:
        raise ValueError("native LANL2DZ basis or ECP payload differs from the pinned library model")

    v = np.asarray(mol.intor_symmetric("ECPscalar"), dtype=float)
    if (v.shape != (nao, nao) or not np.isfinite(v).all() or np.max(abs(v-v.T)) > AO_TOL
            or np.linalg.norm(v) <= 1e-8):
        raise ValueError("missing/invalid nonzero native ECPscalar AO matrix")
    return v


def audit(mol, reference, post, ecp, correction, total, expected):
    """Close the valence-electron model, operator, and independent native FCI checks."""
    import numpy as np
    import pyscf
    from pyscf import ao2mo, fci
    nao = expected["spherical_ao_count"]
    hcore = np.asarray(reference.get_hcore())
    kin = mol.intor_symmetric("int1e_kin")
    nuc = mol.intor_symmetric("int1e_nuc")
    if np.iscomplexobj(hcore) or hcore.shape != (nao, nao) or not np.isfinite(hcore).all():
        raise ValueError("invalid actual RHF core Hamiltonian")
    hres = float(np.max(abs(hcore-kin-nuc-ecp)))
    if not math.isfinite(hres) or hres > AO_TOL:
        raise ValueError("RHF hcore does not contain exactly native kinetic + effective-charge nuclear + ECPscalar")
    xyz = mol.atom_coords()
    e_nuc_formula = math.fsum(float(mol.atom_charge(i)*mol.atom_charge(j)
                                   / np.linalg.norm(xyz[i]-xyz[j]))
                              for i in range(mol.natm) for j in range(i))
    e_nuc = float(mol.energy_nuc())
    if not math.isclose(e_nuc, e_nuc_formula, rel_tol=0, abs_tol=AO_TOL):
        raise ValueError("nuclear repulsion did not use verified effective charges")
    occ = np.asarray(reference.mo_occ)
    eps = np.asarray(reference.mo_energy)
    c = np.asarray(reference.mo_coeff)
    s = np.asarray(reference.get_ovlp())
    density = np.asarray(reference.make_rdm1())
    if (occ.shape != (nao,) or occ.tolist() != [2.0]+[0.0]*(nao-1)
            or any(np.iscomplexobj(a) or a.shape != (nao, nao) or not np.isfinite(a).all()
                   for a in (c, s, density))
            or np.iscomplexobj(eps) or eps.shape != (nao,) or not np.isfinite(eps).all()
            or post.nocc != 1 or post.nmo != nao
            or not np.array_equal(post.get_frozen_mask(), np.ones(nao, dtype=bool))):
        raise ValueError("native RHF/CCSD occupancy or active-space evidence is inconsistent")
    metric_n = float(np.einsum("ij,ji->", density, s))
    orth = float(np.max(abs(c.T@s@c-np.eye(nao))))
    gap = float(eps[1:].min()-eps[0])
    if abs(metric_n-2) > AO_TOL or orth > AO_TOL or gap < GAP_MIN:
        raise ValueError("uncertified real RHF occupation metric or nonpositive occupied-to-virtual gap")
    if not math.isfinite(correction) or abs(correction) > TRIPLES_TOL:
        raise ValueError("nonzero triples correction for a two-electron Hamiltonian")

    # Native complete singlet FCI, not CCSD amplitudes/reported correlation reused.
    # Full pspace under the 16-AO cap. Check the returned eigenpair independently
    # by the Hamiltonian action; the pspace branch need not set a convergence flag.
    mo_h = c.T@hcore@c
    eri = ao2mo.kernel(mol, c)
    solver = fci.direct_spin0.FCISolver(mol)
    energy, ci = solver.kernel(mo_h, eri, nao, (1, 1), ecore=e_nuc,
                               pspace_size=nao**2, davidson_only=False)
    ci = np.asarray(ci)
    applied = solver.contract_2e(solver.absorb_h1e(mo_h, eri, nao, (1, 1), .5), ci, nao, (1, 1))
    resid = float(np.linalg.norm(applied-(energy-e_nuc)*ci))
    s2 = float(solver.spin_square(ci, nao, (1, 1))[0])
    fci_e = float(energy)
    if ci.shape != (nao, nao):
        raise ValueError("invalid two-electron FCI eigenvector dimensions")
    overlap2 = float(ci[0, 0]**2)
    if (not all(math.isfinite(x) for x in (fci_e, resid, s2, overlap2))
            or abs(float(np.linalg.norm(ci))-1) > 1e-9
            or resid > FCI_RESIDUAL or abs(s2) > 1e-8 or overlap2 < 1e-8
            or abs(fci_e-total) > FCI_E_TOL):
        raise ValueError("CCSD(T) failed the two-electron singlet FCI eigenpair or total-energy cross-check")
    evidence = {**expected, "schema": SCHEMA, "hamiltonian": MODEL, "angular_representation": "spherical",
                "separate_relativistic_correction": False, "pyscf_version": str(pyscf.__version__),
                "explicit_electrons": 2, "occupied_spatial_orbitals": 1,
                "correlated_electrons": 2, "n_frozen": 0, "mo_occupation": occ.tolist(),
                "density_overlap_trace": metric_n, "mo_metric_residual_max": orth,
                "rhf_orbital_gap_hartree": gap, "ecp_ao_frobenius_hartree": float(np.linalg.norm(ecp)),
                "ecp_ao_sha256_float64_le": hashlib.sha256(np.asarray(ecp, dtype="<f8").tobytes()).hexdigest(),
                "rhf_hcore_residual_max_hartree": hres, "nuclear_repulsion_hartree": e_nuc,
                "nuclear_charge_rebuild_hartree": e_nuc_formula, "triples_correction_hartree": correction,
                "fci_singlet_energy_hartree": fci_e, "fci_eigen_residual_hartree": resid,
                "fci_spin_square": s2, "fci_rhf_determinant_overlap_squared": overlap2,
                "ccsd_t_fci_difference_hartree": total-fci_e}
    return evidence


def verify(value, expected, data):
    """Reject mismatched/unrequested or arithmetically inconsistent worker receipt."""
    if expected is None:
        if value is not None:
            raise ValueError("unrequested CCSD(T)/LANL2DZ audit evidence")
        return
    if not isinstance(value, dict):
        raise ValueError("missing CCSD(T)/LANL2DZ audit evidence")
    nao = expected["spherical_ao_count"]
    core = {r["symbol"]: r["removed_core_electrons"] for r in expected["atoms"] if r["removed_core_electrons"]}
    tags = {"schema": SCHEMA, "hamiltonian": MODEL, "angular_representation": "spherical",
            "explicit_electrons": 2, "occupied_spatial_orbitals": 1, "correlated_electrons": 2,
            "n_frozen": 0, "spherical_ao_count": nao}
    def close(key, bound, offset=0, *, nonnegative=False):
        number = value.get(key)
        return (_n(number) and abs(number-offset) <= bound and (not nonnegative or number >= 0))
    def same(a, b):
        if type(a) is not type(b):
            return False
        if isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in b)
        if isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a,b))
        return a == b
    rows = expected["atoms"]
    declared_repulsion = math.fsum(rows[i]["effective_nuclear_charge"] * rows[j]["effective_nuclear_charge"]
                                  * BOHR_ANGSTROM / math.dist(rows[i]["coordinates_angstrom"],
                                                              rows[j]["coordinates_angstrom"])
                                  for i in range(len(rows)) for j in range(i))
    if (any(type(value.get(k)) is not type(v) or value[k] != v for k,v in tags.items())
            or value.get("separate_relativistic_correction") is not False
            or not isinstance(value.get("pyscf_version"), str) or not value["pyscf_version"]
            or any(not same(value.get(k), expected[k]) for k in ("atoms", "basis_sha256", "ecp_sha256"))
            or data.get("basis_name") != BNAME or data.get("basis") != BACKEND_NAME
            or data.get("basis_source") != "builtin" or data.get("cart") is not False
            or data.get("spherical") is not True or data.get("device") != "cpu"
            or not same(data.get("ecp_core"), core) or not same(data.get("ecp"), {s: BACKEND_NAME for s in core})
            or type(data.get("nao")) is not int or data["nao"] != nao
            or type(data.get("n_frozen")) is not int or data["n_frozen"] != 0
            or any(data.get(k) is not None for k in ("gradient", "gradient_method", "hessian_kind"))):
        raise ValueError("CCSD(T)/LANL2DZ atomic or Hamiltonian evidence disagrees with request")
    occ = value.get("mo_occupation")
    if (not isinstance(occ, list) or len(occ) != nao or not all(_n(item) for item in occ)
            or occ != [2]+[0]*(nao-1)
            or not close("density_overlap_trace", AO_TOL, 2)
            or not close("mo_metric_residual_max", AO_TOL, nonnegative=True)
            or not _n(value.get("rhf_orbital_gap_hartree")) or value["rhf_orbital_gap_hartree"] < GAP_MIN
            or not _n(value.get("ecp_ao_frobenius_hartree")) or value["ecp_ao_frobenius_hartree"] <= 1e-8
            or not isinstance(value.get("ecp_ao_sha256_float64_le"), str)
            or not re.fullmatch("[0-9a-f]{64}", value["ecp_ao_sha256_float64_le"])
            or not close("rhf_hcore_residual_max_hartree", AO_TOL, nonnegative=True)
            or not close("nuclear_charge_rebuild_hartree", AO_TOL, declared_repulsion, nonnegative=True)
            or not close("nuclear_repulsion_hartree", AO_TOL, value["nuclear_charge_rebuild_hartree"], nonnegative=True)):
        raise ValueError("CCSD(T)/LANL2DZ invalid numerical orbital/operator evidence")
    fci_e = value.get("fci_singlet_energy_hartree")
    total = data.get("total_energy")
    t = data.get("ccsd_t_correction")
    overlap = value.get("fci_rhf_determinant_overlap_squared")
    if (not _n(fci_e) or not _n(total) or not _n(t)
            or not close("triples_correction_hartree", TRIPLES_TOL)
            or value["triples_correction_hartree"] != t
            or not close("fci_eigen_residual_hartree", FCI_RESIDUAL, nonnegative=True)
            or not close("fci_spin_square", 1e-8) or not _n(overlap) or not 1e-8 <= overlap <= 1+1e-9
            or not close("ccsd_t_fci_difference_hartree", FCI_E_TOL)
            or not close("ccsd_t_fci_difference_hartree", 1e-13, total-fci_e)):
        raise ValueError("CCSD(T)/LANL2DZ invalid same-model two-electron FCI check")
