"""Bounded native RHF and B3LYP OPT -> FREQ, local-owner data only."""
import json
import math
from pathlib import Path
import re
import sys
from collections import namedtuple

if __package__:
    from . import b3lyp_link, b3lyp_linked_ir
else:
    import b3lyp_link, b3lyp_linked_ir

OPT = "rhf_opt_checkpoint"
SOURCE = "rhf_opt_source"
MATCH = "rhf_opt_reference_match"
ORIGIN = "verified_opt_generation"
OPT_CHECK = "rhf_opt_checkpoint_verified"
FREQ_CHECK = "rhf_opt_reference_verified"
PIN = "2.15.1"
Variant = namedtuple("Variant",
    "opt source match opt_check freq_check method schema conv_tol hessian")
RHF = Variant(OPT, SOURCE, MATCH, OPT_CHECK, FREQ_CHECK, "RHF",
              "molviz.rhf-opt-endpoint/1", 1e-9, "analytic")
B3LYP = Variant("b3lyp_opt_checkpoint", "b3lyp_opt_source", "b3lyp_opt_reference_match",
                "b3lyp_opt_checkpoint_verified", "b3lyp_opt_reference_verified",
                "B3LYP", "molviz.b3lyp-opt-endpoint/1", b3lyp_link.CONV_TOL, "numeric")
VARIANTS = (RHF, B3LYP)


def selected(options):
    names = [v for v in VARIANTS if v.opt in options or v.source in options]
    need(len(names) <= 1, "split RHF and B3LYP endpoint selectors are mutually exclusive")
    return names[0] if names else None


def matches_method(name, variant):
    return str(name).upper() in ({"HF", "RHF"} if variant is RHF else {"B3LYP"})


def model_energy_labels(basis, variant):
    return ({f"HF/{basis}", f"RHF/{basis}"} if variant is RHF else {f"B3LYP/{basis}"})
COORD_TOL = 5e-12  # angstrom; full precision, not visual matching or RMSD
XYZ_TOL = 5.001e-9 # eight decimal places in the worker's final.xyz
ATOM_NUM = dict(zip("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split(), range(1, 19)))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def is_number(x):
    return type(x) in (int, float) and abs(x) <= 1e300 and math.isfinite(x)


def atoms(items):
    need(type(items) is list and 2 <= len(items) <= 8, "split RHF needs 2–8 atoms")
    need(all(type(row) is list and len(row) == 4 and type(row[0]) is str
             and row[0] in ATOM_NUM and all(is_number(x) and abs(x) <= 100 for x in row[1:])
             for row in items), "split RHF needs finite ordered H–Ar coordinates in Å")
    nelec = sum(ATOM_NUM[row[0]] for row in items)
    need(2 <= nelec <= 40 and nelec % 2 == 0, "split RHF needs 2–40 even electrons")
    return items


def same_atoms(one, other, tol=COORD_TOL):
    a, b = atoms(one), atoms(other)
    return len(a) == len(b) and all(row[0] == ref[0] and
        all(abs(x-y) <= tol for x, y in zip(row[1:], ref[1:])) for row, ref in zip(a, b))


def selector(obj):
    need(type(obj) is dict and set(obj) == {"job_id", "run_id"}, "linked OPT source needs exactly job_id and run_id")
    jid, rid = obj["job_id"], obj["run_id"]
    need(type(jid) is str and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}", jid)
         and not jid.endswith(".") and type(rid) is str
         and re.fullmatch(r"run-[0-9]{4,}-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}", rid),
         "invalid linked OPT source identity")
    return jid, rid


def intent(opts, phase):
    b3lyp_linked_ir.check_intent(opts, phase)
    variant = selected(opts)
    if variant is None:
        return
    common = {"device", "df", "conv_tol", "max_cycle", "freq_method", "ir", "grid"}
    if phase == "opt":
        need(opts.get(variant.opt) is True and set(opts) <= common | {variant.opt, "freq", "maxsteps"},
             "split checkpoint is opt-only; unsupported optimizer/model option")
        need(opts.get("freq", False) is False and opts.get("ir", False) is False,
             "split checkpoint is opt-only (no frequency or IR)")
        need(type(opts.get("maxsteps", 50)) is int and 1 <= opts.get("maxsteps", 50) <= 200,
             "split checkpoint maxsteps must be an integer 1..200")
    elif phase == "freq":
        need(variant.source in opts and set(opts) <= common | {variant.source, "ir_solver", b3lyp_linked_ir.OPTION},
             "linked OPT/FREQ rejects unrecognized/model/tolerance overrides")
        selector(opts[variant.source])
        if "ir_solver" in opts:
            # The one allowed composition must also satisfy the pre-existing
            # analytic-IR native scope, archive and solver evidence checks.
            need(variant is RHF and opts.get("ir") is True and opts["ir_solver"] == "native-rhf-hessian-cphf-v1",
                 "split RHF only accepts the explicit native analytic RHF IR solver with ir:true")
    else:
        raise ValueError("linked OPT/FREQ selectors are only for those job types")
    if variant is B3LYP:
        need(opts.get("ir", False) is b3lyp_linked_ir.selected(opts) and is_number(opts.get("conv_tol"))
             and opts["conv_tol"] == b3lyp_link.CONV_TOL and
             (phase != "freq" or opts.get("freq_method") == "numeric"),
             "split B3LYP requires conv_tol=1e-12 and numeric FREQ; IR needs the explicit linked IR selector")
    need(opts.get("device", "cpu") == "cpu" and opts.get("df") is False
         and opts.get("conv_tol", variant.conv_tol) == variant.conv_tol
         and type(opts.get("max_cycle", 100)) is int and opts.get("max_cycle", 100) == 100
         and type(opts.get("grid", 4)) is int and opts.get("grid", 4) == 4
         and opts.get("freq_method", variant.hessian) == variant.hessian
         and type(opts.get("ir", False)) is bool, "linked OPT/FREQ requires its pinned conventional CPU method, grid and tolerance")


def scope(spec):
    phase = spec["job_type"]
    opt = spec["options"]
    intent(opt, phase)
    variant = selected(opt)
    need(variant is not None, "missing linked OPT/FREQ selector")
    need(sys.platform.startswith(("linux", "win")) and spec.get("device") == "cpu"
         and type(spec.get("charge")) is int and spec["charge"] == 0
         and type(spec.get("mult")) is int and spec["mult"] == 1
         and matches_method(spec.get("method", ""), variant)
         and (variant is RHF or (type(spec.get("nproc")) is int and spec["nproc"] == 1))
         and str(spec.get("basis", "")).upper() in {"STO-3G", "6-31G"}
         and type(spec.get("spherical")) is bool and not spec.get("route")
         and not any(k in spec for k in ("solvent", "gen_basis", "gen_ecp", "ecp", "pseudo")),
         "linked OPT/FREQ needs matching neutral gas-phase STO-3G or 6-31G CPU model, no route")
    atoms(spec["atoms"])


def load_text(path, limit=2_000_000):
    need(path.resolve(strict=True) == path and path.is_file(), "source artifact not at its fixed local path")
    with path.open("rb") as f:
        payload = f.read(limit + 1)
    need(len(payload) <= limit, "source artifact exceeds size limit")
    return payload.decode("utf-8-sig")


def read_json(path):
    def unique(obj):
        record = dict(obj)
        need(len(obj) == len(record), "duplicate key in source artifact")
        return record
    x = json.loads(load_text(path), object_pairs_hook=unique)
    need(type(x) is dict, "source artifact is not an object")
    return x


def parse_xyz(path):
    lines = load_text(path, 8192).strip().splitlines()
    need(len(lines) >= 4 and int(lines[0]) == len(lines) - 2, "invalid endpoint XYZ")
    result = []
    for line in lines[2:]:
        symbol, x, y, z = line.split()
        result.append([symbol, float(x), float(y), float(z)])
    return atoms(result)


def native_receipt(mf, spec):
    import numpy as np
    import pyscf
    from pyscf.scf.hf import RHF as NativeRHF
    mol = mf.mol
    variant = selected(spec["options"])
    # An optimizer scanner subclasses RHF, but its underlay must be the
    # unmodified native RHF reference (no wrapper/DF/solvent/field hooks).
    chain = type(mf).__mro__
    if variant is B3LYP:
        grid = b3lyp_link.grid_matches(mf, rebuild=True)
    else:
        need(NativeRHF in chain and (type(mf) is NativeRHF or
            all(c.__module__ in ("pyscf.scf.hf", "pyscf.lib.misc")
                for c in chain[:chain.index(NativeRHF)])), "split RHF reference is not ordinary native RHF")
    need(pyscf.__version__ == PIN and mf.converged is True and
         not getattr(mf, "with_solvent", None) and not getattr(mf, "with_df", None)
         and mf.conv_tol == variant.conv_tol and mf.max_cycle == 100
         and mol.charge == mol.spin == 0 and not mol.has_ecp() and not mol._pseudo
         and not mol.symmetry and mol.cart is not spec["spherical"],
         "linked OPT/FREQ reference is not the declared conventional vacuum model")
    coords = mol.atom_coords(unit="Angstrom").tolist()
    ordered = atoms([[mol.atom_pure_symbol(i), *row] for i, row in enumerate(coords)])
    need(mol.nelectron == sum(ATOM_NUM[row[0]] for row in ordered) and
         list(mol.atom_charges()) == [ATOM_NUM[row[0]] for row in ordered],
         "native electron count or nuclear charges differ")
    nao = mol.nao_nr()
    coefficients, occupations = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    need(2 <= nao <= 60 and coefficients.shape == (nao, nao) and occupations.shape == (nao,)
         and not np.iscomplexobj(coefficients) and np.isfinite(coefficients).all()
         and np.all((occupations == 0) | (occupations == 2))
         and int(occupations.sum()) == mol.nelectron, "invalid native closed-shell endpoint orbitals")
    occupied = coefficients[:, occupations == 2]
    s = mf.get_ovlp()
    need(np.max(np.abs(occupied.T @ s @ occupied - np.eye(occupied.shape[1]))) < 1e-8
         and is_number(float(mf.e_tot)), "invalid occupied-subspace metric or energy")
    extra_record, extra_model = {}, {}
    if variant is B3LYP:
        extra_record = {"atoms_bohr": mol.atom_coords().tolist(), "grid": grid,
                        "gap_hartree": b3lyp_link.electronic_gap(mf)}
        extra_model = dict(xc="b3lyp", scf_method="RKS", libxc_version=b3lyp_link.LIBXC,
                           xc_libxc_id=402, exact_exchange=0.2, grid=b3lyp_link.GRID,
                           grid_policy=b3lyp_link.GRID_POLICY,
                           conv_tol_grad=b3lyp_link.CONV_TOL_GRAD, grid_response=True)
    return {"schema": variant.schema, "atoms_angstrom": ordered, **extra_record,
            "model": dict(method=variant.method, basis=str(spec["basis"]).upper(),
                          backend_version=pyscf.__version__, cart=bool(mol.cart),
                          ecp="none", solvent="none", constraints="none", df=False,
                          charge=0, multiplicity=1, conv_tol=mf.conv_tol, max_cycle=mf.max_cycle,
                          nao=nao, basis_shells=mol._basis, **extra_model),
            "energy_hartree": float(mf.e_tot), "occupied_coefficients": occupied.tolist(),
            "ao_overlap": s.tolist(), "ao_hcore_hartree": mf.get_hcore().tolist()}


def compare_reference(mf, spec, source):
    import numpy as np
    actual = native_receipt(mf, spec)
    saved = source["receipt"]
    need(same_atoms(saved["atoms_angstrom"], actual["atoms_angstrom"])
         and saved["model"] == actual["model"], "native FREQ geometry/basis/model differs from OPT")
    variant = selected(spec["options"])
    if variant is B3LYP:
        need(actual["grid"] == saved.get("grid") and actual["atoms_bohr"] == saved.get("atoms_bohr"),
             "B3LYP source and FREQ exact geometry or actual SCF grids differ")
    a, b = (np.asarray(x["occupied_coefficients"], dtype=float) for x in (actual, saved))
    need(a.shape == b.shape and np.isfinite(b).all(), "invalid retained occupied coefficients")
    overlap = mf.get_ovlp()
    for key in ("ao_overlap", "ao_hcore_hartree"):
        left, right = (np.asarray(item[key], dtype=float) for item in (actual, saved))
        need(left.shape == right.shape and np.isfinite(right).all()
             and np.allclose(left, right, atol=3e-11, rtol=2e-12),
             "OPT and FREQ native AO metric/one-electron Hamiltonian differ")
    need(np.max(np.abs(b.T @ overlap @ b - np.eye(b.shape[1]))) < 1e-8,
         "retained occupied space is not orthonormal in the FREQ AO metric")
    # Largest principal angle in the AO metric; independent of signs and
    # rotations among the occupied orbitals. Compare energies separately.
    sv = np.linalg.svd(a.T @ overlap @ b, compute_uv=False)
    error = abs(actual["energy_hartree"] - saved["energy_hartree"])
    need(np.max(np.abs(sv - 1)) <= 5e-9 and error <= 2e-8,
         "FREQ SCF did not reproduce the OPT occupied subspace/energy")
    return {"source": source["source"], "generation": source["generation"],
            "model": actual["model"], "atoms_angstrom": actual["atoms_angstrom"],
            "energy_delta_hartree": error, "min_occupied_overlap": float(min(sv)),
            "max_occupied_overlap": float(max(sv)),
            **({"grid": actual["grid"], "gap_hartree": actual["gap_hartree"]}
               if variant is B3LYP else {})}


def verify_opt_payload(receipt, data, spec, xyz):
    scope(spec)
    variant = selected(spec["options"])
    need(type(receipt) is dict and receipt.get("schema") == variant.schema
         and type(receipt.get("model")) is dict and data.get("job_type") == "opt"
         and data.get("ok") is True and data.get("opt_converged") is True
         and data.get("scf_converged") is True and not data.get("frequencies"),
         "source does not have a converged native OPT-only endpoint receipt")
    geom = receipt["atoms_angstrom"]
    # Worker output exists at the fixed endpoint path and must match its JSON,
    # not a result-supplied alias or a differently ordered structure.
    need(same_atoms(geom, xyz, XYZ_TOL) and xyz == data.get("final_xyz")
         and [a[0] for a in geom] == [a[0] for a in spec["atoms"]],
         "source endpoint XYZ, worker geometry or atom order conflict")
    model = receipt["model"]
    expect = dict(method=variant.method, backend_version=PIN, charge=0, multiplicity=1,
                  cart=not spec["spherical"], ecp="none", solvent="none", constraints="none",
                  df=False, basis=str(spec["basis"]).upper(), conv_tol=variant.conv_tol, max_cycle=100)
    if variant is B3LYP:
        expect.update(xc="b3lyp", scf_method="RKS", libxc_version=b3lyp_link.LIBXC,
                      xc_libxc_id=402, exact_exchange=0.2, grid=b3lyp_link.GRID,
                      grid_policy=b3lyp_link.GRID_POLICY, conv_tol_grad=b3lyp_link.CONV_TOL_GRAD,
                      grid_response=True)
        grid, xyz_bohr = receipt.get("grid"), receipt.get("atoms_bohr")
        need(type(xyz_bohr) is list and len(xyz_bohr) == len(geom)
             and all(type(v) is list and len(v) == 3 and all(is_number(x) for x in v)
                     for v in xyz_bohr) and valid_grid(grid)
             and is_number(receipt.get("gap_hartree")) and receipt["gap_hartree"] >= b3lyp_link.MIN_GAP
             and all(abs(x * 0.52917721092-y) <= COORD_TOL for v, a in zip(xyz_bohr, geom)
                     for x, y in zip(v, a[1:]))
             and data.get("scf_method") == "RKS" and data.get("method", "").upper() == "B3LYP",
             "B3LYP endpoint exact geometry or pinned quadrature evidence missing")
    need(all(type(model.get(k)) is type(v) and model[k] == v for k, v in expect.items())
         and data.get("charge") == 0 and data.get("mult") == 1 and data.get("cart") is expect["cart"]
         and data.get("ecp") == {} and data.get("basis_source") == "builtin"
         and str(data.get("basis_name", "")).upper() == expect["basis"]
         and data.get("solvent_state", {}).get("applied") is False,
         "source receipt model differs from prepared and observed native model")
    e = receipt.get("energy_hartree")
    need(is_number(e) and is_number(data.get("energy")) and abs(e-data["energy"]) <= 1e-11,
         "source optimizer and native endpoint energies conflict")
    n, m = model.get("nao"), sum(ATOM_NUM[x[0]] for x in geom)//2
    coeff = receipt.get("occupied_coefficients")
    need(type(n) is int and 2 <= n <= 60 and n == data.get("nao")
         and type(coeff) is list and len(coeff) == n and
         all(type(row) is list and len(row) == m and all(is_number(x) for x in row) for row in coeff)
         and type(model.get("basis_shells")) is dict,
         "source endpoint lacks a complete real restricted model and occupied space")
    for field in ("ao_overlap", "ao_hcore_hartree"):
        a = receipt.get(field)
        need(type(a) is list and len(a) == n and all(type(row) is list and len(row) == n
             and all(is_number(x) for x in row) for row in a), "source AO matrices incomplete")


def load_source(root, chosen, freq_spec, registry_type):
    jid, rid = selector(chosen)
    manifest = registry_type.artifact_manifest_at(root, jid)
    need(manifest["run_id"] == rid and manifest["state"] == "done", "source generation not current and accepted")
    folder = Path(root) / jid / "runs" / rid
    target = f"runs/{rid}/output/final.xyz"
    need(any(a["field"] == "geometry.final" and a["available"] and
             a["path"] == target for a in manifest["artifacts"]), "missing accepted source final.xyz")
    task = read_json(folder / "task.json")
    terminal = read_json(folder / "result.json")
    spec = read_json(folder / "input" / "job.json")
    native = read_json(folder / "output" / "result.json")
    accepted = terminal.get("acceptance", {})
    variant = selected(freq_spec["options"])
    generation = manifest["generation"]
    need((task.get("id"), task.get("run_id"), task.get("generation")) == (jid, rid, generation)
         and task.get("engine") == terminal.get("engine") == "pyscf"
         and task.get("job_type") == "opt" and task.get("options", {}).get(variant.opt) is True
         and spec.get("options", {}).get(variant.opt) is True
         and terminal.get("ok") is True and terminal.get("converged") is True
         and accepted.get("mode") == "cpu" and accepted.get("outcome") == "ok"
         and accepted.get("requested_stages") == ["opt"]
         and accepted.get("reported_job_type") == "opt" and accepted.get("returncode") == 0
         and {variant.opt_check, "convergence", "final_geometry"} <= set(accepted.get("checks", [])),
         "source is missing its current archived OPT-only preparation/acceptance")
    # Compare archived request to effective prepared input to catch edits to just one.
    opts = task["options"]
    intent(opts, "opt")
    req = task.get("molecule", {})
    req_atoms = [[a["symbol"], *a["xyz"]] for a in req.get("atoms", [])]
    need(not req.get("source_file") and same_atoms(req_atoms, spec["atoms"])
         and req.get("charge") == spec["charge"] == 0 and req.get("mult") == spec["mult"] == 1
         and str(task.get("basis", "")).upper() == str(spec["basis"]).upper()
         and str(task.get("method", "")).upper() == str(spec["method"]).upper()
         and opts.get("maxsteps", 50) == spec["options"]["maxsteps"],
         "source task differs from archived native preparation")
    receipt = terminal.get(variant.opt)
    need(native.get(variant.opt) == receipt and native.get("energy") == terminal.get("energy"),
         "source native and terminal receipts disagree")
    verify_opt_payload(receipt, native, spec, parse_xyz(folder / "output" / "final.xyz"))
    scope(freq_spec)
    need(same_atoms(receipt["atoms_angstrom"], freq_spec["atoms"]) and
         str(freq_spec["basis"]).upper() == receipt["model"]["basis"]
         and freq_spec["spherical"] is spec["spherical"]
         and matches_method(freq_spec["method"], variant)
         and matches_method(spec["method"], variant),
         "FREQ input does not match source geometry/order/basis/angular convention")
    need(registry_type.artifact_manifest_at(root, jid)["run_id"] == rid, "source generation changed during read")
    binding = {"source": chosen, "generation": generation, "receipt": receipt}
    if b3lyp_linked_ir.selected(freq_spec["options"]):
        binding[b3lyp_linked_ir.OPTION] = True
    if "ir_solver" in freq_spec["options"]:
        binding["analytic_ir_geometry"] = _analytic_ir().native_spec(freq_spec)
        need(binding["analytic_ir_geometry"], "split analytic IR missing native geometry binding")
    return binding


def _analytic_ir():
    if __package__:
        from . import rhf_analytic_ir
    else:  # the local PySCF worker runs directly by file
        import rhf_analytic_ir
    return rhf_analytic_ir


def _verify_ir(data, binding):
    """Keep the worker and adapter's two receipts tied on later HTML replay."""
    expected = binding.get("analytic_ir_geometry")
    irm = data.get("ir_model") or {}
    need(type(irm) is dict, "malformed IR model in split RHF")
    proof = data.get("analytic_ir_evidence")
    if not expected:
        need(proof is None and not irm.get("solver") and not data.get("ir_solver")
             and "analytic_ir_hessian_sha256" not in data["hessian"],
             "unexpected analytic IR in numerical FREQ")
        return
    solver = _analytic_ir()
    fm, hs = data["freq_model"], data["hessian"]
    need(type(proof) is dict and type(irm) is dict and data.get("scf_method") == "RHF"
         and data.get("scf_integral_model") == {"kind": "conventional"}
         and data.get("ir_status") == "ok" and data.get("ir_units") == "km/mol"
         and irm.get("solver") == solver.SOLVER and irm.get("scf_method") == "RHF"
         and data.get("ir_method") == "RHF/" + fm["basis"]
         and irm.get("dipole_derivative") == "analytic-nuclear-response"
         and irm.get("step_angstrom") is None and irm.get("same_model_as_freq") is True
         and irm.get("units") == "km/mol" and irm.get("solvent") is None
         and all(k in irm and _record(irm[k]) == _record(fm[k]) for k in
                 ("method", "basis", "scf_grid", "df", "auxbasis", "conv_tol",
                  "max_cycle", "device", "spin", "mult"))
         and hs.get("analytic_ir_hessian_sha256") == proof.get("hessian_sha256"),
         "linked analytic IR model or Hessian binding mismatch")
    try:
        solver.verify(proof, len(binding["receipt"]["atoms_angstrom"]), expected,
                      data["frequencies"], data["ir_frequencies"], data["ir_intensities"])
    except (TypeError, ArithmeticError, KeyError, ValueError) as exc:
        raise ValueError("linked analytic IR response or projection mismatch") from exc


def valid_grid(grid):
    return (type(grid) is dict and set(grid) == {"policy", "level", "points", "sha256"}
            and grid["policy"] == b3lyp_link.GRID_POLICY and type(grid["level"]) is int
            and grid["level"] == b3lyp_link.GRID and type(grid["points"]) is int
            and 0 < grid["points"] <= 200_000 and type(grid["sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", grid["sha256"]) is not None)


def verify_frequency(data, binding):
    saved = binding["receipt"]
    variant = next(v for v in VARIANTS if v.schema == saved["schema"])
    match = data.get(variant.match)
    model = data.get("freq_model", {})
    need(type(match) is dict and match.get("source") == binding["source"]
         and type(match.get("generation")) is int and match["generation"] == binding["generation"]
         and match.get("model") == saved["model"]
         and same_atoms(match.get("atoms_angstrom"), saved["atoms_angstrom"])
         and data.get("job_type") == "freq" and model.get("geometry_source") == ORIGIN
         and model.get("same_level") is True
         and data.get("hessian_kind") == variant.hessian and data.get("hessian", {}).get("cache") == "off",
         "FREQ result missing verified linked endpoint, model, or Hessian")
    e, low, high = (match.get(k) for k in ("energy_delta_hartree", "min_occupied_overlap", "max_occupied_overlap"))
    need(all(is_number(x) for x in (e, low, high)) and 0 <= e <= 2e-8
         and 1-5e-9 <= low <= high <= 1+5e-9 and is_number(data.get("energy"))
         and e == abs(data["energy"] - saved["energy_hartree"]),
         "FREQ energy or occupied subspace did not meet source replay bounds")
    thermo = data.get("thermo", {})
    need(type(thermo) is dict and thermo.get("same_level") is True
         and thermo.get("geometry_source") == ORIGIN
         and (thermo.get("valid") is not True or
              (data.get("gradient_ok") is True and not data.get("imaginary"))),
         "FREQ thermochemistry conflicts with same-level/gradient/curvature evidence")
    if variant is B3LYP:
        hs = data["hessian"]
        linked_ir = binding.get(b3lyp_linked_ir.OPTION) is True
        n = len(saved["atoms_angstrom"])
        floor = b3lyp_link.MIN_FREQ_THERMO
        frequencies = data.get("frequencies")
        reference = saved["model"]
        basis = reference["basis"]
        need(data.get("scf_method") == "RKS" and data.get("method", "").upper() == "B3LYP"
             and str(data.get("basis","")).upper() == str(data.get("basis_name","")).upper() == basis
             and data.get("basis_source") == "builtin"
             and data.get("energy_label") == "B3LYP/" + basis
             and data.get("device") == "cpu" and data.get("scf_converged") is True
             and data.get("charge") == data.get("spin") == 0 and data.get("mult") == 1
             and data.get("ecp") == data.get("ecp_core") == {}
             and data.get("cart") is reference["cart"] and data.get("spherical") is (not reference["cart"])
             and data.get("solvent_state",{}).get("applied") is False
             and data.get("nao") == reference["nao"] and data.get("scf_grid") == reference["grid"]
             and model.get("constraints") == "none" and model.get("hessian_grid") == reference["grid"]
             and hs.get("grid") == reference["grid"] and hs.get("grid_scope") == "scf"
             and hs.get("points") == 6*n and hs.get("shape") == [3*n,3*n]
             and hs.get("model",{}).get("freq_method") == "numeric"
             and hs.get("model",{}).get("requested_freq_method") is None
             and valid_grid(match.get("grid")) and match["grid"] == saved["grid"]
             and is_number(match.get("gap_hartree")) and match["gap_hartree"] >= b3lyp_link.MIN_GAP
             and hs.get("method") == "numeric" and hs.get("delta_bohr") == b3lyp_link.STEP_BOHR
             and type(data.get("gradient_ok")) is bool
             and all(frequency_grid_model(m, reference) for m in (model, hs.get("model")))
             and (linked_ir or not any(data.get(k) for k in ("ir_status","ir_frequencies","ir_intensities")))
             and type(frequencies) is list and bool(frequencies) and all(is_number(x) for x in frequencies)
             and (thermo.get("valid") is not True or min(frequencies) >= floor),
             "B3LYP split frequency quadrature, Hessian or gradient witness mismatch")
        verify_stencil(data, n)
        harmonic = verify_harmonics(data, saved["atoms_angstrom"], saved["atoms_bohr"],
                                    return_modes=linked_ir)
        if linked_ir:
            need(not any(k in data for k in ("analytic_ir_evidence","shared_numeric_ir_evidence"))
                 and not any(k in hs for k in ("analytic_ir_hessian_sha256","shared_ir_hessian_sha256")),
                 "linked B3LYP IR may not include an alternative IR solver receipt")
            b3lyp_linked_ir.verify(data, binding, harmonic, _record)
            return
    need(b3lyp_linked_ir.FIELD not in data and b3lyp_linked_ir.HESSIAN_FIELD not in data["hessian"],
         "unrequested linked B3LYP IR receipt")
    _verify_ir(data, binding)


def verify_stencil(data, n):
    """Reconstruct the Cartesian Hessian directly from the native stencil gradients."""
    hs = data["hessian"]
    seq = hs.get("b3lyp_stencil")
    post_grad = hs.get("b3lyp_cartesian_gradient")
    final_hess = hs.get("b3lyp_cartesian_hessian")

    def vector(arr, length):
        return type(arr) is list and len(arr)==length and all(is_number(x) for x in arr)

    def gradient(arr):
        return type(arr) is list and len(arr)==n and all(vector(row,3) for row in arr)

    need(type(seq) is list and len(seq) == 6*n and
         all(type(row) is list and len(row) == 8 and all(type(v) is int for v in row[:3])
             and valid_grid(row[3]) and gradient(row[4]) and is_number(row[5])
             and is_number(row[6]) and row[6] >= b3lyp_link.MIN_GAP and is_number(row[7])
             and b3lyp_link.MIN_DISPLACED_OCCUPIED_OVERLAP <= row[7] <= 1+5e-9 for row in seq)
         and [row[:3] for row in seq] == [[i,j,k] for i in range(n)
                                           for j in range(3) for k in (1,-1)]
         and len({row[3]["sha256"] for row in seq}) == 6*n and gradient(post_grad)
         and type(final_hess) is list and len(final_hess) == n
         and all(type(a) is list and len(a) == n
                 and all(type(b) is list and len(b)==3 and all(vector(c,3) for c in b)
                         for b in a) for a in final_hess),
         "B3LYP split missing a complete paired Cartesian Hessian stencil")
    den = 2 * b3lyp_link.STEP_BOHR

    def h(i,j,a,b):
        pos = 2 * (3*i+a)
        return (seq[pos][4][j][b]-seq[pos+1][4][j][b])/den

    asymmetry, err = 0., 0.
    for i in range(n):
        for j in range(n):
            for a in range(3):
                for b in range(3):
                    p,q = h(i,j,a,b),h(j,i,b,a)
                    asymmetry = max(asymmetry,abs(p-q))
                    err = max(err,abs(0.5*(p+q)-final_hess[i][j][a][b]))
    need(err <= 1e-12 and is_number(hs.get("max_asymmetry")) and
         abs(hs["max_asymmetry"] - asymmetry) <= 1e-12 and
         0 <= asymmetry <= b3lyp_link.MAX_ASYMMETRY,
         "B3LYP split Hessian fails replay or Cartesian antisymmetry gate")
    gmax = max(abs(x) for row in post_grad for x in row)
    grms = math.sqrt(sum(x*x for row in post_grad for x in row)/(3*n))
    gatom = max(math.sqrt(sum(x*x for x in row)) for row in post_grad)
    stat = data.get("stationarity_gradient")
    need(type(stat) is dict and stat.get("units") == "hartree/bohr"
         and abs(stat["max_atom_norm"]-gatom) <= 1e-12
         and abs(stat["rms_cartesian_components"]-grms) <= 1e-12
         and abs(data["gradient_max"]-round(gmax,10)) <= 1e-12
         and abs(data["gradient_rms"]-round(grms,10)) <= 1e-12
         and stat.get("max_atom_norm_tol") == 4.5e-4 and stat.get("rms_cartesian_components_tol") == 3e-4
         and data["gradient_ok"] is stat.get("ok") is (gatom <= 4.5e-4 and grms <= 3e-4),
         "B3LYP split linked gradient does not meet its reported stationarity gate")


# PySCF 2.15.1 default, isotope-averaged masses in unified atomic mass units.
# Retained here for replay without an electronic-structure interpreter.
_AVG_MASS = (0., 1.008, 4.002602, 6.94, 9.0121831, 10.81, 12.011, 14.007,
             15.999, 18.998403163, 20.1797, 22.98976928, 24.305, 26.9815385,
             28.085, 30.973761998, 32.06, 35.45, 39.948)
_HARMONIC_WAVENUMBER = (6.626070040e-34 /
    (2*math.pi*0.52917721092e-10)**2 /
    math.sqrt(9.10938356e-31 * (1e-3/6.022140857e23)) / 299792458 * 1e-2)


def verify_harmonics(data, geom, xyz_bohr, *, return_modes=False):
    """Check actual mass-weighted interior Hessian, excluding rigid modes by SVD."""
    import numpy as np

    n = len(geom)
    masses = np.array([_AVG_MASS[ATOM_NUM[a[0]]] for a in geom])
    xyz = np.asarray(xyz_bohr, dtype=float)
    relative = xyz - np.average(xyz, weights=masses, axis=0)
    rigid = [np.tile(axis, (n,1)) for axis in np.eye(3)]
    rigid.extend(np.cross(axis, relative) for axis in np.eye(3))
    sqrtmass = np.sqrt(masses)[:,None]
    q,sv,_ = np.linalg.svd(np.stack([(sqrtmass*x).ravel() for x in rigid],axis=1),
                           full_matrices=True)
    # Refuse ambiguous near-linear geometry, independently of mode-size or
    # desired thermochemistry. Inertial/T-R-rank degeneracy is not arbitrary.
    rel = sv[-1]/sv[0]
    need(sv[-2] > 1e-7*sv[0] and (rel <= 1e-7 or rel >= 1e-3),
         "B3LYP split near-linear rigid-mode rank is unresolved")
    rank = 5 if rel <= 1e-7 else 6
    basis = q[:,rank:]
    native_h = np.asarray(data["hessian"]["b3lyp_cartesian_hessian"],dtype=float)
    mw = native_h / (sqrtmass[:,None,:,None]*sqrtmass[None,:,None,:])
    matrix = mw.transpose(0,2,1,3).reshape(3*n,3*n)
    reduced = basis.T @ matrix @ basis
    if return_modes:
        lam, vectors = np.linalg.eigh(reduced)
    else:
        lam = np.linalg.eigvalsh(reduced)
    values = _HARMONIC_WAVENUMBER * np.sign(lam)*np.sqrt(np.abs(lam))
    reported = np.asarray(data["frequencies"], dtype=float)
    negative = reported[reported < -1.0].tolist()
    need(len(values)==len(reported) and np.allclose(values, reported, rtol=0, atol=1e-6)
         and data.get("imaginary")==negative and data.get("n_imaginary")==len(negative),
         "B3LYP split mass-weighted Hessian does not reproduce the signed spectrum")
    thermo = data.get("thermo",{})
    if thermo.get("valid") is True:
        # One algebraic RRHO check, not independent calorimetric validation.
        need(is_number(thermo.get("zpe_hartree")) and
             abs(thermo["zpe_hartree"] - sum(reported)/(2*219474.6313702)) <= 1e-8,
             "B3LYP split RRHO zero-point energy does not match the signed spectrum")
    if return_modes:
        return values, basis @ vectors, masses


def frequency_grid_model(m, reference):
    return (type(m) is dict and m.get("method") == "B3LYP"
            and str(m.get("basis","")).upper() == reference["basis"]
            and m.get("cart") is reference["cart"] and m.get("ecp") == {}
            and m.get("solvent") is None and m.get("conv_tol") == reference["conv_tol"]
            and m.get("max_cycle") == reference["max_cycle"] and m.get("device") == "cpu"
            and m.get("df") is False and m.get("auxbasis") == "auto"
            and m.get("backend") == "pyscf" and m.get("backend_version") == PIN
            and m.get("hessian_kind") == "numeric" and m.get("scf_grid") == b3lyp_link.GRID
            and m.get("hess_grid") is None and m.get("xc") == "b3lyp"
            and m.get("gradient_grid_response") is True and m.get("hessian_grid_response") is True
            and m.get("grid_response_consistent") is True and m.get("model_consistency") == "consistent"
            and m.get("grid_policy") == b3lyp_link.GRID_POLICY
            and m.get("conv_tol_grad") == b3lyp_link.CONV_TOL_GRAD
            and m.get("libxc_version") == b3lyp_link.LIBXC)


def generation_layout(workdir):
    folder = Path(workdir)
    need(folder.resolve(strict=True) == folder and folder.parent.name == "runs",
         "linked OPT/FREQ needs a managed run directory")
    return folder.parent.parent.parent, folder


def _record(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def _report_payload(result, native, task, spec, variant):
    """Cross-check displayed tags, worker observations and the recorded task."""
    # FREQ Result.converged is nullable (no optimizer); use the SCF receipt.
    need(result.get("ok") is True and result.get("state") == "done"
         and result.get("exit_code") == 0 and result.get("error") is None
         and result.get("converged") is None and result.get("energy_unit") == "hartree"
         and result.get("geometry_source") == ORIGIN and result.get("backend") == "cpu"
         and native.get("ok") is True and native.get("converged") is True
         and native.get("scf_converged") is True and native.get("device") == "cpu"
         and type(native.get("thermo_valid")) is bool
         and native["thermo_valid"] is native["thermo"].get("valid")
         and native["thermo_valid"] is result["thermo"].get("valid"),
         "FREQ state, units or thermochemistry status conflict")
    shared = ("energy", "energy_label", "basis", "basis_name", "basis_source",
              "cart", "spherical", "charge", "mult", "spin", "nao", "device",
              "scf_converged", "hessian", "hessian_kind", "modes_count",
              "gradient_ok", "gradient_max", "gradient_rms", "gradient_units",
              "frequencies", "imaginary", "n_imaginary", "stationary_point",
              "thermo_valid", "freq_model", "solvent_state", variant.match)
    need(all(k in result and k in native and _record(result[k]) == _record(native[k])
             for k in shared), "FREQ labels, harmonic data or model differ from native result")
    model = result["freq_model"]
    hmodel = result["hessian"]["model"]
    expect_basis = str(spec["basis"]).upper()
    method = str(spec["method"]).upper()
    need(matches_method(method, variant) and matches_method(native["method"], variant)
         and str(native["basis_name"]).upper() == str(native["basis"]).upper() == expect_basis
         and str(native["energy_label"]).upper() in model_energy_labels(expect_basis, variant)
         and native["cart"] is not spec["spherical"] and native["spherical"] is spec["spherical"]
         and native["charge"] == spec["charge"] == native["spin"] == 0 and native["mult"] == 1
         and native["basis_source"] == "builtin" and native["solvent_state"]["applied"] is False
         and native["modes_count"] == len(native["frequencies"])
         and all(matches_method(x["method"], variant) and str(x["basis"]).upper() == expect_basis
                 and x["df"] is False and x["backend"] == "pyscf" and x["backend_version"] == PIN
                 and x["hessian_kind"] == variant.hessian and x["cart"] is native["cart"]
                 and x["conv_tol"] == variant.conv_tol and x["max_cycle"] == 100 and x["device"] == "cpu"
                 for x in (model, hmodel)),
         "linked frequency method, geometry model or Hessian scope conflict")
    if native.get("ir_status") == "ok":
        irm = native["ir_model"]
        need(type(irm) is dict and irm.get("same_model_as_freq") is True
             and irm.get("units") == native.get("ir_units") == "km/mol"
             and irm.get("scf_method") == ("RHF" if variant is RHF else "RKS") and irm.get("solvent") is None
             and str(native.get("ir_method", "")).upper() in model_energy_labels(expect_basis, variant)
             and all(k in irm and _record(irm[k]) == _record(model[k]) for k in
                     ("method", "basis", "scf_grid", "df", "auxbasis", "conv_tol",
                      "max_cycle", "device", "spin", "mult")),
             "linked IR metadata and frequency model conflict")
    need(task["options"].get("ir", False) is spec["options"].get("ir", False)
         and (bool(spec["options"].get("ir")) or not native.get("ir_intensities")),
         "IR request does not match prepared or native FREQ")
    selected = "ir_solver" in task["options"]
    need(task["options"].get("ir_solver") == spec["options"].get("ir_solver")
         and selected == ("analytic_ir_verified" in result["acceptance"]["checks"])
         and (not selected or (type(task["resources"]["nproc"]) is int
                               and task["resources"]["nproc"] == spec["nproc"] == 1)),
         "linked analytic IR route, thread count or acceptance mismatch")
    b3lyp_ir_requested = b3lyp_linked_ir.selected(task["options"])
    need(task["options"].get(b3lyp_linked_ir.OPTION) is spec["options"].get(b3lyp_linked_ir.OPTION)
         and b3lyp_ir_requested == (b3lyp_linked_ir.CHECK in result["acceptance"]["checks"])
         and (not b3lyp_ir_requested or
              (variant is B3LYP and type(task["resources"]["nproc"]) is int
               and task["resources"]["nproc"] == spec["nproc"] == 1)),
         "linked B3LYP IR route, thread count or acceptance mismatch")


def verified_report(raw, full, molecule, registry_type):
    """Require both current committed generations and the displayed geometry."""
    rid, jid = raw.get("run_id"), raw.get("job_id")
    selector({"job_id": jid, "run_id": rid})
    origin = Path(full)
    need(origin.name == "result.json" and origin.resolve(strict=True) == origin,
         "not the fixed terminal result path")
    folder = origin.parent
    job = folder.parent.parent if folder.name == rid and folder.parent.name == "runs" else folder
    need(job.name == jid, "report source is not a registered FREQ job")
    manifest = registry_type.artifact_manifest_at(job.parent, jid)
    need(manifest["run_id"] == rid and manifest["generation"] == raw.get("generation")
         and manifest["state"] == "done", "report FREQ generation is no longer current")
    run = job / "runs" / rid
    terminal = read_json(run / "result.json")
    task = read_json(run / "task.json")
    spec = read_json(run / "input" / "job.json")
    native = read_json(run / "output" / "result.json")
    # An energy value without its original unit, model label or SCF state is
    # not a verified result. Compare the complete public mirror to the archived
    # Result (including type, not True == 1), not a short whitelist of values.
    need(_record(raw) == _record(read_json(origin)) == _record(terminal),
         "report result differs from committed FREQ result")
    variant = selected(spec["options"])
    need(variant is not None, "missing archived linked FREQ selector")
    _report_payload(terminal, native, task, spec, variant)
    accepted = terminal["acceptance"]
    need((task.get("id"), task.get("run_id"), task.get("generation")) ==
         (jid, rid, manifest["generation"]) and task.get("engine") == "pyscf"
         and task.get("job_type") == accepted.get("reported_job_type") == "freq"
         and accepted.get("requested_stages") == ["freq"] and accepted.get("mode") == "cpu"
         and accepted.get("outcome") == "ok" and accepted.get("returncode") == 0
         and {variant.freq_check, "convergence", "frequency_count"} <= set(accepted.get("checks", []))
         and raw.get("engine") == "pyscf", "missing accepted FREQ-only phase")
    chosen = spec["options"][variant.source]
    intent(task.get("options", {}), "freq")
    req = task.get("molecule", {})
    req_atoms = [[a["symbol"], *a["xyz"]] for a in req.get("atoms", [])]
    need(task["options"].get(variant.source) == chosen and not req.get("source_file")
         and same_atoms(req_atoms, spec["atoms"])
         and req.get("charge") == spec["charge"] == 0 and req.get("mult") == spec["mult"] == 1
         and str(task.get("basis", "")).upper() == str(spec["basis"]).upper()
         and str(task.get("method", "")).upper() == str(spec["method"]).upper(),
         "report archived FREQ task and preparation disagree")
    binding = load_source(job.parent, chosen, spec, registry_type)
    verify_frequency(native, binding)
    need(all(native.get(k) == terminal.get(k) for k in
             ("energy", "frequencies", "imaginary", "gradient_ok", "freq_model", variant.match))
         and all(native["thermo"].get(k) == v for k, v in terminal["thermo"].items()),
         "report native FREQ result differs from terminal values")
    # The verified linked report also shows IR. Do not pair committed
    # thermochemistry with altered root-mirror sticks or solver provenance.
    ir_fields = ("ir_frequencies", "ir_intensities", "ir_units", "ir_status", "ir_method",
                 "ir_model", "ir_solver", "ir_reason",
                 "analytic_ir_evidence", "shared_numeric_ir_evidence", b3lyp_linked_ir.FIELD)
    need(all(_record(raw.get(k)) == _record(terminal.get(k)) == _record(native.get(k))
             for k in ir_fields),
         "linked FREQ IR values/units/model differ from the committed result")
    aux = raw.get("extra")
    need(not isinstance(aux, dict) or not (set(aux) & set(ir_fields)),
         "linked FREQ IR may not be shadowed by external extra metadata")
    need(molecule is not None and same_atoms(
         [[a.sym, *(float(v) for v in a.xyz)] for a in molecule.atoms], spec["atoms"], XYZ_TOL),
         "report plotted geometry differs from the verified endpoint")
    return binding
