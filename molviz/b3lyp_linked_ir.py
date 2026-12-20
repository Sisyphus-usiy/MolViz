"""Harmonic stick IR from the *same* displaced RKS states as linked B3LYP FREQ."""

import math

if __package__:
    from . import b3lyp_link as linked
else:
    import b3lyp_link as linked

OPTION = "b3lyp_linked_ir"
FIELD = "b3lyp_linked_ir_evidence"
CHECK = "b3lyp_linked_ir_verified"
SOLVER = "linked-b3lyp-numeric-displacements-v1"
SCHEMA = "molviz.b3lyp-linked-ir/1"
HESSIAN_FIELD = "b3lyp_linked_dipoles"
BOHR_ANGSTROM = .52917721092  # Pinned PySCF 2.15.1 geometry convention.
DEBYE_PER_E_BOHR = 2.541746415744903
IR_FACTOR = 42.2561           # (D/Å/sqrt(amu))^2 -> km/mol.
GROUP_GAP_CM = 0.10           # Adjacent modes closer than the working resolution.
TRANSLATION_MAX = .005       # D/Å, neutral-model derivative residual.
MODEL_FIELDS = ("method", "basis", "scf_grid", "df", "auxbasis", "conv_tol",
                "max_cycle", "device", "spin", "mult", "xc", "grid_policy",
                "conv_tol_grad", "libxc_version", "backend", "backend_version")


def selected(options):
    return options.get(OPTION) is True


def check_intent(options, phase):
    if OPTION in options and not (selected(options) and phase == "freq"
            and "b3lyp_opt_source" in options and options.get("ir") is True
            and "ir_solver" not in options):
        raise ValueError(OPTION + " requires true, verified B3LYP FREQ source, ir:true and no ir_solver override")


def _array(data, shape, label):
    import numpy as np
    vals = np.asarray(data)
    if vals.shape != shape or vals.dtype.kind not in "fiu" or not np.isfinite(vals).all():
        raise ValueError("Invalid linked IR " + label)
    return np.asarray(vals, dtype=float)


def native_dipole(center, moved, target):
    """Use the actual shifted RKS density, before any other SCF or model call."""
    import numpy as np
    from pyscf.dft.rks import RKS
    native, mol = center.mol, moved.mol
    n = native.nao_nr()
    if (type(moved) is not RKS or moved.converged is not True
            or mol.charge or mol.spin or mol.has_ecp() or mol._pseudo or mol.symmetry
            or mol.cart is not native.cart or mol._basis != native._basis
            or mol.nelectron != native.nelectron or mol.nao_nr() != n
            or not np.array_equal(mol.atom_charges(), native.atom_charges())
            or not np.array_equal(mol.atom_coords(), target)):
        raise ValueError("Displaced linked IR state differs from its native Hessian geometry/model")
    density = _array(moved.make_rdm1(), (n,n), "displaced density")
    overlap = _array(moved.get_ovlp(), (n,n), "displaced overlap")
    if (np.max(np.abs(density-density.T)) > 1e-10
            or abs(np.einsum("ij,ji->",density,overlap)-mol.nelectron) > 2e-8):
        raise ValueError("Displaced linked IR density fails symmetry or electron-count check")
    with mol.with_common_orig((0.,0.,0.)):
        pos = _array(mol.intor_symmetric("int1e_r", comp=3), (3,n,n), "position integrals")
    dipole = DEBYE_PER_E_BOHR * (
        mol.atom_charges() @ target - np.einsum("cij,ji->c", pos, density))
    return _array(dipole, (3,), "total dipole").tolist()


def _derive(meta, count):
    import numpy as np
    rows, stencil = meta.get(HESSIAN_FIELD), meta.get("b3lyp_stencil")
    if (type(rows) is not list or len(rows) != 6*count
            or type(stencil) is not list or len(stencil) != len(rows)):
        raise ValueError("Linked IR needs every verified Hessian displacement")
    dipoles = []
    for j,(row,h) in enumerate(zip(rows,stencil)):
        if (type(row) is not list or len(row) != 5
                or any(type(x) is not int for x in row[:3])
                or row[:3] != [j//6,(j//2)%3,1 if j%2==0 else -1]
                or row[:3] != h[:3] or row[3] != h[3]["sha256"]
                or type(row[4]) is not list or any(type(x) not in (float,int) for x in row[4])):
            raise ValueError("Linked IR dipole displacements do not match the native Hessian")
        dipoles.append(_array(row[4],(3,),"total dipole"))
    D = np.asarray(dipoles)
    D = (D[::2] - D[1::2]).T / (2 * linked.STEP_BOHR * BOHR_ANGSTROM)
    trans = float(np.max(np.abs(D.reshape(3,count,3).sum(axis=1))))
    if not 0 <= trans <= TRANSLATION_MAX:
        raise ValueError("Linked IR violates the neutral translational dipole sum rule")
    return D, trans


def rebuild(data, binding, harmonic):
    """Rebuild signed derivatives, frequency-matched mode projections and cluster sums.

    harmonic: (computed native-matching frequency columns, mass-weighted modes, masses).
    Each row and source is linked by the adapter to the archived native Hessian.
    """
    import numpy as np
    hs = data["hessian"]
    n = len(binding["receipt"]["atoms_angstrom"])
    values, Q, masses = harmonic
    values = _array(values,(len(data["frequencies"]),),"mode frequencies")
    Q = _array(Q,(3*n,len(values)),"modes")
    masses = _array(masses,(n,),"masses")
    if (data.get("gradient_ok") is not True or data.get("thermo_valid") is not True
            or data.get("thermo",{}).get("valid") is not True
            or data.get("stationary_point") != "minimum" or data.get("imaginary") != []
            or len(values) == 0 or min(values) < linked.MIN_FREQ_THERMO):
        raise ValueError("Linked IR requires a verified stationary minimum with no unresolved soft modes")
    D, trans = _derive(hs,n)
    modal = D @ (np.repeat(masses**-.5,3)[:,None] * Q)
    I = _array(IR_FACTOR*np.sum(modal**2, axis=0),(len(values),),"modal intensities")
    clusters = []
    # Use native reported frequencies to make the grouping boundary replay-stable.
    freqs = data["frequencies"]
    for j,f in enumerate(freqs):
        if j and f-freqs[j-1] <= GROUP_GAP_CM:
            clusters[-1].append(j)
        else:
            clusters.append([j])
    groups = [{"mode_indices_1based": [k+1 for k in idx],
        "wavenumber_cm": round(math.fsum(freqs[k] for k in idx)/len(idx),4),
        "intensity_km_mol": round(math.fsum(float(I[k]) for k in idx),4)}
        for idx in clusters]
    return dict(schema=SCHEMA,solver=SOLVER,source=binding["source"],
                generation=binding["generation"],center_grid_sha256=binding["receipt"]["grid"]["sha256"],
                reused_displaced_scf_count=6*n,additional_ir_scf_count=0,step_bohr=linked.STEP_BOHR,
                step_angstrom=linked.STEP_BOHR*BOHR_ANGSTROM,derivative_units="Debye/Angstrom",
                spectrum_units="km/mol",translation_sum_rule_max=trans,group_gap_cm=GROUP_GAP_CM,
                dipole_derivative_debye_angstrom=D.tolist(),groups=groups)


def ir_model(data):
    model = data["freq_model"]
    return {**{k:model[k] for k in MODEL_FIELDS},
            "scf_method":"RKS","dipole_derivative":"numeric-shared-native-displaced-SCF",
            "solver":SOLVER,"step_bohr":linked.STEP_BOHR,"step_angstrom":linked.STEP_BOHR*BOHR_ANGSTROM,
            "units":"km/mol","same_model_as_freq":True,"solvent":None}


def populate(data, binding, harmonic):
    proof = rebuild(data,binding,harmonic)
    data.update({FIELD:proof,"ir_model":ir_model(data),
                 "ir_status":"ok","ir_units":"km/mol","ir_reason":None,
                 "ir_method":"B3LYP/"+binding["receipt"]["model"]["basis"],
                 "ir_frequencies":[g["wavenumber_cm"] for g in proof["groups"]],
                 "ir_intensities":[g["intensity_km_mol"] for g in proof["groups"]]})


def verify(data, binding, harmonic, record):
    proof = rebuild(data,binding,harmonic)
    saved = data.get(FIELD)
    if (type(saved) is not dict or set(saved) != set(proof)
            or any(record(saved[k]) != record(v) for k,v in proof.items()
                   if k not in ("groups","translation_sum_rule_max","dipole_derivative_debye_angstrom"))
            or type(saved["translation_sum_rule_max"]) not in (float,int)
            or not math.isfinite(saved["translation_sum_rule_max"])
            or abs(saved["translation_sum_rule_max"]-proof["translation_sum_rule_max"]) > 1e-11
            or data.get("ir_status") != "ok" or data.get("ir_reason") is not None
            or data.get("ir_units") != "km/mol"
            or data.get("ir_method") != "B3LYP/"+binding["receipt"]["model"]["basis"]
            or data.get("ir_solver") is not None
            or record(data.get("ir_model")) != record(ir_model(data))):
        raise ValueError("Linked numeric IR provenance/model does not match the accepted calculation")
    import numpy as np
    shape = (3,3*len(binding["receipt"]["atoms_angstrom"]))
    if np.max(np.abs(_array(saved["dipole_derivative_debye_angstrom"],shape,"recorded derivative")
                   - _array(proof["dipole_derivative_debye_angstrom"],shape,"replayed derivative"))) > 1e-11:
        raise ValueError("Linked IR signed dipole derivative disagrees with actual samples")
    groups=data.get(FIELD,{}).get("groups")
    if type(groups) is not list or len(groups)!=len(proof["groups"]):
        raise ValueError("Linked IR grouped mode count differs")
    for a,b in zip(groups,proof["groups"]):
        if (type(a) is not dict or set(a)!=set(b)
                or record(a["mode_indices_1based"]) != record(b["mode_indices_1based"])
                or record(a["wavenumber_cm"]) != record(b["wavenumber_cm"])
                or type(a["intensity_km_mol"]) not in (float,int)
                or not math.isfinite(a["intensity_km_mol"]) or a["intensity_km_mol"]<0
                or abs(a["intensity_km_mol"]-b["intensity_km_mol"])>2e-8):
            raise ValueError("Linked IR modal projection disagrees with the signed Hessian")
    if (record(data.get("ir_frequencies")) != record([g["wavenumber_cm"] for g in groups])
            or record(data.get("ir_intensities")) != record([g["intensity_km_mol"] for g in groups])):
        raise ValueError("Linked IR public sticks disagree with their replayed projection")
