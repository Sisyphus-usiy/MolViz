"""Opt-in harmonic 0-0 estimate for independently checked RHF/CIS endpoints."""
from __future__ import annotations

import math

if __package__:
    from . import raman_all_modes, td_emission, tdopt_curvature as C
else:
    import raman_all_modes, td_emission
    import tdopt_curvature as C

OPTION = "tdopt_harmonic_00"
RAW_FIELD = "tdopt_harmonic_00_evidence"
FIELD = "tdopt_adiabatic_harmonic_00"
CHECK = "tdopt_adiabatic_harmonic_00_verified"
RAW_SCHEMA = "molviz.rhf-cis-harmonic-00-evidence/1"
SCHEMA = "molviz.rhf-cis-harmonic-00/1"
MODEL = "gas-neutral-conventional-all-electron-rhf-cis-singlet"
OPT_MAX = 80
GROUND_GMAX = 5e-6
GROUND_GNORM = 8e-6
MAX_FREQ_ERROR = .15
MIN_FREQ = 100.
MAX_CENTER_ENERGY_ERROR = 5e-9
# A gap is a signed energy difference, never an absolute value.
SUPPORTED_OPTIONS = frozenset({
    OPTION, "tdopt_harmonic_modes", C.OPTION, C.anchor.OPTION,
    "vertical_emission", "td_state", "td_solver", "td_singlet", "tdopt_fc_progression",
    "tdopt_polyatomic_fc",
    "df", "device", "allow_cpu_fallback", "conv_tol", "max_cycle", "maxsteps",
})
REF_OVERLAP_MIN = .999
LINEAR_LANDING_MAX_BOHR = 1e-4
GEOMOPT_TOL = dict(
    convergence_energy=1e-10, convergence_grms=1.5e-6, convergence_gmax=3e-6,
    convergence_drms=2e-5, convergence_dmax=4e-5,
)


def requested(options, engine, job, method):
    choose = options.get(OPTION, False)
    C.need(type(choose) is bool, OPTION + " must be true or false")
    if choose:
        C.need(not set(options).difference(SUPPORTED_OPTIONS), "unsupported option with " + OPTION)
        C.need(options.get("tdopt_harmonic_modes") is True and C.requested(options, engine, job, method),
               OPTION + " requires explicit anchored RHF/TDA, positive curvature and tdopt_harmonic_modes")
    return choose


def geometry_guard(x):
    """Optimizer iterates do not have a fixed molecular rigid rank."""
    import numpy as np
    n=len(x)
    C.need(2<=n<=C.MAX_N and x.shape==(n,3) and np.isfinite(x).all() and C.mx(x)<=100
           and min(np.linalg.norm(x[i]-x[j]) for i in range(n) for j in range(i))>=.75,
           "ground geometry outside numerical scope")


def endpoint_geometry(landing):
    """Only snap within a strict tolerance, then test all five-rank vibrations."""
    import numpy as np
    geometry_guard(landing)
    try:
        C.frame(landing)
    except C.CurvatureError as exc:
        if "near-linear endpoint" not in str(exc):
            raise
        center=landing.mean(axis=0)
        rel=landing-center
        _,_,Vt=np.linalg.svd(rel,full_matrices=False)
        axis=Vt[0]
        exact=center+np.outer(rel@axis,axis)
        C.need(float(np.max(np.linalg.norm(exact-landing,axis=1)))<=LINEAR_LANDING_MAX_BOHR,
               "ground near-linear landing is outside exact-line displacement budget")
        C.need(C.frame(exact)[3]==5,"ground exact-line landing construction failed")
        return exact,"verified-linear-landing"
    return landing,"none"


def header(initial, end, state, basis, cart, nao, no, curvature):
    return dict(
        schema=RAW_SCHEMA, electronic_model=MODEL, backend_version=C.VERSION,
        charge=0, spin=0, response_root=state, basis=basis.strip().lower(),
        cart=cart, nao=nao, nocc=no, source_initial_sha256=C.signature(initial["xyz"]),
        source_excited_frame_sha256=C.signature(end),
        source_excited_curvature_sha256=C.signature(curvature),
    )


def _scalar_reconstruct(ground, center, d):
    """Reconstruct two complete scalar energy stencils and extrapolate h² error."""
    import numpy as np
    C.required_keys(center, ("energy_hartree", "ao_commutator", "minimum_occupied_overlap"))
    center_energy = center["energy_hartree"]
    C.need(C.finite(center_energy) and C.finite(center["ao_commutator"], 0, 1e-10)
           and C.finite(center["minimum_occupied_overlap"], 1-2e-8, 1+2e-8),
           "ground RHF and direct AO fixed point disagree or are not stationary")
    plan = list(C.scalar_plan(d))
    rows = ground["scalar_points"]
    C.need(type(rows) is list and len(rows) == len(plan), "missing ground direct AO energy stencil")
    spectra, grads = [], []
    width = 2*d*d
    for pos, h in enumerate(C.SCALAR_STEPS):
        M, grad = np.zeros((d, d)), np.zeros(d)
        data = {}
        for offsets, sample in zip(plan[pos*width:(pos+1)*width], rows[pos*width:(pos+1)*width]):
            C.required_keys(sample, ("offsets_bohr", "energy_hartree", "ao_commutator", "minimum_occupied_overlap"))
            e = sample["energy_hartree"]
            C.need(C.signature(sample["offsets_bohr"])==C.signature(offsets) and C.finite(e)
                   and C.finite(sample["ao_commutator"], 0, 1e-10)
                   and C.finite(sample["minimum_occupied_overlap"], REF_OVERLAP_MIN, 1+2e-8),
                   "invalid ground scalar point or occupied-state continuation")
            ident=tuple(round(v/h) for v in offsets)
            data[ident] = e-center_energy
        for i in range(d):
            q = np.eye(d, dtype=int)[i]
            ep, em = [data[tuple(t*q)] for t in (1,-1)]
            grad[i] = (ep-em)/(2*h)
            M[i,i] = (ep+em)/(h*h)
            for j in range(i):
                p = np.eye(d, dtype=int)[j]
                M[i,j] = M[j,i] = math.fsum(
                    a*b*data[tuple(a*q+b*p)] for a in (-1,1) for b in (-1,1)
                )/(4*h*h)
        spectra.append(M)
        grads.append(grad)
    return (4*spectra[1]-spectra[0])/3, (4*grads[1]-grads[0])/3


def summarize(raw, initial, end, state, basis, cart, nao, no, curvature, excited_harmonic):
    """Adapter rebuilds both numerical minimum assessments and all output units."""
    import numpy as np
    from . import tdopt_harmonic as H
    from .vib_kernel import _MASS, CM, H as PLANCK, C as LIGHT, EH
    hp = H.verify(excited_harmonic, curvature, end, state, basis, cart, nao, no)
    tags = [a[0] for a in end["xyz"]]
    C.scope(basis, tags, 0)
    C.need(tags == [a[0] for a in initial["xyz"]], "initial and excited atom order disagree")
    meta = header(initial, end, state, basis, cart, nao, no, curvature)
    C.required_keys(raw, (*meta, "ground"))
    C.need(C.signature({k:raw[k] for k in meta})==C.signature(meta),
           "ground receipt belongs to a different TDOPT geometry, state, basis or electronic model")
    g = raw["ground"]
    C.required_keys(g, ("geometry_bohr", "optimizer_landing_bohr", "geometry_reconditioning",
                        "internal_basis", "energy_hartree", "gradient_hartree_per_bohr",
                        "hessian_hartree_per_bohr2", "native_orbital_residual", "orbital_stability",
                        "optimizer_calls", "initial_geometry_bohr", "scalar_center", "scalar_points"))
    n = len(tags)
    v0 = C.arr(g["initial_geometry_bohr"], (n,3))
    q0 = C.arr([a[1:] for a in initial["xyz"]], (n,3))
    C.need(C.near(v0*C.BOHR_ANG, q0, 8e-8), "ground optimization did not start from same ordered input")
    x = C.arr(g["geometry_bohr"], (n,3))
    landed, reconditioning = endpoint_geometry(C.arr(g["optimizer_landing_bohr"],(n,3)))
    C.need(reconditioning==g["geometry_reconditioning"] and C.near(landed,x,2e-11),
           "qualified ground geometry differs from the checked optimizer landing")
    B, T, R, rank = C.frame(x, g["internal_basis"])
    d = B.shape[1]
    gradient = C.arr(g["gradient_hartree_per_bohr"], (n,3))
    Eg = g["energy_hartree"]
    C.need(C.finite(Eg) and C.finite(g["native_orbital_residual"],0,1e-8)
           and type(g["optimizer_calls"]) is int and 1<=g["optimizer_calls"]<=OPT_MAX+2
           and C.mx(gradient)<=GROUND_GMAX and np.linalg.norm(B.T@gradient.ravel())<=GROUND_GNORM
           and C.mx(gradient.sum(axis=0))<=1e-8 and C.mx(np.cross(x-x.mean(axis=0),gradient).sum(axis=0))<=1e-8,
           "ground optimizer did not produce a stationary qualified RHF endpoint")
    try:
        raman_all_modes.verify_stability(g["orbital_stability"],no*(nao-no))
    except ValueError as exc:
        raise C.CurvatureError("missing or nonpositive ground RHF orbital stability") from exc
    K, scalar_gradient = _scalar_reconstruct(g, g["scalar_center"], d)
    C.need(abs(Eg-g["scalar_center"]["energy_hartree"])<=MAX_CENTER_ENERGY_ERROR
           and C.near(scalar_gradient,B.T@gradient.ravel(),3e-7),
           "ground scalar RHF stationary energy/gradient did not match native evaluation")
    native = C.arr(g["hessian_hartree_per_bohr2"], (3*n,3*n))
    ward_g = np.column_stack([np.cross(a,gradient).ravel() for a in np.eye(3)])
    C.need(C.mx(native-native.T)<=2e-7 and C.mx(native@T)<=2e-7
           and C.mx(native@R-ward_g)<=2e-7, "ground RHF Hessian fails Cartesian/rigid identities")
    ref = H._ward_matrix(K,B,R,ward_g)
    masses = np.array([_MASS[z] for z in tags],dtype=float)
    C.need(C.signature(hp["masses_amu"])==C.signature(masses.tolist()),
           "nuclear mass convention differs between endpoints")
    W,s,_,_ = H._projection(x,masses,B,T,R,rank)
    def eval_freq(A):
        M = W.T @ (A/(s[:,None]*s[None,:])) @ W
        a = np.linalg.eigvalsh((M+M.T)/2)
        C.need(a[0]>(MIN_FREQ/CM)**2, "ground endpoint is a saddle or has unresolved soft curvature")
        return CM*np.sqrt(a)
    fn, fr = eval_freq(native), eval_freq(ref)
    diff = C.mx(fn-fr)
    C.need(diff<=MAX_FREQ_ERROR, "ground native and independent AO scalar harmonic frequencies disagree")
    conv = .5 * PLANCK * LIGHT * 100 / EH
    z_g = conv*float(fn.sum())
    z_e = hp["excited_state_harmonic_zpe_hartree"]
    Ee = curvature["center_native"]["energy"]
    Esq = curvature["center_native"]["scf_energy"]
    opt_e = end["energy"]
    # Use the tightly recertified electronic center paired with the actual
    # excited-state derivatives, retaining the legacy vertical-line reference.
    vert = opt_e-end["scf_energy"]
    ad = Ee-Eg
    gap = math.fsum([ad,z_e,-z_g])
    C.need(Eg <= Esq+MAX_CENTER_ENERGY_ERROR and
           all(C.finite(v,td_emission.MIN_GAP_HARTREE,100.) for v in (vert,ad,gap)),
           "ground endpoint not below the excited-geometry RHF reference or transition gap is unresolved")
    ev = gap*td_emission.HARTREE_TO_EV
    return dict(
        schema=SCHEMA, electronic_model=MODEL, backend_version=C.VERSION,
        basis=meta["basis"], cart=cart, mass_model=H.MASS_MODEL, masses_amu=masses.tolist(),
        excited_state_index=state, ground_state_index=0,
        ground_geometry_angstrom=[[z,*row.tolist()] for z,row in zip(tags,x*C.BOHR_ANG)],
        excited_geometry_angstrom=end["xyz"], ground_rigid_rank=rank, excited_rigid_rank=hp["rigid_rank"],
        ground_electronic_energy_hartree=Eg, excited_electronic_energy_hartree=Ee,
        excited_optimizer_electronic_energy_hartree=opt_e,
        excited_center_recompute_delta_hartree=Ee-opt_e,
        ground_frequencies_cm1=fn.tolist(), ground_independent_frequencies_cm1=fr.tolist(),
        ground_frequency_crosscheck_max_cm1=diff, excited_frequencies_cm1=hp["frequencies_cm1"],
        ground_geometry_reconditioning=reconditioning,
        ground_harmonic_zpe_hartree=z_g, excited_harmonic_zpe_hartree=z_e,
        delta_zpe_hartree=z_e-z_g, adiabatic_electronic_gap_hartree=ad,
        vertical_reference_emission_gap_hartree=vert, harmonic_00_hartree=gap,
        harmonic_00_ev=ev, harmonic_00_cm1=ev/td_emission.HC_EV_NM*1e7,
        harmonic_00_vacuum_nm=td_emission.HC_EV_NM/ev,
        endpoint_scope="two-checked-local-numerical-minima",
        harmonic_estimate_only=True, no_line_shape_or_transition_strength=True,
        native_ground_evidence_sha256=C.signature(raw),
        excited_harmonic_sha256=C.signature(hp),
    )

