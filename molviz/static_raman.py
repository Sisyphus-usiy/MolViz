"""One-mode nonresonant Raman activity from static RHF finite fields."""
import math

if __package__:
    from . import static_alpha
else:  # standalone worker launched by a separate PySCF interpreter
    import static_alpha

SCHEMA = "molviz.rhf-static-nonresonant-raman/1"
MASS_MODEL = "pyscf-standard-isotope-average-amu"
BOHR_ANGSTROM = 0.52917721092
STEP = 0.01  # angstrom * sqrt(amu)
MIN_FREQUENCY = 100.
MIN_SEPARATION = 2.  # cm^-1; no basis-dependent individual line in a degenerate subspace
GRAD_MAX = 5e-5  # Ha/bohr; direct analytic nuclear gradient per-atom vector norm
MAX_ATOMS = 8
MAX_AO = 50
_GEOM_TOL = 2e-8  # angstrom
_KEYS = frozenset(("raman_mode", "raman_depolarization", "device", "allow_cpu_fallback", "df",
                   "conv_tol", "max_cycle", "freq_method"))


def requested(options, engine, job_type):
    if "raman_mode" not in options:
        return None
    value = options["raman_mode"]
    if type(value) is not int or not 1 <= value <= 3*MAX_ATOMS-5:
        raise ValueError("options.raman_mode must be a positive 1-based mode index")
    if engine != "pyscf" or job_type != "freq":
        raise ValueError("options.raman_mode requires engine=pyscf and job_type=freq")
    return value


def request_settings(raw):
    unknown = sorted(set(raw).difference(_KEYS))
    if unknown:
        raise ValueError("unsupported Raman options: " + ", ".join(unknown))
    if (raw.get("df", False) is not False or raw.get("allow_cpu_fallback", False) is not False
            or raw.get("freq_method", "analytic") != "analytic"):
        raise ValueError("Raman requires an analytic conventional RHF Hessian, no DF or CPU fallback")


def scope(job_type, method, charge, mult, device, solvent, ecp, natoms):
    if not (job_type == "freq" and str(method).strip().upper() in ("HF", "RHF")
            and type(charge) is int and charge == 0 and type(mult) is int and mult == 1
            and device == "cpu" and not solvent and not ecp and 2 <= natoms <= MAX_ATOMS):
        raise ValueError("Raman requires neutral gas-phase all-electron CPU HF/RHF singlet freq (2..8 atoms)")


def _num(x, bound=1e12):
    return type(x) in (int, float) and abs(x) <= bound


def _rows(value, n, bound=1e12):
    return (isinstance(value, list) and len(value) == n
            and all(isinstance(row, list) and len(row) == 3
                    and all(_num(x,bound) for x in row) for row in value))


def _same_coords(a, b):
    return (len(a) == len(b)
            and all(abs(x-y) <= _GEOM_TOL for ar, br in zip(a,b) for x,y in zip(ar,br)))


def _center(raw, request_mode, frequencies, symbols, request_coords):
    if not isinstance(raw, dict) or raw.get("mass_model") != MASS_MODEL:
        raise ValueError("missing or unsupported Raman mode evidence")
    if type(raw.get("mode")) is not int or raw["mode"] != request_mode:
        raise ValueError("Raman mode does not match the request")
    f = raw.get("frequency_cm1")
    if (not isinstance(frequencies, list) or not 1 <= request_mode <= len(frequencies)
            or any(not _num(x, 1e5) or x < 50 for x in frequencies)
            or not _num(f,1e5) or f < MIN_FREQUENCY or f != frequencies[request_mode-1]
            or any(abs(x-f) < max(MIN_SEPARATION, 1e-4*f)
                   for i,x in enumerate(frequencies, 1) if i != request_mode)):
        raise ValueError("Raman requires a stable minimum and an isolated real mode at least 100 cm^-1")
    n = len(symbols)
    pos, grads, vec = (raw.get(name) for name in ("coordinates_angstrom",
                                                  "analytic_gradient_ha_bohr",
                                                  "mode_vector_amu_inv_sqrt"))
    masses = raw.get("masses_amu")
    if (not 2 <= n <= MAX_ATOMS or raw.get("symbols") != symbols
            or not (_rows(pos,n,1e4) and _rows(request_coords,n,1e4) and _same_coords(pos,request_coords)
                    and _rows(grads,n,1e4) and _rows(vec,n,2.0))
            or not isinstance(masses,list) or len(masses) != n
            or not all(_num(x,300.) and x > .5 for x in masses)):
        raise ValueError("invalid Raman geometry, gradient, mass or mode array")
    for i in range(n):
        if any(symbols[j] == symbols[i] and masses[i] != masses[j] for j in range(i)):
            raise ValueError("inconsistent isotope-averaged masses within one element")
    gmax = max(math.hypot(*g) for g in grads)
    if gmax > GRAD_MAX:
        raise ValueError("Raman requires an analytic max atom gradient norm <= 5e-5 Ha/bohr")
    norm = math.fsum(m*math.fsum(x*x for x in u) for m,u in zip(masses,vec))
    trans = [math.fsum(m*u[j] for m,u in zip(masses,vec)) for j in range(3)]
    com = [math.fsum(m*r[j] for m,r in zip(masses,pos))/sum(masses) for j in range(3)]
    rel = [[x-c for x,c in zip(r,com)] for r in pos]
    rot = [math.fsum(m*(r[j]*u[k]-r[k]*u[j]) for m,r,u in zip(masses,rel,vec))
           for j,k in ((1,2),(2,0),(0,1))]
    if (abs(norm-1) > 1e-7 or math.hypot(*trans) > 1e-6
            or math.hypot(*rot) > 1e-6*max(1.,max(math.hypot(*r) for r in rel))):
        raise ValueError("Raman mode is not mass-normalized and Eckart-projected")
    return gmax


def center_check(center, request_mode, frequencies, symbols, request_coords):
    """Reject invalid modes without spending 52 additional RHF kernels."""
    return _center(center, request_mode, frequencies, symbols, request_coords)


def _derivative(minus, plus, h, field="fine"):
    key = "raw_tensor_coarse_au" if field == "coarse" else "raw_tensor_fine_au"
    a, b = minus[key], plus[key]
    # Symmetrize only already-accepted static response; BOHR^3 converts volume.
    return [[BOHR_ANGSTROM**3 * ((b[i][j]+b[j][i])-(a[i][j]+a[j][i]))/(4*h)
             for j in range(3)] for i in range(3)]


def invariants(d):
    """d = d(alpha volume in angstrom^3)/dQ in angstrom^2/sqrt(amu)."""
    if not (_rows(d,3) and all(d[i][j] == d[j][i] for i in range(3) for j in range(3))):
        raise ValueError("Raman derivative must be a finite symmetric 3x3 tensor")
    a,b,c = [d[i][i] for i in range(3)]
    mean = (a+b+c)/3
    gamma2 = ((a-b)**2+(b-c)**2+(c-a)**2
              + 6*(d[0][1]**2+d[1][2]**2+d[2][0]**2))/2
    return mean, gamma2, 45*mean**2 + 7*gamma2


def summarize(raw, request_mode, frequencies, symbols, request_coords, expected_scf_tol):
    gmax = _center(raw, request_mode, frequencies, symbols, request_coords)
    pos, vec = raw["coordinates_angstrom"], raw["mode_vector_amu_inv_sqrt"]
    samples = raw.get("samples")
    if not isinstance(samples, list) or len(samples) != 4:
        raise ValueError("Raman requires four displacement samples")
    all_alpha = []
    for sample,q in zip(samples,(-STEP,STEP,-STEP/2,STEP/2)):
        if not (isinstance(sample,dict) and _num(sample.get("q_angstrom_sqrt_amu"))
                and sample["q_angstrom_sqrt_amu"] == q
                and _num(sample.get("center_occupied_overlap_min"))
                and static_alpha.OVERLAP_MIN <= sample["center_occupied_overlap_min"] <= 1+1e-10
                and _rows(sample.get("coordinates_angstrom"),len(symbols),1e4)):
            raise ValueError("invalid Raman displacement or changed RHF occupied space")
        coords = sample["coordinates_angstrom"]
        expected_coords = [[r+q*v for r,v in zip(row,u)] for row,u in zip(pos,vec)]
        if not _same_coords(coords,expected_coords):
            raise ValueError("Raman displacement geometry does not match the weighted mode")
        alpha = static_alpha.verify(sample.get("polarizability"),sample.get("zero_field_energy_hartree"))
        origin = [math.fsum(row[j] for row in coords)/len(coords)/BOHR_ANGSTROM for j in range(3)]
        if (alpha["scf_conv_tol_hartree"] != expected_scf_tol
                or not all(abs(a-b) < 1e-7 for a,b in zip(origin,alpha["coordinate_origin_bohr"]))):
            raise ValueError("Raman field sample tolerance or center does not match requested displacement")
        all_alpha.append(alpha)
    coarse = _derivative(*all_alpha[:2],STEP)
    fine = _derivative(*all_alpha[2:],STEP/2)
    # Check both Q and electric-field step sizes independently at both levels.
    coarse_field_coarse_q = _derivative(*all_alpha[:2],STEP,field="coarse")
    coarse_field_fine_q = _derivative(*all_alpha[2:],STEP/2,field="coarse")
    for other in (coarse,coarse_field_coarse_q,coarse_field_fine_q):
        if any(abs(a-b) > 5e-3 + .01*max(abs(a),abs(b))
               for row,alt in zip(fine,other) for a,b in zip(row,alt)):
            raise ValueError("Raman tensor derivative is not stable under nuclear and field step halving")
    mean, gamma2, activity = invariants(fine)
    return dict(schema=SCHEMA, mode=request_mode, frequency_cm1=raw["frequency_cm1"],
                derivative_tensor_a2_sqrtamu_inv=fine, mean_derivative_a2_sqrtamu_inv=mean,
                anisotropic_derivative_squared_a4_amu_inv=gamma2,
                activity_a4_amu_inv=activity, diagnostic_max_atom_gradient_ha_bohr=gmax,
                step_angstrom_sqrt_amu=STEP, derivative_coarse_q_a2_sqrtamu_inv=coarse,
                derivative_coarse_field_coarse_q_a2_sqrtamu_inv=coarse_field_coarse_q,
                derivative_coarse_field_fine_q_a2_sqrtamu_inv=coarse_field_fine_q,
                mass_model=MASS_MODEL, masses_amu=raw["masses_amu"],
                mode_vector_amu_inv_sqrt=vec, geometry_angstrom=pos, symbols=symbols,
                analytic_gradient_ha_bohr=raw["analytic_gradient_ha_bohr"],
                displacement_samples=samples)
