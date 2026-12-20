"""Validated finite-field contract for fixed-nuclei conventional RHF."""
import math

SCHEMA = "molviz.static-dipole-polarizability/1"
FIELD_AU = 0.001
SCF_TOL = 1e-12
GRAD_TOL = 1e-7
GAP_MIN = 0.02
OVERLAP_MIN = 0.95
MAX_ATOMS = 12
MAX_AO = 80
_REQUEST_KEYS = frozenset(("polarizability", "device", "allow_cpu_fallback", "df",
                           "conv_tol", "max_cycle", "hyperpolarizability"))


def requested(options):
    value = options.get("polarizability", False)
    if type(value) is not bool:
        raise ValueError("options.polarizability must be true or false")
    return value


def scope(job_type, method, charge, mult, device, solvent, ecp, natoms):
    if not (job_type == "sp" and str(method).strip().upper() in ("HF", "RHF")
            and type(charge) is int and charge == 0 and type(mult) is int and mult == 1
            and device == "cpu" and not solvent and not ecp and 0 < natoms <= MAX_ATOMS):
        raise ValueError("polarizability requires a neutral gas-phase all-electron CPU "
                         "conventional HF/RHF singlet sp with at most 12 atoms")


def request_settings(raw):
    unknown = sorted(set(raw).difference(_REQUEST_KEYS))
    if unknown:
        raise ValueError("unsupported polarizability options: " + ", ".join(unknown))
    if raw.get("df", False) is not False or raw.get("allow_cpu_fallback", False) is not False:
        raise ValueError("polarizability does not permit DF or CPU fallback")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _vec3(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_number, value))


def _point(record):
    if not (isinstance(record, dict) and record.get("scf_converged") is True
            and _vec3(record.get("dipole_e_bohr")) and _number(record.get("energy_hartree"))
            and _number(record.get("orbital_grad_norm"))
            and 0.0 <= record["orbital_grad_norm"] <= GRAD_TOL
            and _number(record.get("homo_lumo_gap_hartree"))
            and record["homo_lumo_gap_hartree"] >= GAP_MIN
            and _number(record.get("occupied_overlap_min"))
            and OVERLAP_MIN <= record["occupied_overlap_min"] <= 1.0 + 1e-10):
        raise ValueError("unconverged or numerically unsupported RHF field point")
    return record["dipole_e_bohr"], record["energy_hartree"]


def _close(a, b, atol, rtol):
    return abs(a-b) <= atol + rtol*max(abs(a), abs(b))


def summarize(origin, scf_tol, base, points):
    """Recompute evidence from raw field samples; reject malformed or unstable results."""
    if not (_vec3(origin) and _number(scf_tol) and 0.0 < scf_tol <= SCF_TOL
            and isinstance(points, list) and len(points) == 12):
        raise ValueError("incomplete polarizability field evidence")
    mu0, e0 = _point(base)
    tensors = []
    for level, h in enumerate((FIELD_AU, FIELD_AU/2)):
        tensor = [[None]*3 for _ in range(3)]
        for col in range(3):
            pair = []
            for j, sign in enumerate((-1, 1)):
                row = points[level*6+2*col+j]
                field = [0.0]*3
                field[col] = sign*h
                if not isinstance(row, dict) or not _vec3(row.get("field_au")) or row["field_au"] != field:
                    raise ValueError("missing, reordered or incorrect field sample")
                pair.append(_point(row))
            (minus, em), (plus, ep) = pair
            for i in range(3):
                tensor[i][col] = (plus[i]-minus[i])/(2*h)
            derivative = -(ep-em)/(2*h)
            curvature = -(ep+em-2*e0)/(h*h)
            if not (_close(derivative, mu0[col], 2e-4, 3e-3)
                    and _close(curvature, tensor[col][col], 2e-3, 5e-3)):
                raise ValueError("dipole and energy finite differences disagree")
        tensors.append(tensor)
    coarse, fine = tensors
    for i in range(3):
        for j in range(3):
            if not (_number(coarse[i][j]) and _number(fine[i][j])
                    and _close(coarse[i][j], fine[i][j], 2e-4, 3e-3)
                    and _close(coarse[i][j], coarse[j][i], 2e-4, 3e-3)
                    and _close(fine[i][j], fine[j][i], 2e-4, 3e-3)):
                raise ValueError("step-size agreement or tensor reciprocity failed")
    rich = [[(4*fine[i][j]-coarse[i][j])/3 for j in range(3)] for i in range(3)]
    if not all(_number(x) for row in rich for x in row):
        raise ValueError('nonfinite Richardson extrapolation')
    sym = [[(rich[i][j]+rich[j][i])/2 for j in range(3)] for i in range(3)]
    # Check positive semidefiniteness up to the absolute resolution floor,
    # using all principal minors of the symmetric shifted 3x3 matrix.
    a, b, c = (sym[i][i]+2e-4 for i in range(3))
    d, e, f = sym[0][1], sym[0][2], sym[1][2]
    if min(a, b, c, a*b-d*d, a*c-e*e, b*c-f*f,
           a*b*c+2*d*e*f-a*f*f-b*e*e-c*d*d) < 0:
        raise ValueError("non-positive-static-response RHF branch")
    return dict(schema=SCHEMA, method="conventional-RHF-finite-field", extrapolation="richardson-o2",
                units="au", axis_order=["x", "y", "z"], coordinate_origin_bohr=origin,
                field_step_au=FIELD_AU, fine_field_step_au=FIELD_AU/2,
                scf_conv_tol_hartree=scf_tol, tensor_au=sym,
                raw_tensor_coarse_au=coarse, raw_tensor_fine_au=fine, raw_tensor_extrapolated_au=rich,
                mean_au=sum(sym[i][i] for i in range(3))/3, zero_field=base, field_samples=points)


def verify(payload, energy):
    if not isinstance(payload, dict) or not _number(energy):
        raise ValueError("missing polarizability result")
    expected = summarize(payload.get("coordinate_origin_bohr"),
                         payload.get("scf_conv_tol_hartree"),
                         payload.get("zero_field"), payload.get("field_samples"))
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("polarizability metadata or derived values do not match raw evidence")
    if energy != expected["zero_field"]["energy_hartree"]:
        raise ValueError("polarizability zero-field energy differs from native result")
    return expected
