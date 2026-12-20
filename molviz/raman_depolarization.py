"""Orientationally averaged polarized Placzek depolarization ratio, no intensities."""
import math

from . import static_raman

SCHEMA = "molviz.rhf-raman-polarized-depolarization/1"
MIN_TENSOR_NORM = .005  # in the derivative units, empirical floor
MAX_RATIO_SPREAD = .02  # dimensionless, empirical step-sensitivity criterion
TENSORS = {
    "fine_q_fine_field": "derivative_tensor_a2_sqrtamu_inv",
    "coarse_q_fine_field": "derivative_coarse_q_a2_sqrtamu_inv",
    "coarse_q_coarse_field": "derivative_coarse_field_coarse_q_a2_sqrtamu_inv",
    "fine_q_coarse_field": "derivative_coarse_field_fine_q_a2_sqrtamu_inv",
}


def requested(options, engine, job_type):
    flag = options.get("raman_depolarization", False)
    if type(flag) is not bool:
        raise ValueError("options.raman_depolarization must be true or false")
    if flag and static_raman.requested(options,engine,job_type) is None:
        raise ValueError("Raman depolarization requires a verified options.raman_mode")
    return flag


def _channels(tensor):
    mean,gamma2,_ = static_raman.invariants(tensor)
    parallel = 45*mean**2 + 4*gamma2
    perpendicular = 3*gamma2
    return mean,gamma2,parallel,perpendicular


def _norm(tensor):
    return math.hypot(*(x for row in tensor for x in row))


def summarize(raman):
    """Derive and label one mode's right-angle polarized ratio from accepted activity evidence."""
    if (not isinstance(raman,dict) or raman.get("schema")!=static_raman.SCHEMA
            or type(raman.get("mode")) is not int or raman["mode"] < 1
            or type(raman.get("frequency_cm1")) not in (int,float)
            or not static_raman.MIN_FREQUENCY <= raman["frequency_cm1"] <= 1e5):
        raise ValueError("Raman depolarization requires an accepted mode-resolved derivative")
    tensors = {label:raman.get(key) for label,key in TENSORS.items()}
    channels = {label:_channels(value) for label,value in tensors.items()}
    # Use .75*(4*gamma^2/parallel) rather than 3*gamma^2/parallel
    # so that finite-precision scaling cannot stray beyond the exact 3/4 limit.
    ratios = {label:(.75*(4*gamma2/para) if para > 0 else None)
              for label,(_,gamma2,para,_) in channels.items()}
    key = "fine_q_fine_field"
    mean,gamma2,para,perp = channels[key]
    if (mean != raman.get("mean_derivative_a2_sqrtamu_inv")
            or gamma2 != raman.get("anisotropic_derivative_squared_a4_amu_inv")
            or not math.isclose(para+perp,raman.get("activity_a4_amu_inv",-1.),
                                rel_tol=2e-15,abs_tol=0)):
        raise ValueError("Raman depolarization channel factors disagree with source activity")
    reference = tensors[key]
    delta = max(_norm([[v-w for v,w in zip(r,s)] for r,s in zip(a,reference)])
                for a in tensors.values())
    norm = _norm(reference)
    floor_value = max(MIN_TENSOR_NORM,4*delta)
    finite = [x for x in ratios.values() if x is not None]
    spread = max(finite)-min(finite) if len(finite)==len(ratios) else None
    if para == 0:
        status,ratio = "zero-denominator",None
    elif norm <= floor_value:
        status,ratio = "below-resolution",None
    elif spread is None or spread > MAX_RATIO_SPREAD:
        status,ratio = "step-sensitive",None
    else:
        status,ratio = "defined",ratios[key]
    return dict(schema=SCHEMA,model="static-nonresonant-placzek",
                orientational_average="isotropic-random",
                incident_polarization="linear",incident_electric_field="perpendicular-to-scattering-plane",
                scattering_angle_degrees=90,
                analyzer_ratio="perpendicular/parallel-to-incident-polarization",
                mode=raman["mode"],frequency_cm1=raman["frequency_cm1"],status=status,
                ratio=ratio,parallel_invariant_a4_amu_inv=para,
                perpendicular_invariant_a4_amu_inv=perp,
                diagnostic_derivative_norm_a2_sqrtamu_inv=norm,
                empirical_signal_floor_a2_sqrtamu_inv=floor_value,
                empirical_ratio_spread_limit=MAX_RATIO_SPREAD,
                diagnostic_step_ratios=ratios,diagnostic_ratio_spread=spread)
