"""Diagonal static first hyperpolarizability from one RHF alpha field receipt."""
from __future__ import annotations

import math

if __package__:
    from . import static_alpha
else:
    import static_alpha

SCHEMA = "molviz.rhf-static-first-hyperpolarizability-diagonal/1"
METHOD = "conventional-RHF-static-finite-field"
SCF_TOL = 1e-13
SCF_ORBITAL_GRAD_TOL = 1e-8
GRAD_SELECT_TOL = 1e-10
MIN_INDICATOR = .02
MAX_ROUNDOFF_INDICATOR = .01
AXES = ("xxx","yyy","zzz")


def requested(options, engine, job_type, method):
    value = options.get("hyperpolarizability", False)
    if type(value) is not bool:
        raise ValueError("options.hyperpolarizability must be true or false")
    if value and (engine!="pyscf" or job_type!="sp" or str(method).strip().upper() not in ("HF","RHF")
                  or options.get("polarizability") is not True):
        raise ValueError("hyperpolarizability requires engine=pyscf, conventional HF/RHF sp, "
                         "and options.polarizability=true")
    return value


def _second(mu0, mu_m, mu_p, h):
    return math.fsum([mu_m,mu_p,-mu0,-mu0])/(h*h)


def _ulp_second(mu0,mu_m,mu_p,h):
    return (math.ulp(mu_m)+math.ulp(mu_p)+2*math.ulp(mu0))/(h*h)


def summarize(alpha):
    """Recompute diagonal beta, independent odd-energy check, and resolution flags."""
    if (not isinstance(alpha,dict) or alpha.get("schema")!=static_alpha.SCHEMA
            or alpha.get("method")!="conventional-RHF-finite-field"
            or not isinstance(alpha.get("zero_field"),dict)):
        raise ValueError("diagonal beta requires the validated conventional RHF field receipt")
    energy = alpha["zero_field"].get("energy_hartree")
    evidence = static_alpha.verify(alpha,energy)
    zero,samples = evidence["zero_field"],evidence["field_samples"]
    if (evidence["scf_conv_tol_hartree"] > SCF_TOL
            or any(r["orbital_grad_norm"] > SCF_ORBITAL_GRAD_TOL for r in [zero,*samples])):
        raise ValueError("RHF convergence evidence does not meet the tighter beta tolerances")
    h = static_alpha.FIELD_AU
    fine_h = h/2
    components = {}
    for axis,name in enumerate(AXES):
        minus,plus,fine_minus,fine_plus = [samples[k+2*axis] for k in (0,1,6,7)]
        mu0 = zero["dipole_e_bohr"][axis]
        mu_m,mu_p,mu_fm,mu_fp = [r["dipole_e_bohr"][axis]
                                for r in (minus,plus,fine_minus,fine_plus)]
        em,ep,efm,efp = [r["energy_hartree"] for r in (minus,plus,fine_minus,fine_plus)]
        coarse = _second(mu0,mu_m,mu_p,h)
        fine = _second(mu0,mu_fm,mu_fp,fine_h)
        beta = (4*fine-coarse)/3
        # E'(F) = -mu(F). The odd slopes cancel the exactly unknown linear
        # coefficient; no center dipole is used in this energy-only estimate.
        # O(h)-O(h/2) = -beta*h^2/8 + O(h^4).
        e_beta = -8*math.fsum([ep,-em,-2*efp,2*efm])/(2*h**3)
        ulp_d = (_ulp_second(mu0,mu_m,mu_p,h)+4*_ulp_second(mu0,mu_fm,mu_fp,fine_h))/3
        ulp_e = 4*(math.ulp(ep)+math.ulp(em)+2*(math.ulp(efp)+math.ulp(efm)))/h**3
        rounding = 4*(ulp_d+ulp_e)
        if (not all(math.isfinite(x) for x in (coarse,fine,beta,e_beta,rounding))
                or rounding > MAX_ROUNDOFF_INDICATOR):
            raise ValueError("diagonal beta arithmetic cancellation too large for "+name)
        step_diff = abs(coarse-fine)
        energy_diff = abs(beta-e_beta)
        if (step_diff > .02 + .02*max(abs(coarse),abs(fine))
                or energy_diff > .04 + rounding + .03*max(abs(beta),abs(e_beta))):
            raise ValueError("diagonal beta step/energy consistency failed for "+name)
        # This is an empirical reportability indicator, NOT a certified bound on
        # electronic, discretization, or model error.
        indicator = max(MIN_INDICATOR,rounding,abs(beta-fine),2*energy_diff)
        resolved = abs(beta)>indicator
        components[name] = dict(value_au=beta if resolved else None,diagnostic_estimate_au=beta,
                                status="resolved" if resolved else "below-resolution",
                                dipole_second_difference_coarse_au=coarse,
                                dipole_second_difference_fine_au=fine,
                                negative_third_energy_derivative_estimate_au=e_beta,
                                floating_point_indicator_au=rounding,
                                empirical_resolution_indicator_au=indicator)
    return dict(schema=SCHEMA,method=METHOD,scope="cartesian-diagonal-only",units="au",
                sign="beta=second-dipole-derivative=negative-third-energy-derivative",
                field_steps_au=[h,fine_h],coordinate_origin_bohr=evidence["coordinate_origin_bohr"],
                scf_conv_tol_hartree=evidence["scf_conv_tol_hartree"],components=components)


def verify(data, alpha):
    expected = summarize(alpha)
    if data!=expected:
        raise ValueError("published diagonal beta does not match RHF field evidence")
    return expected
