"""Strict result contract for a single TDOPT -> S0 vertical transition."""
import math

SCHEMA = "molviz.tdopt-vertical-emission-line/1"
HARTREE_TO_EV = 27.211386245988
# h (6.62607015e-34 J s) * c (299792458 m/s) / e (1.602176634e-19 J/eV)
HC_EV_NM = 1239.8419843320026
MIN_GAP_HARTREE = 1e-4


def requested(options, engine, job_type):
    value = options.get("vertical_emission", False)
    if type(value) is not bool:
        raise ValueError("options.vertical_emission must be true or false")
    if value and (engine != "pyscf" or job_type != "tdopt"):
        raise ValueError("options.vertical_emission=true requires engine=pyscf, job_type=tdopt")
    return value


def solver_label(mode, method):
    if mode not in ("tda", "tddft"):
        raise ValueError("unrecognized TDOPT response solver")
    if mode == "tda":
        return "TDA"
    return ("TDHF" if str(method).strip().upper() in ("HF", "RHF", "SCF") else "TDDFT")


def _finite(value, bound):
    return type(value) in (int, float) and abs(value) <= bound


def summarize(raw, final, state, solver):
    """Verify an upward length-gauge strength and report a downward line center."""
    if not isinstance(raw, dict) or raw.get("gauge") != "length":
        raise ValueError("missing length-gauge emission evidence")
    if not isinstance(final, dict) or type(final.get("step")) is not int:
        raise ValueError("missing final TDOPT frame")
    if (type(state) is not int or state < 1 or solver not in ("TDA", "TDHF", "TDDFT")
            or type(raw.get("state")) is not int or raw["state"] != state
            or raw.get("solver") != solver
            or type(raw.get("step")) is not int or raw["step"] != final["step"]
            or raw.get("xyz") != final.get("xyz")):
        raise ValueError("emission evidence does not belong to the selected TDOPT endpoint")
    gap = raw.get("gap_hartree")
    pos = raw.get("transition_position_au")
    if not (_finite(gap, 1e6) and gap > MIN_GAP_HARTREE
            and isinstance(pos, list) and len(pos) == 3
            and all(_finite(x, 1e6) for x in pos)):
        raise ValueError("nonpositive, collapsed or invalid transition")
    e_s0 = final.get("scf_energy")
    e_excited = final.get("energy")
    gap_ev_record = final.get("excitation_energy_ev")
    f_reverse = final.get("oscillator_strength")
    ev = gap * HARTREE_TO_EV
    if not (all(_finite(x, 1e10) for x in (e_s0, e_excited, gap_ev_record, f_reverse))
            and f_reverse >= 0 and gap_ev_record > 0 and e_excited > e_s0
            and math.isclose(e_excited, e_s0 + gap, rel_tol=0,
                             abs_tol=8*math.ulp(float(e_excited)) + 2e-10)
            and math.isclose(ev, gap_ev_record, abs_tol=2e-9, rel_tol=3e-8)):
        raise ValueError("final-state transition gap or oscillator strength is inconsistent")
    dip2 = math.fsum(x*x for x in pos)
    if not math.isclose(f_reverse, 2/3*gap*dip2, abs_tol=1e-14, rel_tol=2e-8):
        raise ValueError("reverse absorption oscillator strength disagrees with length-gauge transition dipole")
    return dict(schema=SCHEMA, line_kind="vertical-emission-electric-dipole",
                geometry_source="tdopt_final", geometry_angstrom=final["xyz"],
                trajectory_step=final["step"], response_solver=solver, gauge="length",
                final_electronic_state_index=0, initial_electronic_state_index=state,
                ground_energy_hartree=e_s0, excited_energy_hartree=e_excited,
                transition_energy_hartree=gap, transition_energy_ev=ev,
                vacuum_wavelength_nm=HC_EV_NM/ev,
                electric_dipole_strength_au=dip2,
                reverse_absorption_oscillator_strength_length=f_reverse)
