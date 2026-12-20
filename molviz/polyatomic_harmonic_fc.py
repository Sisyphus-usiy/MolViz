"""Low-quanta Condon sticks for two supplied nonlinear harmonic surfaces.

All integration is exact for the common rectilinear quadratic model, not a
coordinate-exact treatment of distinct molecular vibrational manifolds.
"""
import hashlib
import itertools
import json
import math
import os
import re
import stat
import sys

import numpy as np

REQUEST = "molviz.polyatomic-harmonic-condon-input/1"
SCHEMA = "molviz.polyatomic-harmonic-condon-sticks/1"
MASS_U = 1822.888486209             # electron masses per unified atomic mass unit
CM_PER_HA = 219474.6313632          # spectroscopic Eh/(h c)
EV_PER_HA = 27.211386245988
MAX_BYTES = 131072
LINE_MERGE = 1e-6                  # cm^-1, anchored to first member, not chaining
THRESHOLD = 1e-10                  # Eh, discard unresolved photon energies from rates

_ELEMENTS = frozenset(("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar "
    "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb "
    "Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd "
    "Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr "
    "Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds "
    "Rg Cn Nh Fl Mc Lv Ts Og").split())


class Error(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def need(test, message, code="E_USAGE"):
    if not test:
        raise Error(code, message)


def keys(value, expected, label):
    need(type(value) is dict and value.keys() == set(expected),
         label + " is missing keys or has unknown keys")


def scalar(value, lo, hi, label):
    # Compare before float conversion, so huge JSON integers fail closed too.
    need(type(value) in (int, float) and lo <= value <= hi, label + " out of range")
    return float(value)


def _json_unique(pairs):
    obj = {}
    for key, value in pairs:
        need(key not in obj, "duplicate JSON key", "E_INPUT")
        obj[key] = value
    return obj


def _bad_constant(_value):
    raise Error("E_INPUT", "nonfinite JSON constant")


def _load(task):
    if type(task) is dict:
        return task
    need(isinstance(task, (str, os.PathLike)), "input must be a JSON object or file")
    try:
        from .portable_input import open_regular
        with open_regular(task) as stream:
            meta = os.fstat(stream.fileno())
            need(stat.S_ISREG(meta.st_mode) and meta.st_size <= MAX_BYTES,
                 "input must be a regular JSON file of at most 128 KiB", "E_INPUT")
            raw = stream.read(MAX_BYTES + 1)
        need(len(raw) <= MAX_BYTES, "input exceeds 128 KiB", "E_INPUT")
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_json_unique,
                          parse_constant=_bad_constant)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, Error):
            raise
        raise Error("E_INPUT", "could not read strict UTF-8 harmonic FC JSON") from None


def _read_surface(value, label):
    keys(value, ("atoms", "hessian_hartree_per_bohr2"), label)
    atoms = value["atoms"]
    need(type(atoms) is list and 3 <= len(atoms) <= 6, "each endpoint needs 3 to 6 atoms")
    ids, elements, masses, xyz = [], [], [], []
    for atom in atoms:
        keys(atom, ("id", "element", "mass_u", "xyz_bohr"), label + " atom")
        tag, symbol = atom["id"], atom["element"]
        need(type(tag) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,24}", tag)
             and tag not in ids, "invalid or duplicate atom ID")
        need(type(symbol) is str and symbol in _ELEMENTS, "invalid element symbol")
        coordinates = atom["xyz_bohr"]
        need(type(coordinates) is list and len(coordinates) == 3, "expected Bohr x, y, z")
        ids.append(tag)
        elements.append(symbol)
        masses.append(scalar(atom["mass_u"], .8, 300, "isotope mass in u"))
        xyz.append([scalar(x, -1e4, 1e4, "coordinate in Bohr") for x in coordinates])
    h = value["hessian_hartree_per_bohr2"]
    n = 3 * len(atoms)
    need(type(h) is list and len(h) == n and all(type(row) is list and len(row) == n
          for row in h), "expected full 3N by 3N Cartesian Hessian")
    h = np.array([[scalar(x, -1000, 1000, "Cartesian Hessian entry") for x in row] for row in h])
    need(np.linalg.norm(h-h.T, ord=2) <= 2e-8*max(np.linalg.norm(h, ord=2), 1e-6),
         "Cartesian Hessian not symmetric at relative 2e-8")
    return ids, elements, np.array(masses), np.array(xyz), (h+h.T)/2


def _center(x, m):
    return x - np.average(x, axis=0, weights=m)


def _geometry(x, m, label):
    distances = [np.linalg.norm(x[i]-x[j]) for i, j in itertools.combinations(range(len(x)), 2)]
    need(min(distances) >= .35 and max(distances) <= 20, label + ": pair distances outside scope")
    q = x*np.sqrt(m)[:, None]
    inertia = np.eye(3)*np.sum(q*q) - q.T@q
    moments = np.linalg.eigvalsh(inertia)
    ratio = float(moments[0]/moments[-1])
    need(ratio >= .025, label + ": linear or near-linear geometry")
    gens = np.eye(3)
    rigid = np.stack([(np.broadcast_to(y, x.shape)*np.sqrt(m)[:, None]).ravel() for y in gens]
        + [(np.cross(y, x)*np.sqrt(m)[:, None]).ravel() for y in gens], axis=1)
    rigid = rigid / np.linalg.norm(rigid, axis=0)
    frame, sigma, _ = np.linalg.svd(rigid, full_matrices=True)
    need(sigma[-1] > .1, label + ": unresolved six-dimensional rigid space")
    return frame[:, :6], frame[:, 6:], ratio


def _modes(h, v, label):
    projected = v.T @ h @ v
    vals, vectors = np.linalg.eigh((projected + projected.T)/2)
    need(np.all(vals >= (50/CM_PER_HA)**2) and np.all(vals <= (8000/CM_PER_HA)**2),
         label + ": positive resolved internal frequencies 50–8000 cm^-1 required", "E_NOCONV")
    return np.sqrt(vals), vectors


def _model(data):
    keys(data, ("schema","ground","excited","electronic_minimum_gap_hartree"), "request")
    need(data["schema"] == REQUEST, "unsupported user-supplied harmonic FC request schema")
    gap = scalar(data["electronic_minimum_gap_hartree"], 1e-8, 2., "electronic minimum gap")
    i, el, m, xg, hg = _read_surface(data["ground"], "ground")
    j, ele, me, xe, he = _read_surface(data["excited"], "excited")
    need(set(i) == set(j), "endpoint atom IDs differ")
    p = np.array([j.index(atom) for atom in i])
    need(np.array_equal(m, me[p]) and el == [ele[a] for a in p],
         "endpoint isotope masses or elements differ")
    idx = (3*p[:,None] + np.arange(3)[None,:]).ravel()
    xe, he = _center(xe[p], m), he[np.ix_(idx, idx)]
    xg = _center(xg, m)
    t_g, v_g, lin_g = _geometry(xg, m, "ground")
    _geometry(xe, m, "excited")
    xcg, xce = xg*np.sqrt(m)[:,None], xe*np.sqrt(m)[:,None]
    left, singular, right = np.linalg.svd(xce.T@xcg)
    sign = np.linalg.det(left@right)
    need(singular[1] > .02*singular[0] and
         (sign > 0 or singular[1]-singular[2] > 1e-7*singular[0]),
         "ill-conditioned proper mass alignment")
    # Row coordinates transform as x_e R. Column Cartesian vectors as R^T x_e.
    rot = (left*np.array([1, 1, 1 if sign > 0 else -1])[None,:]) @ right
    xe = xe@rot
    transform = np.kron(np.eye(len(i)), rot.T)
    he = transform@he@transform.T
    t_e, v_e, lin_e = _geometry(xe, m, "aligned excited")
    diff = xe-xg
    dm = (diff*np.sqrt(m)[:,None]).ravel()
    delta_rel = float(np.linalg.norm(dm)/np.linalg.norm(xcg))
    delta_max = float(max(np.linalg.norm(diff, axis=1)))
    delta_rigid = float(np.linalg.norm(t_g.T@dm))
    sigma_space = np.linalg.svd(v_g.T@v_e, compute_uv=False).min()
    need(delta_rel <= .20 and delta_max <= .75 and sigma_space >= .96,
         "endpoint geometry or tangent change outside common-reference chart scope")
    need(delta_rigid <= 1e-8*max(np.linalg.norm(xcg), .1),
         "excited displacement is not in the ground vibrational tangent after alignment", "E_NOCONV")
    w = np.repeat(np.sqrt(m*MASS_U), 3)
    hg, he = hg/w[:,None]/w[None,:], he/w[:,None]/w[None,:]
    rigid_hg = float(np.linalg.norm(hg@t_g, ord=2)/max(np.linalg.norm(hg, ord=2), 1e-14))
    rigid_he = float(np.linalg.norm(he@t_e, ord=2)/max(np.linalg.norm(he, ord=2), 1e-14))
    need(max(rigid_hg, rigid_he) <= 2e-4,
         "endpoint Hessian has unresolved external-coordinate curvature", "E_NOCONV")
    wg, mode_g = _modes(hg, v_g, "ground")
    we_local, _ = _modes(he, v_e, "excited own tangent")
    we, mode_e = _modes(he, v_g, "excited common tangent")
    displacement = mode_g.T @ v_g.T @ dm * math.sqrt(MASS_U)
    orient = mode_g.T@mode_e
    return gap, wg, we, orient, displacement, {
        "atom_ids_in_ground_order": i, "masses_u": m.tolist(),
        "ground_inertia_ratio": lin_g, "excited_inertia_ratio": lin_e,
        "mass_weighted_alignment_relative_displacement": delta_rel,
        "maximum_atom_displacement_bohr": delta_max,
        "minimum_original_tangent_overlap_singular_value": float(sigma_space),
        "maximum_chart_angle_degrees": math.degrees(math.acos(min(1., sigma_space))),
        "mass_weighted_rigid_displacement_residual_sqrt_u_bohr": delta_rigid,
        "ground_rigid_hessian_relative_norm": rigid_hg,
        "excited_rigid_hessian_relative_norm": rigid_he,
        "excited_own_tangent_frequencies_cm1_before_common_projection":
            (we_local*CM_PER_HA).tolist(),
    }


def _overlaps(wg, we, orient, d, max_quanta):
    ag = np.diag(wg)
    ae = (orient*we[None,:])@orient.T
    g = ag+ae
    chol = np.linalg.cholesky(g)
    cov = np.linalg.solve(chol.T, np.linalg.solve(chol, np.eye(len(d))))
    center = cov@(ae@d)
    diff = center-d
    # Non-negative expression avoids subtracting two large displacements.
    shift = center@(ag@center) + diff@(ae@diff)
    logp = (len(d)*math.log(2) + .5*(np.log(wg).sum()+np.log(we).sum())
                 -2*np.log(np.diag(chol)).sum() - shift)
    need(-500 < logp <= 1e-10, "0–0 overlap outside stable resolved domain", "E_NOCONV")
    base = math.exp(min(float(logp), 0.))
    scaled_mean = np.sqrt(2*wg)*center
    second = np.outer(scaled_mean, scaled_mean) + 2*np.sqrt(np.outer(wg,wg))*cov
    components = [((), base)]
    if max_quanta >= 1:
        components.extend(((i,), base*float(v)**2) for i,v in enumerate(scaled_mean))
    if max_quanta >= 2:
        for i,j in itertools.combinations_with_replacement(range(len(d)),2):
            a = ((second[i,i]-1)/math.sqrt(2)) if i == j else second[i,j]
            components.append(((i,j), base*float(a)**2))
    total = math.fsum(v for _,v in components)
    need(0 < total <= 1+2e-10, "truncated overlaps violate normalization", "E_NOCONV")
    return components, min(total,1.)


def _sticks(components, total, wg, e00):
    rows, nonpositive, threshold, open_ = [], [], [], []
    for occupied, prob in components:
        e = e00-math.fsum(wg[i] for i in occupied)
        if e > THRESHOLD:
            status = "open"
            open_.append(prob)
        elif e < -THRESHOLD:
            status = "closed"
            nonpositive.append(prob)
        else:
            status = "unresolved_at_photon_threshold"
            threshold.append(prob)
        if status == "open":
            rows.append((e*CM_PER_HA, prob, tuple(i+1 for i in occupied)))
    rows.sort(key=lambda row:(-row[0], row[2]))
    groups = []
    for cm, prob, occupied in rows:
        if not groups or groups[-1][0][0]-cm > LINE_MERGE:
            groups.append([])
        groups[-1].append((cm, prob, occupied))
    strengths = [math.fsum((cm/CM_PER_HA)**3*p for cm,p,_ in group) for group in groups]
    norm = math.fsum(strengths)
    need(norm > 0 and math.isfinite(norm), "no resolved positive photon line rate", "E_NOCONV")
    out = []
    for group, strength in zip(groups,strengths):
        probability = math.fsum(p for _,p,_ in group)
        photon_cm = math.fsum(cm*p for cm,p,_ in group)/probability if probability else group[0][0]
        out.append({
            "photon_wavenumber_cm1": photon_cm, "photon_energy_ev": photon_cm/CM_PER_HA*EV_PER_HA,
            "vacuum_wavelength_nm": 1e7/photon_cm, "franck_condon_factor": probability,
            "relative_photon_rate_within_reported_open_channels": strength/norm,
            "members_ground_mode_quanta_1_based": [list(occupied) for _,_,occupied in group],
        })
    return out, {"calculated": total, "reported_open": math.fsum(open_),
        "calculated_closed": math.fsum(nonpositive), "calculated_unresolved_threshold": math.fsum(threshold),
        "unallocated_outside_quanta_cutoff": 1-total}


def run(task, *, max_quanta=2):
    """Compute validated user-supplied model sticks, not an electronic job."""
    need(sys.platform.startswith(("linux", "win")), "polyatomic harmonic FC is supported on Linux/Windows CPU only")
    need(type(max_quanta) is int and 0 <= max_quanta <= 2, "max_quanta must be 0, 1 or 2")
    data = _load(task)
    try:
        gap, wg, we, orient, disp, diagnostics = _model(data)
        e00 = gap + .5*(math.fsum(we)-math.fsum(wg))
        need(e00 > THRESHOLD, "no resolved positive 0–0 emission energy", "E_NOCONV")
        components, total = _overlaps(wg,we,orient,disp,max_quanta)
        sticks, mass = _sticks(components,total,wg,e00)
    except np.linalg.LinAlgError:
        raise Error("E_NOCONV", "harmonic model could not be resolved numerically") from None
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                   allow_nan=False, separators=(",",":")).encode()).hexdigest()
    return {
        "ok": True, "schema": SCHEMA, "request_canonical_sha256": digest,
        "source": "user_supplied_hessians_coordinates_and_adiabatic_gap_not_independently_verified",
        "model": "cold_harmonic_condon_common_ground_tangent_propagated_quadratics",
        "projection_approximation": "excited_cartesian_hessian_rotated_then_projected_to_ground_tangent",
        "endpoint_stationarity_verified": False, "full_spectrum": False,
        "electronic_minimum_gap_hartree": gap, "harmonic_00_hartree": e00,
        "harmonic_00_ev": e00*EV_PER_HA, "max_ground_total_quanta": max_quanta,
        "initial_excited_total_quanta": 0, "ground_frequencies_cm1": (wg*CM_PER_HA).tolist(),
        "excited_common_frequencies_cm1": (we*CM_PER_HA).tolist(),
        "excited_mode_coordinates_from_ground_modes": {
           "definition": "Q_excited = J Q_ground + K; mass unit electron, distance bohr",
           "J": orient.T.tolist(), "K": (-orient.T@disp).tolist(),
           "orientation_warning": "mode signs and exactly degenerate eigenvectors are not unique"},
        "franck_condon_probability_ledger": mass, "sticks": sticks,
        "line_merge_resolution_cm1": LINE_MERGE, "signed_photon_cutoff_hartree": THRESHOLD,
        "note": "Relative rates use E^3 times squared overlap for fixed nonzero electronic dipole, "
                "conditional on calculated open channels; not absolute or experimental intensity.",
        "diagnostics": diagnostics,
    }
