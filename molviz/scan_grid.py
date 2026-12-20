"""Bounded simultaneous relaxed bond/angle map; no nested 1-D relaxation."""
from __future__ import annotations

import itertools
import math
import shutil
import sys

import numpy as np

OPTION = "scan_grid"
FIELD = "scan_grid"
SCHEMA = "molviz.simultaneous-relaxed-bond-angle/1"
RANK_MIN = 1e-5  # sigma_min/sigma_max of normalized Cartesian normal rows
TANGENT_RMS_TOL = 3e-4  # Ha/bohr (component RMS)
TANGENT_MAX_TOL = 4.5e-4  # Ha/bohr (max atomic norm)
DEFAULT_MAXSTEPS = 50
# geomeTRIC's own internal-coordinate convergence and the accepted endpoint's
# fresh Cartesian joint tangent are different measures. Tighten optimization
# itself so the fixed endpoint scientific gate is not relaxed.
OPTIMIZER_TOLERANCES = {"convergence_grms": 1e-4, "convergence_gmax": 1.5e-4,
                        "convergence_energy": 1e-7, "convergence_drms": 5e-4,
                        "convergence_dmax": 1e-3}
SYMBOLS = frozenset("H He Li Be B C N O F Ne".lower().split())
BASES = frozenset(("sto-3g", "6-31g", "6-31g(d)", "6-31g*"))
RAW_KEYS = frozenset((OPTION, "grid", "df", "conv_tol", "max_cycle", "maxsteps",
                      "device", "optimize"))
UNITS = {"bond": "angstrom", "angle": "degree", "gradient": "hartree/bohr",
         "energy": "hartree", "geometry": "angstrom"}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def request(raw):
    if OPTION not in raw:
        return None
    unknown = set(raw)-RAW_KEYS
    if unknown or raw.get("optimize", True) is not True:
        raise ValueError("simultaneous scan_grid only supports its own relaxed gas-phase model; "
                         "no 1-D scan, checkpoint or other option may be combined"
                         + (": " + ", ".join(sorted(unknown)) if unknown else ""))
    if raw.get("device", "cpu") != "cpu":
        raise ValueError("simultaneous scan_grid requires device=cpu")
    if raw.get("df", False) is not False:
        raise ValueError("scan_grid requires conventional integrals (df=false)")
    maxsteps = raw.get("maxsteps", DEFAULT_MAXSTEPS)
    if type(maxsteps) is not int or not 1 <= maxsteps <= 150:
        raise ValueError("scan_grid maxsteps must be an integer in 1..150")
    if "grid" in raw and (type(raw["grid"]) is not int or not 1 <= raw["grid"] <= 5):
        raise ValueError("scan_grid DFT grid level must be an integer in 1..5")
    if "max_cycle" in raw and (type(raw["max_cycle"]) is not int or not 1 <= raw["max_cycle"] <= 150):
        raise ValueError("scan_grid max_cycle must be an integer in 1..150")
    if "conv_tol" in raw and (not finite(raw["conv_tol"]) or not 1e-12 <= raw["conv_tol"] <= 1e-8):
        raise ValueError("scan_grid SCF conv_tol must be within 1e-12..1e-8")
    return normalize(raw[OPTION])


def normalize(raw):
    if type(raw) is not dict or set(raw) != {"bond", "angle"}:
        raise ValueError("scan_grid must contain exactly a bond axis and an angle axis")
    model = {}
    for key, arity, lo, hi in (("bond", 2, .6, 2.5), ("angle", 3, 25., 155.)):
        obj = raw[key]
        if type(obj) is not dict or set(obj) != {"indices", "points"}:
            raise ValueError(f"scan_grid {key} requires exactly indices and points")
        ids, points = obj["indices"], obj["points"]
        if (type(ids) is not list or len(ids) != arity or
                any(type(i) is not int or not 1 <= i <= 8 for i in ids) or len(set(ids)) != arity):
            raise ValueError(f"scan_grid {key} indices must be distinct 1-based integers")
        if (type(points) is not list or not 2 <= len(points) <= 4 or
                any(not finite(x) or not lo <= x <= hi for x in points) or
                len(set(points)) != len(points)):
            raise ValueError(f"scan_grid {key} needs 2..4 unique finite targets within {lo}..{hi}")
        model[key] = {"indices": list(ids), "points": list(map(float, points))}
    if len(model["bond"]["points"])*len(model["angle"]["points"]) > 9:
        raise ValueError("scan_grid is limited to nine simultaneously constrained points")
    return model


def scope(*, native, method, basis, mult, charge, symbols, model, solvent, custom_basis):
    if (not sys.platform.startswith(("linux", "win")) or not native or solvent or custom_basis
            or str(method).upper() not in ("HF", "RHF", "B3LYP")
            or str(basis).lower() not in BASES or mult != 1 or charge != 0
            or not 3 <= len(symbols) <= 8
            or not all(str(s).lower() in SYMBOLS for s in symbols)):
        raise ValueError("scan_grid requires CPU gas-phase neutral singlet HF/B3LYP, "
                         "3..8 H-Ne atoms and an allowed built-in all-electron basis")
    if any(max(axis["indices"]) > len(symbols) for axis in model.values()):
        raise ValueError("scan_grid constraint atom index is outside the molecule")


def ordered_targets(model):
    return list(itertools.product(model["bond"]["points"], model["angle"]["points"]))


def xyz_array(raw, n):
    if (not isinstance(raw, (list, tuple)) or len(raw) != n
            or any(not isinstance(row, (list, tuple)) or len(row) != 3
                   or any(not finite(x) or abs(x)>1e4 for x in row) for row in raw)):
        raise ValueError("grid geometry/gradient has invalid Cartesian value or shape")
    return np.asarray(raw, dtype=float)


def measure(coords, model):
    """Return (Å,radian) coordinates and their dimensional Cartesian Jacobian."""
    p, q = (i-1 for i in model["bond"]["indices"])
    a, b, c = (i-1 for i in model["angle"]["indices"])
    d = coords[p]-coords[q]
    length = float(np.linalg.norm(d))
    u, v = coords[a]-coords[b], coords[c]-coords[b]
    lu, lv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if min(length, lu, lv) < .4:
        raise ValueError("degenerate grid bond or angular arm")
    u, v = u/lu, v/lv
    cosine = float(np.dot(u, v))
    sine = float(np.linalg.norm(np.cross(u, v)))
    if sine < 1e-5:
        raise ValueError("degenerate grid angle")
    dbond = np.zeros_like(coords)
    dbond[p],dbond[q] = d/length,-d/length
    dangle = np.zeros_like(coords)
    dangle[a]=-(v-cosine*u)/(sine*lu)
    dangle[c]=-(u-cosine*v)/(sine*lv)
    dangle[b]=-dangle[a]-dangle[c]
    return np.array([length, math.atan2(sine, cosine)]), np.stack((dbond.ravel(), dangle.ravel()))


def subspace(J):
    norms=np.linalg.norm(J,axis=1)
    if not np.isfinite(norms).all() or np.min(norms)<=0:
        raise ValueError("singular grid constraint Jacobian")
    A=J/norms[:,None]
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    ratio = float(s[-1]/s[0])
    if not math.isfinite(ratio) or ratio < RANK_MIN:
        raise ValueError("grid constraint Jacobian is not full rank")
    return norms,u,s,vt,ratio


def collisions(coords):
    return any(np.linalg.norm(coords[i]-coords[j])<.4
               for i in range(len(coords)) for j in range(i))


def starting_point(base, model, targets):
    """Damped two-equation minimum-displacement predictor, not the optimizer."""
    target = np.array([targets[0], math.radians(targets[1])])
    coords = np.array(base,dtype=float,copy=True)
    if collisions(coords):
        raise ValueError("overlapping starting atoms")
    for _ in range(35):
        value,J=measure(coords,model)
        norms,u,s,vt,_=subspace(J)
        error=target-value
        if np.max(np.abs(error)) < 1e-8:
            return coords
        step=vt.T@((u.T@(error/norms))/s)
        step*=min(1.,.2/max(float(np.linalg.norm(step)),1e-12))
        size=float(np.linalg.norm(error))
        for j in range(10):
            trial=coords+(2.**-j)*step.reshape(coords.shape)
            if collisions(trial): continue
            v,_=measure(trial,model)
            if np.linalg.norm(target-v)<size:
                coords=trial
                break
        else:
            break
    raise ValueError("could not seed both grid constraints safely")


def check_geometry(coords, gradient, model, target, tolerances):
    if collisions(coords):
        raise ValueError("grid point contains overlapping atoms")
    value,J = measure(coords,model)
    _,_,_,vt,ratio = subspace(J)
    values=[float(value[0]),float(math.degrees(value[1]))]
    residual=[values[0]-target[0],values[1]-target[1]]
    if any(abs(x)>tol for x,tol in zip(residual,tolerances)):
        raise ValueError(f"simultaneous constraint residual exceeds tolerance: {residual}")
    g=gradient.ravel()
    tangent=(g-vt.T@(vt@g)).reshape(coords.shape)
    rms=float(np.sqrt(np.mean(tangent**2)))
    maximum=float(np.max(np.linalg.norm(tangent,axis=1)))
    if not math.isfinite(rms) or not math.isfinite(maximum) or rms>TANGENT_RMS_TOL or maximum>TANGENT_MAX_TOL:
        raise ValueError(f"not jointly constrained-stationary (RMS {rms:.3g}, max {maximum:.3g} Ha/bohr)")
    return {"values":values,"residuals":residual,"rank_ratio":ratio,
            "tangent_rms":rms,"tangent_max_atom_norm":maximum}


def calculate(scan, mol, model, *, method, basis, maxsteps, nproc, scf, notify):
    atom_model=scan._spec_from(mol)
    base = np.asarray(atom_model.coords, dtype=float)
    _,J=measure(base,model)
    subspace(J)
    cart=scan._needs_cart(basis)
    scan._set_threads(nproc)
    directory,ini=scan._prepare_scratch()
    rows=[]; failed=[]
    targets=ordered_targets(model)
    tolerances=(scan._DEV_TOL["bond"],scan._DEV_TOL["angle"])
    def writer(target):
        def write(path):
            with open(path,"w",encoding="utf-8",newline="\n") as fh:
                fh.write("$set\n")
                for key,label,val in zip(("bond","angle"),("distance","angle"),target):
                    ids=" ".join(str(i) for i in model[key]["indices"])
                    fh.write(f"{label} {ids} {val:.8f}\n")
        return write
    try:
        for index,target in enumerate(targets):
            try:
                start=starting_point(base,model,target)
                result=scan._optimise_point(
                    atom_model,start,"bond",tuple(i-1 for i in model["bond"]["indices"]),
                    target[0],method=method,basis=basis,cart=cart,maxsteps=maxsteps,
                    directory=directory,tag=f"map-{index:03d}",log_ini=ini,
                    scf_options=scf,_constraint_writer=writer(target),
                    _optimizer_tolerances=OPTIMIZER_TOLERANCES)
                if not result["converged"] or result["error"] or result["scf_ok"] is False:
                    raise ValueError(result["error"] or "constrained optimization or intermediate SCF did not converge")
                coords=xyz_array(np.asarray(result["geometry"]).tolist(),atom_model.n_atoms)
                fresh=scan._make_mol(atom_model,coords,basis,cart)
                mf=scan._build_mf(fresh,method,**scf)
                energy=float(mf.kernel())
                if not mf.converged or not math.isfinite(energy):
                    raise ValueError("fresh endpoint SCF did not converge")
                gradient=xyz_array(np.asarray(mf.nuc_grad_method().kernel()).tolist(),atom_model.n_atoms)
                derived=check_geometry(coords,gradient,model,target,tolerances)
                rows.append(dict(derived,index=index,targets=list(target),geometry=coords.tolist(),
                                 gradient=gradient.tolist(),energy=energy,cycles=result["cycles"]))
                notify(index,len(targets),"accepted")
            except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                failed.append({"index":index,"targets":list(target),"reason":str(exc)})
                notify(index,len(targets),"not accepted: "+str(exc))
    finally:
        scan._release_handlers(directory)
        shutil.rmtree(directory,ignore_errors=True)
    if failed:
        return None,failed
    index=min(range(len(rows)),key=lambda i: (rows[i]["energy"],i))
    minimum=rows[index]["energy"]
    for row in rows:
        row["relative_energy_ha"]=row["energy"]-minimum
    return {"schema":SCHEMA,"axes":model,"units":UNITS,"points":rows,"minimum_index":index,
            "minimum_energy_ha":minimum,"ordering":"bond-major,angle-minor"},[]


def validate(receipt, model, n_atoms, energy, tolerances):
    """Adapter: independently bind submitted cells and reconstruct map diagnostics."""
    if (type(receipt) is not dict or receipt.get("schema")!=SCHEMA or
            receipt.get("axes")!=model or receipt.get("units")!=UNITS or
            receipt.get("ordering")!="bond-major,angle-minor"):
        raise ValueError("grid receipt metadata differs from prepared request")
    targets=ordered_targets(model)
    rows=receipt.get("points")
    if type(rows) is not list or len(rows)!=len(targets):
        raise ValueError("grid receipt does not contain a complete point set")
    e=[]
    for i,(target,row) in enumerate(zip(targets,rows)):
        if (type(row) is not dict or type(row.get("index")) is not int or row["index"]!=i or
                type(row.get("targets")) is not list or len(row["targets"])!=2 or
                not all(map(finite,row["targets"])) or row["targets"]!=list(target) or
                not finite(row.get("energy")) or type(row.get("cycles")) is not int or row["cycles"]<0):
            raise ValueError(f"grid row {i+1} does not match its ordered submitted targets")
        coords=xyz_array(row.get("geometry"),n_atoms)
        gradient=xyz_array(row.get("gradient"),n_atoms)
        got=check_geometry(coords,gradient,model,target,tolerances)
        for key,value in got.items():
            raw=row.get(key)
            if type(value) is list:
                if (type(raw) is not list or len(raw)!=len(value)
                        or any(not finite(x) or abs(x-y)>1e-10 for x,y in zip(raw,value))):
                    raise ValueError(f"grid row {i+1} derived {key} disagrees")
            elif not finite(raw) or abs(raw-value)>1e-10:
                raise ValueError(f"grid row {i+1} derived {key} disagrees")
        e.append(row["energy"])
    index=min(range(len(e)),key=lambda i:(e[i],i))
    if type(receipt.get("minimum_index")) is not int or receipt["minimum_index"]!=index or receipt.get("minimum_energy_ha")!=e[index] or energy!=e[index]:
        raise ValueError("grid minimum is inconsistent with point energies")
    if any(not finite(row.get("relative_energy_ha")) or abs(row["relative_energy_ha"]-(en-e[index]))>1e-10 for row,en in zip(rows,e)):
        raise ValueError("grid relative energies do not match the minimum")
    return {"points":len(rows),"min_rank_ratio":min(r["rank_ratio"] for r in rows),
            "max_tangent_rms":max(r["tangent_rms"] for r in rows),
            "max_tangent_atom_norm":max(r["tangent_max_atom_norm"] for r in rows)}
