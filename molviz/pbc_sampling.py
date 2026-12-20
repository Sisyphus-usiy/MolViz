"""All-or-nothing paired FFT/XC and k-mesh sensitivity for small periodic PBE.

Each corner is a fresh KRKS calculation. The density diagnostic is a finite
set of low reciprocal modes of the sampled valence electron number density.
It is not the complete norm of a continuous density or an error estimate.
"""
from __future__ import annotations

from itertools import product
import math
import os
from pathlib import Path
import sys
import time

if __package__:
    from . import pbc_kmesh as km
else:
    # The isolated backend need not have MolViz installed.
    from importlib.util import module_from_spec, spec_from_file_location
    _loader = spec_from_file_location("_molviz_pbc_kmesh", Path(__file__).with_name("pbc_kmesh.py"))
    km = module_from_spec(_loader)
    _loader.loader.exec_module(km)

common = km.common
PBCError = common.PBCError
INPUT = "molviz.pbc-pbe-sampling-check/1"
RESULT = "molviz.pbc-pbe-sampling-check-result/1"
_POINT = "molviz.pbc-pbe-sampling-point/1"
_POINT_RESULT = "molviz.pbc-pbe-sampling-point-result/1"
_MAX_WORK = 1_440_000
_MODES = [list(g) for g in product((-1,0,1),repeat=3) if any(g)]
# SHA-256 of compact JSON [GTH-DZVP shells, GTH-PBE-qN parameters] in the
# pinned PySCF version. This is not a hash of the solver or an authentication.
_TABLE_IDS = {
    "H": "b4f594b8f8500c23777dc99012a285dff3af3e9fda57b1c1726d72eef304c452",
    "He": "a4545ab8c71fbee6798842c8c2b5b2fdb112d04a71d1268b83c94d9c65d18d45",
    "C": "0cfdb7a22248b70b1fed5349c4107aeed69e9f986b1f32cf12c10fda09f95ad8",
    "N": "1cec7d7d8043741ea48fe25be77add8eaa320034c52c50bcfff0690495e539d5",
    "O": "09035f60cb3fc85ed4b9bdead0c260b384b5547d128074ec201837837466d47a",
    "F": "d3d4b722747caff158ae27ee940b59edbe730ff449980a4d688a6ae12102cfef",
    "Ne": "cdbebb5fd96fefe3c28c83e8b705ef407c0fa52bf6ff8acb0dda01faa04d28a4",
    "Si": "fe748a0a90394bef6065e5128edf97449c5138dad895c703f4627d09bbd2caa7",
    "Ar": "9554423ab394ea278f74d50792aef4789925cd343d0b3e932901216f131a00ac",
}
_MODEL = ("pyscf_version","device","solver","xc","df","xc_grid","cell_dimension",
          "cell_charge","cell_spin","angular_representation","smearing","cell_precision",
          "scf_conv_tol","cell_vectors_angstrom","atom_positions_angstrom","atom_symbols",
          "resolved_gth_tables","ionic_valence_charges","nao","valence_electrons_per_cell")


def _normalize_point(raw):
    required = (set(common._ARGB) - {"kpoint"}) | {"kmesh"}
    if not isinstance(raw,dict) or set(raw) != required or raw["schema"] != _POINT:
        raise PBCError("E_USAGE","explicit sampling cell, atoms, GTH inputs and both grids required")
    k = raw["kmesh"]
    if not isinstance(k,list) or len(k) != 3 or not all(type(x) is int and 1 <= x <= 3 for x in k):
        raise PBCError("E_USAGE","kmesh must be three integers in 1..3")
    gamma = {key:v for key,v in raw.items() if key != "kmesh"}
    gamma = common.normalize(dict(gamma,schema=common.INPUT_SCHEMA,kpoint=[0,0,0]))
    gamma.pop("kpoint")
    if len(gamma["atoms"]) > km.MAX_ATOMS or math.prod(k)*math.prod(gamma["mesh"]) > km.MAX_GRID_TIMES_K:
        raise PBCError("E_USAGE","corner exceeds six atoms or 600000 grid points times k-points")
    return dict(gamma,schema=_POINT,kmesh=list(k))


def _plan(raw):
    if (not isinstance(raw,dict) or set(raw) != {"schema","base","meshes","kmeshes"}
            or raw["schema"] != INPUT or not isinstance(raw["base"],dict)
            or set(raw["base"]) != common._ARGB - {"schema","mesh","kpoint"}
            or any(not isinstance(raw[k],list) or len(raw[k]) != 2 for k in ("meshes","kmeshes"))):
        raise PBCError("E_USAGE","expected "+INPUT+" with one base, two meshes and two kmeshes")
    corners = [_normalize_point(dict(raw["base"],schema=_POINT,mesh=m,kmesh=k))
               for m,k in product(raw["meshes"],raw["kmeshes"])]
    m0,m1 = corners[0]["mesh"],corners[2]["mesh"]
    k0,k1 = corners[0]["kmesh"],corners[1]["kmesh"]
    for a,b in ((m0,m1),(k0,k1)):
        if a == b or any(x > y for x,y in zip(a,b)):
            raise PBCError("E_USAGE","both grid pairs must be distinct and componentwise nondecreasing")
    if sum(math.prod(p["mesh"])*math.prod(p["kmesh"]) for p in corners) > _MAX_WORK:
        raise PBCError("E_USAGE","aggregate grid points times k-points exceeds 1440000")
    base = {k:v for k,v in corners[0].items() if k not in ("schema","mesh","kmesh")}
    return dict(schema=INPUT,base=base,meshes=[m0,m1],kmeshes=[k0,k1]),corners


def _partners(kmesh):
    # -k modulo reciprocal lattice: the -1/2 boundary is its own partner.
    for a,b,c in product(*(range(n) for n in kmesh)):
        x,y,z = kmesh
        yield ((-a % x)*y + (-b % y))*z + (-c % z)


def _record(point,cell,mf,dm,field):
    """Backend-only checks in the real spherical GTH AO Bloch convention."""
    import numpy as np
    mesh = point["cell_mesh"]
    n = math.prod(mesh)
    volume = float(cell.vol)
    xyz = np.asarray(mf.grids.coords)
    w = np.asarray(mf.grids.weights)
    expected = np.stack(np.meshgrid(*(np.fft.fftfreq(s) for s in mesh),indexing="ij"),axis=-1)
    expected = expected.reshape(n,3) @ cell.lattice_vectors()
    if (xyz.shape != (n,3) or w.shape != (n,)
            or not np.allclose(xyz,expected,atol=1e-10,rtol=0)
            or not np.allclose(w,volume/n,atol=1e-12,rtol=0)
            or np.iscomplexobj(field) or field.min() < -1e-9):
        raise ValueError("valence grid order, weights, or sampled density rejected")
    q = np.fft.fftn(field.reshape(mesh)) * (volume/n)
    partners = list(_partners(point["kmesh"]))
    eps = np.asarray(mf.mo_energy)
    point.update(
        volume_bohr3=volume,scf_conv_tol_grad=float(mf.conv_tol_grad),
        time_reversal_dm_residual=float(np.max(abs(dm[partners]-dm.conj()))),
        time_reversal_eigenvalues_residual_hartree=float(np.max(abs(eps[partners]-eps))),
        sampled_electrons_zero_mode=float(q[0,0,0].real),
        density_modes=[dict(g=g,real_electrons=float(q[tuple(g)].real),imag_electrons=float(q[tuple(g)].imag))
                       for g in _MODES],
    )
    point["point_sha256"] = common._digest(point)
    return point


_POINT_KEYS = set(_MODEL) | set("""
    ao_density_electrons_per_cell cell_mesh converged density_modes
    energy_components_hartree_per_cell energy_hartree_per_cell fft_mesh kmesh
    kmesh_convention kpoint_checks kpoint_weighting nkpoints nominal_scaled_kpoints
    ok orbital_gradient_norm_per_sqrt_k point_sha256 primitive_cell_ewald_hartree
    request request_sha256 sampled_electrons_zero_mode sampled_global_frontier_gap_hartree
    scf_conv_tol_grad schema time_reversal_dm_residual time_reversal_eigenvalues_residual_hartree
    uniform_grid_electrons_per_cell volume_bohr3 xc_mesh
""".split())
_K_KEYS = set("""
    ao_density_electrons ao_overlap_min_eigenvalue mo_occupations occupied_electrons
    occupied_frontier_hartree one_electron_expectation_hartree reciprocal_cartesian_inv_bohr
    scaled virtual_frontier_hartree weight
""".split())
_TABLE_KEYS = {"basis_name","basis_shells","pseudo_name","pseudo_parameters","table_sha256"}


def _positive_moments(modes,q0):
    # For nonnegative density the moments q(a-b) are a Gram matrix of
    # sampled plane waves with a,b in {0,1}^3. Check all 26 jointly.
    import numpy as np
    q = {tuple(r["g"]):_value(r) for r in modes}
    q[0,0,0] = q0
    bits = list(product(range(2),repeat=3))
    gram = np.array([[q[tuple(x-y for x,y in zip(a,b))] for b in bits] for a in bits])
    if not np.linalg.eigvalsh(gram).min() >= -1e-8:
        raise ValueError("incompatible low modes for a nonnegative density")


def _check(spec,p):
    """Reject any incomplete or heterogeneous contrast before energy publication."""
    km.verify(spec,p,result_schema=_POINT_RESULT)
    if (set(p) != _POINT_KEYS or any(set(row) != _K_KEYS for row in p["kpoint_checks"])
            or any(set(row) != _TABLE_KEYS for row in p["resolved_gth_tables"].values())
            or any(type(v) is not int for v in p["ionic_valence_charges"])
            or common._digest(p["nominal_scaled_kpoints"]) != common._digest(km.scaled_points(spec["kmesh"]))
            or p.get("point_sha256") != common._digest({k:v for k,v in p.items() if k != "point_sha256"})
            or common._digest(p["request"]) != common._digest(spec)
            or common._digest(p["kmesh"]) != common._digest(spec["kmesh"])
            or any(common._digest(p[k]) != common._digest(spec["mesh"])
                   for k in ("cell_mesh","fft_mesh","xc_mesh"))
            or p["ok"] is not True or p["converged"] is not True or p["smearing"] is not False
            or any(type(p[k]) is not int for k in
                   ("cell_charge","cell_spin","cell_dimension","nkpoints","valence_electrons_per_cell"))
            or any(row["table_sha256"] != _TABLE_IDS[s] for s,row in p["resolved_gth_tables"].items())
            or p.get("scf_conv_tol_grad") != common.SCF_GRAD_TOL
            or not km._near(p.get("volume_bohr3"),math.prod(spec["cell_angstrom"])/common.BOHR_ANGSTROM**3,2e-7)
            or not km._near(p.get("sampled_electrons_zero_mode"),p["uniform_grid_electrons_per_cell"],1e-9)):
        raise ValueError("inconsistent sampling point provenance, GTH parameters, volume or charge")
    for name,cap in (("time_reversal_dm_residual",1e-7),("time_reversal_eigenvalues_residual_hartree",1e-7)):
        if not common._finite(p.get(name)) or not 0 <= p[name] <= cap:
            raise ValueError("time-reversed Bloch spectra or densities inconsistent")
    rows = p["kpoint_checks"]
    expected_occ = [2]*(p["valence_electrons_per_cell"]//2) + [0]*(p["nao"]-p["valence_electrons_per_cell"]//2)
    for row,j in zip(rows,_partners(spec["kmesh"])):
        if (type(row["occupied_electrons"]) is not int or row["mo_occupations"] != expected_occ
                or any(abs(row[k]-rows[j][k]) > 1e-7 for k in
                       ("occupied_frontier_hartree","virtual_frontier_hartree",
                        "one_electron_expectation_hartree","ao_overlap_min_eigenvalue"))):
            raise ValueError("non-Aufbau or asymmetric unreduced k-mesh evidence")
    modes = p.get("density_modes")
    if not isinstance(modes,list) or len(modes) != len(_MODES):
        raise ValueError("incomplete valence Fourier receipt")
    for row,g in zip(modes,_MODES):
        if (not isinstance(row,dict) or set(row) != {"g","real_electrons","imag_electrons"}
                or common._canonical(row["g"]) != common._canonical(g)
                or not common._finite(row["real_electrons"]) or not common._finite(row["imag_electrons"])
                or abs(_value(row)) > p["sampled_electrons_zero_mode"] + 1e-6):
            raise ValueError("invalid density harmonic, units or charge bound")
    if any(abs(_value(a) - _value(b).conjugate()) > 1e-9 for a,b in zip(modes,reversed(modes))):
        raise ValueError("real valence density conjugation failed")
    _positive_moments(modes,p["sampled_electrons_zero_mode"])
    return p


def _value(mode):
    return complex(mode["real_electrons"],mode["imag_electrons"])


def _contrast(points,weights):
    def total(values):
        return math.fsum(w*x for w,x in zip(weights,values))
    # Compare complex coefficients at the SAME primitive reciprocal indices.
    sq = []
    for rows in zip(*(p["density_modes"] for p in points)):
        sq.extend(total(row[key] for row in rows)**2 for key in ("real_electrons","imag_electrons"))
    return dict(weights=list(weights),
                energy_hartree_per_cell=total(p["energy_hartree_per_cell"] for p in points),
                low_mode_l2_electrons=math.sqrt(math.fsum(sq)))


def _assemble(spec,points):
    model_hashes = {common._digest({k:p[k] for k in _MODEL}) for p in points}
    if len(points) != 4 or len(model_hashes) != 1:
        raise PBCError("E_COMPUTE","incomplete comparison or changed electronic model")
    contrasts = {
        "k_at_mesh0":(-1,1,0,0), "k_at_mesh1":(0,0,-1,1),
        "mesh_at_k0":(-1,0,1,0), "mesh_at_k1":(0,-1,0,1),
        "mixed":(1,-1,-1,1),
    }
    return dict(
        ok=True,schema=RESULT,request=spec,request_sha256=common._digest(spec),
        fixed_model_sha256=model_hashes.pop(),points=points,
        point_order=["mesh0_k0","mesh0_k1","mesh1_k0","mesh1_k1"],
        contrasts={name:_contrast(points,w) for name,w in contrasts.items()},
        density_convention="valence electron count; (cell volume/N) sum_x rho(x) exp(-2pi i g.x_fractional)",
        low_mode_l2="Euclidean norm of complex coefficient contrasts over {-1,0,1}^3 except g=0",
        scope="four independent finite-grid SCFs; no convergence, branch identity, continuum error or band-gap claim",
    )


def run(task, *, pyscf_python=None, timeout=360):
    if not sys.platform.startswith(("linux", "win")) or not common._finite(timeout) or not 4 <= timeout <= 720:
        raise PBCError("E_USAGE","CPU sampling requires 4..720 seconds total timeout")
    try:
        spec,corners = _plan(common._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except PBCError:
        raise
    except (OSError,ValueError,TypeError,OverflowError,RecursionError) as exc:
        raise PBCError("E_INPUT","invalid sampling input: "+str(exc)[:240]) from exc
    deadline = time.monotonic() + timeout
    points = []
    for i,corner in enumerate(corners):
        try:
            remaining = deadline-time.monotonic()
            if remaining < 1:
                raise PBCError("E_TIMEOUT","aggregate sampling timeout exhausted")
            point = km._launch(corner,pyscf_python,min(180,remaining),__file__,_check)
            if time.monotonic() > deadline:
                raise PBCError("E_TIMEOUT","aggregate sampling timeout exhausted")
            points.append(point)
        except PBCError as exc:
            raise PBCError(exc.code,"sampling point %d/4: %s"%(i+1,str(exc)[:400])) from exc
        except (TypeError,OSError,ValueError,OverflowError) as exc:
            raise PBCError("E_COMPUTE","sampling worker could not be started or checked") from exc
    return _assemble(spec,points)


def _worker(source,result):
    try:
        point = _normalize_point(common._read_json(source))
        data = km._physical(point,after_grid=_record,result_schema=_POINT_RESULT)
        reply = {"ok":True,"data":_check(point,data)}
    except ImportError:
        reply = {"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"KRKS dependencies unavailable"}}
    except PBCError as exc:
        reply = {"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        reply = {"ok":False,"error":{"code":"E_COMPUTE","message":("sampling failure: "+str(exc))[:400]}}
    Path(result).write_bytes(common._canonical(reply))
    return 0 if reply["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("internal sampling worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
