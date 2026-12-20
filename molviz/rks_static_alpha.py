"""B3LYP static-alpha model scope and fixed-quadrature result receipt."""
from __future__ import annotations

import hashlib
import json
import math
import re

if __package__:
    from . import static_alpha
else:
    import static_alpha

PYSCF_VERSION = "2.15.1"
GRID_SCHEMA = "molviz.b3lyp-frozen-quadrature/1"
METHOD = "conventional-B3LYP-RKS-finite-field"
RECIPE = "treutler-bragg-becke-nwchem"
LIBRARY = "LibXC"
DEFAULT_LEVEL = 4
MAX_ATOMS = 8
MAX_GRID_POINTS = 500000
ARRAYS = ("coords","weights","non0tab","screen_index","atm_idx","quadrature_weights")
_ALLOWED = frozenset(("polarizability","device","allow_cpu_fallback","df",
                      "conv_tol","max_cycle","grid"))
_HEX = re.compile(r"^[0-9a-f]{64}$")


def applies(method):
    return isinstance(method,str) and method.strip().upper() == "B3LYP"


def request_settings(raw):
    unknown = sorted(set(raw) - _ALLOWED)
    if unknown:
        raise ValueError("unsupported B3LYP polarizability options: " + ", ".join(unknown))
    if raw.get("df",False) is not False or raw.get("allow_cpu_fallback",False) is not False:
        raise ValueError("B3LYP polarizability does not permit DF or CPU fallback")
    level = raw.get("grid",DEFAULT_LEVEL)
    if type(level) is not int or not 3 <= level <= 5:
        raise ValueError("B3LYP polarizability grid must be an integer in 3..5")
    return level


def scope(job_type, method, charge, mult, device, solvent, ecp, natoms):
    if not (job_type=="sp" and applies(method) and type(charge) is int and charge==0
            and type(mult) is int and mult==1 and device=="cpu"
            and not solvent and not ecp and 0 < natoms <= MAX_ATOMS):
        raise ValueError("B3LYP polarizability requires neutral gas-phase all-electron CPU B3LYP singlet sp (<=8 atoms)")


def signature(data):
    return hashlib.sha256(json.dumps(data,allow_nan=False,sort_keys=True,
                                    separators=(",",":")).encode("ascii")).hexdigest()


def verify_grid(proof, expected_level):
    if not isinstance(proof,dict):
        raise ValueError("missing B3LYP frozen quadrature receipt")
    content = {k:v for k,v in proof.items() if k!="sha256"}
    n, block, nbas = (proof.get(k) for k in ("point_count","ao_screen_block_size","ao_shell_count"))
    libxc = proof.get("xc_library_version")
    if (proof.get("sha256")!=signature(content) or proof.get("schema")!=GRID_SCHEMA
            or proof.get("recipe")!=RECIPE or proof.get("pyscf_version")!=PYSCF_VERSION
            or proof.get("xc_library")!=LIBRARY or not isinstance(libxc,str)
            or not re.fullmatch(r"[0-9A-Za-z.+-]{1,40}",libxc)
            or proof.get("xc_name")!="b3lyp" or proof.get("global_exchange_fraction")!=.2
            or proof.get("level")!=expected_level or type(proof.get("level")) is not int
            or proof.get("small_rho_cutoff")!=0. or proof.get("density_pruning") is not False
            or proof.get("grid_rebuild_allowed") is not False
            or proof.get("density_fitting") is not False
            or type(n) is not int or not 0 < n <= MAX_GRID_POINTS
            or type(block) is not int or not 0 < block <= 1000
            or type(nbas) is not int or not 0 < nbas <= static_alpha.MAX_AO):
        raise ValueError("invalid B3LYP quadrature or integration settings")
    arr = proof.get("arrays")
    cutoff = proof.get("ao_screen_cutoff")
    if not isinstance(arr,dict) or set(arr)!=set(ARRAYS) or type(cutoff) is not float or not 0 < cutoff < 1:
        raise ValueError("missing fixed-grid arrays or AO cutoff")
    for name in ARRAYS:
        desc = arr[name]
        if name=="coords":
            shape, code = [n,3],"f8"
        elif name in ("non0tab","screen_index"):
            shape, code = [(n+block-1)//block,nbas],"u1"
        elif name=="atm_idx":
            shape, code = [n],"i4"
        else:
            shape, code = [n],"f8"
        if (not isinstance(desc,dict) or desc.get("shape")!=shape
                or desc.get("order") not in ("C","F")
                or not isinstance(desc.get("dtype"),str) or desc["dtype"][1:] != code
                or not isinstance(desc.get("sha256"),str) or not _HEX.fullmatch(desc["sha256"])):
            raise ValueError("invalid B3LYP quadrature array receipt: " + name)
    if arr["screen_index"]!=arr["non0tab"]:
        raise ValueError("B3LYP integration masks disagree")
    return proof["sha256"]


def verify(payload, energy, expected_level, expected_origin_bohr):
    if not isinstance(payload,dict) or payload.get("method")!=METHOD:
        raise ValueError("missing conventional B3LYP RKS finite-field result")
    proof = payload.get("quadrature")
    dig = verify_grid(proof,expected_level)
    # Preserve exactly the RHF numerical receipt and its tests; only the model
    # label is overridden for the shared field-consistency verification.
    baseline = dict(payload,method="conventional-RHF-finite-field")
    expected = static_alpha.verify(baseline,energy)
    if not all(math.isclose(a,b,rel_tol=0,abs_tol=2e-8)
               for a,b in zip(expected["coordinate_origin_bohr"],expected_origin_bohr)):
        raise ValueError("B3LYP field origin differs from the submitted geometry")
    if any(item.get("quadrature_sha256")!=dig for item in
           [expected["zero_field"],*expected["field_samples"]]):
        raise ValueError("reference and field points did not share one frozen grid")
    return dict(expected,method=METHOD,quadrature=proof)
