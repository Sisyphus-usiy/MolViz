"""Strict, explicitly requested conventional B3LYP Hessian experiment."""
from __future__ import annotations
import math

OPTION="hessian_solver"
SOLVER="nuclear-gram-projected-v1"
SCHEMA="molviz.pyscf.experimental_hessian"
PIN="2.15.1"

def requested(options,engine,job_type):
    if OPTION not in options:
        return None
    if type(options[OPTION]) is not str or options[OPTION]!=SOLVER:
        raise ValueError("options.hessian_solver must be '"+SOLVER+"' or omitted")
    if engine!="pyscf" or job_type!="freq":
        raise ValueError("options.hessian_solver requires engine=pyscf, job_type=freq")
    return SOLVER

def scope(options,*,platform,method,device,charge,mult,natm,solvent,ecp,cache_env):
    if (not platform.startswith(("linux", "win")) or device!="cpu"
            or not isinstance(method,str) or method.strip().upper()!="B3LYP"
            or type(charge) is not int or charge!=0 or type(mult) is not int or mult!=1
            or type(natm) is not int or not 2<=natm<=6 or solvent or ecp):
        raise ValueError("Experimental Hessian requires CPU FREQ, gas-phase neutral all-electron B3LYP singlet, 2-6 atoms")
    fm=options.get("freq_method","analytic")
    reference=options.get("reference","RKS")
    if (options.get("df") is not False or not isinstance(fm,str) or fm.strip().lower()!="analytic"
            or not isinstance(reference,str) or reference.strip().upper() not in ("RKS","RHF")
            or options.get("hess_grid") is not None or options.get("hess_cache_dir") is not None
            or cache_env or options.get("allow_cpu_fallback",False) is not False
            or options.get("broken_symmetry") or options.get("raman_mode") is not None
            or options.get("polarizability") or options.get("freq")):
        raise ValueError("Experimental Hessian requires df=false and analytic; no Hessian grid override, cache, fallback, or alternate reference")

def _real(x):
    return type(x) in (int,float) and math.isfinite(x)

def checked(data,solver,natoms,expected_grid):
    """Validate the native receipt against independently expected job settings."""
    h=data.get("hessian")
    model=h.get("model") if isinstance(h,dict) else None
    ev=data.get("hessian_solver_evidence")
    if not (solver==SOLVER and isinstance(h,dict) and isinstance(model,dict) and isinstance(ev,dict)
            and data.get("ok") is True and data.get("job_type")=="freq" and data.get("device")=="cpu"
            and type(data.get("natm")) is int and data["natm"]==natoms and 2<=natoms<=6
            and type(data.get("nao")) is int and 2<=data["nao"]<=24
            and data.get("method")=="b3lyp" and data.get("scf_method")=="RKS"
            and data.get("scf_converged") is True and data.get("ecp")=={} and data.get("ecp_core")=={}
            and type(data.get("charge")) is int and data["charge"]==0
            and type(data.get("spin")) is int and data["spin"]==0
            and type(data.get("mult")) is int and data["mult"]==1
            and data.get("hessian_kind")==data.get("hessian_method")=="analytic"
            and h.get("device")=="cpu" and h.get("method")=="analytic" and h.get("cache")=="off"
            and h.get("shape")==[3*natoms,3*natoms] and h.get("grid_scope")=="scf"
            and model.get("backend")=="pyscf" and model.get("backend_version")==PIN
            and model.get("device")=="cpu" and model.get("xc")=="b3lyp"
            and "solvent" in model and model["solvent"] is None and model.get("ecp")=={}
            and model.get("df") is False and model.get("freq_method")=="analytic"
            and "hess_grid" in model and model["hess_grid"] is None
            and type(expected_grid) is int and all(type(g) is int and g==expected_grid for g in
                (data.get("scf_grid"),h.get("grid"),h.get("scf_grid"),model.get("scf_grid")))):
        raise ValueError("missing or contradictory restricted analytic Hessian model")
    if not (ev.get("schema")==SCHEMA and type(ev.get("version")) is int and ev["version"]==1
            and ev.get("solver")==solver and ev.get("experimental") is True
            and ev.get("partial")=="nuclear-xc-gram" and ev.get("response")=="projected-direct"
            and ev.get("backend_version")==PIN and ev.get("stock_response_checked") is True
            and type(ev.get("natoms")) is int and ev["natoms"]==natoms
            and type(ev.get("nao")) is int and ev["nao"]==data["nao"]
            and type(ev.get("grid_points")) is int and 0<ev["grid_points"]<=100000):
        raise ValueError("missing or contradictory experimental solver receipt")
    n=ev.get("response_residual_norm"); t=ev.get("response_target"); a=ev.get("residual_max_hartree")
    if not (_real(n) and _real(t) and _real(a) and 0<=n<=t and t>0 and a>=0):
        raise ValueError("invalid original-operator orbital response certificate")
    keys=("schema","version","solver","experimental","partial","response","backend_version",
          "stock_response_checked","natoms","nao","grid_points","response_residual_norm",
          "response_target","residual_max_hartree")
    return {k:ev[k] for k in keys}

def run(h):
    """Run only the requested experimental paths. Never invokes fallback wrappers."""
    import hashlib
    from pathlib import Path
    import numpy as np
    import pyscf
    from pyscf.dft import numint,rks
    from pyscf.grad import rks as grad
    from pyscf.hessian import rhf
    from pyscf.scf import _response_functions
    if __package__:
        from . import hess_response_lab as response, nuclear_gram_lab as gram
        from .pyscf_source_id import source_sha256
    else:
        import hess_response_lab as response, nuclear_gram_lab as gram
        from pyscf_source_id import source_sha256
    pins=(
        (numint,"495e90f0b88260bac1c2bd47601edd06d83fe3d1afb9d077488ce048839beb29"),
        (grad,"b7905056657f0dac2d57f895b51d6a846d041c681127dc0d3647dd7ecdfc7a34"),
        (rhf,"fd4cddda2453e8f12bbf5ef286baeaf8d03f5945a6eaeb4033129ab532f096b2"),
        (_response_functions,"e107dd58965fd1d182414339c95cd33f0e2d4e23d6e8e63aa08b0c301f395edb"),
    )
    if pyscf.__version__!=PIN or any(source_sha256(mod.__file__)!=digest for mod,digest in pins):
        raise ValueError("experimental solver requires the verified PySCF 2.15.1 implementation")
    mf=h.base; mol=h.mol; ni=mf._numint
    if not (type(mf) is rks.RKS and type(ni) is numint.NumInt and mol is mf.mol
            and mf.converged is True and mol.charge==0 and mol.spin==0 and not mol.has_ecp()
            and 2<=mol.natm<=6 and 2<=mol.nao_nr()<=24 and h.grids is None and not h.grid_response
            and h.level_shift==0 and getattr(mf,"with_df",None) is None
            and getattr(mf,"with_solvent",None) is None and not getattr(mf,"with_x2c",None)
            and mf.xc.lower()=="b3lyp" and not mf.do_nlc() and ni.omega is None
            and getattr(mf,"second_grids",None) is None
            and not any(k in vars(ni) for k in ("block_loop","eval_ao","eval_rho2","eval_xc_eff","eval_xc1","libxc"))):
        raise ValueError("actual backend is outside the verified restricted B3LYP scope")
    if mf.grids.coords is None or not 0<len(mf.grids.coords)<=100000:
        raise ValueError("experimental solver requires a built reference grid with at most 100000 points")
    partial=gram.guarded(h,gram.build())
    old_p,old_r=h.partial_hess_elec,h.solve_mo1
    computed_p=0; diag=None
    def part(*a,**kw):
        nonlocal computed_p
        out=partial(*a,**kw)
        if out.shape!=(mol.natm,mol.natm,3,3) or not np.isfinite(out).all():
            raise ValueError("invalid nuclear Gram partial")
        computed_p+=1
        return out
    def projected(eps,c,occ,h1ao,fx=None,atmlst=None,max_memory=4000,verbose=None):
        nonlocal diag
        if diag is not None or fx is not None or list(atmlst if atmlst is not None else range(mol.natm))!=list(range(mol.natm)):
            raise ValueError("unexpected response request")
        m,e,diag=response.projected_response(mf,eps,c,occ,h1ao)
        return m,e
    try:
        h.partial_hess_elec=part; h.solve_mo1=projected
        result=h.kernel()
    finally:
        h.partial_hess_elec=old_p; h.solve_mo1=old_r
    target=float(mf.conv_tol_cpscf)
    if (computed_p!=1 or not isinstance(diag,dict) or diag.get("algorithm")!="projected-direct"
            or not _real(diag.get("response_residual_norm"))
            or not _real(diag.get("residual_max_hartree")) or not _real(target) or target<=0
            or not 0<=diag["response_residual_norm"]<=target
            or diag["residual_max_hartree"]<0 or diag.get("response_target")!=target
            or diag.get("nao")!=mol.nao_nr()):
        raise ValueError("experimental partial or independent response gate did not finish")
    return result,dict(schema=SCHEMA,version=1,solver=SOLVER,experimental=True,
        partial="nuclear-xc-gram",response="projected-direct",backend_version=PIN,
        stock_response_checked=True,natoms=int(mol.natm),nao=int(mol.nao_nr()),
        grid_points=len(mf.grids.coords),response_residual_norm=diag["response_residual_norm"],
        response_target=target,residual_max_hartree=diag["residual_max_hartree"])
