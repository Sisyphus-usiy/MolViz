"""Fixed-geometry Cartesian analytic gradient of the first isolated RHF-TDA state."""
from __future__ import annotations
import math

OPTION=FIELD="td_analytic_gradient"
SCHEMA="molviz.rhf-tda-first-singlet-cartesian-gradient/1"
MODEL="analytic fixed-geometry Cartesian derivative of E_RHF + omega_TDA(root 1)"
RIGID_TOL=2e-7


def _num(x):
    return type(x) in (float,int) and math.isfinite(x)


def requested(options,engine,job,method):
    v=options.get(OPTION,False)
    if type(v) is not bool:
        raise ValueError("td_analytic_gradient must be a boolean")
    if v and (engine!="pyscf" or job!="td" or str(method).strip().upper() not in ("HF","RHF")):
        raise ValueError("td_analytic_gradient requires native PySCF restricted HF TDA TD")
    return v


def scope(want):
    syms=sorted(want["atom_symbols"])
    if syms not in (["H","H"],["H","H","O"]):
        raise ValueError("audited fixed-geometry TDA gradients currently support H2 and H2O")
    if syms==["H","H"] and want["basis"]!="6-31G":
        raise ValueError("audited H2 TDA gradient requires two root dimensions (use 6-31G)")


def _rigid(g,x):
    import numpy as np
    origin=x.mean(axis=0)
    return dict(translation_sum_hartree_per_bohr=g.sum(axis=0).tolist(),
                rotation_torque_about_centroid_hartree=np.cross(x-origin,g).sum(axis=0).tolist())


def build(expected,dipole,grad_total,grad_ground,xyz):
    """Reduce full native gradients; the linked response audit is already validated."""
    import numpy as np
    n=len(expected["atom_symbols"])
    ex=np.asarray(grad_total); gs=np.asarray(grad_ground); x=np.asarray(xyz)
    if any(a.shape!=(n,3) or np.iscomplexobj(a) or not np.isfinite(a).all() for a in (ex,gs,x)):
        raise ValueError("invalid native TDA/ground gradient or aligned nuclear geometry")
    gap=ex-gs
    stages={}
    for name,g in (("excited_total",ex),("ground_total",gs),("excitation_difference",gap)):
        stages[name]=dict(gradient_hartree_per_bohr=g.tolist(),max_abs_hartree_per_bohr=float(np.max(abs(g))),
                          **_rigid(g,x))
    stages["excited_total"]["force_hartree_per_bohr"]=(-ex).tolist()
    scalar_keys=("ground_energy_hartree","excitation_roots_hartree","excited_total_energy_hartree",
                 "isolated_root_gap_hartree","tda_eigen_residual_max_hartree",
                 "native_seed_action_residual_max_hartree","cphf_residual_max_hartree",
                 "cphf_dense_residual_max_hartree","cphf_singlet_min_eigenvalue_hartree","nao","nocc",
                 "state_selection","pyscf_version")
    out=dict(schema=SCHEMA,model=MODEL,state=1,**expected,fixed_geometry=True,
             geometry_optimized=False,gradient_units="hartree/bohr",force_convention="force = -gradient",
             **{k:dipole[k] for k in scalar_keys},**stages)
    return verify(out,expected,dipole["ground_energy_hartree"])


def verify(value,expected,energy,rounded_ev=None):
    import numpy as np
    if __package__:
        from . import td_relaxed_dipole as d
    else:
        import td_relaxed_dipole as d
    def req(test,why):
        if not test: raise ValueError("audited TDA gradient "+why)
    def vector(a):
        return isinstance(a,list) and len(a)==3 and all(_num(x) for x in a)
    def close(x,y,tol=d.CHECK_TOL):
        return _num(x) and _num(y) and abs(x-y)<=tol
    scope(expected)
    tags=dict(schema=SCHEMA,model=MODEL,state=1,fixed_geometry=True,geometry_optimized=False,
              gradient_units="hartree/bohr",force_convention="force = -gradient",
              state_selection=d.STATE_SELECTION,pyscf_version=d.PYSCF)
    req(isinstance(value,dict) and all(type(value.get(k)) is type(w) and value[k]==w
              for k,w in {**expected,**tags}.items()),"wrong scope/geometry or units")
    nao=value.get("nao"); no=value.get("nocc")
    roots=value.get("excitation_roots_hartree")
    req(type(nao) is int and type(no) is int and 1<nao<=d.MAX_AO and no==expected["electrons"]//2
        and 2<=no*(nao-no)<=d.MAX_OV and isinstance(roots,list) and len(roots)==2
        and all(_num(x) for x in roots) and roots[0]>=1e-4 and roots[1]-roots[0]>=d.ISOLATION_HA,
        "root isolation or dimensions absent")
    req(close(value.get("ground_energy_hartree"),energy)
        and close(value.get("excited_total_energy_hartree"),energy+roots[0])
        and close(value.get("isolated_root_gap_hartree"),roots[1]-roots[0]),"wrong same-root energy evidence")
    if rounded_ev is not None:
        req(close(rounded_ev,roots[0]*d.HARTREE_EV,.00051),"selected root does not match native TD spectrum")
    for k in ("tda_eigen_residual_max_hartree","native_seed_action_residual_max_hartree",
              "cphf_residual_max_hartree","cphf_dense_residual_max_hartree"):
        req(_num(value.get(k)) and 0<=value[k]<=d.CHECK_TOL,"first-root/CPHF residual failed")
    req(_num(value.get("cphf_singlet_min_eigenvalue_hartree")) and
        value["cphf_singlet_min_eigenvalue_hartree"]>=1e-5,"singlet stability evidence missing")
    x=np.asarray(expected["geometry_angstrom"])/d.BOHR_ANGSTROM; n=len(x)
    matrices=[]
    for k in ("excited_total","ground_total","excitation_difference"):
        p=value.get(k)
        req(isinstance(p,dict) and isinstance(p.get("gradient_hartree_per_bohr"),list)
            and len(p["gradient_hartree_per_bohr"])==n and all(vector(r) for r in p["gradient_hartree_per_bohr"]),
            "missing fixed-geometry Cartesian derivative")
        g=np.asarray(p["gradient_hartree_per_bohr"])
        req(close(p.get("max_abs_hartree_per_bohr"),float(np.max(abs(g))),1e-12),"max norm mismatch")
        sums=_rigid(g,x)
        for l,v in sums.items():
            req(vector(p.get(l)) and max(abs(y) for y in v)<=RIGID_TOL and
                np.allclose(p[l],v,atol=1e-11,rtol=0),"rigid translation or rotation sum rule failed")
        matrices.append(g)
    forces=value["excited_total"].get("force_hartree_per_bohr")
    req(isinstance(forces,list) and len(forces)==n and all(vector(row) for row in forces)
        and np.allclose(forces,-matrices[0],atol=1e-11,rtol=0)
        and np.allclose(matrices[2],matrices[0]-matrices[1],atol=1e-11,rtol=0),"force sign or gradient decomposition inconsistent")
    return value
