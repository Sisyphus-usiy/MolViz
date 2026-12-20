"""Exact unsmeared point-charge derivatives of the existing RHF total."""
from __future__ import annotations
import math

OPTION="gradients"
FIELD="analytic_gradients"
SCHEMA="molviz.rhf-point-charge-analytic-gradients/1"
MODEL="relaxed RHF total with unsmeared fixed point-charge electrostatics"
CONVENTION="force = -gradient"
AO_TOL=2e-9
TOTAL_TOL=2e-8
TRANS_TOL=5e-7
TORQUE_TOL=1e-6
BASIS_AO={"sto-3g":{"H":1,"O":5},"6-31g(d)":{"H":2,"O":14}}
Z={"H":1,"O":8}

GENERAL_SOLVER="analytic-rhf-frozen-charge-general-v1"
GENERAL_SCHEMA="molviz.rhf-point-charge-general-analytic-gradients/1"
GENERAL_Z={"H":1,"He":2,"C":6,"N":7,"O":8,"F":9,"Ne":10}
SECTORS=("singlet_real","singlet_imaginary","triplet_real","triplet_imaginary")
CURVATURE_FLOOR=1e-5


def _general(spec):
    return spec.get("gradient_solver")==GENERAL_SOLVER


def _dimensions(spec):
    symbols=[a["symbol"] for a in spec["atoms"]]
    sto=spec["basis"]=="sto-3g"
    sizes=[(1 if sto else 2) if a in ("H","He") else (5 if sto else 14) for a in symbols]
    n=sum(sizes)
    nel=sum(GENERAL_Z[a] for a in symbols)
    occ=nel//2
    return sizes,n,nel,occ*(n-occ)


def _verify_stability(value,d):
    if (not isinstance(value,dict) or set(value)!={"tangent_dimension","sectors","max_antisymmetric_hartree"}
            or type(value["tangent_dimension"]) is not int or value["tangent_dimension"]!=d
            or not _num(value["max_antisymmetric_hartree"]) or not 0<=value["max_antisymmetric_hartree"]<=1e-9):
        raise ValueError("incorrect dense RHF stability receipt")
    blocks=value["sectors"]
    if not isinstance(blocks,dict) or set(blocks)!=set(SECTORS):
        raise ValueError("missing dense RHF spin/complex orbital stability block")
    for name in SECTORS:
        pair=blocks[name]
        if (not isinstance(pair,list) or len(pair)!=2 or not all(map(_num,pair))
                or not CURVATURE_FLOOR<=pair[0]<=pair[1] or pair[1]/pair[0]>1e7):
            raise ValueError("unstable, unresolved, or ill-conditioned RHF "+name+
                             " orbital curvature (Ha eigenvalue bounds: "+str(pair)+")")
    return value


def _orbital_stability(mf,d):
    # The fixed site Hamiltonian is density independent. The actual embedded
    # occupied/virtual gaps already contain that one-body field. Its two-body
    # derivative is zero, so the ordinary bare RHF kernel applies.
    import numpy as np
    from pyscf.tdscf.rhf import get_ab
    a,b=get_ab(mf,singlet=True)
    c,f=get_ab(mf,singlet=False)
    data=dict(tangent_dimension=d,sectors={},max_antisymmetric_hartree=0.)
    for name,block in zip(SECTORS,(a+b,a-b,c+f,c-f)):
        mat=block.reshape(d,d)
        if np.iscomplexobj(mat) or not np.isfinite(mat).all():
            raise ValueError("invalid dense RHF "+name+" orbital stability matrix")
        data["max_antisymmetric_hartree"]=max(data["max_antisymmetric_hartree"],float(np.max(abs(mat-mat.T))))
        w=np.linalg.eigvalsh((mat+mat.T)*.5)
        data["sectors"][name]=[float(w[0]),float(w[-1])]
    return _verify_stability(data,d)


def scope(spec):
    if _general(spec):
        sizes,n,nel,d=_dimensions(spec)
        if not (2<=len(sizes)<=6 and 1<=len(spec["point_charges"])<=4 and
                nel%2==0 and 0<nel//2<n<=24 and 0<d<=128):
            raise ValueError("general analytic gradients require 2–6 QM nuclei, 1–4 sites, "+
                             "≤24 spherical AO and ≤128 occupied–virtual rotations")
        return
    symbols=sorted(a["symbol"] for a in spec["atoms"])
    if symbols not in (["H","H"],["H","H","O"]) or not 1<=len(spec["point_charges"])<=2:
        raise ValueError("analytic point-charge gradients require H2 or H2O and exactly 1–2 sites")


def _num(v):
    return type(v) in (int,float) and math.isfinite(v) and abs(v)<=1e6


def _coulomb(R,S,Zs,charges):
    import numpy as np
    delta=R[:,None,:]-S[None,:,:]
    pair=(Zs[:,None]*charges[None,:]/np.linalg.norm(delta,axis=2)**3)[:,:,None]*delta
    return -pair.sum(axis=1),pair.sum(axis=0)


def _electronic(D,G,q,slices):
    """G[x,j,µ,ν] is the derivative on the bra electronic coordinate."""
    import numpy as np
    indiv=2*np.einsum("xjab,ba,j->xja",G,D,q)
    qm=np.asarray([indiv[:,:,a:b].sum(axis=(1,2)) for a,b in slices])
    sites=-indiv.sum(axis=2).T
    return qm,sites


def _rigid(R,S,gR,gS):
    import numpy as np
    x=np.concatenate((R,S)); g=np.concatenate((gR,gS))
    center=x.mean(axis=0)
    return (g.sum(axis=0),np.cross(x-center,g).sum(axis=0))


def compute(spec,vac,em,D,data):
    """Audit analytic nuclear and site channels without extra SCF or smear."""
    import numpy as np
    from pyscf.qmmm.itrf import QMMMGrad
    scope(spec)
    bohr=data["bohr_angstrom"]
    mol=em.mol
    R=np.asarray(mol.atom_coords())
    S=np.asarray(em.mm_mol.atom_coords())
    q=np.asarray(em.mm_mol.atom_charges())
    zs=np.asarray(mol.atom_charges())
    nR,nS=len(R),len(S)
    n=mol.nao_nr()
    if (em.mm_mol.charge_model!="point" or mol.cart is not False or mol.ecp
            or vac.mol is not mol or not em.converged
            or not np.allclose(R,np.asarray([a["position_angstrom"] for a in spec["atoms"]])/bohr,atol=1e-10,rtol=0)
            or not np.allclose(S,np.asarray([a["position_angstrom"] for a in spec["point_charges"]])/bohr,atol=1e-10,rtol=0)
            or not np.allclose(q,[a["charge_e"] for a in spec["point_charges"]],atol=1e-12,rtol=0)):
        raise ValueError("analytic point-charge operator or coordinates differ from the accepted model")
    stability=None
    if _general(spec):
        d=_dimensions(spec)[3]
        if data["vacuum_embedded_occupied_overlap_min"]<.98:
            raise ValueError("general analytic gradients require occupied vacuum/embedded overlap ≥0.98")
        stability={name:_orbital_stability(mf,d) for name,mf in (("vacuum",vac),("embedded",em))}
    # Both integral interfaces represent a true unsmeared point Coulomb
    # operator. PySCF's grad_hcore_mm instead uses finite-width fake Gaussians
    # even in its point scheme; deliberately do not call it.
    grid=np.asarray(mol.intor("int1e_grids_ip",grids=S))
    rinv=[]
    for x in S:
        with mol.with_rinv_orig(x):
            rinv.append(np.asarray(mol.intor("int1e_iprinv",comp=3)))
    rinv=np.stack(rinv,axis=1)
    if (grid.shape!=(3,nS,n,n) or rinv.shape!=grid.shape or np.iscomplexobj(grid)
            or not np.isfinite(grid).all() or not np.isfinite(rinv).all()):
        raise ValueError("point-charge AO derivative integrals are malformed")
    obs_delta=float(np.max(abs(grid-rinv)))
    if obs_delta>AO_TOL:
        raise ValueError("unsmeared origin derivative disagrees with native grids derivative")
    slices=mol.aoslice_by_atom()[:,2:4].tolist()
    gEl_qm,gEl_s=_electronic(D,grid,q,slices)
    gNuc_qm,gNuc_s=_coulomb(R,S,zs,q)
    at=list(range(nR))
    native=em.nuc_grad_method()
    if not isinstance(native,QMMMGrad) or native.base is not em:
        raise ValueError("native analytic QMMM nuclear gradient unavailable")
    g_qm=np.asarray(native.kernel(atmlst=at))
    native_nuc_s=np.asarray(native.grad_nuc_mm())
    # This is the bare RHF AO derivative operator, evaluated with the
    # EMBEDDED state and its energy-weighted density. Its Pulay term therefore
    # belongs to the embedded Fock eigenvalues, not the vacuum density.
    gbare=np.asarray(vac.nuc_grad_method().kernel(
        mo_energy=em.mo_energy,mo_coeff=em.mo_coeff,mo_occ=em.mo_occ,atmlst=at))
    if (g_qm.shape!=(nR,3) or gbare.shape!=(nR,3) or native_nuc_s.shape!=(nS,3)
            or any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (g_qm,gbare,native_nuc_s))):
        raise ValueError("native analytic embedding derivative arrays have wrong dimensions")
    explicit_qm=gbare+gEl_qm+gNuc_qm
    d_qm=float(np.max(abs(g_qm-explicit_qm)))
    d_ns=float(np.max(abs(native_nuc_s-gNuc_s)))
    g_site=gEl_s+gNuc_s
    delta,tau=_rigid(R,S,g_qm,g_site)
    receipt=dict(schema=SCHEMA,model=MODEL,pyscf_version=data["pyscf_version"],gradient_units="hartree/bohr",
                 force_convention=CONVENTION,energy_hartree=data["embedded_qm_plus_external_electrostatic_energy_hartree"],
                 site_positions_fixed_during_scf=True,parametric_site_derivative=True,
                 analytic_qm_nuclear_gradient=True,unsmeared_electron_site_derivative=True,
                 mm_charge_charge_included=False,mm_mechanics_included=False,
                 qm_coordinates_bohr=R.tolist(),site_coordinates_bohr=S.tolist(),atom_ao_slices=slices,
                 embedded_density_ao=np.asarray(D).tolist(),overlap_ao=np.asarray(em.get_ovlp()).tolist(),
                 bra_spatial_derivative_ao_xyz_site_indices=grid.tolist(),
                 qm_total_gradient_hartree_per_bohr=g_qm.tolist(),qm_total_force_hartree_per_bohr=(-g_qm).tolist(),
                 site_total_gradient_hartree_per_bohr=g_site.tolist(),site_total_force_hartree_per_bohr=(-g_site).tolist(),
                 qm_gradient_components=dict(bare_qm_ao_derivative_with_embedded_pulay=gbare.tolist(),
                       electron_point_charge_basis_center=gEl_qm.tolist(),nucleus_point_charge=gNuc_qm.tolist()),
                 site_gradient_components=dict(electron_point_charge=gEl_s.tolist(),nucleus_point_charge=gNuc_s.tolist()),
                 ao_grids_vs_rinv_origin_max_abs=obs_delta,
                 qm_native_vs_components_max_hartree_per_bohr=d_qm,
                 site_nuclear_native_vs_formula_max_hartree_per_bohr=d_ns,
                 translation_sum_hartree_per_bohr=delta.tolist(),rotation_torque_about_centroid_hartree=tau.tolist())
    if stability is not None:
        receipt.update(schema=GENERAL_SCHEMA,gradient_solver=GENERAL_SOLVER,
                       orbital_stability_hartree=stability)
    return verify(spec,data,receipt)


def verify(spec,data,value):
    import numpy as np
    scope(spec)
    def req(ok,message):
        if not ok:
            raise ValueError("analytic point-charge gradient "+message)
    def array(x,shape):
        # dtype coercion alone would allow booleans, string numbers and ragged arrays.
        if not shape:
            req(_num(x),"receipt contains non-numeric or nonfinite component")
            return x
        req(isinstance(x,list) and len(x)==shape[0],"receipt array shape differs")
        return [array(row,shape[1:]) for row in x]
    def arr(x,shape):
        return np.asarray(array(x,shape),dtype=float)
    def eq(a,b,tol=TOTAL_TOL):
        return bool(np.allclose(a,b,rtol=0,atol=tol))
    required=dict(schema=GENERAL_SCHEMA if _general(spec) else SCHEMA,model=MODEL,pyscf_version=data["pyscf_version"],gradient_units="hartree/bohr",
                  force_convention=CONVENTION,site_positions_fixed_during_scf=True,parametric_site_derivative=True,
                  analytic_qm_nuclear_gradient=True,unsmeared_electron_site_derivative=True,
                  mm_charge_charge_included=False,mm_mechanics_included=False)
    req(isinstance(value,dict) and all(type(value.get(k)) is type(v) and value[k]==v
        for k,v in required.items()),"receipt has wrong model/geometry derivative semantics")
    if _general(spec):
        d=_dimensions(spec)[3]
        stability=value.get("orbital_stability_hartree")
        req(data["vacuum_embedded_occupied_overlap_min"]>=.98 and
            isinstance(stability,dict) and set(stability)=={"vacuum","embedded"},
            "lacks the general-route stability or state-overlap gate")
        req(value.get("gradient_solver")==GENERAL_SOLVER,"general solver identifier differs")
        for name in ("vacuum","embedded"):
            _verify_stability(stability[name],d)
    elif "gradient_solver" in value or "orbital_stability_hartree" in value:
        raise ValueError("unrequested general analytic gradient receipt")
    E=value.get("energy_hartree")
    req(_num(E) and E==data["embedded_qm_plus_external_electrostatic_energy_hartree"],"total-energy fingerprint differs")
    bohr=data["bohr_angstrom"]; nR=len(spec["atoms"]); nS=len(spec["point_charges"]); n=data["ao_count"]
    R=arr(value.get("qm_coordinates_bohr"),(nR,3)); S=arr(value.get("site_coordinates_bohr"),(nS,3))
    req(eq(R,np.asarray([a["position_angstrom"] for a in spec["atoms"]])/bohr,1e-10) and
        eq(S,np.asarray([a["position_angstrom"] for a in spec["point_charges"]])/bohr,1e-10),
        "does not use the exact embedded energy coordinates")
    sizes=(_dimensions(spec)[0] if _general(spec) else
           [BASIS_AO[spec["basis"]][a["symbol"]] for a in spec["atoms"]])
    edges=np.cumsum([0]+sizes).tolist()
    slices=[[a,b] for a,b in zip(edges,edges[1:])]
    given=value.get("atom_ao_slices")
    req(isinstance(given,list) and all(isinstance(row,list) and all(type(v) is int for v in row)
                                      for row in given) and given==slices and edges[-1]==n,
        "AO centers do not match the original spherical basis")
    G=arr(value.get("bra_spatial_derivative_ao_xyz_site_indices"),(3,nS,n,n))
    D=arr(value.get("embedded_density_ao"),(n,n)); O=arr(value.get("overlap_ao"),(n,n))
    req(eq(D,D.T,1e-10) and eq(O,O.T,1e-10) and np.linalg.eigvalsh(O).min()>1e-8
        and abs(float(np.trace(D@O))-data["electron_count"])<1e-6
        and eq(D@O@D,2*D,1e-6),"embedded RHF density/overlap is not the declared 2/0 state")
    q=np.asarray([a["charge_e"] for a in spec["point_charges"]]); zs=np.asarray([(GENERAL_Z if _general(spec) else Z)[a["symbol"]] for a in spec["atoms"]])
    gElR,gElS=_electronic(D,G,q,slices); gNuR,gNuS=_coulomb(R,S,zs,q)
    a=value.get("qm_gradient_components"); b=value.get("site_gradient_components")
    req(isinstance(a,dict) and isinstance(b,dict),"missing separate electronic/nuclear derivatives")
    bare=arr(a.get("bare_qm_ao_derivative_with_embedded_pulay"),(nR,3))
    req(eq(arr(a.get("electron_point_charge_basis_center"),(nR,3)),gElR) and
        eq(arr(a.get("nucleus_point_charge"),(nR,3)),gNuR) and
        eq(arr(b.get("electron_point_charge"),(nS,3)),gElS) and
        eq(arr(b.get("nucleus_point_charge"),(nS,3)),gNuS),"embedded derivative components do not reconstruct")
    gR=arr(value.get("qm_total_gradient_hartree_per_bohr"),(nR,3))
    gS=arr(value.get("site_total_gradient_hartree_per_bohr"),(nS,3))
    req(eq(gR,bare+gElR+gNuR) and eq(gS,gElS+gNuS) and
        eq(arr(value.get("qm_total_force_hartree_per_bohr"),(nR,3)),-gR,1e-12) and
        eq(arr(value.get("site_total_force_hartree_per_bohr"),(nS,3)),-gS,1e-12),"force sign or total mismatch")
    calc=float(np.max(abs(gR-bare-gElR-gNuR)))
    for k,t in (("ao_grids_vs_rinv_origin_max_abs",AO_TOL),("qm_native_vs_components_max_hartree_per_bohr",TOTAL_TOL),
                ("site_nuclear_native_vs_formula_max_hartree_per_bohr",TOTAL_TOL)):
        x=value.get(k)
        req(_num(x) and 0<=x<=t,"unverified native derivative residual")
    req(abs(value["qm_native_vs_components_max_hartree_per_bohr"]-calc)<1e-12,"inconsistent native QM closure")
    t,r=_rigid(R,S,gR,gS)
    req(np.max(abs(t))<=TRANS_TOL and np.max(abs(r))<=TORQUE_TOL and
        eq(arr(value.get("translation_sum_hartree_per_bohr"),(3,)),t,1e-12) and
        eq(arr(value.get("rotation_torque_about_centroid_hartree"),(3,)),r,1e-12),"joint translation or torque closure failed")
    return value
