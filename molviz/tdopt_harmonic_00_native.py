"""Independent ground RHF optimization and same-model curvature evidence."""
import numpy as np

if __package__:
    from . import tdopt_harmonic_00 as p, tdopt_curvature_native as Cn
else:
    import tdopt_harmonic_00 as p
    import tdopt_curvature_native as Cn

C = p.C


def _rhf(mol):
    from pyscf.scf.hf import RHF
    mf = RHF(mol)
    mf.chkfile = None
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 120
    energy = float(mf.kernel())
    C.need(mf.converged and C.finite(energy), "ground RHF did not converge")
    gn = float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
    grad = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
    C.need(C.finite(gn,0,1e-8) and grad.shape==(mol.natm,3) and np.isfinite(grad).all(),
           "ground RHF stationarity or gradient failed")
    return mf, energy, gn, grad


def compute(mol, initial, end, state, basis, cart, curvature, maxsteps):
    import pyscf
    from pyscf import gto
    from pyscf.geomopt.addons import as_pyscf_method
    from pyscf.geomopt.geometric_solver import kernel
    C.need(pyscf.__version__==C.VERSION and pyscf.lib.num_threads()==1
           and mol.spin==0 and mol.charge==0 and not mol.has_ecp() and not mol.symmetry
           and type(mol.basis) is str and mol.basis.strip().lower()==basis.strip().lower()
           and type(cart) is bool and mol.cart is cart, "harmonic 0-0 requires one exact built-in gas RHF model")
    tags = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    C.scope(basis,tags,mol.charge)
    no,nv = C.anchor.dimensions(mol)
    orig = mol.atom_coords(unit="Bohr")
    calls = 0
    p.geometry_guard(orig)

    def point(geom):
        nonlocal calls
        p.geometry_guard(geom.atom_coords(unit="Bohr"))
        calls += 1
        C.need(calls <= min(p.OPT_MAX,maxsteps)+2,"ground optimizer call budget exceeded")
        _,e,_,g = _rhf(geom)
        return e,g

    conv, gmol = kernel(as_pyscf_method(mol,point),maxsteps=min(p.OPT_MAX,maxsteps),**p.GEOMOPT_TOL)
    C.need(conv and calls>0,"ground geometry did not converge")
    optimizer_landing=gmol.atom_coords(unit="Bohr")
    verified,reconditioning=p.endpoint_geometry(optimizer_landing)
    if reconditioning != "none":
        gmol=gmol.set_geom_(verified,unit="Bohr",inplace=False)
    gf,e,res,grad = _rhf(gmol)
    C.need(C.mx(grad)<=p.GROUND_GMAX,"ground endpoint residual gradient too large")
    try:
        stab = p.raman_all_modes.orbital_stability(gf)
    except ValueError as exc:
        raise C.CurvatureError("ground RHF failed positive four-sector orbital stability") from exc
    x = gmol.atom_coords(unit="Bohr")
    B,_,_,_ = C.frame(x)
    hv = np.asarray(gf.Hessian().kernel(),dtype=float)
    n = mol.natm
    C.need(hv.shape==(n,n,3,3) and np.isfinite(hv).all(),"invalid ground analytic RHF Hessian")
    hv = hv.transpose(0,2,1,3).reshape(3*n,3*n)
    O = gf.mo_coeff[:,:no]

    def scalar(q):
        xq = x + (B @ np.asarray(q)).reshape(n,3)
        displaced = gmol.set_geom_(xq,unit="Bohr",inplace=False)
        en,_,coeff,_,comm = Cn._separate_scf(displaced)
        cross = gto.intor_cross("int1e_ovlp",gmol,displaced)
        overlap = np.linalg.svd(O.T@cross@coeff[:,:no],compute_uv=False)[-1]
        return dict(energy_hartree=float(en),ao_commutator=float(comm),minimum_occupied_overlap=float(overlap))

    ground = dict(
        geometry_bohr=x.tolist(),optimizer_landing_bohr=optimizer_landing.tolist(),
        geometry_reconditioning=reconditioning,internal_basis=B.tolist(),energy_hartree=e,
        gradient_hartree_per_bohr=grad.tolist(),hessian_hartree_per_bohr2=hv.tolist(),
        native_orbital_residual=res,orbital_stability=stab,optimizer_calls=calls,
        initial_geometry_bohr=orig.tolist(),scalar_center=scalar([0.]*B.shape[1]),
        scalar_points=[dict(offsets_bohr=q,**scalar(q)) for q in C.scalar_plan(B.shape[1])],
    )
    return dict(p.header(initial,end,state,basis,cart,no+nv,no,curvature),ground=ground)

