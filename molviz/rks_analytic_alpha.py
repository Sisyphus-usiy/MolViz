"""Experimental fixed-grid conventional B3LYP alpha via dense analytic CPKS."""
import math
if __package__:
    from . import analytic_alpha,static_alpha,rks_static_alpha
    from .pyscf_source_id import source_sha256
else:
    import analytic_alpha
    import static_alpha
    import rks_static_alpha
    from pyscf_source_id import source_sha256

OPTION="polarizability_solver"
SOLVER="analytic-cpks-b3lyp-v1"
SCHEMA="molviz.static-dipole-polarizability-cpks-b3lyp/1"
METHOD="conventional-B3LYP-RKS-analytic-CPKS"
FIELD_CHECK="not-applicable-analytic-response"
MAX_POINTS=100000

def requested(options,engine,job_type,method):
    if OPTION not in options:
        return None
    if type(options[OPTION]) is not str or options[OPTION]!=SOLVER:
        raise ValueError("options.polarizability_solver must be '"+SOLVER+"' or omitted")
    if (options.get("polarizability") is not True or engine!="pyscf" or job_type!="sp"
            or not rks_static_alpha.applies(method)):
        raise ValueError("CPKS requires polarizability=true, engine=pyscf and B3LYP SP")
    beta=options.get("hyperpolarizability",False)
    if type(beta) is not bool or beta:
        raise ValueError("analytic B3LYP CPKS cannot be combined with finite-field beta")
    return SOLVER

def request_settings(raw):
    return rks_static_alpha.request_settings({k:v for k,v in raw.items()
                                              if k not in (OPTION,"hyperpolarizability")})

def scope(version,nao,nelec):
    if (version!=analytic_alpha.PIN or type(nao) is not int or not 2<=nao<=analytic_alpha.MAX_AO
            or type(nelec) is not int or nelec<=0 or nelec%2):
        raise ValueError("B3LYP analytic CPKS requires pinned PySCF and 2–24 AOs")
    o=nelec//2
    if not 0<o<nao or o*(nao-o)>analytic_alpha.MAX_DIM:
        raise ValueError("unsupported singlet CPKS occupied–virtual space")

def verify(result,energy,*,scf_tol,natoms,nao,nelec,level,origin):
    scope(analytic_alpha.PIN,nao,nelec)
    if not (isinstance(result,dict) and result.get("schema")==SCHEMA and result.get("method")==METHOD
            and result.get("solver")==SOLVER and result.get("experimental") is True
            and result.get("backend_version")==analytic_alpha.PIN and result.get("units")=="au"
            and result.get("axis_order")==["x","y","z"]
            and result.get("stock_response_checked") is True
            and result.get("field_slope_check")==FIELD_CHECK
            and type(result.get("displaced_scf_points")) is int and result["displaced_scf_points"]==0
            and not {"field_samples","field_step_au","fine_field_step_au","extrapolation"}.intersection(result)
            and static_alpha._vec3(origin) and static_alpha._vec3(result.get("coordinate_origin_bohr"))
            and static_alpha._number(scf_tol) and 0<scf_tol<=static_alpha.SCF_TOL
            and result.get("scf_conv_tol_hartree")==scf_tol
            and static_alpha._number(energy)
            and result.get("ao_eri_source") in ("same-scf-packed","fresh-conventional-packed")
            and type(natoms) is int and 1<=natoms<=rks_static_alpha.MAX_ATOMS):
        raise ValueError("inconsistent analytic B3LYP CPKS provenance")
    base=result.get("zero_field")
    _mu,e=static_alpha._point(base)
    if e!=energy or "field_au" in base:
        raise ValueError("invalid zero-field CPKS reference")
    proof=result.get("quadrature")
    digest=rks_static_alpha.verify_grid(proof,level)
    if (proof["point_count"]>MAX_POINTS or result.get("response_quadrature_sha256")!=digest
            or base.get("quadrature_sha256")!=digest or result.get("grid_points_consumed")!=proof["point_count"]
            or not all(math.isclose(a,b,rel_tol=0,abs_tol=2e-8)
                       for a,b in zip(result["coordinate_origin_bohr"],origin))):
        raise ValueError("CPKS operator did not share the prepared frozen reference quadrature")
    d=analytic_alpha._derived(result,natoms,nao,nelec)
    if any(result.get(k)!=v for k,v in d.items()):
        raise ValueError("CPKS tensor or equation residual differs from native evidence")
    keys=("schema","method","solver","experimental","backend_version","units","axis_order",
          "stock_response_checked","displaced_scf_points","field_slope_check","coordinate_origin_bohr",
          "scf_conv_tol_hartree","ao_eri_source","zero_field","natoms","nao","dimension",
          "n_occupied","n_virtual","canonical_gap_hartree","operator_raw_reciprocity_hartree",
          "curvature_spectrum_hartree","dipole_rhs_vo","orbital_derivative_vo",
          "assembled_operator_action_vo","stock_operator_action_vo","quadrature",
          "response_quadrature_sha256","grid_points_consumed")
    return {**{k:result[k] for k in keys},**d}

def _response_features(a,c_v,c_o):
    """rho and three gradient derivatives of each virtual-occupied product."""
    import numpy as np
    v=a@c_v; o=a@c_o
    t=np.empty((4,a.shape[1],c_v.shape[1]*c_o.shape[1]))
    t[0]=(v[0,:,:,None]*o[0,:,None,:]).reshape(t.shape[1:])
    for j in (1,2,3):
        t[j]=(v[j,:,:,None]*o[0,:,None,:]+v[0,:,:,None]*o[j,:,None,:]).reshape(t.shape[1:])
    return t

def _gga_action(t,grad,vs,frr,frs,fss):
    """Chain rule from (rho,sigma=|grad rho|**2), not stock transform_fxc."""
    import numpy as np
    z=2*np.einsum("ig,igd->gd",grad,t[1:4])
    u=np.empty_like(t)
    u[0]=frr[:,None]*t[0]+frs[:,None]*z
    induced_sigma=frs[:,None]*t[0]+fss[:,None]*z
    for j in range(3):
        u[j+1]=2*(grad[j,:,None]*induced_sigma+vs[:,None]*t[j+1])
    return u

def _hybrid_integrals(vo,exchange,gap,hyb):
    import numpy as np
    v,o=gap.shape;oi=analytic_alpha._pair_table(o);vi=analytic_alpha._pair_table(v)
    if vo.shape!=(v,o,v,o) or exchange.shape!=(o*(o+1)//2,v*(v+1)//2):
        raise ValueError("invalid CPKS transformed ERI shape")
    a=4*vo
    for k in range(v):
        a[k]-=hyb*exchange[oi[:,None,:],vi[k,None,:,None]]
        a[k]-=hyb*vo.transpose(0,3,2,1)[k]
    a=a.reshape(gap.size,gap.size)
    a[np.diag_indices(gap.size)]+=gap.ravel()
    return a

def _project_xc(mf,mol,grid,c,occ,cv,co,libxc):
    import numpy as np
    from pyscf.dft import numint
    npt=len(grid.coords); d=co.shape[1]*cv.shape[1]; k=np.zeros((d,d))
    off=0
    ni=mf._numint
    if ni._xc_type("b3lyp")!="GGA":
        raise ValueError("B3LYP CPKS XC type mismatch")
    for ao,mask,w,xyz in ni.block_loop(mol,grid,c.shape[0],1,blksize=18*numint.BLKSIZE):
        end=off+len(w)
        q=slice(off,end)
        if not np.array_equal(w,grid.weights[q]) or not np.array_equal(xyz,grid.coords[q]):
            raise ValueError("B3LYP CPKS integration block changed quadrature")
        rho=ni.eval_rho2(mol,ao,c,occ,mask,"GGA")
        _e,v,f,_k=libxc.eval_xc("b3lyp",rho,spin=0,deriv=2)
        if (rho.shape!=(4,len(w)) or len(v)!=2 or len(f)!=3
                or any(x.shape!=(len(w),) or not np.isfinite(x).all() for x in (*v,*f))):
            raise ValueError("invalid raw LibXC singlet derivatives")
        t=_response_features(ao,cv,co)
        u=_gga_action(t,rho[1:4],v[1],f[0],f[1],f[2])
        u*=w[None,:,None]
        k+=t.reshape(-1,d).T@u.reshape(-1,d)
        off=end
        del t,u,rho,v,f
    if off!=npt or not np.isfinite(k).all(): raise ValueError("incomplete/nonfinite projected XC response")
    return 4*k,off

def compute(mf,mol,frozen,grid):
    from pathlib import Path
    import numpy as np
    import pyscf
    from pyscf import ao2mo,gto
    from pyscf.ao2mo import _ao2mo
    from pyscf.dft import libxc,numint,rks,xc_deriv
    from pyscf.scf import hf,_response_functions
    n=int(mol.natm);p=int(mol.nao_nr());ne=int(mol.nelectron)
    scope(pyscf.__version__,p,ne)
    pins=(
        (numint.__file__,"495e90f0b88260bac1c2bd47601edd06d83fe3d1afb9d077488ce048839beb29"),
        (rks.__file__,"879e9737126afd1b322b5b681e210431a54b2b4a3efe473c5e4dc0addd74dde3"),
        (libxc.__file__,"2433cad151b6f10f0682a22c34476b9cb3a7e3747724b4f00cf647a9305629b1"),
        (libxc._itrf._name,"cd0689eaf1599001c92274da19c972c31cd35c95c72737e8a60d4b8a3b29bfd1"),
        (xc_deriv.__file__,"260a15764987548c07e5d2fe7933cc5eb949092f8bf7dd808162ba41dbde9da3"),
        (hf.__file__,"2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738"),
        (_response_functions.__file__,"e107dd58965fd1d182414339c95cd33f0e2d4e23d6e8e63aa08b0c301f395edb"),
        (ao2mo.incore.__file__,"8cf747e10cfb7a7469451f37af6ce40f60408040af86782d5dfdfc1da4671e77"),
        (_ao2mo.__file__,"cda6e37491a1b400e5e0754b752d51b3cf345edd16aba64c6bb711f0137f59f9"),
        (_ao2mo.libao2mo._name,"db9c39a886621416b69e698e6e8c521356428b4a40ac37143ad014160574f36b"))
    native_hashes={
        "db9c39a886621416b69e698e6e8c521356428b4a40ac37143ad014160574f36b":
            "3a60021c4daf04a45caba097883ae7d713f681cf6391ca7027756beae232ebb5",
        "cd0689eaf1599001c92274da19c972c31cd35c95c72737e8a60d4b8a3b29bfd1":
            "f38a62d991fbc8504fde6f7c57eb11032418ab8f21a7f0f64c23c32197d23515",
    }
    if any(source_sha256(path)!=(native_hashes.get(digest,digest)
                              if Path(path).suffix.lower()==".dll" else digest)
           for path,digest in pins):
        raise ValueError("B3LYP CPKS requires verified native XC/AO2MO libraries")
    if not (type(mol) is gto.Mole and type(mf) is rks.RKS and mf.mol is mol and mf.converged is True
            and not mol.charge and not mol.spin and not mol.has_ecp() and not mol.symmetry and mol.omega==0
            and getattr(mf,"with_x2c",None) is None and not mf.do_nlc() and 1<=n<=rks_static_alpha.MAX_ATOMS
            and 0<len(grid.coords)<=MAX_POINTS
            and not any(k in vars(mf) for k in ("get_hcore","get_ovlp","get_jk","get_veff","gen_response"))
            and not any(k in vars(mf._numint) for k in ("block_loop","eval_ao","eval_rho2","eval_xc_eff","eval_xc1","nr_rks_fxc","libxc"))):
        raise ValueError("actual reference is outside the frozen conventional B3LYP CPKS scope")
    dig=frozen.check(mf,grid)
    c=np.asarray(mf.mo_coeff);occ=np.asarray(mf.mo_occ);eps=np.asarray(mf.mo_energy)
    if not (c.shape==(p,p) and c.dtype==np.float64 and np.isfinite(c).all()
            and occ.shape==(p,) and np.isin(occ,[0,2]).all()
            and eps.shape==(p,) and np.isrealobj(eps) and np.isfinite(eps).all()):
        raise ValueError("B3LYP CPKS requires real integer-occupied orbitals")
    co=c[:,occ==2];cv=c[:,occ==0];o=co.shape[1];v=cv.shape[1];d=o*v
    if o!=ne//2 or not 0<d<=analytic_alpha.MAX_DIM:
        raise ValueError("invalid actual occupied–virtual dimension")
    s=np.asarray(mf.get_ovlp())
    if not np.isfinite(s).all() or np.max(abs(c.T@s@c-np.eye(p)))>1e-8:
        raise ValueError("invalid zero-field RKS orthonormality")
    dm=np.asarray(mf.make_rdm1())
    fock=np.asarray(mf.get_hcore())+np.asarray(mf.get_veff(mol,dm,hermi=1))
    if not np.isfinite(fock).all() or np.max(abs(fock-fock.T))>1e-9:
        raise ValueError("zero-field RKS Fock is nonfinite or asymmetric")
    foo=co.T@fock@co; fvv=cv.T@fock@cv
    eo,uo=np.linalg.eigh((foo+foo.T)*.5); ev,uv=np.linalg.eigh((fvv+fvv.T)*.5)
    co=co@uo;cv=cv@uv
    gap=ev[:,None]-eo[None,:]
    if np.min(gap)<static_alpha.GAP_MIN: raise ValueError("B3LYP CPKS gap below reference floor")
    xyz=mol.atom_coords(); origin=xyz.mean(axis=0)
    with mol.with_common_orig(origin):
        pos=np.asarray(mol.intor_symmetric("int1e_r",comp=3))
    nuc=mol.atom_charges()@(xyz-origin)
    mu=nuc-np.einsum("xij,ji->x",pos,dm)
    base=dict(scf_converged=True,orbital_grad_norm=float(np.linalg.norm(mf.get_grad(c,occ,fock))),
             homo_lumo_gap_hartree=float(np.min(eps[occ==0])-np.max(eps[occ==2])),
             occupied_overlap_min=float(np.min(np.linalg.svd(co.T@s@co,compute_uv=False))),
             energy_hartree=float(mf.e_tot),dipole_e_bohr=mu.tolist(),quadrature_sha256=dig)
    static_alpha._point(base)
    pp=p*(p+1)//2; size=pp*(pp+1)//2
    eri=getattr(mf,"_eri",None);source="same-scf-packed"
    if not (isinstance(eri,np.ndarray) and eri.size==size and eri.dtype==np.float64):
        eri=mol.intor("int2e",aosym="s8");source="fresh-conventional-packed"
    if eri.size!=size or not np.isfinite(eri).all(): raise ValueError("invalid packed RKS AO ERIs")
    hyb=float(mf._numint.rsh_and_hybrid_coeff("b3lyp",0)[2])
    vo=ao2mo.incore.general(eri,(cv,co,cv,co),compact=False).reshape(v,o,v,o)
    if o<=v:
        ex=ao2mo.incore.general(eri,(co,co,cv,cv),compact=True)
    else:
        ex=ao2mo.incore.general(eri,(cv,cv,co,co),compact=True).T
    a=_hybrid_integrals(vo,ex,gap,hyb)
    del vo,ex,eri
    xc,used=_project_xc(mf,mol,grid,c,occ,cv,co,libxc)
    a+=xc
    del xc
    frozen.check(mf,grid)
    if not np.isfinite(a).all(): raise ValueError("nonfinite B3LYP CPKS operator")
    skew=float(np.max(abs(a-a.T)))
    if skew>analytic_alpha.OP_SKEW_LIMIT: raise ValueError("asymmetric raw B3LYP CPKS operator")
    symmetric=(a+a.T)*.5
    eig=np.linalg.eigvalsh(symmetric)
    if not np.isfinite(eig).all() or eig[0]<analytic_alpha.CURV_MIN or eig[-1]/eig[0]>analytic_alpha.COND_MAX:
        raise ValueError("noncoercive or ill-conditioned B3LYP singlet response")
    b=cv.T@pos@co
    x=np.linalg.solve(symmetric,-b.reshape(3,d).T).T
    x3=x.reshape(3,v,o)
    d1=2*(cv@x3@co.T)
    d1+=d1.transpose(0,2,1).copy()
    # The pinned stock NumInt cache independently builds its own full fxc
    # and applies it in AO space; it receives none of our packed projections.
    vind=_response_functions._gen_rhf_response(mf,mo_coeff=c,mo_occ=occ,hermi=1,grids=grid)
    stock=(gap*x3+cv.T@vind(d1)@co).reshape(3,d)
    if frozen.check(mf,grid)!=dig: raise ValueError("CPKS grid changed")
    result=dict(schema=SCHEMA,method=METHOD,solver=SOLVER,experimental=True,
        backend_version=analytic_alpha.PIN,units="au",axis_order=["x","y","z"],
        stock_response_checked=True,displaced_scf_points=0,field_slope_check=FIELD_CHECK,
        coordinate_origin_bohr=origin.tolist(),scf_conv_tol_hartree=float(mf.conv_tol),
        ao_eri_source=source,zero_field=base,natoms=n,nao=p,n_occupied=o,n_virtual=v,dimension=d,
        canonical_gap_hartree=float(np.min(gap)),operator_raw_reciprocity_hartree=skew,
        curvature_spectrum_hartree=eig.tolist(),dipole_rhs_vo=b.reshape(3,d).tolist(),
        orbital_derivative_vo=x.tolist(),assembled_operator_action_vo=(x@a.T).tolist(),
        stock_operator_action_vo=stock.tolist(),quadrature=frozen.receipt,
        response_quadrature_sha256=dig,grid_points_consumed=used)
    result.update(analytic_alpha._derived(result,n,p,ne))
    return verify(result,float(mf.e_tot),scf_tol=float(mf.conv_tol),natoms=n,nao=p,nelec=ne,
                  level=frozen.level,origin=origin.tolist())
