"""Strict, bounded, opt-in static RHF polarizability from dense analytic CPHF."""
from __future__ import annotations

import math
if __package__:
    from . import static_alpha
    from .pyscf_source_id import module_sha256, source_sha256
else:
    import static_alpha
    from pyscf_source_id import module_sha256, source_sha256

OPTION="polarizability_solver"
SOLVER="analytic-cphf-v1"
SCHEMA="molviz.static-dipole-polarizability-cphf/1"
PIN="2.15.1"
MAX_AO=24
MAX_DIM=144
CURV_MIN=1e-4
COND_MAX=1e7
OP_SKEW_LIMIT=1e-8 # Ha in canonical occupied-virtual coordinates
RHS_ABS_LIMIT=1e-9
RHS_REL_LIMIT=1e-10
ALPHA_RECIP_LIMIT=1e-8
ALPHA_REL_LIMIT=1e-10

WIDE_SOLVER="analytic-cphf-packed-wide-v1"
WIDE_SCHEMA="molviz.static-dipole-polarizability-cphf-packed-wide/1"
WIDE_MAX_AO=50
WIDE_MAX_DIM=400
WIDE_COUNTS_CAP_BYTES=32*1024**2
WIDE_NATIVE_RESERVE_MB=64.
WIDE_EXCHANGE_LAYOUT="smaller-triangular-MO-pair-first"

def schema_for(solver):
    if solver==SOLVER: return SCHEMA
    if solver==WIDE_SOLVER: return WIDE_SCHEMA
    raise ValueError("unknown analytic CPHF solver")

def limits(solver):
    if solver==SOLVER: return MAX_AO,MAX_DIM
    if solver==WIDE_SOLVER: return WIDE_MAX_AO,WIDE_MAX_DIM
    raise ValueError("unknown analytic CPHF solver")

def planned_wide_bytes(p,o):
    """Conservative aggregate of known work arrays, not process RSS."""
    if type(p) is not int or type(o) is not int or not 2<=p<=WIDE_MAX_AO or not 0<o<p:
        raise ValueError("packed-wide dimensions outside scope")
    v=p-o;d=o*v
    if d>WIDE_MAX_DIM: raise ValueError("packed-wide tangent outside scope")
    pp=p*(p+1)//2; ao8=pp*(pp+1)//2
    po=o*(o+1)//2; pv=v*(v+1)//2; s=min(po,pv)
    # Includes one defensive copy of AO ERI, both half buffers by sum, 56-row
    # reusable native block staging, two packed MO outputs and raw/sym/factor
    # matrices, one indexed exchange row tile, and small geometry/MO vectors.
    return 8*(2*ao8 + pp*(d+s) + 56*(d+s) + po*pv + 4*d*d
              + o*o*v + 24*p*p + 24*d)

def _wide_memory_check(p,o,memory):
    if not isinstance(memory,dict): raise ValueError("missing packed-wide memory evidence")
    b=planned_wide_bytes(p,o)
    scf_limit=memory.get("configured_memory_mb")
    rss=memory.get("resident_memory_at_check_mb")
    if (type(memory.get("accounted_work_array_bytes")) is not int
            or memory["accounted_work_array_bytes"]!=b or b>WIDE_COUNTS_CAP_BYTES
            or memory.get("native_reserve_mb")!=WIDE_NATIVE_RESERVE_MB
            or not _num(scf_limit) or not _num(rss) or rss<=0
            or scf_limit-rss < b/1e6+WIDE_NATIVE_RESERVE_MB):
        raise ValueError("packed-wide CPHF did not meet memory admission")

def _pair_table(n):
    import numpy as np
    i=np.arange(n)
    a=np.maximum(i[:,None],i[None,:])
    b=np.minimum(i[:,None],i[None,:])
    return a*(a+1)//2+b

def _assemble_packed(vo,exchange,gap):
    """exchange[ij_pair,ab_pair]; raw chemist integrals, no sqrt(2) factors."""
    import numpy as np
    v,o=gap.shape;p=o*(o+1)//2;q=v*(v+1)//2
    if vo.shape!=(v,o,v,o) or exchange.shape!=(p,q):
        raise ValueError("incorrect packed CPHF integral shape")
    ij=_pair_table(o); ab=_pair_table(v)
    a=4*vo
    for k in range(v):
        a[k]-=exchange[ij[:,None,:],ab[k,None,:,None]]
    a-=vo.transpose(0,3,2,1)
    a=a.reshape(o*v,o*v)
    a[np.diag_indices(o*v)]+=gap.ravel()
    return a


def requested(options,engine,job_type):
    if OPTION not in options:
        return None
    if type(options[OPTION]) is not str or options[OPTION]!=SOLVER:
        raise ValueError("options.polarizability_solver must be '"+SOLVER+"' or omitted")
    if options.get("polarizability") is not True or engine!="pyscf" or job_type!="sp":
        raise ValueError("analytic CPHF requires polarizability=true, engine=pyscf and job_type=sp")
    return SOLVER

def request_settings(raw,solver):
    if solver is None:
        static_alpha.request_settings(raw)
    else:
        static_alpha.request_settings({k:v for k,v in raw.items() if k!=OPTION})

def _num(x):
    return type(x) in (int,float) and math.isfinite(x)

def _rows(x,n):
    if not (isinstance(x,list) and len(x)==3 and
            all(isinstance(r,list) and len(r)==n and all(map(_num,r)) for r in x)):
        raise ValueError("malformed CPHF evidence matrix")
    return x

def _tensor(b,x):
    return [[-4*math.fsum(u*v for u,v in zip(b[i],x[j])) for j in range(3)] for i in range(3)]

def _derived(ev,natoms,nao,nelec,solver=SOLVER):
    max_ao,max_dim=limits(solver)
    if not (type(natoms) is int and 1<=natoms<=static_alpha.MAX_ATOMS
            and type(nao) is int and 2<=nao<=max_ao and type(nelec) is int and nelec>0 and nelec%2==0):
        raise ValueError("CPHF dimension evidence outside scope")
    o=nelec//2
    if not 0<o<nao: raise ValueError("missing occupied or virtual sector")
    v=nao-o;d=o*v
    if not (d<=max_dim and ev.get("nao")==nao and ev.get("natoms")==natoms
            and ev.get("n_occupied")==o and ev.get("n_virtual")==v and ev.get("dimension")==d
            and all(type(ev[k]) is int for k in ("nao","natoms","n_occupied","n_virtual","dimension"))):
        raise ValueError("inconsistent canonical tangent dimension")
    g=ev.get("canonical_gap_hartree");ask=ev.get("operator_raw_reciprocity_hartree")
    eig=ev.get("curvature_spectrum_hartree")
    if not (_num(g) and g>=static_alpha.GAP_MIN and _num(ask) and 0<=ask<=OP_SKEW_LIMIT
            and isinstance(eig,list) and len(eig)==d and all(map(_num,eig))
            and eig==sorted(eig) and eig[0]>=CURV_MIN and eig[-1]/eig[0]<=COND_MAX):
        raise ValueError("noncoercive, ill-conditioned or asymmetric singlet response")
    b=_rows(ev.get("dipole_rhs_vo"),d);x=_rows(ev.get("orbital_derivative_vo"),d)
    stock=_rows(ev.get("stock_operator_action_vo"),d)
    dense=_rows(ev.get("assembled_operator_action_vo"),d)
    rhs_max=max(abs(z) for row in b for z in row)
    limit=RHS_ABS_LIMIT+RHS_REL_LIMIT*rhs_max
    norm=lambda y:max(abs(a+c) for c0,a0 in zip(y,b) for c,a in zip(c0,a0))
    rs=norm(stock);ra=norm(dense)
    if not (_num(limit) and _num(rs) and _num(ra) and 0<=rs<=limit and 0<=ra<=limit):
        raise ValueError("original or assembled CPHF equation residual too large")
    raw=_tensor(b,x)
    _rows(raw,3)
    scale=max(abs(y) for row in raw for y in row)
    skew=max(abs(raw[i][j]-raw[j][i]) for i in range(3) for j in range(3))
    if not _num(skew) or skew>ALPHA_RECIP_LIMIT+ALPHA_REL_LIMIT*scale:
        raise ValueError("analytic polarizability violates reciprocity")
    sym=[[raw[i][j]*.5+raw[j][i]*.5 for j in range(3)] for i in range(3)]
    # Check PSD after an absolute+scale tolerance shift. No clamping of eigenvalues.
    pscale=max(1.,scale)
    shift=(1e-10+1e-10*scale)/pscale
    a,b0,c=(sym[i][i]/pscale+shift for i in range(3))
    u,w,z=(sym[i][j]/pscale for i,j in ((0,1),(0,2),(1,2)))
    if min(a,b0,c,a*b0-u*u,a*c-w*w,b0*c-z*z,
           a*b0*c+2*u*w*z-a*z*z-b0*w*w-c*u*u)<0:
        raise ValueError("nonpositive static polarizability")
    return dict(tensor_au=sym,raw_tensor_au=raw,mean_au=math.fsum(sym[i][i]/3 for i in range(3)),
                tensor_reciprocity_max_au=skew,
                stock_response_residual_max_hartree=rs,assembled_response_residual_max_hartree=ra,
                response_residual_limit_hartree=limit,min_curvature_hartree=eig[0],
                max_curvature_hartree=eig[-1],curvature_condition=eig[-1]/eig[0])

def verify(payload,energy,*,scf_tol,natoms,nao,nelec,solver=SOLVER):
    if not (isinstance(payload,dict) and _num(energy) and payload.get("schema")==schema_for(solver)
            and payload.get("method")=="conventional-RHF-analytic-CPHF"
            and payload.get("solver")==solver and payload.get("experimental") is True
            and payload.get("backend_version")==PIN and payload.get("units")=="au"
            and payload.get("axis_order")==["x","y","z"]
            and payload.get("stock_response_checked") is True
            and type(payload.get("displaced_scf_points")) is int and payload.get("displaced_scf_points")==0
            and not {"field_samples","field_step_au","fine_field_step_au","extrapolation"}.intersection(payload)
            and static_alpha._vec3(payload.get("coordinate_origin_bohr"))
            and _num(payload.get("scf_conv_tol_hartree"))
            and 0<payload["scf_conv_tol_hartree"]<=static_alpha.SCF_TOL
            and payload["scf_conv_tol_hartree"]==scf_tol
            and payload.get("ao_eri_source") in ("same-scf-packed","fresh-conventional-packed")):
        raise ValueError("missing or inconsistent analytic CPHF provenance")
    base=payload.get("zero_field")
    _mu,e=static_alpha._point(base)
    if "field_au" in base:
        raise ValueError("analytic zero-field receipt may not contain a field sample")
    if e!=energy:
        raise ValueError("CPHF reference energy differs from native SCF energy")
    derived=_derived(payload,natoms,nao,nelec,solver)
    if solver==WIDE_SOLVER:
        if payload.get("exchange_layout")!=WIDE_EXCHANGE_LAYOUT:
            raise ValueError("missing packed-wide operator representation")
        _wide_memory_check(nao,nelec//2,payload.get("memory_admission"))
    if any(payload.get(k)!=v for k,v in derived.items()):
        raise ValueError("analytic polarizability differs from the native CPHF evidence")
    # Pass only accepted field names, not unexpected incoming JSON.
    keys=("schema","method","solver","experimental","backend_version","units","axis_order",
          "stock_response_checked","displaced_scf_points","coordinate_origin_bohr","scf_conv_tol_hartree",
          "ao_eri_source","zero_field","natoms","nao","dimension","n_occupied","n_virtual",
          "canonical_gap_hartree","operator_raw_reciprocity_hartree","curvature_spectrum_hartree",
          "dipole_rhs_vo","orbital_derivative_vo","assembled_operator_action_vo","stock_operator_action_vo")
    if solver==WIDE_SOLVER:
        keys+=("exchange_layout","memory_admission")
    return {**{k:payload[k] for k in keys},**derived}

def _assemble(vo,exchange,gap):
    """Chemist's (ai|bj) and (ab|ij) blocks; result uses (a,i) flattening."""
    import numpy as np
    a=(4*vo-exchange.transpose(0,2,1,3)-vo.transpose(0,3,2,1)).reshape(gap.size,gap.size)
    a[np.diag_indices(gap.size)]+=gap.ravel()
    return a

def compute(mf,mol,*,solver=SOLVER):
    """Actual once-converged conventional RHF; two incore transforms, no field SCFs."""
    from pathlib import Path
    import numpy as np
    import pyscf
    from pyscf import ao2mo,gto
    max_ao,max_dim=limits(solver)
    wide=solver==WIDE_SOLVER
    from pyscf.scf import hf,_response_functions
    pins=(
        (hf,"2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738"),
        (_response_functions,"e107dd58965fd1d182414339c95cd33f0e2d4e23d6e8e63aa08b0c301f395edb"),
        (ao2mo.incore,"8cf747e10cfb7a7469451f37af6ce40f60408040af86782d5dfdfc1da4671e77"),
    )
    if pyscf.__version__!=PIN or any(source_sha256(m.__file__)!=t for m,t in pins):
        raise ValueError("analytic CPHF requires verified PySCF 2.15.1")
    if wide:
        from pyscf.ao2mo import _ao2mo
        native=Path(_ao2mo.libao2mo._name)
        native_pin=("3a60021c4daf04a45caba097883ae7d713f681cf6391ca7027756beae232ebb5"
                    if native.suffix.lower()==".dll" else
                    "db9c39a886621416b69e698e6e8c521356428b4a40ac37143ad014160574f36b")
        if (source_sha256(_ao2mo.__file__)!=
                "cda6e37491a1b400e5e0754b752d51b3cf345edd16aba64c6bb711f0137f59f9"
                or source_sha256(native)!=native_pin):
            raise ValueError("packed-wide CPHF requires verified native triangular AO2MO backend")
    p=int(mol.nao_nr()); n=int(mol.natm); ne=int(mol.nelectron)
    if not (type(mol) is gto.Mole and type(mf) is hf.RHF and mf.mol is mol and mf.converged is True
            and not mol.spin and not mol.charge and not mol.has_ecp() and not mol.symmetry and mol.omega==0
            and getattr(mf,"with_df",None) is None and getattr(mf,"with_solvent",None) is None
            and not getattr(mf,"with_x2c",None) and getattr(mf,"omega",None) is None
            and not any(k in vars(mf) for k in ("get_hcore","get_ovlp","get_jk","get_veff","gen_response"))
            and 1<=n<=static_alpha.MAX_ATOMS and 2<=p<=max_ao and ne>0 and ne%2==0):
        raise ValueError("actual reference is outside the conventional RHF CPHF scope")
    c=np.asarray(mf.mo_coeff);occ=np.asarray(mf.mo_occ); eps=np.asarray(mf.mo_energy)
    if not (c.shape==(p,p) and c.dtype==np.float64 and np.isfinite(c).all()
            and occ.shape==(p,) and np.isin(occ,[0,2]).all()
            and eps.shape==(p,) and np.isrealobj(eps) and np.isfinite(eps).all()):
        raise ValueError("analytic CPHF requires real canonical integer-occupied orbitals")
    co=c[:,occ==2];cv=c[:,occ==0]; o=co.shape[1];v=cv.shape[1];d=o*v
    if not (o==ne//2 and v>0 and 0<d<=max_dim):
        raise ValueError("canonical occupied-virtual sector too large or empty")
    s=np.asarray(mf.get_ovlp())
    if not np.isfinite(s).all() or np.max(abs(c.T@s@c-np.eye(p)))>1e-8:
        raise ValueError("invalid reference orthonormality")
    dm=np.asarray(mf.make_rdm1())
    fock=np.asarray(mf.get_hcore())+np.asarray(mf.get_veff(mol,dm,hermi=1))
    if not np.isfinite(fock).all() or np.max(abs(fock-fock.T))>1e-9:
        raise ValueError("zero-field Fock matrix is nonfinite or asymmetric")
    foo=co.T@fock@co; fvv=cv.T@fock@cv
    # Recanonicalize occupied and virtual spaces separately using the actual
    # final Fock matrix. The reference density and SCF state are unchanged.
    eo,uo=np.linalg.eigh((foo+foo.T)*.5)
    ev,uv=np.linalg.eigh((fvv+fvv.T)*.5)
    co=co@uo;cv=cv@uv
    gap=ev[:,None]-eo[None,:]
    if np.min(gap)<static_alpha.GAP_MIN:
        raise ValueError("canonical gap below original RHF response floor")
    xyz=mol.atom_coords(); origin=xyz.mean(axis=0)
    with mol.with_common_orig(origin):
        pos=np.asarray(mol.intor_symmetric("int1e_r",comp=3))
    nuc=mol.atom_charges()@(xyz-origin)
    mu=nuc-np.einsum("xij,ji->x",pos,dm)
    base=dict(scf_converged=True,orbital_grad_norm=float(np.linalg.norm(mf.get_grad(c,occ,fock))),
              homo_lumo_gap_hartree=float(np.min(eps[occ==0])-np.max(eps[occ==2])),
              occupied_overlap_min=float(np.min(np.linalg.svd(co.T@s@co,compute_uv=False))),
              energy_hartree=float(mf.e_tot),dipole_e_bohr=mu.tolist())
    static_alpha._point(base)
    if wide:
        memory_plan=dict(accounted_work_array_bytes=planned_wide_bytes(p,o),
                         configured_memory_mb=float(mf.max_memory),
                         resident_memory_at_check_mb=float(pyscf.lib.current_memory()[0]),
                         native_reserve_mb=WIDE_NATIVE_RESERVE_MB)
        _wide_memory_check(p,o,memory_plan)
    pair=p*(p+1)//2; eri_len=pair*(pair+1)//2
    eri=getattr(mf,"_eri",None)
    source="same-scf-packed"
    if not (isinstance(eri,np.ndarray) and eri.size==eri_len and eri.dtype==np.float64):
        eri=mol.intor("int2e",aosym="s8")
        source="fresh-conventional-packed"
    if eri.size!=eri_len or not np.isfinite(eri).all():
        raise ValueError("invalid packed AO ERI")
    vo=ao2mo.incore.general(eri,(cv,co,cv,co),compact=False).reshape(v,o,v,o)
    if wide:
        if o<=v:
            exchange=ao2mo.incore.general(eri,(co,co,cv,cv),compact=True)
        else:
            exchange=ao2mo.incore.general(eri,(cv,cv,co,co),compact=True).T
        a=_assemble_packed(vo,exchange,gap)
    else:
        exchange=ao2mo.incore.general(eri,(cv,cv,co,co),compact=False).reshape(v,v,o,o)
        a=_assemble(vo,exchange,gap)
    del vo,exchange,eri
    if not np.isfinite(a).all(): raise ValueError("non-finite CPHF operator")
    skew=float(np.max(np.abs(a-a.T)))
    if skew>OP_SKEW_LIMIT: raise ValueError("asymmetric raw CPHF operator")
    symmetric=(a+a.T)*.5
    eig=np.linalg.eigvalsh(symmetric)
    if not np.isfinite(eig).all() or eig[0]<CURV_MIN or eig[-1]/eig[0]>COND_MAX:
        raise ValueError("noncoercive or ill-conditioned RHF electric response")
    b=cv.T@pos@co
    x=np.linalg.solve(symmetric,-b.reshape(3,d).T).T
    x3=x.reshape(3,v,o)
    d1=2*(cv@x3@co.T)
    d1+=d1.transpose(0,2,1).copy()
    vind=_response_functions._gen_rhf_response(mf,hermi=1)
    stock=(gap*x3+cv.T@vind(d1)@co).reshape(3,d)
    payload=dict(schema=schema_for(solver),method="conventional-RHF-analytic-CPHF",solver=solver,
        experimental=True,backend_version=PIN,units="au",axis_order=["x","y","z"],
        stock_response_checked=True,displaced_scf_points=0,
        coordinate_origin_bohr=origin.tolist(),scf_conv_tol_hartree=float(mf.conv_tol),
        ao_eri_source=source,zero_field=base,natoms=n,nao=p,n_occupied=o,n_virtual=v,dimension=d,
        canonical_gap_hartree=float(np.min(gap)),operator_raw_reciprocity_hartree=skew,
        curvature_spectrum_hartree=eig.tolist(),dipole_rhs_vo=b.reshape(3,d).tolist(),
        orbital_derivative_vo=x.tolist(),assembled_operator_action_vo=(x@a.T).tolist(),
        stock_operator_action_vo=stock.tolist())
    if wide:
        payload.update(exchange_layout=WIDE_EXCHANGE_LAYOUT,memory_admission=memory_plan)
    return {**payload,**_derived(payload,n,p,ne,solver)}
