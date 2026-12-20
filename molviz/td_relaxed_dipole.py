"""Analytic first singlet RHF–TDA dipole from a pinned native Z-vector."""
from __future__ import annotations
import math

if __package__:
    from . import td_analytic_gradient as gradient
else:
    import td_analytic_gradient as gradient

OPTION=FIELD="td_relaxed_permanent_dipole"
SCHEMA="molviz.rhf-tda-relaxed-permanent-dipole/1"
PYSCF="2.15.1"
STATE_SELECTION="dense first-two isolated seeds checked by native action; native TDA root solve"
MODEL="first isolated singlet RHF-TDA relaxed fixed-nuclei energy derivative"
BOHR_ANGSTROM=.52917721092
AU_DEBYE=2.541746473
HARTREE_EV=27.211386245988
Z={"H":1,"He":2,"Li":3,"C":6,"N":7,"O":8,"F":9}
PUBLIC={OPTION,gradient.OPTION,"tda","nstates","device","df","allow_cpu_fallback","td_singlet"}
SCF_TOL=1e-13
SCF_GRAD=1e-9
TDA_TOL=1e-10
CPHF_TOL=1e-12
CHECK_TOL=3e-8
ISOLATION_HA=.003
MAX_AO=20
MAX_OV=80


def _number(v):
    return type(v) in (int,float) and math.isfinite(v)


def verify_published_roots(value, data):
    """Tie both internal isolation roots to the public ordered TD spectrum."""
    rows=data.get("excitations")
    flags=data.get("td_root_converged")
    roots=value.get("excitation_roots_hartree")
    if (not isinstance(rows,list) or len(rows)!=2
            or not isinstance(flags,list) or len(flags)!=2
            or any(flag is not True for flag in flags)
            or not isinstance(roots,list) or len(roots)!=2
            or not all(_number(r) for r in roots)):
        raise ValueError("missing two converged published TDA roots")
    ev=[]
    for rank,(row,root) in enumerate(zip(rows,roots),1):
        if (not isinstance(row,dict) or type(row.get("index")) is not int
                or row["index"]!=rank or not _number(row.get("ev"))
                or row["ev"]<=0 or abs(row["ev"]-root*HARTREE_EV)>.00051):
            raise ValueError("audited TDA root does not match ordered published spectrum")
        ev.append(row["ev"])
    if not ev[0]<ev[1]:
        raise ValueError("published TDA root energies are not strictly ordered")



def requested(options,engine,job,method):
    v=options.get(OPTION,False)
    if type(v) is not bool:
        raise ValueError("td_relaxed_permanent_dipole must be a boolean")
    if v and (engine!="pyscf" or job!="td" or str(method).strip().upper() not in ("HF","RHF")):
        raise ValueError("td_relaxed_permanent_dipole requires a native PySCF HF TD job")
    return v


def native(*,dipole=True,full_gradient=False):
    opts={"tda":True,"nstates":2,"df":False,"conv_tol":SCF_TOL,"max_cycle":150}
    if dipole:opts[OPTION]=True
    if full_gradient:opts[gradient.OPTION]=True
    return opts


def scope(options,platform,device,solvent,basis,charge,mult,atoms,*,raw=True):
    if (not platform.startswith(("linux", "win")) or device!="cpu" or solvent
            or type(charge) is not int or charge!=0 or type(mult) is not int or mult!=1):
        raise ValueError("relaxed TDA dipole requires gas phase CPU neutral singlet")
    allowed=PUBLIC if raw else (PUBLIC|{"conv_tol","max_cycle"})
    if set(options)-allowed:
        raise ValueError("unsupported relaxed TDA dipole options: "+", ".join(sorted(set(options)-allowed)))
    if not raw and any(options.get(k,v)!=v or type(options.get(k,v)) is not type(v)
                       for k,v in native(dipole=options.get(OPTION,False) is True,
                                         full_gradient=options.get(gradient.OPTION,False) is True).items()):
        raise ValueError("invalid native relaxed TDA dipole controls")
    if (options.get("tda") is not True or type(options.get("nstates",2)) is not int
            or options.get("nstates",2)!=2 or options.get("td_singlet",True) is not True
            or options.get("df",False) is not False or options.get("allow_cpu_fallback",False) is not False
            or str(options.get("device","cpu")).strip().lower()!="cpu"):
        raise ValueError("relaxed TDA dipole requires tda=true, 2 singlet roots, exact integrals and no fallback")
    basis=str(basis).strip().upper()
    if basis not in ("STO-3G","6-31G"):
        raise ValueError("relaxed TDA dipole supports built-in STO-3G or 6-31G")
    if (not isinstance(atoms,(tuple,list)) or not 2<=len(atoms)<=3
            or any(not isinstance(a,(tuple,list)) or len(a)!=4 or not isinstance(a[0],str) or a[0] not in Z
                   or not all(_number(x) and abs(x)<=100 for x in a[1:]) for a in atoms)):
        raise ValueError("relaxed TDA dipole requires 2–3 H/He/Li/C/N/O/F atoms")
    if any(math.dist(a[1:],b[1:])<.5 for i,a in enumerate(atoms) for b in atoms[:i]):
        raise ValueError("relaxed TDA dipole requires centers at least 0.5 Å apart")
    symbols=[a[0] for a in atoms]
    ne=sum(Z[s] for s in symbols)
    if ne%2:
        raise ValueError("relaxed TDA dipole requires an even all-electron model")
    return dict(basis=basis,angular_representation="spherical" if basis=="STO-3G" else "cartesian",
                atom_symbols=symbols,geometry_angstrom=[list(map(float,a[1:])) for a in atoms],electrons=ne)


def _finite(*matrices):
    import numpy as np
    return all(not np.iscomplexobj(x) and np.isfinite(x).all() for x in matrices)


def _dense(solver,nocc,nvir):
    import numpy as np
    a,bb=map(np.asarray,solver.get_ab())
    shape=(nocc,nvir,nocc,nvir)
    if a.shape!=shape or bb.shape!=shape or not _finite(a,bb):
        raise ValueError("native TDA response kernels are malformed")
    a=a.reshape(nocc*nvir,-1); bb=bb.reshape(nocc*nvir,-1)
    if max(float(np.max(abs(m-m.T))) for m in (a,bb))>1e-9:
        raise ValueError("native TDA and singlet response matrices are not symmetric")
    eps,modes=np.linalg.eigh(a)
    singular_min=float(np.linalg.eigvalsh(a+bb)[0])
    if eps[0]<1e-4 or eps[1]-eps[0]<ISOLATION_HA or singular_min<1e-5:
        raise ArithmeticError("first TDA root or native singlet CPHF branch is not isolated/stable")
    return a,a+bb,eps,singular_min,modes


def seed(mf,solver,mol):
    """Seed true isolated eigenvectors into the still-audited native TDA solve."""
    import numpy as np
    n=mol.nao_nr(); no=mol.nelectron//2; nv=n-no
    if not 1<n<=MAX_AO or not 2<=no*nv<=MAX_OV:
        raise ValueError("bounded TDA seed requires a complete small occupied-virtual space")
    A,L,eps,lmin,modes=_dense(solver,no,nv)
    if eps[0]<=float(solver.positive_eig_threshold)+1e-6:
        raise ArithmeticError("lowest dense TDA state lies inside native positive-root cutoff")
    seeds=np.array(modes[:,:2].T,order="C")
    vind,_=solver.gen_vind(mf)
    applied=np.asarray(vind(seeds.copy()))
    if applied.shape!=seeds.shape or not _finite(applied):
        raise ValueError("native TDA seed action has invalid dimensions")
    gap=float(np.max(abs(applied-seeds*eps[:2,None])))
    if gap>CHECK_TOL:
        raise ArithmeticError("dense lowest TDA seeds disagree with native matrix-free action: %.4g Ha"%gap)
    return seeds,(A,L,eps,lmin,gap)


def calculate(mf,solver,mol,expected,seed_audit,*,full_gradient=False):
    import numpy as np
    import pyscf
    from pyscf.scf.hf import RHF
    from pyscf.tdscf.rhf import TDA
    from pyscf.grad.tdrhf import Gradients
    if pyscf.__version__!=PYSCF:
        raise ValueError("native relaxed TDA dipole requires PySCF "+PYSCF)
    if (type(mf) is not RHF or type(solver) is not TDA or solver._scf is not mf
            or not mf.converged or solver.singlet is not True or solver.frozen is not None
            or getattr(mf,"with_df",None) is not None or getattr(mf,"with_solvent",None) is not None
            or mol.charge!=0 or mol.spin!=0 or mol.has_ecp() or mol.nelectron!=expected["electrons"]
            or mol.symmetry is not False or mol.cart is not (expected["angular_representation"]=="cartesian")):
        raise ValueError("native relaxed dipole requires the requested stock unscreened RHF/TDA model")
    n=mol.nao_nr()
    no=mol.nelectron//2
    nv=n-no
    occ=np.asarray(mf.mo_occ); C=np.asarray(mf.mo_coeff); m_eps=np.asarray(mf.mo_energy)
    if (not 1<n<=MAX_AO or not 2<=no*nv<=MAX_OV or occ.tolist()!=[2.]*no+[0.]*nv
            or C.shape!=(n,n) or m_eps.shape!=(n,) or not _finite(C,m_eps)
            or m_eps[no:].min()-m_eps[:no].max()<1e-5):
        raise ValueError("native TDA dipole orbital dimensions, gap or occupation rejected")
    A,L,dense_e,lmin,seed_gap=seed_audit
    e=np.asarray(solver.e)
    cv=np.asarray(solver.converged)
    if (e.shape!=(2,) or not _finite(e) or cv.shape!=(2,) or cv.dtype.kind!="b" or not cv.all()
            or max(abs(e-dense_e[:2]))>CHECK_TOL):
        raise ArithmeticError("native TDA spectrum is inconsistent with dense first-root audit: native=%s dense=%s"
                              %(e.tolist(),dense_e[:2].tolist()))
    X,Y=solver.xy[0]
    X=np.asarray(X); Y=np.asarray(Y)
    if (X.shape!=(no,nv) or (Y.shape not in ((),X.shape)) or not _finite(X,Y) or np.any(Y!=0)
            or abs(float(np.linalg.norm(X)**2)-.5)>CHECK_TOL):
        raise ValueError("native TDA eigenvector has wrong closed-shell or Y normalization")
    a_res=float(np.max(abs((A@X.ravel()-e[0]*X.ravel()))))
    if a_res>CHECK_TOL:
        raise ArithmeticError("native first TDA root residual too large")
    g=solver.nuc_grad_method()
    if type(g) is not Gradients or g.base is not solver:
        raise ValueError("native pinned TD gradient Z-vector hook unavailable")
    snapshots=[]; seen=[]
    at=list(range(mol.natm)) if full_gradient else [0]
    original=g.extra_force
    def capture(ia,frame):
        if len(seen)>=len(at) or ia!=at[len(seen)]:
            raise ValueError("unexpected native TD gradient atom identity or order")
        seen.append(ia)
        if ia==0:
            rows={}
            for key in ("z1","z1ao","dmzoo","oo0","wvo"):
                rows[key]=np.asarray(frame[key]).copy()
            rows["vind"]=np.asarray(frame["fvind"](rows["z1"])).reshape(nv,no).copy()
            snapshots.append(rows)
        return original(ia,frame)
    g.extra_force=capture
    g.cphf_conv_tol=CPHF_TOL
    g.cphf_max_cycle=150
    excited_grad=np.asarray(g.kernel(state=1,singlet=True,atmlst=at))
    if excited_grad.shape!=(len(at),3) or not _finite(excited_grad) or len(snapshots)!=1 or seen!=at:
        raise ArithmeticError("native relaxed TDA response/gradient hook failed")
    snap=snapshots[0]
    z=snap["z1"]; w=snap["wvo"]; Kz=snap["vind"]
    if (any(v.shape!=(nv,no) for v in (z,w,Kz))
            or any(snap[k].shape!=(n,n) for k in ("z1ao","dmzoo","oo0"))
            or not _finite(*snap.values())):
        raise ValueError("native relaxed TDA response intermediates malformed")
    gap=m_eps[no:,None]-m_eps[:no]
    res=float(np.max(abs(gap*z+Kz+w)))
    dense_res=float(np.max(abs(L@z.T.ravel()+w.T.ravel())))
    if max(res,dense_res)>CHECK_TOL:
        raise ArithmeticError("native TDA relaxation failed both CPHF equation checks")
    Co,Cv=C[:,:no],C[:,no:]
    # PySCF spin-adapted X has norm squared 1/2.
    unrel_delta=Cv@(2*X.T@X)@Cv.T-Co@(2*X@X.T)@Co.T
    z_ao=Cv@z@Co.T
    ground=np.asarray(mf.make_rdm1())
    if max(float(np.max(abs(a-b))) for a,b in ((unrel_delta,snap["dmzoo"]),(z_ao,snap["z1ao"]),
                                               (ground,2*snap["oo0"])))>1e-9:
        raise ValueError("independent closed-shell density construction disagrees with native response")
    unrel=ground+unrel_delta
    delta=.5*(z_ao+z_ao.T)
    relaxed=unrel+delta
    ov=np.asarray(mf.get_ovlp())
    xyz=np.asarray(mol.atom_coords())
    exp_xyz=np.asarray(expected["geometry_angstrom"])/BOHR_ANGSTROM
    if ([mol.atom_pure_symbol(i) for i in range(mol.natm)]!=expected["atom_symbols"]
            or not np.allclose(xyz,exp_xyz,atol=1e-10,rtol=0)):
        raise ValueError("relaxed TDA requires the exact prepared fixed geometry")
    origin=xyz.mean(axis=0)
    with mol.with_common_orig(origin):
        pos=np.asarray(mol.intor_symmetric("int1e_r",comp=3))
    nuc=np.asarray(mol.atom_charges())@(xyz-origin)
    if ov.shape!=(n,n) or pos.shape!=(3,n,n) or not _finite(ov,pos,nuc,ground,unrel,relaxed):
        raise ValueError("invalid AO position/overlap moment evidence")
    def moment(D):
        elec=-np.einsum("xij,ji->x",pos,D)
        return dict(density_ao=D.tolist(),electron_trace=float(np.einsum("ij,ji->",D,ov)),
                    electronic_au=elec.tolist(),total_au=(elec+nuc).tolist(),
                    total_debye=(AU_DEBYE*(elec+nuc)).tolist())
    out=dict(schema=SCHEMA,model=MODEL,pyscf_version=PYSCF,state=1,**expected,nao=n,nocc=no,
             fixed_nuclei=True,transition_dipole=False,
             state_selection=STATE_SELECTION,
             native_seed_action_residual_max_hartree=seed_gap,origin_bohr=origin.tolist(),
             nuclear_dipole_au=nuc.tolist(),overlap_ao=ov.tolist(),position_ao_bohr=pos.tolist(),
             ground_energy_hartree=float(mf.e_tot),excitation_roots_hartree=e.tolist(),
             excited_total_energy_hartree=float(mf.e_tot+e[0]),
             isolated_root_gap_hartree=float(e[1]-e[0]),tda_eigen_residual_max_hartree=a_res,
             cphf_residual_max_hartree=res,cphf_dense_residual_max_hartree=dense_res,
             cphf_singlet_min_eigenvalue_hartree=lmin,
             ground=moment(ground),unrelaxed_tda=moment(unrel),relaxed_tda=moment(relaxed),
             orbital_response_density_ao=delta.tolist())
    verify(out,expected,float(mf.e_tot))
    if full_gradient:
        native_ground=mf.nuc_grad_method()
        ground_grad=np.asarray(native_ground.kernel(atmlst=at))
        out[gradient.FIELD]=gradient.build(expected,out,excited_grad,ground_grad,xyz)
    return out


def verify(value,expected,energy,rounded_excitation_ev=None):
    import numpy as np
    def req(test,why):
        if not test:
            raise ValueError("relaxed TDA dipole "+why)
    def vec(v,n):
        return isinstance(v,list) and len(v)==n and all(_number(x) for x in v)
    def matrix(a,n):
        return isinstance(a,list) and len(a)==n and all(vec(row,n) for row in a)
    def close(x,y,tol=CHECK_TOL):
        return _number(x) and _number(y) and abs(x-y)<=tol
    tags=dict(schema=SCHEMA,model=MODEL,pyscf_version=PYSCF,state=1,fixed_nuclei=True,transition_dipole=False,
              state_selection=STATE_SELECTION)
    req(isinstance(value,dict) and all(type(value.get(k)) is type(v) and value[k]==v
                   for k,v in {**expected,**tags}.items()),"model/geometry receipt mismatch")
    n=value.get("nao"); no=value.get("nocc")
    ne=expected["electrons"]
    req(type(n) is int and type(no) is int and no==ne//2 and 1<n<=MAX_AO and 2<=no*(n-no)<=MAX_OV,
        "AO or active spin dimensions invalid")
    roots=value.get("excitation_roots_hartree")
    req(vec(roots,2) and roots[0]>=1e-4 and roots[1]-roots[0]>=ISOLATION_HA
        and close(value.get("isolated_root_gap_hartree"),roots[1]-roots[0])
        and close(value.get("ground_energy_hartree"),energy)
        and close(value.get("excited_total_energy_hartree"),energy+roots[0]),
        "energy branch mismatch")
    if rounded_excitation_ev is not None:
        req(close(rounded_excitation_ev,roots[0]*HARTREE_EV,.00051),"root mismatches TD excitation list")
    for k in ("tda_eigen_residual_max_hartree","native_seed_action_residual_max_hartree",
              "cphf_residual_max_hartree","cphf_dense_residual_max_hartree"):
        req(_number(value.get(k)) and 0<=value[k]<=CHECK_TOL,"unverified response residual")
    req(_number(value.get("cphf_singlet_min_eigenvalue_hartree"))
        and value["cphf_singlet_min_eigenvalue_hartree"]>=1e-5,"nonpositive singlet response model")
    geom=np.asarray(expected["geometry_angstrom"])/BOHR_ANGSTROM
    origin=geom.mean(axis=0)
    nuc=np.asarray([Z[s] for s in expected["atom_symbols"]])@(geom-origin)
    req(vec(value.get("origin_bohr"),3) and vec(value.get("nuclear_dipole_au"),3)
        and np.allclose(origin,value["origin_bohr"],atol=1e-10,rtol=0)
        and np.allclose(nuc,value["nuclear_dipole_au"],atol=1e-9,rtol=0),"wrong fixed-geometry origin or nuclear term")
    ov=value.get("overlap_ao"); pos=value.get("position_ao_bohr")
    req(matrix(ov,n) and isinstance(pos,list) and len(pos)==3 and all(matrix(m,n) for m in pos),
        "missing AO overlap/position evidence")
    ov=np.asarray(ov); pos=np.asarray(pos)
    req(np.max(abs(ov-ov.T))<1e-9 and float(np.linalg.eigvalsh(ov).min())>1e-7
        and float(np.max(abs(pos-pos.swapaxes(-1,-2))))<1e-9,"AO moment metric invalid")
    Ds=[]
    for key in ("ground","unrelaxed_tda","relaxed_tda"):
        m=value.get(key)
        req(isinstance(m,dict) and matrix(m.get("density_ao"),n)
            and vec(m.get("total_au"),3) and vec(m.get("electronic_au"),3)
            and vec(m.get("total_debye"),3),"missing analytic dipole components")
        D=np.asarray(m["density_ao"]); trace=float(np.einsum("ij,ji->",D,ov))
        e=-np.einsum("xij,ji->x",pos,D)
        req(np.max(abs(D-D.T))<1e-9 and close(trace,ne) and close(m.get("electron_trace"),trace)
            and np.allclose(e,m["electronic_au"],rtol=0,atol=CHECK_TOL)
            and np.allclose(e+nuc,m["total_au"],rtol=0,atol=CHECK_TOL)
            and np.allclose((e+nuc)*AU_DEBYE,m["total_debye"],rtol=0,atol=CHECK_TOL),
            "trace, energy-derivative dipole or conversion inconsistent")
        Ds.append(D)
    delta=value.get("orbital_response_density_ao")
    req(matrix(delta,n) and np.max(abs(Ds[2]-Ds[1]-np.asarray(delta)))<1e-9
        and float(np.max(abs(Ds[0]@ov@Ds[0]-2*Ds[0])))<CHECK_TOL,
        "orbital relaxation or restricted ground density mismatch")
    return value
