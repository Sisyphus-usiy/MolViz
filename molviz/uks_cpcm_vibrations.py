"""Full moving-grid semilocal UKS equilibrium C-PCM nuclear Hessian and internal modes."""
from __future__ import annotations
import hashlib,math,os,sys,subprocess,tempfile
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import (uhf_cpcm_dynamic_alpha as optical, uhf_optical_placzek as cavity,
    uks_cpcm_alpha as eq, uks_static_alpha as ks)
from molviz.dynamic_alpha import _json,_read,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uks-equilibrium-cpcm-vibration-task/1"
OUTPUT="molviz.uks-equilibrium-cpcm-vibration-result/1"
FIELDS=(*optical._FIN,*optical._CAV,"xc","grid")
FREQ=5140.487138493369
MAX_FORCE=2e-6
UHFAlphaError,require=eq.UHFAlphaError,eq.require
B=eq.BOHR_A
def normalize(t):
    require(_keys(t,("schema",*FIELDS,"epsilon_static","masses_amu","cartesian_step_bohr")) and t["schema"]==INPUT,
            "expected neutral static-equilibrium UKS/PCM Hessian task","E_USAGE")
    u=eq.normalize(dict(schema=eq.INPUT,dielectric=t["epsilon_static"],**{k:t[k] for k in FIELDS}))
    n,_,_,a0,b0,_=eq.counts(u);m=t["masses_amu"];h=t["cartesian_step_bohr"]
    require(len(u["atoms"])==3 and u["grid"]=="R35-L110" and 0<b0<a0<n and _vector(m,3) and all(.8<=v<=30 for v in m)
            and _finite(h) and .0008<=h<=.003,"expected open-shell triatomic, supported named grid R35-L110, explicit masses and small Cartesian step","E_USAGE")
    x,y,z=[q["position_angstrom"] for q in u["atoms"]]
    a,b=([v-w for v,w in zip(c,x)] for c in (y,z))
    c=[a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3] for i in range(3)]
    norm=lambda v:math.sqrt(sum(r*r for r in v))
    require(norm(c)>.17*norm(a)*norm(b),"nonlinear triatomic required","E_USAGE")
    return dict(schema=INPUT,**{k:u[k] for k in FIELDS},epsilon_static=u["dielectric"],masses_amu=list(map(float,m)),cartesian_step_bohr=float(h))
def header(t):
    x,kind,_=ks.XCS[t["xc"]]
    return dict(schema=OUTPUT,task_sha256=_digest(t),
         method="true static equilibrium UKS/SWIG C-PCM; signed SCF analytic gradients with full atom-centered XC grid response",
         xc=t["xc"],explicit_libxc_functional=x,xc_family=kind,xc_grid=t["grid"],
         xc_grid_definition="unpruned Treutler-Ahlrichs radial / Lebedev angular / original Becke / Treutler radii adjustment",
         libxc=ks.LIBXC_PIN,full_moving_xc_grid_gradient=True,
         epsilon_static=t["epsilon_static"],masses_amu=t["masses_amu"],hessian_units="Eh/a0^2",frequency_units="cm^-1",
         fixed_lab_grid_requires_rigid_projection=True,projected_internal_dimension=3,
         scope="stationary bent small neutral molecules; harmonic projected internal modes, not optical activity or experimental spectrum")
def aa(v):
    import numpy as np
    return np.asarray(v)
def ma(v):
    import numpy as np
    return float(np.max(abs(v),initial=0))
def space(t):
    import numpy as np
    from scipy import linalg
    R=np.array([a["position_angstrom"] for a in t["atoms"]])/B
    m=aa(t["masses_amu"]);s=np.sqrt(m);r=R-(m@R)/m.sum()
    trans=np.column_stack([(s[:,None]*v).ravel()/np.sqrt(m.sum()) for v in np.eye(3)])
    spin=np.column_stack([(s[:,None]*np.cross(v,r)).ravel() for v in np.eye(3)])
    rot,S,_=linalg.svd(spin,full_matrices=False)
    require(S[-1]>1e-4 and ma(trans.T@rot)<1e-9,"uncertified rigid coordinate projection","E_NOCONV")
    ext=np.c_[trans,rot];I=linalg.null_space(ext.T)
    require(I.shape==(9,3) and ma(I@I.T+ext@ext.T-np.eye(9))<1e-10,"external/internal projector closure failed","E_NOCONV")
    return np.repeat(s,3),ext,I
def shift(t,j,q):
    A=[dict(symbol=x["symbol"],position_angstrom=x["position_angstrom"].copy()) for x in t["atoms"]]
    A[j//3]["position_angstrom"][j%3]+=B*q
    return A
def verify(t,o):
    import numpy as np
    meta=header(t)
    keys=("center","cartesian_certificates","samples","raw_cartesian_hessians","hessian","checks","internal_projector","modes")
    require(_keys(o,(*meta,*keys)) and all(_json(o[k])==_json(v) for k,v in meta.items()),"wrong equilibrium vibration request/receipt")
    c=o["center"];cert=o["cartesian_certificates"];ss=o["samples"];e=t["epsilon_static"]
    require(type(cert) is list and len(cert)==9 and type(ss) is list and len(ss)==36,"incomplete Cartesian evidence")
    sha=lambda s:type(s) is str and len(s)==64 and not (set(s)-set("0123456789abcdef"))
    matrix=lambda z,n:type(z) is list and len(z)==n and all(_vector(r,n) for r in z)
    def one(x,j,h,atoms):
        K=("axis","displacement_bohr","geometry_sha256","density_sha256","surface_sha256","topology_sha256",
            "energy_hartree","static_half_energy_ha","s2","orbital_residual","occupied_overlap","gradient","solute_gradient","solvent_gradient",
            "xc_grid_sha256","xc_grid_node_count","xc_energy_ha","xc_spin_integrals","xc_grid_force","real_orbital_curvature_bounds_ha")
        require(_keys(x,K) and x[K[0]]==j and x[K[1]]==h and x[K[2]]==_digest(atoms)
                and all(sha(x[k]) for k in K[3:6]) and x["topology_sha256"]==c["topology_sha256"]
                and all(_finite(x[k]) for k in K[6:11]) and x["static_half_energy_ha"]<=1e-9
                and -.000001<=x["s2"]-(t["multiplicity"]**2-1)/4<=.15
                and 0<=x["orbital_residual"]<=1e-7 and .98<=x["occupied_overlap"]<=1+1e-8
                and all(matrix(x[k],3) for k in K[11:14]) and ma(aa(x["gradient"])-aa(x["solute_gradient"])-aa(x["solvent_gradient"]))<=2e-9
                and sha(x[K[14]]) and x[K[15]]==3*35*110 and _finite(x[K[16]]) and _vector(x[K[17]],2)
                and ma(aa(x[K[17]])-aa(eq.counts(t)[3:5]))<=.02 and matrix(x[K[18]],3) and _vector(x[K[19]],2)
                and 1e-4<=x[K[19]][0]<=x[K[19]][1]<=1e6*x[K[19]][0],
                "unqualified geometry, static branch, or moving-cavity gradient")
        if e==1:
            require(ma(aa(x["solvent_gradient"]))<=1e-8 and abs(x["static_half_energy_ha"])<=1e-9,"vacuum solvent gradient not zero")
    one(c,None,0.,t["atoms"]);require(ma(aa(c["gradient"]))<=MAX_FORCE,"electronic geometry not stationary")
    h=t["cartesian_step_bohr"]
    for q in cert:
        K=("angular_patch_labels","topology_sha256","max_abs_Q_bohr_sqrt_amu","minimum_retained_weight_switch",
             "max_omitted_weight_switch","minimum_retained_distance_from_switch_one")
        require(_keys(q,K) and q[K[1]]==_digest(q[K[0]])==c["topology_sha256"] and
               type(q[K[0]]) is list and len(q[K[0]])==3 and all(type(r) is list and sorted(set(r))==r and
                  all(type(i) is int and 0<=i<t["lebedev_points"] for i in r) for r in q[K[0]])
               and all(_finite(q[k]) for k in K[2:]) and q[K[2]]==2*h and q[K[3]]>4e-16 and 0<=q[K[4]]<.25e-16 and q[K[5]]>0.,
               "wrong Cartesian angular patch interval certificate")
    require(type(o["raw_cartesian_hessians"]) is list and len(o["raw_cartesian_hessians"])==2
            and all(matrix(q,9) for q in o["raw_cartesian_hessians"]) and matrix(o["hessian"],9)
            and matrix(o["internal_projector"],9),"invalid Hessian array")
    ds=[]
    for b,k in enumerate((h,2*h)):
        rows=[]
        for j in range(9):
            L,R=ss[18*b+2*j:18*b+2*j+2]
            for i,s in ((L,-k),(R,k)):one(i,j,s,shift(t,j,s))
            rows.append((aa(R["gradient"]).ravel()-aa(L["gradient"]).ravel())/(2*k))
        A=np.array(rows).T
        require(ma(A-aa(o["raw_cartesian_hessians"][b]))<=1e-9 and ma(A-A.T)<=1e-5,"raw Cartesian reciprocity/evidence mismatch")
        ds.append(A)
    D=(4*ds[0]-ds[1])/3;H=(D+D.T)/2
    s,E,I=space(t);P=I@I.T;K=H/s[:,None]/s
    require(ma(H-aa(o["hessian"]))<=1e-9 and ma(P-aa(o["internal_projector"]))<=1e-9,"wrong Cartesian Hessian or mass projector")
    checks=[ma(D-D.T),ma(ds[0]-ds[1]),ma(K@E[:,:3]),ma(K@E[:,3:])]
    refs=(1e-5,5e-5,2e-6,2e-3)
    require(_vector(o["checks"],4) and all(a<=v and abs(a-b)<2e-9 for a,b,v in zip(checks,o["checks"],refs)),"Cartesian step, reciprocity or rigid leakage guard failed")
    V=[];f0=0.
    require(type(o["modes"]) is list and len(o["modes"])==3,"missing harmonic internal spectrum")
    for j,z in enumerate(o["modes"]):
        F=("ordinal","eigenvalue","frequency_cm1","mass_weighted_direction","cartesian_direction_per_sqrt_amu")
        require(_keys(z,F) and z[F[0]]==j+1 and _finite(z[F[1]]) and z[F[1]]>=5e-4 and _finite(z[F[2]])
               and math.isclose(z[F[2]],FREQ*math.sqrt(z[F[1]]),rel_tol=2e-9) and z[F[2]]-f0>=10
               and matrix(z[F[3]],3) and matrix(z[F[4]],3),"unqualified positive isolated harmonic mode")
        w=aa(z[F[3]]).ravel()
        require(ma(w/s-aa(z[F[4]]).ravel())<=1e-9 and ma(P@w-w)<=1e-8 and ma(P@K@P@w-z[F[1]]*w)<=1e-8,
                "mode not a genuine eigenvector of projected physical Hessian")
        V.append(w);f0=z[F[2]]
    W=aa(V);require(ma(W@W.T-np.eye(3))<=1e-8 and ma(W.T@W-P)<=1e-8,"modes do not span the actual internal space")
    return o
def solve(t, *, _return_link_reference=False):
    import numpy as np,pyscf
    from scipy import linalg
    from pyscf import gto,scf,lib
    from pyscf.dft import uks,numint,gen_grid,libxc,radi
    from pyscf.scf import _response_functions
    from pyscf.grad import uks as gu,rks as gr
    from pyscf.solvent.grad import pcm as gp
    from pyscf.solvent import pcm,_attach_solvent as at
    mods=(libxc,numint,uks,gen_grid,_response_functions,scf.hf,scf.uhf,pcm,gu,gr,gp,at)
    pins=(*ks.MODULE_PINS,eq.PCM_SHA,
          "3c1c3f84791dab8697d43ec7411821b7e66efa096df6b63dc7042c0aa8bdc20f",
          "b7905056657f0dac2d57f895b51d6a846d041c681127dc0d3647dd7ecdfc7a34",
          "d1660374b33fda34487c4643a07be11f0911655a91c54efd11e134d4984bf244",
          "62bccb0155efd8c6f9260fcca3d003e36ac88662a1ed020ba21e6ff4af8f0c67")
    require(pyscf.__version__==ks.PIN and libxc.__version__==ks.LIBXC_PIN and all(
            hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==q for m,q in zip(mods,pins)),
            "pinned equilibrium UKS/SWIG PCM moving-grid nuclear gradient backend required","E_ENGINE_MISSING")
    lib.num_threads(1);n,_,sp,a,b,d=eq.counts(t);el=(a,b);ep=t["epsilon_static"]
    xc,kind,_=ks.XCS[t["xc"]]
    def fit(ats,base=None):
        mol=gto.M(atom=[(x["symbol"],aa(x["position_angstrom"])/B) for x in ats],unit="Bohr",basis=t["basis"],spin=sp,
                  charge=0,cart=False,symmetry=False,verbose=0,parse_arg=False,max_memory=280)
        require(mol.nao_nr()==n and mol.nelec==el and not mol.ecp and not mol.pseudo,"basis mismatch","E_USAGE")
        raw=uks.UKS(mol);raw.xc=xc;raw.nlc=0;raw.small_rho_cutoff=0.;raw._numint.libxc=libxc
        grid=raw.grids;grid.atom_grid=ks.GRID[t["grid"]];grid.prune=None;grid.alignment=1
        grid.radi_method=radi.treutler_ahlrichs;grid.radii_adjust=radi.treutler_atomic_radii_adjust
        grid.becke_scheme=gen_grid.original_becke;grid.build(with_non0tab=True,sort_grids=False)
        stamp=lambda:hashlib.sha256(np.asarray(grid.coords,dtype="<f8").tobytes()+np.asarray(grid.weights,dtype="<f8").tobytes()).hexdigest()
        gd=stamp();N=len(grid.weights)
        require(N==3*35*110 and np.isfinite(grid.coords).all() and np.isfinite(grid.weights).all()
             and not libxc.is_hybrid_xc(xc) and not raw.do_nlc() and libxc.xc_type(xc)==kind,
             "unexpected quadrature size, hybrid, or nonlocal functional","E_USAGE")
        p=pcm.PCM(mol);p.method="C-PCM";p.eps=ep;p.frozen=False;p.equilibrium_solvation=True
        p.lebedev_order=eq.RULES[t["lebedev_points"]];p.surface_discretization_method="SWIG";p.radii_table=pcm.modified_Bondi.copy()
        for x,r in t["radii_angstrom"].items():p.radii_table[gto.charge(x)]=r/B
        m=pcm.pcm_for_scf(raw,p)
        for q in (raw,m):q.chkfile=None;q.conv_tol=1e-13;q.conv_tol_grad=2e-9;q.max_cycle=140;q.diis_space=14
        S=raw.get_ovlp()
        occ=lambda f:[c[:,q>0] for c,q in zip(f.mo_coeff,f.mo_occ)]
        overlap=lambda C,A,T:min(float(linalg.svdvals(c.T@T@v)[-1]) for c,v in zip(C,A))
        test=lambda f:-1e-6<=float(f.spin_square()[0])-sp*(sp+2)/4<=.15
        if base is None:
            raw.kernel();require(raw.converged and test(raw),"gas initializer spin branch failed","E_NOCONV")
            dm=raw.make_rdm1();C=occ(raw)
            for eps in optical.ramp(ep):
                p.eps=eps;p.build();m.kernel(dm0=dm)
                require(m.converged and test(m) and overlap(C,occ(m),S)>=.97,"static UKS spin branch failed dielectric ramp","E_NOCONV")
                dm=m.make_rdm1();C=occ(m)
            ov=1.
        else:
            old,C,dm=base;m.kernel(dm0=dm)
            require(m.converged and test(m),"displaced UKS solvent SCF failed or left spin branch","E_NOCONV")
            ov=overlap(C,occ(m),gto.intor_cross("int1e_ovlp",old,mol))
            require(.98<=ov<=1+1e-8,"displaced occupied UKS branch lost","E_NOCONV")
        C=np.array(m.mo_coeff);occnum=np.array(m.mo_occ);E=np.array(m.mo_energy)
        require(np.isrealobj(C) and all(np.array_equal(q,np.arange(n)<k) for q,k in zip(occnum,el)),
                "noncanonical real spin occupations","E_NOCONV")
        dm=m.make_rdm1();E0,V=p.kernel(dm.sum(axis=0));T=raw.get_fock(dm=dm)+V
        stat=max(max(ma(v.T@S@v-np.eye(n)),ma(v.T@X@v-np.diag(y))) for v,X,y in zip(C,T,E))
        q=p._intermediates["q_sym"];vol=p._intermediates["v_grids"]
        gap=np.concatenate([(y[k:,None]-y[None,:k]).ravel() for y,k in zip(E,el)])
        require(stat<=1e-7 and linalg.eigvalsh(S)[0]>=1e-6 and p.eps==ep and not p.frozen and p.equilibrium_solvation
                and m.grids is grid and m.xc==xc and stamp()==gd and gap.min()>=1e-5
                and abs(float(m.scf_summary["e_solvent"])-E0)<=1e-9 and abs(.5*(q@vol)-E0)<=1e-9,
               "nonstationary equilibrium UKS SCF or wrong cavity/grid","E_NOCONV")
        # Real spin-conserving stability, assembled in modest blocks from the
        # actual relaxed, pure semilocal UKS response on this geometry's grid.
        ou=[c[:,:k] for c,k in zip(C,el)];vi=[c[:,k:] for c,k in zip(C,el)]
        terms=[]
        for j,(O,W) in enumerate(zip(ou,vi)):
            terms.extend((j,np.outer(x,y)+np.outer(y,x)) for x in W.T for y in O.T)
        A=np.diag(gap);resp=m.gen_response(mo_coeff=C,mo_occ=occnum,hermi=1,with_j=True,with_nlc=False)
        for a0 in range(0,d,8):
            r=terms[a0:a0+8];P=np.zeros((2,len(r),n,n))
            for j,(i,M) in enumerate(r):P[i,j]=M
            U=resp(P)
            cols=np.concatenate([np.einsum("pa,kpq,qi->kai",W,Y,O,optimize=True).reshape(len(r),-1)
                                 for W,Y,O in zip(vi,U,ou)],axis=1)
            A[:,a0:a0+len(r)]+=cols.T
        require(np.isfinite(A).all() and ma(A-A.T)<=1e-8,"invalid real orbital-curvature matrix","E_NOCONV")
        k0,k1=linalg.eigvalsh((A+A.T)/2)[[0,-1]]
        require(1e-4<=k0<=k1<=1e6*k0,"unstable or singular real UKS solvent branch","E_NOCONV")
        f=m.nuc_grad_method();f.grid_response=True;hook=f.extra_force;seen={}
        def capture(ia,env):
            v=hook(ia,env);seen[ia]=aa(v).copy();return v
        f.extra_force=capture;G=f.kernel()
        nc,ex,_=raw._numint.nr_uks(mol,grid,xc,dm,max_memory=140)
        require(isinstance(f,gp.WithSolventGrad) and isinstance(f,gu.Gradients) and f.grid_response is True
             and G.shape==(3,3) and np.isfinite(G).all() and ma(G-f.de_solute-f.de_solvent)<=2e-9
             and sorted(seen)==list(range(3)) and all(v.shape==(3,) and np.isfinite(v).all() for v in seen.values())
             and ma(nc-aa(el))<=.02 and abs(ex-m.scf_summary["exc"])<=1e-7 and stamp()==gd
             and p.equilibrium_solvation and not p.frozen and p.eps==ep,
             "analytic nuclear gradient lacks verified moving cavity or XC grid force","E_NOCONV")
        return dict(geometry_sha256=_digest(ats),density_sha256=_digest(dm.tolist()),surface_sha256=_digest(optical.closed.base._surface(p)),
                    energy_hartree=float(m.e_tot),static_half_energy_ha=float(E0),s2=float(m.spin_square()[0]),orbital_residual=stat,
                    occupied_overlap=ov,gradient=G.tolist(),solute_gradient=f.de_solute.tolist(),solvent_gradient=f.de_solvent.tolist(),
                    xc_grid_sha256=gd,xc_grid_node_count=N,xc_energy_ha=float(ex),xc_spin_integrals=nc.tolist(),
                    xc_grid_force=[seen[i].tolist() for i in range(3)],real_orbital_curvature_bounds_ha=[float(k0),float(k1)]),(mol,occ(m),dm),p.surface
    h=t["cartesian_step_bohr"];center,base,cs=fit(t["atoms"])
    require(ma(aa(center["gradient"]))<=MAX_FORCE,"geometry not fully stationary; no harmonic modes","E_NOCONV")
    geo=dict(t,masses_amu=[1.]*3,finest_step_bohr_sqrt_amu=h/2)
    cert=[cavity.certificate(geo,u.tolist()) for u in np.eye(9).reshape(9,3,3)]
    def tag(v,u,j,k,proof):
        p,grid=proof
        require(all(np.array_equal(u["norm_vec"][a:b],grid[ind]) for (a,b),ind in zip(u["gslice_by_atom"],p["angular_patch_labels"])),
                "actual raw angular labels differ at Cartesian nuclear sample","E_NOCONV")
        v.update(axis=j,displacement_bohr=k,topology_sha256=p["topology_sha256"]);return v
    tag(center,cs,None,0.,cert[0]);rows=[];Ds=[]
    for k in (h,2*h):
        cols=[]
        for j in range(9):
            pair=[]
            for q in (-k,k):
                x,_,s=fit(shift(t,j,q),base)
                rows.append(tag(x,s,j,q,cert[j]));pair.append(aa(x["gradient"]).ravel())
            cols.append((pair[1]-pair[0])/(2*k))
        z=aa(cols).T;require(ma(z-z.T)<=1e-5,"raw Cartesian gradient reciprocity failed","E_NOCONV");Ds.append(z)
    D=(4*Ds[0]-Ds[1])/3;H=(D+D.T)/2;s,E,I=space(t);P=I@I.T;K=H/s[:,None]/s
    limits=[ma(D-D.T),ma(Ds[0]-Ds[1]),ma(K@E[:,:3]),ma(K@E[:,3:])]
    require(all(a<=v for a,v in zip(limits,(1e-5,5e-5,2e-6,2e-3))),"Cartesian energy-curvature or rigid leakage not verified","E_NOCONV")
    y,V=linalg.eigh(I.T@K@I);require(y[0]>=5e-4,"unstable internal nuclear curvature","E_NOCONV")
    w=FREQ*np.sqrt(y);require(min(np.diff(w))>=10.,"internal modes not individually isolated","E_NOCONV")
    U=I@V;lines=[]
    for j in range(3):
        q=U[:,j];q*=1 if q[np.argmax(abs(q))]>=0 else -1
        lines.append(dict(ordinal=j+1,eigenvalue=float(y[j]),frequency_cm1=float(w[j]),mass_weighted_direction=q.reshape(3,3).tolist(),
                     cartesian_direction_per_sqrt_amu=(q/s).reshape(3,3).tolist()))
    result=verify(t,dict(header(t),center=center,cartesian_certificates=[c[0] for c in cert],samples=rows,raw_cartesian_hessians=[d.tolist() for d in Ds],
                         hessian=H.tolist(),checks=limits,internal_projector=P.tolist(),modes=lines))

    return (result,base) if _return_link_reference else result

def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UKS worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=280):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 360,
            "equilibrium UKS C-PCM vibrations is Linux CPU only, timeout 1–360 s", "E_USAGE")
    try:
        spec = normalize(_read(task, 32*1024) if isinstance(task, (str, os.PathLike)) else task)
    except UHFAlphaError:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise UHFAlphaError("E_INPUT", str(exc)[:450]) from None
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, TypeError, ValueError):
        raise UHFAlphaError("E_ENGINE_MISSING", "cannot execute selected PySCF backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-uks-cpcm-vibrations-") as work:
        root = Path(work)
        inp, out, conf = (root/x for x in ("request.json", "result.json", "pyscf_config.py"))
        inp.write_bytes(_json(spec))
        conf.write_text("# stock PySCF", encoding="ascii")
        env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=work, TMPDIR=work, PYSCF_TMPDIR=work,
                   PYSCF_CONFIG_FILE=str(conf), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        try:
            p = subprocess.run([py, "-I", "-B", str(Path(__file__).resolve()), "--worker",
                                str(inp), str(out)], env=env, cwd=work, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise UHFAlphaError("E_TIMEOUT", "equilibrium UKS C-PCM vibrations worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 512*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UKS result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise UHFAlphaError("E_COMPUTE", "UKS vibration receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uks-cpcm-vibrations command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
