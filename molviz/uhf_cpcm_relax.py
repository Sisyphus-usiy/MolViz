from __future__ import annotations
import hashlib,math,os,sys,subprocess,tempfile
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uhf_cpcm_vibrations as vib,uhf_cpcm_alpha as eq,uhf_cpcm_dynamic_alpha as optical,uhf_optical_placzek as cavity
from molviz.dynamic_alpha import _json,_read,_keys,_finite,_vector,_digest,ERR_CODES
from molviz.uhf_cpcm_vibrations import aa,ma
UHFAlphaError,require=eq.UHFAlphaError,eq.require
INPUT="molviz.uhf-equilibrium-cpcm-relax-task/1"
OUTPUT="molviz.uhf-equilibrium-cpcm-relax-result/1"
FIELDS=(*vib.FIELDS,"epsilon_static","masses_amu","cartesian_step_bohr")
LINK=("mode_ordinal","epsilon_optical","laser_energy_hartree","finest_step_bohr_sqrt_amu")
FULL=2e-6
PROJECTED=6e-8
STEP=.035
RADIUS=.16
B=vib.B

def vibration_task(t,atoms=None):
    u={k:t[k] for k in FIELDS}
    if atoms is not None:u["atoms"]=atoms
    return vib.normalize(dict(schema=vib.INPUT,**u))

def optical_task(t,end,v):
    o=t["optical_mode"]
    f={k:end[k] for k in (*vib.FIELDS,"epsilon_static","masses_amu")}
    return cavity.normalize(dict(schema=cavity.INPUT,**f,**{k:o[k] for k in LINK[1:]},
                  directions=[v["modes"][o["mode_ordinal"]-1]["mass_weighted_direction"]]))

def normalize(t):
    require(_keys(t,("schema",*FIELDS,"max_accepted_steps","optical_mode")) and t["schema"]==INPUT,
            "expected equilibrium UHF/SWIG near-minimum relaxation task","E_USAGE")
    v=vibration_task(t)
    n,_,_,a,b,_=eq.counts(v); k=t["max_accepted_steps"];m=t["optical_mode"]
    require(type(k) is int and 1<=k<=30 and a*(n-a)+b*(n-b)<=180 and 1<=v["epsilon_static"]<=20.,
            "requires 1–30 accepted steps, orbital space at most 180, and static dielectric in [1,20]","E_USAGE")
    if m is not None:
        require(_keys(m,LINK) and type(m[LINK[0]]) is int and 1<=m[LINK[0]]<=3
            and all(_finite(m[q]) for q in LINK[1:]) and 1<=m[LINK[1]]<=v["epsilon_static"]
            and 0<=m[LINK[2]]<=.20 and .001<=m[LINK[3]]<=.009,
            "invalid selected optical-mode request","E_USAGE")
        m={q:int(m[q]) if i==0 else float(m[q]) for i,q in enumerate(LINK)}
    return dict(schema=INPUT,**{q:v[q] for q in FIELDS},max_accepted_steps=k,optical_mode=m)

def header(t):
    return dict(schema=OUTPUT,task_sha256=_digest(t),method="local BFGS on starting mass-weighted Eckart slice; analytic equilibrium UHF/SWIG nuclear gradient",
                regime="local basin only; lab-frame finite SWIG gradient and projected internal Hessian",
                bohr_to_angstrom=B,full_gradient_tolerance_ha_bohr=FULL,
                slice_gradient_tolerance_ha_bohr_sqrt_amu=PROJECTED,max_step_bohr_sqrt_amu=STEP,
                max_distance_from_start_bohr_sqrt_amu=RADIUS,epsilon_static=t["epsilon_static"],
                reequilibrates_at_every_evaluated_nuclear_geometry=True,
                electronic_overlap_checks="actual accepted ends and midpoint, not continuous electronic proof",
                nuclear_curvature_claim="positive projected internal modes, not positivity or exact rotation nullity of the full finite-grid Hessian")

def point(t,x):
    return [dict(symbol=a["symbol"],position_angstrom=[float(v*B) for v in y]) for a,y in zip(t["atoms"],x.reshape(3,3))]

def coord(A):
    return aa([a["position_angstrom"] for a in A]).ravel()/B

def cert(t,a,b,s):
    x=coord(a);y=coord(b);d=(y-x)*s;h=float(d@d)**.5/2.
    require(h>0,"zero segment","E_NOCONV")
    mid=point(t,(x+y)/2)
    fun=dict(t,atoms=mid,finest_step_bohr_sqrt_amu=h/4.)
    return mid,cavity.certificate(fun,(d/(2*h)).reshape(3,3).tolist())

def label(u,proof):
    import numpy as np
    p,grid=proof
    require(all(np.array_equal(u["norm_vec"][a:b],grid[ind])
                for (a,b),ind in zip(u["gslice_by_atom"],p["angular_patch_labels"])),
            "real SWIG angular patch labels disagree with the step certificate","E_NOCONV")
    return p["topology_sha256"]

def _engine(t):
    import numpy as np,pyscf
    from scipy import linalg
    from pyscf import gto,scf,lib
    from pyscf.soscf import newton_ah
    from pyscf.grad import uhf as gu
    from pyscf.solvent.grad import pcm as gp
    from pyscf.solvent import pcm,_attach_solvent as at
    pins=((newton_ah,"4b49a82cc3bf8b1af5c4eb7c9a4749b3e606b8f1e9914c10c222795f20bbb3f9"),(pcm,eq.PCM_SHA),(scf.hf,optical.st.HF_SHA),(scf.uhf,optical.st.UHF_SHA),
          (gu,"1b277545185d0b249ade3f606b16fdba115312df4f4358684b59a8a5abf6965c"),
          (gp,"d1660374b33fda34487c4643a07be11f0911655a91c54efd11e134d4984bf244"),
          (at,"62bccb0155efd8c6f9260fcca3d003e36ac88662a1ed020ba21e6ff4af8f0c67"))
    require(pyscf.__version__==eq.PIN and all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==p for m,p in pins),
            "pinned equilibrium UHF/SWIG PCM analytic gradient backend required","E_ENGINE_MISSING")
    lib.num_threads(1);n,_,sp,a,b,_=eq.counts(t);el=(a,b);ep=t["epsilon_static"]
    def fit(ats,base=None):
        mol=gto.M(atom=[(x["symbol"],aa(x["position_angstrom"])/B) for x in ats],unit="Bohr",basis=t["basis"],spin=sp,
                  charge=0,cart=False,symmetry=False,verbose=0,parse_arg=False,max_memory=320)
        require(mol.nao_nr()==n and mol.nelec==el and not mol.ecp and not mol.pseudo,"basis mismatch")
        raw=scf.uhf.UHF(mol);p=pcm.PCM(mol);p.method="C-PCM";p.eps=ep;p.frozen=False;p.equilibrium_solvation=True
        p.lebedev_order=eq.RULES[t["lebedev_points"]];p.surface_discretization_method="SWIG";p.radii_table=pcm.modified_Bondi.copy()
        for x,r in t["radii_angstrom"].items():p.radii_table[gto.charge(x)]=r/B
        m=pcm.pcm_for_scf(raw,p)
        for q in (raw,m):q.chkfile=None;q.conv_tol=1e-13;q.conv_tol_grad=2e-9;q.max_cycle=150;q.diis_space=14
        S=raw.get_ovlp()
        occ=lambda f:[c[:,q>0] for c,q in zip(f.mo_coeff,f.mo_occ)]
        overlap=lambda C,A,T:min(float(linalg.svdvals(c.T@T@a)[-1]) for c,a in zip(C,A) if c.shape[1])
        test=lambda f:-1e-6<=float(f.spin_square()[0])-sp*(sp+2)/4<=.15
        if base is None:
            raw.kernel();require(raw.converged,"gas initializer not converged","E_NOCONV")
            dm=raw.make_rdm1();C=occ(raw)
            for eps in optical.ramp(ep):
                p.eps=eps;p.build();m.kernel(dm0=dm)
                require(m.converged and test(m) and overlap(C,occ(m),S)>=.97,"static spin branch failed dielectric ramp","E_NOCONV")
                dm=m.make_rdm1();C=occ(m)
            ov=1.
        else:
            old,C,dm=base;m.kernel(dm0=dm)
            require(m.converged and test(m),"displaced solvent SCF failed or spin branch left reference","E_NOCONV")
            ov=overlap(C,occ(m),gto.intor_cross("int1e_ovlp",old,mol))
            require(.98<=ov<=1+1e-8,"displaced occupied electronic branch lost","E_NOCONV")
        require(np.isrealobj(m.mo_coeff) and all(np.array_equal(o,np.arange(n)<k) for o,k in zip(m.mo_occ,el)),
                "noncanonical spin occupations","E_NOCONV")
        dm=m.make_rdm1();E0,V=p.kernel(dm.sum(axis=0));E=m.mo_energy;T=raw.get_fock(dm=dm)+V
        stat=max(max(ma(C.T@S@C-np.eye(n)),ma(C.T@X@C-np.diag(y))) for C,X,y in zip(m.mo_coeff,T,E))
        q=p._intermediates["q_sym"];vol=p._intermediates["v_grids"]
        require(stat<=1e-7 and linalg.eigvalsh(S)[0]>=1e-6 and p.eps==ep and not p.frozen and p.equilibrium_solvation
                and abs(float(m.scf_summary["e_solvent"])-E0)<=1e-9 and abs(.5*(q@vol)-E0)<1e-9
                and all(float(np.min(y[k:,None]-y[None,:k]))>=1e-5 for y,k in zip(E,el)),
               "nonstationary equilibrium dielectric SCF","E_NOCONV")
        go,op,_=newton_ah.gen_g_hop_uhf(m,m.mo_coeff,m.mo_occ,fock_ao=T,with_symmetry=False)
        require(0<go.size<=180 and ma(go)<=1e-7,"insufficient real orbital stationarity","E_NOCONV")
        K=np.column_stack([op(x) for x in np.eye(go.size)])
        asym=ma(K-K.T)
        require(np.isrealobj(K) and asym<=1e-8,"nonsymmetric real orbital Hessian","E_NOCONV")
        lam=float(linalg.eigvalsh((K+K.T)/2,subset_by_index=(0,0))[0])
        require(lam>=1e-4,"not a positive real-collinear solvent orbital Hessian","E_NOCONV")
        f=m.nuc_grad_method();G=f.kernel()
        require(isinstance(f,gp.WithSolventGrad) and G.shape==(3,3) and np.isfinite(G).all()
                and ma(G-f.de_solute-f.de_solvent)<=2e-9 and p.equilibrium_solvation and not p.frozen and p.eps==ep,
                "analytic nuclear gradient lacks equilibrium moving-cavity component")
        return dict(geometry_sha256=_digest(ats),density_sha256=_digest(dm.tolist()),surface_sha256=_digest(optical.closed.base._surface(p)),
              energy_hartree=float(m.e_tot),static_half_energy_ha=float(E0),s2=float(m.spin_square()[0]),orbital_residual=stat,
              occupied_overlap=ov,orbital_curvature_min_ha=lam,orbital_curvature_asymmetry=asym,gradient=G.tolist(),solute_gradient=f.de_solute.tolist(),solvent_gradient=f.de_solvent.tolist()),(mol,occ(m),dm),p.surface
    return fit

def fit_record(o,atoms,top):
    return dict(o,atoms=atoms,topology_sha256=top)

def solve(t):
    import numpy as np
    from scipy import linalg
    from pyscf import gto
    fit=_engine(t)
    s,E,I=vib.space(vibration_task(t));r0=coord(t["atoms"]);x=np.zeros(3)
    f,base,surface=fit(t["atoms"])
    _,z=cert(t,t["atoms"],point(t,r0+I[:,0]*1e-10/s),s)
    top=label(surface,z)
    path=[fit_record(f,t["atoms"],top)];segments=[];K=np.eye(3)*.35
    grad=lambda r:I.T@(aa(r["gradient"]).ravel()/s)
    require(ma(aa(f["gradient"]))<=.10,"starting force outside local relaxation scope","E_NOCONV")
    for j in range(t["max_accepted_steps"]+1):
        g=grad(f);q=aa(f["gradient"]).ravel()/s
        if ma(I@I.T@q)<=PROJECTED:
            require(ma(aa(f["gradient"]))<=FULL,"internal forces small but finite-grid rigid force not stationary","E_NOCONV")
            break
        require(j<t["max_accepted_steps"],"accepted step limit reached before full stationarity","E_NOCONV")
        d=-linalg.solve(K,g,assume_a="pos")
        d*=min(1.,STEP/np.linalg.norm(d))
        last="insufficient energy descent"
        for k in range(15):
            v=x+d;end=point(t,r0+(I@v)/s)
            if np.linalg.norm(v)>RADIUS:
                last="local Eckart radius exceeded"
            else:
                try:
                    mid,pf=cert(t,path[-1]["atoms"],end,s)
                    M,bridge,ms=fit(mid,base);mhash=label(ms,pf)
                    N,nb,ns=fit(end,bridge);nhash=label(ns,pf)
                    require(mhash==nhash==top,"SWIG topology changed since start","E_NOCONV")
                    dx=coord(end)-coord(path[-1]["atoms"])
                    ds=[float(aa(a["gradient"]).ravel()@dx) for a in (f,M,N)]
                    de=N["energy_hartree"]-f["energy_hartree"]
                    err=abs(de-(ds[0]+4*ds[1]+ds[2])/6)
                    require(ds[0]<0 and de<=1e-4*ds[0]+3e-12 and err<=8e-9+.005*abs(de),
                            "analytic gradient and energy descent disagree on candidate step","E_NOCONV")
                except UHFAlphaError as exc:
                    if exc.code!="E_NOCONV":raise
                    last=str(exc)[:280]
                else:
                    break
            d*=.5
        else:
            raise UHFAlphaError("E_NOCONV","no certifiable local optimization step: "+last)
        path.append(fit_record(N,end,nhash))
        segments.append(dict(midpoint=fit_record(M,mid,mhash),swig_interval=pf[0],trial_count=k+1,directional_energy_residual_ha=err))
        y=grad(N)-g;w=K@d;dw=float(d@w);dy=float(d@y)
        if dw>1e-15:
            th=1. if dy>=.20*dw else .80*dw/(dw-dy)
            yd=th*y+(1-th)*w
            K=K-np.outer(w,w)/dw+np.outer(yd,yd)/float(yd@d)
            K=(K+K.T)/2.
        f,base,x=N,nb,v
    end=vibration_task(t,path[-1]["atoms"])
    unc,uc,us=fit(end["atoms"])
    fh=label(us,z if not segments else pf)
    old,C,_=base;other,F,_=uc
    ovp=gto.intor_cross("int1e_ovlp",old,other)
    overlap=min(float(linalg.svdvals(a.T@ovp@b)[-1]) for a,b in zip(C,F))
    require(overlap>=.9999,"restart from dielectric ramp found another electronic branch","E_NOCONV")
    unc["occupied_overlap"]=overlap
    require(ma(aa(unc["gradient"]))<=FULL and ma(I@I.T@(aa(unc["gradient"]).ravel()/s))<=PROJECTED,
            "independent dielectric restart did not retain stationary nucleus","E_NOCONV")
    vib_result=vib.solve(end)
    optic=None
    if t["optical_mode"] is not None:
        k=t["optical_mode"]["mode_ordinal"]
        optic=dict(mode_ordinal=k,frequency_cm1=vib_result["modes"][k-1]["frequency_cm1"],
                    response=cavity.solve(optical_task(t,end,vib_result)))
    q=aa(f["gradient"]).ravel()/s
    return verify(t,dict(header(t),trajectory=path,segments=segments,restart=fit_record(unc,end["atoms"],fh),
                         final_atoms=end["atoms"],internal_rigid_gradient_at_endpoint=[ma(E.T@q),ma(I.T@q),ma(aa(f["gradient"]))],
                         vibrations=vib_result,optical_mode=optic))

def verify(t,o):
    import numpy as np
    h=header(t);K=("trajectory","segments","restart","final_atoms","internal_rigid_gradient_at_endpoint","vibrations","optical_mode")
    require(_keys(o,(*h,*K)) and all(_json(v)==_json(o[k]) for k,v in h.items()),"wrong relaxation model or request receipt")
    T=o["trajectory"];D=o["segments"]
    require(type(T) is list and type(D) is list and 1<=len(T)<=1+t["max_accepted_steps"] and len(D)+1==len(T),"incomplete accepted trace")
    s,ext,I=vib.space(vibration_task(t));x0=coord(t["atoms"])
    SHA=lambda v:type(v) is str and len(v)==64 and not set(v)-set("abcdef0123456789")
    keys=("atoms","geometry_sha256","density_sha256","surface_sha256","topology_sha256","energy_hartree","static_half_energy_ha","s2",
            "orbital_residual","occupied_overlap","orbital_curvature_min_ha","orbital_curvature_asymmetry","gradient","solute_gradient","solvent_gradient")
    def sample(q):
        require(_keys(q,keys) and q["atoms"]==vibration_task(t,q["atoms"])["atoms"] and q["geometry_sha256"]==_digest(q["atoms"])
                and [a["symbol"] for a in q["atoms"]]==[a["symbol"] for a in t["atoms"]]
                and all(SHA(q[p]) for p in keys[1:5]) and all(_finite(q[p]) for p in keys[5:12]) and q["static_half_energy_ha"]<=1e-9
                and -.000001<=q["s2"]-(t["multiplicity"]**2-1)/4<=.15 and 0<=q["orbital_residual"]<=1e-7
                and .98<=q["occupied_overlap"]<=1+1e-8 and q["orbital_curvature_min_ha"]>=1e-4 and 0<=q["orbital_curvature_asymmetry"]<=1e-8
                and all(type(q[f]) is list and len(q[f])==3 and all(_vector(r,3) for r in q[f]) for f in keys[12:])
                and ma(aa(q["gradient"])-aa(q["solute_gradient"])-aa(q["solvent_gradient"]))<=2e-9,"unqualified moving-cavity gradient or SCF sample")
        if t["epsilon_static"]==1:
            require(abs(q["static_half_energy_ha"])<=1e-9 and ma(aa(q["solvent_gradient"]))<=1e-8,"vacuum check inconsistent")
        z=(coord(q["atoms"])-x0)*s
        require(np.linalg.norm(z)<=RADIUS+2e-12 and ma(ext.T@z)<=2e-11,"geometry is outside local Eckart slice")
    for q in T:sample(q)
    require(T[0]["atoms"]==t["atoms"] and T[-1]["atoms"]==o["final_atoms"],"wrong start or endpoint")
    topo=T[0]["topology_sha256"]
    ck=("angular_patch_labels","topology_sha256","max_abs_Q_bohr_sqrt_amu","minimum_retained_weight_switch",
        "max_omitted_weight_switch","minimum_retained_distance_from_switch_one")
    for j,z in enumerate(D):
        require(_keys(z,("midpoint","swig_interval","trial_count","directional_energy_residual_ha")) and
                type(z["trial_count"]) is int and 1<=z["trial_count"]<=15,"incomplete certified segment")
        M=z["midpoint"];P=z["swig_interval"];A,F=T[j:j+2];sample(M)
        a,m,b=(coord(q["atoms"]) for q in (A,M,F));dx=b-a;sn=np.linalg.norm(dx*s)
        g=[float(aa(q["gradient"]).ravel()@dx) for q in (A,M,F)]
        de=F["energy_hartree"]-A["energy_hartree"];res=abs(de-(g[0]+4*g[1]+g[2])/6.)
        require(_keys(P,ck) and P[ck[1]]==_digest(P[ck[0]])==topo==M["topology_sha256"]==A["topology_sha256"]==F["topology_sha256"]
                and type(P[ck[0]]) is list and len(P[ck[0]])==3 and all(type(x) is list and x and x==sorted(set(x))
                and all(type(l) is int and 0<=l<t["lebedev_points"] for l in x) for x in P[ck[0]])
                and all(_finite(P[q]) for q in ck[2:]) and abs(P[ck[2]]-sn/2.)<=2e-12
                and P[ck[3]]>4e-16 and 0<=P[ck[4]]<.25e-16 and P[ck[5]]>0.
                and ma((a+b)/2-m)<=2e-12 and 0<sn<=STEP+2e-12 and g[0]<0 and de<=1e-4*g[0]+3e-12 and res<=8e-9+.005*abs(de)
                and _finite(z["directional_energy_residual_ha"]) and abs(z["directional_energy_residual_ha"]-res)<=2e-12,
                "segment violates local step, descent, gradient or cavity witness")
    F=T[-1];Q=o["restart"];sample(Q)
    q=aa(F["gradient"]).ravel()/s;sr=aa(Q["gradient"]).ravel()/s;r=[ma(ext.T@q),ma(I.T@q),ma(aa(F["gradient"]))]
    require(ma(I@I.T@q)<=PROJECTED and r[2]<=FULL and ma(aa(Q["gradient"]))<=FULL and ma(I@I.T@sr)<=PROJECTED
            and Q["geometry_sha256"]==F["geometry_sha256"] and Q["topology_sha256"]==topo and Q["occupied_overlap"]>=.9999
            and abs(Q["energy_hartree"]-F["energy_hartree"])<=2e-9 and ma(q-sr)<=2e-7
            and _vector(o[K[4]],3) and ma(aa(o[K[4]])-r)<=2e-12,"no consistent fully stationary, independently restarted geometry")
    end=vibration_task(t,o["final_atoms"]);v=vib.verify(end,o["vibrations"]);vc=v["center"]
    require(vc["geometry_sha256"]==F["geometry_sha256"] and vc["topology_sha256"]==topo
            and abs(vc["energy_hartree"]-F["energy_hartree"])<=2e-9 and ma(aa(vc["gradient"])-aa(Q["gradient"]))<2e-7,
            "modes did not use the optimized equilibrium geometry")
    q=o["optical_mode"]
    if t["optical_mode"] is None:
        require(q is None,"unexpected optical result")
    else:
        require(_keys(q,("mode_ordinal","frequency_cm1","response")) and q["mode_ordinal"]==t["optical_mode"]["mode_ordinal"]
                and q["frequency_cm1"]==v["modes"][q["mode_ordinal"]-1]["frequency_cm1"],"wrong linked harmonic mode")
        w=cavity.verify(optical_task(t,end,v),q["response"])["reference"]
        require(w["geometry_sha256"]==F["geometry_sha256"] and w["topology_sha256"]==topo
                and abs(w["ground_energy_hartree"]-F["energy_hartree"])<=2e-9,"optical stage did not retain the same static branch")
    return o

def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UHF worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=160):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 200,
            "equilibrium UHF C-PCM relaxation is Linux CPU only, timeout 1–200 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-cpcm-relax-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "equilibrium UHF C-PCM relaxation worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 768*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UHF result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError, KeyError):
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uhf-cpcm-relax command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
