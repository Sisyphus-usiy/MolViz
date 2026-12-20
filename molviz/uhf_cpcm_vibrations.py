"""Stationary equilibrium UHF/C-PCM Hessians from signed analytic nuclear gradients."""
from __future__ import annotations
import hashlib,math,os,sys,subprocess,tempfile
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uhf_cpcm_alpha as eq, uhf_cpcm_dynamic_alpha as optical, uhf_optical_placzek as cavity
from molviz.dynamic_alpha import _json,_read,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uhf-equilibrium-cpcm-vibration-task/1"
OUTPUT="molviz.uhf-equilibrium-cpcm-vibration-result/1"
FIELDS=(*optical._FIN,*optical._CAV)
FREQ=5140.487138493369
MAX_FORCE=2e-6
UHFAlphaError,require=eq.UHFAlphaError,eq.require
B=eq.BOHR_A
def normalize(t):
    require(_keys(t,("schema",*FIELDS,"epsilon_static","masses_amu","cartesian_step_bohr")) and t["schema"]==INPUT,
            "expected neutral static-equilibrium UHF/PCM Hessian task","E_USAGE")
    u=eq.normalize(dict(schema=eq.INPUT,dielectric=t["epsilon_static"],**{k:t[k] for k in FIELDS}))
    n,_,_,a0,b0,_=eq.counts(u);m=t["masses_amu"];h=t["cartesian_step_bohr"]
    require(len(u["atoms"])==3 and 0<b0<a0<n and _vector(m,3) and all(.8<=v<=30 for v in m)
            and _finite(h) and .0008<=h<=.003,"expected open-shell triatomic, explicit masses, and stable small Cartesian step","E_USAGE")
    x,y,z=[q["position_angstrom"] for q in u["atoms"]]
    a,b=([v-w for v,w in zip(c,x)] for c in (y,z))
    c=[a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3] for i in range(3)]
    norm=lambda v:math.sqrt(sum(r*r for r in v))
    require(norm(c)>.17*norm(a)*norm(b),"nonlinear triatomic required","E_USAGE")
    return dict(schema=INPUT,**{k:u[k] for k in FIELDS},epsilon_static=u["dielectric"],masses_amu=list(map(float,m)),cartesian_step_bohr=float(h))
def header(t):
    return dict(schema=OUTPUT,task_sha256=_digest(t),method="true static equilibrium UHF/SWIG C-PCM analytic nuclear gradients; signed Cartesian Hessian",
         epsilon_static=t["epsilon_static"],masses_amu=t["masses_amu"],hessian_units="Eh/a0^2",frequency_units="cm^-1",
         fixed_lab_grid_requires_rigid_projection=True,projected_internal_dimension=3,
         scope="stationary bent small molecules; harmonic projected internal modes only, not optical activity or spectral intensity")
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
            "energy_hartree","static_half_energy_ha","s2","orbital_residual","occupied_overlap","gradient","solute_gradient","solvent_gradient")
        require(_keys(x,K) and x[K[0]]==j and x[K[1]]==h and x[K[2]]==_digest(atoms)
                and all(sha(x[k]) for k in K[3:6]) and x["topology_sha256"]==c["topology_sha256"]
                and all(_finite(x[k]) for k in K[6:11]) and x["static_half_energy_ha"]<=1e-9
                and -.000001<=x["s2"]-(t["multiplicity"]**2-1)/4<=.15
                and 0<=x["orbital_residual"]<=1e-7 and .98<=x["occupied_overlap"]<=1+1e-8
                and all(matrix(x[k],3) for k in K[11:]) and ma(aa(x["gradient"])-aa(x["solute_gradient"])-aa(x["solvent_gradient"]))<=2e-9,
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
def solve(t):
    import numpy as np,pyscf
    from scipy import linalg
    from pyscf import gto,scf,lib
    from pyscf.grad import uhf as gu
    from pyscf.solvent.grad import pcm as gp
    from pyscf.solvent import pcm,_attach_solvent as at
    pins=((pcm,eq.PCM_SHA),(scf.hf,optical.st.HF_SHA),(scf.uhf,optical.st.UHF_SHA),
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
        f=m.nuc_grad_method();G=f.kernel()
        require(isinstance(f,gp.WithSolventGrad) and G.shape==(3,3) and np.isfinite(G).all()
                and ma(G-f.de_solute-f.de_solvent)<=2e-9 and p.equilibrium_solvation and not p.frozen and p.eps==ep,
                "analytic nuclear gradient lacks equilibrium moving-cavity component")
        return dict(geometry_sha256=_digest(ats),density_sha256=_digest(dm.tolist()),surface_sha256=_digest(optical.closed.base._surface(p)),
              energy_hartree=float(m.e_tot),static_half_energy_ha=float(E0),s2=float(m.spin_square()[0]),orbital_residual=stat,
              occupied_overlap=ov,gradient=G.tolist(),solute_gradient=f.de_solute.tolist(),solvent_gradient=f.de_solvent.tolist()),(mol,occ(m),dm),p.surface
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
    return verify(t,dict(header(t),center=center,cartesian_certificates=[c[0] for c in cert],samples=rows,raw_cartesian_hessians=[d.tolist() for d in Ds],
                         hessian=H.tolist(),checks=limits,internal_projector=P.tolist(),modes=lines))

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


def run(task, *, pyscf_python=None, timeout=150):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "equilibrium UHF C-PCM vibrations response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-cpcm-vibrations-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "equilibrium UHF C-PCM vibrations response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 384*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UHF result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uhf-cpcm-vibrations command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
