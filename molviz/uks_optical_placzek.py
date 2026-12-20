"""UKS fast optical C-PCM directional Placzek tensor; optionally link an actual computed mode."""
from __future__ import annotations
import math,os,subprocess,sys,tempfile
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uks_cpcm_dynamic_alpha as el,uks_cpcm_vibrations as vib,uhf_optical_placzek as mathref
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES
UHFAlphaError,require=el.UHFAlphaError,el.require
INPUT="molviz.uks-noneq-optical-cpcm-placzek-task/1"
OUTPUT="molviz.uks-noneq-optical-cpcm-placzek-result/1"
F=(*el._FIN,*el._CAV,"epsilon_static","epsilon_optical")
FRAC=.64
REL,ABS=3e-5,3e-6
MODEL="real-collinear SVWN/PBE full spin-coupled adiabatic TDDFT + fast optical SWIG C-PCM solute response"
shift=mathref.shift_atoms

def etask(t,atoms=None):
    v={k:t[k] for k in F}
    if atoms is not None:v["atoms"]=atoms
    return el.normalize(dict(schema=el.INPUT,**v,photon_energies_hartree=[t["laser_energy_hartree"]]))

def vtask(t,h):
    return vib.normalize(dict(schema=vib.INPUT,**{k:t[k] for k in (*vib.FIELDS,"epsilon_static","masses_amu")},cartesian_step_bohr=h))

def normalize(t):
    require(_keys(t,("schema",*F,"laser_energy_hartree","masses_amu","directions","computed_mode","finest_step_bohr_sqrt_amu")) and t["schema"]==INPUT,
            "expected explicit solvent UKS optical Placzek task with supplied directions or one computed mode","E_USAGE")
    e=etask(t);eps=e["photon_energies_hartree"][0];m=t["masses_amu"];d=t["directions"];v=t["computed_mode"];h=t["finest_step_bohr_sqrt_amu"]
    require(len(e["atoms"])==3 and e["grid"]=="R35-L110" and 1e-5<=eps and _vector(m,3) and all(.8<=x<=30 for x in m)
            and _finite(h) and .001<=h<=.009 and type(d) is list,
            "need a positive laser frequency, bent neutral open-shell triatomic, explicit masses, R35-L110 and finest step in [.001,.009]","E_USAGE")
    n=dict(schema=INPUT,**{k:e[k] for k in F},laser_energy_hartree=eps,masses_amu=list(map(float,m)),
           directions=[],computed_mode=None,finest_step_bohr_sqrt_amu=float(h))
    if v is None:
        require(1<=len(d)<=2,"supply one or two normalized internal directions, or one computed mode","E_USAGE")
        vtask(n,.0012)   # shape and method scope only; no vibrational computation.
        for w in d:
            require(type(w) is list and len(w)==3 and all(_vector(x,3) for x in w) and max(mathref.internal_direction(n,w))<=2e-8,
                    "direction must be normalized and internally mass-weighted, with no rigid translation or rotation","E_USAGE")
            n["directions"].append([list(map(float,x)) for x in w])
    else:
        require(not d and _keys(v,("ordinal","cartesian_step_bohr")) and type(v["ordinal"]) is int and 1<=v["ordinal"]<=3,
                "computed mode requires ordinal 1–3 and no supplied direction","E_USAGE")
        q=vtask(n,v["cartesian_step_bohr"])
        n["computed_mode"]=dict(ordinal=v["ordinal"],cartesian_step_bohr=q["cartesian_step_bohr"])
    return n

def header(t):
    return dict(schema=OUTPUT,task_sha256=_digest(t),method=MODEL,xc=t["xc"],xc_grid=t["grid"],
        field_coupling=el.FIELD,laser_energy_hartree=t["laser_energy_hartree"],epsilon_static=t["epsilon_static"],
        epsilon_optical=t["epsilon_optical"],reconverged_static_reference_at_each_geometry=True,
        harmonic_frequencies_computed=t["computed_mode"] is not None,
        observable="nonresonant solute-only projected electric-dipole Placzek activity; not observed intensity",
        spectral_guard_fraction=FRAC,branch_overlap_floor=.98,minimum_linked_reference_overlap=.9999,
        scope="full SWIG topology interval, sampled (not continuous) electronic branch and pole checks; no resonance or line profile",
        displacement="R_i(Q)=R_i(0)+Q*u_i/sqrt(m_i/amu), in bohr with mass-weighted internal unit vector",
        derivative_units="(e^2 a0^2 / Eh) / (a0 sqrt(amu))",activity_units="squared derivative units: 45 iso^2 + 7 anisotropy")

AZ=("Q_bohr_sqrt_amu","geometry_sha256","ground_density_sha256","ground_energy_hartree","first_optical_pole_ha",
    "stable_cross_geometry_occupied_overlap","q_slow_frozen_l2","q_fast_ground_l2","surface_sha256","topology_sha256",
    "alpha_au","xc_grid_sha256","real_optical_curvature_min_ha","cross_spin_fxc_max_ha","static_half_interaction_hartree","s2_ks")
TP=("angular_patch_labels","topology_sha256","max_abs_Q_bohr_sqrt_amu","minimum_retained_weight_switch",
    "max_omitted_weight_switch","minimum_retained_distance_from_switch_one")
DIREC=("direction_index","normalized_mass_weighted_vector","topology_certificate","signed_samples","derivative_tensors_by_step",
       "fine_richardson_tensor","coarse_richardson_tensor","finest_step_discrepancy","richardson_pair_discrepancy",
       "isotropic_derivative","anisotropy_squared","projected_placzek_activity")

def verify(t,out):
    import numpy as np
    H=header(t);require(_keys(out,(*H,"reference","projected_directions","linked_mode")) and
             all(_json(out[k])==_json(v) for k,v in H.items()),"wrong UKS optical Placzek model or input receipt")
    near=lambda a,b:math.isclose(a,b,abs_tol=3e-9,rel_tol=5e-10)
    sha=lambda x:type(x) is str and len(x)==64 and not (set(x)-set("0123456789abcdef"))
    mat=lambda x:type(x) is list and len(x)==3 and all(_vector(v,3) for v in x) and all(near(x[i][j],x[j][i]) for i in range(3) for j in range(3))
    ma=lambda x:float(np.max(abs(x),initial=0.))
    sq=(t["multiplicity"]**2-1)/4.;om=t["laser_energy_hartree"];h=t["finest_step_bohr_sqrt_amu"]
    def sample(q,Q,ats):
        require(_keys(q,AZ) and all(_finite(q[AZ[k]]) for k in (0,3,4,5,6,7,12,13,14,15)) and q[AZ[0]]==Q
          and all(sha(q[AZ[k]]) for k in (1,2,8,9,11)) and q[AZ[1]]==_digest(ats) and mat(q[AZ[10]])
          and om<=FRAC*q[AZ[4]] and .98<=q[AZ[5]]<=1+1e-8 and q[AZ[6]]>=0. and q[AZ[7]]>=0.
          and q[AZ[12]]>=el.MIN_EIG and q[AZ[13]]>0. and q[AZ[14]]<=1e-9 and -1e-6<=q[AZ[15]]-sq<=.2,
          "sample lacks verified geometry, stable spin fxc or safe optical pole")
        if t["epsilon_optical"]==1.:
            require(q[AZ[7]]<=1e-10,"unit optical dielectric cannot have a fast surface charge")
        if t["epsilon_optical"]==t["epsilon_static"]:
            require(q[AZ[6]]<=1e-10,"matched dielectrics cannot have a slow surface charge")
    C=out["reference"];sample(C,0.,t["atoms"])
    v=t["computed_mode"];L=out["linked_mode"]
    if v is None:
        require(L is None,"supplied directions do not have calculated frequencies")
        ds=t["directions"]
    else:
        n=v["ordinal"]
        require(_keys(L,("ordinal","frequency_cm1","stationary_vibrations","occupied_overlap")) and L["ordinal"]==n
                and _finite(L["occupied_overlap"]) and .9999<=L["occupied_overlap"]<=1+1e-8,
                "linked mode not backed by the same occupied minimum")
        q=vib.verify(vtask(t,v["cartesian_step_bohr"]),L["stationary_vibrations"]);b=q["center"];mode=q["modes"][n-1]
        require(mode["frequency_cm1"]==L["frequency_cm1"] and b["geometry_sha256"]==C["geometry_sha256"]
                and b["topology_sha256"]==C["topology_sha256"] and abs(b["energy_hartree"]-C[AZ[3]])<=2e-8
                and abs(b["static_half_energy_ha"]-C[AZ[14]])<=2e-8 and abs(b["s2"]-C[AZ[15]])<=2e-7,
                "mode and optical reference do not share the stationary static model")
        ds=[mode["mass_weighted_direction"]]
    D=out["projected_directions"]
    require(type(D) is list and len(D)==len(ds),"missing optical derivative directions")
    for j,(v,q) in enumerate(zip(ds,D)):
        require(_keys(q,DIREC) and q[DIREC[0]]==j and q[DIREC[1]]==v,"wrong signed Cartesian projection")
        c=q[DIREC[2]]
        require(_keys(c,TP) and type(c[TP[0]]) is list and len(c[TP[0]])==3 and all(type(x) is list and
            x==sorted(set(x)) and all(type(i) is int and 0<=i<t["lebedev_points"] for i in x) for x in c[TP[0]])
            and c[TP[1]]==_digest(c[TP[0]])==C["topology_sha256"] and all(_finite(c[i]) for i in TP[2:])
            and c[TP[2]]==4*h and c[TP[3]]>4e-16 and 0<=c[TP[4]]<.25e-16 and c[TP[5]]>0,
            "whole signed interval SWIG cavity proof missing")
        N=q[DIREC[3]];T=q[DIREC[4]]
        require(type(N) is list and len(N)==6 and type(T) is list and len(T)==3 and all(mat(x) for x in T)
             and len({C[AZ[11]],*(x[AZ[11]] for x in N)})==7,"incomplete signed pairs or reused displaced XC grid")
        for i,g in enumerate((h,2*h,4*h)):
            a,b=N[2*i:2*i+2];sample(a,-g,shift(t,v,-g));sample(b,g,shift(t,v,g))
            require(a["topology_sha256"]==b["topology_sha256"]==c[TP[1]]
                    and ma(np.array(T[i])-(np.array(b["alpha_au"])-np.array(a["alpha_au"]))/(2*g))<=3e-9,
                    "signed derivative fails polarizability pair closure")
        L0,R0=q[DIREC[5]],q[DIREC[6]]
        require(mat(L0) and mat(R0),"unqualified extrapolated tensor")
        a,b,c=map(np.array,T);X,Y=(4*a-b)/3,(4*b-c)/3
        e,f=ma(X-Y),ma(X-a);lim=ABS+REL*max(1.,ma(X))
        require(ma(X-L0)<=3e-9 and ma(Y-R0)<=3e-9 and e<=lim and f<=4*lim
                and all(_finite(q[k]) for k in DIREC[7:]) and near(q[DIREC[7]],f) and near(q[DIREC[8]],e)
                and all(near(q[k],b) for k,b in zip(DIREC[9:],mathref.effects(L0))),
                "Richardson convergence or isotropic/anisotropy/activity closure failed")
    return out

def solve(t):
    import numpy as np
    from scipy import linalg
    from pyscf import gto
    link=t["computed_mode"];vr=None
    if link is not None:
        vr,vgeom=vib.solve(vtask(t,link["cartesian_step_bohr"]),_return_link_reference=True)
        mode=vr["modes"][link["ordinal"]-1]
        d=[mode["mass_weighted_direction"]]
    else:d=t["directions"]
    proofs=[mathref.certificate(t,u) for u in d]
    e,geom=el.solve(etask(t),_return_placzek_geometry_primitives=True)
    ma=lambda x:float(np.max(abs(x),initial=0.))
    def overlap(m0,C0,m1,C1):
        S=gto.intor_cross("int1e_ovlp",m0,m1)
        return min(float(linalg.svdvals(x.T@S@y)[-1]) for x,y in zip(C0,C1))
    if link is None:L=None
    else:
        ov=overlap(vgeom[0],vgeom[1],geom[0],geom[1])
        require(.9999<=ov<=1+1e-8,"stationary vibration restart and optical static reference disagree","E_NOCONV")
        L=dict(ordinal=link["ordinal"],frequency_cm1=mode["frequency_cm1"],stationary_vibrations=vr,occupied_overlap=ov)
    def sample(s,g,p,w,Q,ats):
        mol,C,seg=g;labels=p["angular_patch_labels"]
        require(len(seg["gslice_by_atom"])==len(labels) and all(np.array_equal(seg["norm_vec"][a:b],w[il])
                for (a,b),il in zip(seg["gslice_by_atom"],labels)),"actual kept SWIG angular labels disagree","E_NOCONV")
        pole=float(s["frequency_poles_ha"][0]);om=t["laser_energy_hartree"]
        require(om<=FRAC*pole,("central" if Q==0 else "displaced")+" sample laser above certified UKS optical pole fraction","E_USAGE")
        ov=overlap(geom[0],geom[1],mol,C)
        require(.98<=ov<=1+1e-8,"displaced geometry left the static occupied UKS branch","E_NOCONV")
        a=s["pcm"];h=s["stability"]
        return dict(zip(AZ,(Q,_digest(ats),s["ground_density_sha256"],s["energy_hartree"],pole,ov,float(np.linalg.norm(a["q_slow_frozen"])),
                    float(np.linalg.norm(a["q_fast_at_ground"])),a["surface_sha256"],p["topology_sha256"],s["tensors"][0]["alpha_au"],
                    s["quadrature"]["grid_sha256"],h["real_optical_ha"][0],s["spin_xc"]["opposite_spin_max_fxc_ha"],
                    a["equilibrium_half_interaction_hartree"],s["s2"])))
    r=sample(e,geom,*proofs[0],0.,t["atoms"]);all_D=[];h=t["finest_step_bohr_sqrt_amu"]
    for j,(u,(p,w)) in enumerate(zip(d,proofs)):
        require(p["topology_sha256"]==r["topology_sha256"],"directions do not share the static central cavity","E_NOCONV")
        signed=[];D=[]
        for h0 in (h,2*h,4*h):
            for z in (-h0,h0):
                ats=shift(t,u,z);a,g=el.solve(etask(t,ats),_return_placzek_geometry_primitives=True)
                signed.append(sample(a,g,p,w,z,ats))
            D.append((np.array(signed[-1]["alpha_au"])-np.array(signed[-2]["alpha_au"]))/(2*h0))
        X,Y=(4*D[0]-D[1])/3,(4*D[1]-D[2])/3
        f,k=ma(X-D[0]),ma(X-Y);tol=ABS+REL*max(1.,ma(X))
        require(k<=tol and f<=4*tol,"physical signed displacements do not pass limiting derivative convergence","E_NOCONV")
        all_D.append(dict(zip(DIREC,(j,u,p,signed,[a.tolist() for a in D],X.tolist(),Y.tolist(),f,k,*mathref.effects(X.tolist())))))
    return verify(t,dict(header(t),reference=r,projected_directions=all_D,linked_mode=L))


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


def run(task, *, pyscf_python=None, timeout=330):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 420,
            "projected UKS optical Placzek response is Linux CPU only, timeout 1–420 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uks-optical-placzek-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "projected UKS optical Placzek response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 640*1024, private=True)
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
        raise SystemExit("use the molviz uks-optical-placzek command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
