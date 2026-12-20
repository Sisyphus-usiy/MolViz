"""Projected nonresonant UHF/C-PCM optical Placzek tensor derivatives; no computed vibration frequencies."""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uhf_cpcm_dynamic_alpha as response
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uhf-noneq-optical-cpcm-projected-placzek-task/1"
OUTPUT="molviz.uhf-noneq-optical-cpcm-projected-placzek-result/1"
MODEL="UHF/TDHF equilibrium-at-each-geometry fixed-SWIG fast optical C-PCM projected solute Placzek"
FIELDS=(*response._FIN,*response._CAV,"epsilon_static","epsilon_optical")
UHFAlphaError,require=response.UHFAlphaError,response.require
FRAC=.64
SWITCH_TOL=1e-16
GEN_GRID_SHA="98e2f5549e0d81529cd5001f08e4773aceaa67049848f9cde6208625dccd4d51"
CONV_REL=3e-5
CONV_ABS=3e-6

def response_task(t,atoms=None):
    return dict(schema=response.INPUT,**{k:t[k] for k in FIELDS if k!="atoms"},
                atoms=t["atoms"] if atoms is None else atoms,photon_energies_hartree=[t["laser_energy_hartree"]])

def internal_direction(t,u):
    m=t["masses_amu"];coords=[[v/response.BOHR_A for v in a["position_angstrom"]] for a in t["atoms"]]
    N=len(m);sum_m=math.fsum(m);cm=[math.fsum(m[j]*coords[j][k] for j in range(N))/sum_m for k in range(3)]
    ts=[math.fsum(math.sqrt(A)*v[k] for A,v in zip(m,u)) for k in range(3)]
    ls=[]
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        ls.append(math.fsum(math.sqrt(A)*((r[i]-cm[i])*v[j]-(r[j]-cm[j])*v[i]) for A,v,r in zip(m,u,coords)))
    gyr=math.sqrt(math.fsum(A*math.fsum((x-X)**2 for x,X in zip(r,cm)) for A,r in zip(m,coords)))
    return abs(math.fsum(x*x for v in u for x in v)-1.),max(map(abs,ts))/math.sqrt(sum_m),max(map(abs,ls))/max(gyr,1e-12)

def normalize(t):
    require(_keys(t,("schema",*FIELDS,"laser_energy_hartree","masses_amu","directions","finest_step_bohr_sqrt_amu"))
            and t["schema"]==INPUT,"expected normalized supplied mass-weighted internal directions, not frequencies", "E_USAGE")
    v=response.normalize(response_task(t)); N=len(v["atoms"])
    m=t["masses_amu"];dirs=t["directions"];steps=t["finest_step_bohr_sqrt_amu"]
    require(2<=N<=4 and _vector(m,N) and all(.8<=v<=30. for v in m)
            and type(dirs) is list and 1<=len(dirs)<=2 and _finite(steps) and .001<=steps<=.009,
            "need 2–4 centres, bounded explicit masses, 1–2 supplied directions, and finest step in [.001,.009] bohr sqrt(amu)",
            "E_USAGE")
    n=dict(schema=INPUT,**{k:v[k] for k in FIELDS},laser_energy_hartree=v["photon_energies_hartree"][0],
           masses_amu=list(map(float,m)),directions=[],finest_step_bohr_sqrt_amu=float(steps))
    for d in dirs:
        require(type(d) is list and len(d)==N and all(_vector(v,3) for v in d)
                and max(internal_direction(n,d))<=2e-8,
                "direction must be mass-weighted unit norm, internal, and orthogonal to rigid translations and rotations",
                "E_USAGE")
        n["directions"].append([list(map(float,v)) for v in d])
    return n

def header(t):
    return dict(schema=OUTPUT,task_sha256=_digest(t),method=MODEL,
       field_coupling=response.FIELD,laser_energy_hartree=t["laser_energy_hartree"],
       epsilon_static=t["epsilon_static"],epsilon_optical=t["epsilon_optical"],
       separate_geometry_equilibration=True,harmonic_frequencies_computed=False,
       coordinate_convention="R_i(Q)=R_i(0)+Q*u_i/sqrt(m_i/amu), in bohr; fixed input laboratory frame with internal mass-weighted unit directions",
       derivative_units="(e^2 a0^2 / Eh) / (a0 sqrt(amu))",activity_units="squared derivative units; Placzek 45 isotropic^2+7 anisotropic^2",
       cavity_convention="SWIG geometry-specific cavity fixed during optical response; same kept angular patch IDs and no retained switching knot over full signed displacement interval",
       spectral_guard_fraction=FRAC,branch_overlap_floor=.98)

def shift_atoms(t,u,h):
    return [dict(symbol=a["symbol"],position_angstrom=[x+h*response.BOHR_A*q/math.sqrt(m) for x,q in zip(a["position_angstrom"],v)])
            for a,v,m in zip(t["atoms"],u,t["masses_amu"])]

def certificate(t,u):
    """Geometric interval proof: exact quadratic extrema on every center-to-patch line."""
    import numpy as np
    from pyscf.dft import gen_grid
    from pyscf.solvent import pcm
    require(hashlib.sha256(Path(gen_grid.__file__).read_bytes()).hexdigest()==GEN_GRID_SHA
            and hashlib.sha256(Path(pcm.__file__).read_bytes()).hexdigest()==response.eq.PCM_SHA,
            "pinned stock SWIG/Lebedev backend required","E_ENGINE_MISSING")
    ang=gen_grid.MakeAngularGrid(t["lebedev_points"]);N=len(t["atoms"])
    w=ang[:,3]*(4*np.pi);r=np.array([t["radii_angstrom"][x["symbol"]]/response.BOHR_A for x in t["atoms"]])
    Rs=r*np.sqrt(14./len(ang));c=r-(.5+r/Rs-np.sqrt((r/Rs)**2-1/28))*Rs
    R=np.array([x["position_angstrom"] for x in t["atoms"]])/response.BOHR_A
    dq=np.array(u)/np.sqrt(t["masses_amu"])[:,None]
    h=4*t["finest_step_bohr_sqrt_amu"]; angular_ids=[]
    retained_lo=float("inf");discarded_hi=0.;minimum_knot=float("inf")
    def g(x):
        v=np.clip(x,0.,1.);return v**3*(10+v*(-15+6*v))
    for i in range(N):
        xd=R[i]+r[i]*ang[:,:3]
        relative=xd[:,None,:]-R[None,:,:]
        vel=dq[i]-dq
        A=(relative*relative).sum(axis=2)
        B=(relative*vel[None,:,:]).sum(axis=2);C=(vel*vel).sum(axis=1)
        cp=np.divide(-B,C[None,:],out=np.zeros_like(B),where=C[None,:]>0);cp=np.clip(cp,-h,h)
        low=A+2*B*cp+C[None,:]*cp**2
        high=A+2*abs(B)*h+C[None,:]*h**2
        lo=(np.sqrt(np.maximum(low,0.))-c)/Rs
        hi=(np.sqrt(np.maximum(high,0.))-c)/Rs
        # Bounds padded against double arithmetic at both cutoff surfaces.
        lo-=2e-12;hi+=2e-12
        lo[:,i]=hi[:,i]=2.
        # The backend clips individual d<1e-8. For retained lower bounds
        # preserve the clip explicitly; upper bound without clip is safe.
        low=w*np.prod(g(np.where(lo<1e-8,0.,lo)),axis=1)
        high=w*np.prod(g(hi),axis=1)
        kept=low>4*SWITCH_TOL;dropped=high<.25*SWITCH_TOL
        require(np.all(kept|dropped),"SWIG active angular patch topology not certified over full signed displacement interval","E_NOCONV")
        # Once topology is fixed, no retained patch should cross clipping / polynomial knots.
        knots=np.minimum(abs(lo-1.),abs(hi-1.))
        crossing=(lo<=1.) & (hi>=1.)
        require(not np.any(crossing[kept]),"retained SWIG angular switching knot crossed along signed displacement","E_NOCONV")
        if kept.any():
            retained_lo=min(retained_lo,float(low[kept].min()))
            minimum_knot=min(minimum_knot,float(knots[kept].min()))
        if dropped.any():discarded_hi=max(discarded_hi,float(high[dropped].max()))
        angular_ids.append(np.flatnonzero(kept).tolist())
    require(math.isfinite(retained_lo) and math.isfinite(minimum_knot),"no certified retained SWIG patches","E_NOCONV")
    return dict(angular_patch_labels=angular_ids,topology_sha256=_digest(angular_ids),max_abs_Q_bohr_sqrt_amu=h,
                minimum_retained_weight_switch=retained_lo,max_omitted_weight_switch=discarded_hi,
                minimum_retained_distance_from_switch_one=minimum_knot),ang[:,:3]

def effects(x):
    i=sum(x[k][k] for k in range(3))/3.
    g=.5*((x[0][0]-x[1][1])**2+(x[1][1]-x[2][2])**2+(x[2][2]-x[0][0])**2)
    g+=3*(x[0][1]**2+x[0][2]**2+x[1][2]**2)
    return i,g,45*i*i+7*g

def verify(t,out):
    h=header(t)
    require(_keys(out,(*h,"reference","projected_directions")) and all(_json(out[k])==_json(v) for k,v in h.items()),
            "Placzek scope, fixed-frame convention or request mismatch")
    ds=out["projected_directions"]
    require(type(ds) is list and len(ds)==len(t["directions"]),"wrong number of supplied directions")
    cutoff=FRAC; laser=t["laser_energy_hartree"];h0=t["finest_step_bohr_sqrt_amu"]
    near=lambda a,b:math.isclose(a,b,rel_tol=5e-10,abs_tol=3e-9)
    digest=lambda x:type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
    def mat(x):
        return type(x) is list and len(x)==3 and all(_vector(row,3) for row in x) and all(
                 near(x[i][j],x[j][i]) for i in range(3) for j in range(3))
    def record(v,Q):
        keys=("Q_bohr_sqrt_amu","geometry_sha256","ground_density_sha256","ground_energy_hartree","first_optical_pole_ha",
              "stable_cross_geometry_occupied_overlap","q_slow_frozen_l2","q_fast_ground_l2","surface_sha256","topology_sha256","alpha_au")
        require(_keys(v,keys) and _finite(v[keys[0]]) and v[keys[0]]==Q and
            all(digest(v[k]) for k in (keys[1],keys[2],keys[8],keys[9]))
            and all(_finite(v[k]) for k in keys[3:8]) and v[keys[4]]>0.
            and laser<=cutoff*v[keys[4]] and .98<=v[keys[5]]<=1+1e-8
            and all(0<=v[k] for k in keys[6:8]) and mat(v["alpha_au"]),"invalid sampled optical receipt, stability or laser cutoff")
        if t["epsilon_optical"]==1:
            require(v["q_fast_ground_l2"]<=1e-10,"vacuum optical channel cannot have fast charge")
        if t["epsilon_optical"]==t["epsilon_static"]:
            require(v["q_slow_frozen_l2"]<=1e-10,"equal optical/static dielectric has no slow charge")
    b=out["reference"];record(b,0.)
    require(b["geometry_sha256"]==_digest(t["atoms"]),"invalid zero-displacement lab geometry")
    for i, (u,d) in enumerate(zip(t["directions"],ds)):
        keys=("direction_index","normalized_mass_weighted_vector","topology_certificate","signed_samples","derivative_tensors_by_step",
              "fine_richardson_tensor","coarse_richardson_tensor","finest_step_discrepancy","richardson_pair_discrepancy",
              "isotropic_derivative","anisotropy_squared","projected_placzek_activity")
        require(_keys(d,keys) and d["direction_index"]==i and d[keys[1]]==u,"wrong supplied displacement direction")
        c=d[keys[2]];ck=("angular_patch_labels","topology_sha256","max_abs_Q_bohr_sqrt_amu","minimum_retained_weight_switch",
            "max_omitted_weight_switch","minimum_retained_distance_from_switch_one")
        require(_keys(c,ck) and type(c[ck[0]]) is list and len(c[ck[0]])==len(t["atoms"])
            and all(type(x) is list and len(set(x))==len(x) and x==sorted(x) and
                all(type(j) is int and 0<=j<t["lebedev_points"] for j in x) for x in c[ck[0]])
            and c[ck[1]]==_digest(c[ck[0]])==b["topology_sha256"]
            and all(_finite(c[k]) for k in ck[2:]) and c[ck[2]]==4*h0 and c[ck[3]]>4*SWITCH_TOL
            and 0<=c[ck[4]]<.25*SWITCH_TOL and c[ck[5]]>0.,"invalid full cavity topology certificate")
        S=d["signed_samples"];T=d["derivative_tensors_by_step"]
        require(type(S) is list and len(S)==6 and type(T) is list and len(T)==3 and all(mat(v) for v in T),
            "missing exact paired displacements or derivative tensors")
        for k,s in enumerate((h0,2*h0,4*h0)):
            L,R=S[2*k:2*k+2]
            record(L,-s); record(R,s)
            for v,Q in ((L,-s),(R,s)):
                require(v["geometry_sha256"]==_digest(shift_atoms(t,u,Q)) and v["topology_sha256"]==c[ck[1]],
                        "wrong signed geometry or angular topology")
            require(all(near(T[k][a][b0],(R["alpha_au"][a][b0]-L["alpha_au"][a][b0])/(2*s))
                        for a in range(3) for b0 in range(3)),"first derivative not reconstructed")
        X,Y=d["fine_richardson_tensor"],d["coarse_richardson_tensor"]
        require(mat(X) and mat(Y),"wrong derivative tensor")
        for a in range(3):
            for b0 in range(3):
                for k,M in enumerate((X,Y)):
                    require(near(M[a][b0],(4*T[k][a][b0]-T[k+1][a][b0])/3),"Richardson tensor inconsistent")
        mb=max(abs(v) for row in X for v in row);cut=CONV_ABS+CONV_REL*max(1.,mb)
        e=max(abs(X[i][j]-Y[i][j]) for i in range(3) for j in range(3))
        q=max(abs(X[i][j]-T[0][i][j]) for i in range(3) for j in range(3))
        require(e<=cut and q<=4*cut and _finite(d["richardson_pair_discrepancy"])
            and _finite(d["finest_step_discrepancy"]) and near(e,d["richardson_pair_discrepancy"])
            and near(q,d["finest_step_discrepancy"]),"step convergence uncertified")
        for k,v in zip(keys[-3:],effects(X)):
            require(_finite(d[k]) and near(d[k],v),"wrong projected Placzek invariants or activity")
    return out

def solve(t):
    import numpy as np
    from scipy import linalg
    from pyscf import gto
    proofs=[certificate(t,u) for u in t["directions"]]
    omega=t["laser_energy_hartree"]
    zero,geom0=response.solve(response_task(t),_return_placzek_geometry_primitives=True)
    def sample(s,g,top,grid,q,ats,is_zero=False):
        mol,Co,seg=g;labels=top["angular_patch_labels"]
        require(len(seg["gslice_by_atom"])==len(labels) and all(np.array_equal(seg["norm_vec"][a:b],grid[q0]) for
                   (a,b),q0 in zip(seg["gslice_by_atom"],labels)),"actual SWIG kept angular labels differ from certified topology","E_NOCONV")
        pole=float(s["frequency_poles_ha"][0]);C0,ref=geom0[0],geom0[1]
        require(omega<=FRAC*pole,("central" if is_zero else "displaced")+" sample laser above certified optical pole fraction","E_USAGE")
        cross=gto.intor_cross("int1e_ovlp",C0,mol)
        ov=min(float(linalg.svdvals(A.T@cross@B)[-1]) for A,B in zip(ref,Co) if A.shape[1])
        require(.98<=ov<=1+1e-8,"displaced geometry left the tracked occupied branch","E_NOCONV")
        c=s["pcm"]
        return dict(Q_bohr_sqrt_amu=q,geometry_sha256=_digest(ats),ground_density_sha256=s["ground_density_sha256"],
            ground_energy_hartree=s["energy_hartree"],first_optical_pole_ha=pole,
            stable_cross_geometry_occupied_overlap=ov,q_slow_frozen_l2=float(np.linalg.norm(c["q_slow_frozen"])),
            q_fast_ground_l2=float(np.linalg.norm(c["q_fast_at_ground"])),surface_sha256=c["surface_sha256"],
            topology_sha256=top["topology_sha256"],alpha_au=s["tensors"][0]["alpha_au"])
    zero_receipt=sample(zero,geom0,*proofs[0],0.,t["atoms"],True)
    outputs=[];h=t["finest_step_bohr_sqrt_amu"];ma=lambda x:float(np.max(abs(x),initial=0))
    for q,(u,(top,grid)) in enumerate(zip(t["directions"],proofs)):
        require(top["topology_sha256"]==zero_receipt["topology_sha256"],"directions do not share the same central cavity labels","E_NOCONV")
        all_samples=[];D=[]
        for step in (h,2*h,4*h):
            A=[]
            for sign in (-1.,1.):
                dq=sign*step;ats=shift_atoms(t,u,dq)
                s,g=response.solve(response_task(t,ats),_return_placzek_geometry_primitives=True)
                rr=sample(s,g,top,grid,dq,ats);all_samples.append(rr);A.append(np.array(rr["alpha_au"]))
            D.append((A[1]-A[0])/(2*step))
        X,Y=(4*D[0]-D[1])/3,(4*D[1]-D[2])/3
        a,b=ma(X-Y),ma(X-D[0]);tol=CONV_ABS+CONV_REL*max(1.,ma(X))
        require(a<=tol and b<=4*tol,"signed finite differences failed Richardson/step-convergence guards","E_NOCONV")
        iso,an,activity=effects(X.tolist())
        outputs.append(dict(direction_index=q,normalized_mass_weighted_vector=u,topology_certificate=top,
              signed_samples=all_samples,derivative_tensors_by_step=[x.tolist() for x in D],fine_richardson_tensor=X.tolist(),
              coarse_richardson_tensor=Y.tolist(),finest_step_discrepancy=b,richardson_pair_discrepancy=a,
              isotropic_derivative=iso,anisotropy_squared=an,projected_placzek_activity=activity))
    return verify(t,dict(header(t),reference=zero_receipt,projected_directions=outputs))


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


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "projected UHF optical Placzek response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-optical-placzek-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "projected UHF optical Placzek response worker timed out") from None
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
        raise SystemExit("use the molviz uhf-optical-placzek command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
