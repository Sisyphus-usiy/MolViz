"""Local fixed-cell k-mesh ionic relaxation on all internal Cartesian directions."""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if __package__:
    from . import pbc_kmesh_phonons as K
else:
    _sp=importlib.util.spec_from_file_location("_periodic_bloch",Path(__file__).with_name("pbc_kmesh_phonons.py"))
    K=importlib.util.module_from_spec(_sp);_sp.loader.exec_module(K)
G=K.G;C=K.C
PBCError=C.PBCError
ck=K.ck
TASK="molviz.pbc-pbe-kmesh-ionic-relax/1"
RESULT="molviz.pbc-pbe-kmesh-ionic-relax-result/1"
MODEL="PBE/GTH-SZV/FFTDF UniformGrids, explicit 2-point electronic mesh; fixed cell, all internal Cartesian tangent directions"
TOL=dict(full_cartesian=2e-5,internal_cartesian=1.1e-5,net_translation=3e-5,displacement_limit_bohr=.18,
         stable_fold_bands=5e-7,fold_center_energy=3e-8,fold_signed_gradient=2e-6,
         fold_endpoint_min_curvature=.15,grid_heldout_full_gradient=8.e-5,grid_heldout_gradient_change=5.e-5)
ARM=1.e-4
H=.008
SHIFT=(.37,.41,.19)
OP_KEYS={"schema","max_steps","max_trials","trust_radius_bohr","image_shifts"}


class RelaxError(PBCError):
    def __init__(self,code,msg,diagnostics=None):
        super().__init__(code,msg);self.diagnostics=diagnostics


def _kmodel(t):
    b={k:v for k,v in t.items() if k not in OP_KEYS}
    b.update(schema=K.TASK,nuclear_q=[0.,0.,0.])
    return K.normalize(b)


def normalize(t):
    ck(type(t) is dict and t.get("schema")==TASK and OP_KEYS<=set(t) and "nuclear_q" not in t,
       "use the explicit fixed-cell ionic relaxation schema","E_USAGE")
    b=_kmodel(t);b.pop("nuclear_q")
    ns=t["max_steps"];nt=t["max_trials"];r=t["trust_radius_bohr"];I=t["image_shifts"]
    ck(type(ns) is int and 1<=ns<=12 and type(nt) is int and ns<=nt<=32 and
       type(r) in (float,int) and .010<=r<=.040,"local budget or trust-radius contract invalid","E_USAGE")
    ck(type(I) is list and len(I)==2 and all(type(i) is list and len(i)==3 and all(type(j) is int and -2<=j<=2 for j in i)
       for i in I),"explicit two integer lattice image rows in [-2,2] are required","E_INPUT")
    return dict(b,schema=TASK,max_steps=ns,max_trials=nt,trust_radius_bohr=float(r),image_shifts=I)


def mx(z):return float(abs(z).max())


def space(t):
    import numpy as np
    a=np.asarray(t["cell_vectors_angstrom"])/G.BOHR
    m=np.asarray(t["mass_amu"],dtype=float)
    x=(np.array([v["fractional"] for v in t["atoms"]])+np.array(t["image_shifts"]))@a
    w=2*m/(m.sum());u=np.sqrt(w)
    V=np.vstack((-u[1]*np.eye(3),u[0]*np.eye(3)))/np.linalg.norm(u)
    wmat=np.repeat(1./u,3)
    B=V*wmat[:,None]
    ck(mx(m@B.reshape(2,3,3).transpose(1,0,2))<1e-12,
       "mass-centered Cartesian tangent construction failed","E_COMPUTE")
    return a,np.linalg.inv(a),m,x,B


def _geometry(x,x0,a,ai):
    import numpy as np
    ck(x.shape==(2,3) and np.isfinite(x).all() and np.linalg.norm(x-x0,axis=1).max()<=TOL["displacement_limit_bohr"]+1e-13,
       "trial left the bounded unwrapped local displacement domain")
    d=(x[1]-x[0])@ai;d-=np.rint(d)
    r=min(np.linalg.norm((d+z)@a) for z in ((i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)))
    ck(r>0.70/G.BOHR,"periodic ionic trial approaches a near-image contact")


def _full(r,B):
    import numpy as np
    g=np.asarray(r["state"]["gradient_Ha_per_bohr"])
    return g,B.T@g,mx(g),mx(g.reshape(2,3).sum(axis=0))


def _counts(r,B):
    _,g,full,net=_full(r,B)
    return dict(max_full_cartesian_gradient_Ha_per_bohr=full,max_internal_mass_scaled_gradient_Ha_per_bohr=mx(g),
                raw_translation_force_sum_Ha_per_bohr=net)


def _converged(c):
    return c["max_full_cartesian_gradient_Ha_per_bohr"]<=TOL["full_cartesian"] and c["max_internal_mass_scaled_gradient_Ha_per_bohr"]<=TOL["internal_cartesian"] and c["raw_translation_force_sum_Ha_per_bohr"]<=TOL["net_translation"]


def _direction(g,B,inv,trust):
    import numpy as np
    d=-inv@g
    sz=float(np.linalg.norm((B@d).reshape(2,3),axis=1).max())
    ck(sz>1e-12 and float(g@d)<0,"projected search stalled before the full Cartesian convergence gate")
    return d*min(1.,trust/sz)


def _update(inv,s,y):
    import numpy as np
    I=np.eye(3)
    sy=float(s@y)
    if sy<=1e-6*np.linalg.norm(s)*np.linalg.norm(y) or sy<=1e-12:return I/.75
    Q=I-np.outer(s,y)/sy
    R=Q@inv@Q.T+np.outer(s,s)/sy
    d=np.linalg.eigvalsh(R)
    return R if d.min()>.02 and d.max()<12 and d.max()/d.min()<90 else I/.75


def _trust(tr,i,d,B):
    import numpy as np
    n=float(np.linalg.norm((B@d).reshape(2,3),axis=1).max())
    if i:return max(.007,.75*tr)
    return min(.040,tr*1.25) if n>.8*tr else tr


def _directions():
    import numpy as np
    I=np.eye(3)
    return [(str(i),I[i]) for i in range(3)]+[(str(i)+str(j),(I[i]+I[j])/np.sqrt(2)) for i,j in ((0,1),(0,2),(1,2))]


def solve(t):
    import numpy as np
    t=normalize(t);m0=_kmodel(t);e=K.Engine(m0)
    A,ai,m,start,B=space(t)
    mesh=t["mesh"];refined=t["refined_mesh"]
    def pt(x,native,grid,ref=None,anchor=None):
        _geometry(np.asarray(x),start if anchor is None else anchor,A,ai)
        u,v,r=e.point(x,grid,native,ref)
        return dict(unwrapped_cartesian_bohr=np.asarray(x).tolist(),state=u,model=v),r
    initial,root=pt(start,True,mesh)
    active=initial;pos=start.copy();steps=[];trials=0
    trust=t["trust_radius_bohr"];inv=np.eye(3)/.75
    def fail(kind,msg):
        diag=_counts(active,B);diag.update(reason=kind,accepted_steps=len(steps),trial_evaluations=trials,
                    energy_was_lowered=active["state"]["E_Ha"]<initial["state"]["E_Ha"])
        raise RelaxError("E_NOCONV",msg,diag)
    for counter in range(t["max_steps"]):
        if _converged(_counts(active,B)):break
        _,g,_,_=_full(active,B)
        try:d=_direction(g,B,inv,trust)
        except PBCError:fail("projected_stall_with_full_force","projected search stalled without the full raw Cartesian force passing")
        hist=[];done=False
        for j in range(7):
            if trials>=t["max_trials"]:fail("trial_budget","trial budget reached before full Cartesian force convergence")
            z=d*(.5**j);p=pos+(B@z).reshape(2,3);trials+=1
            try:f,rs=pt(p,True,mesh,root)
            except PBCError as err:
                if err.code!="E_NOCONV":raise
                hist.append(dict(kind="rejected_backend_or_geometry",step_scale=.5**j,reason=str(err)[:300]))
                continue
            E=active["state"]["E_Ha"];En=f["state"]["E_Ha"];slope=float(g@z)
            if En>=E or En>E+ARM*slope:
                hist.append(dict(kind="rejected_armijo",step_scale=.5**j,point=f));continue
            hist.append(dict(kind="accepted_armijo",step_scale=.5**j,point=f));done=True
            steps.append(dict(used_trust_radius_bohr=trust,unscaled_tangent_step=d.tolist(),line_trials=hist))
            root=rs;pos=p;active=f
            gn=_full(active,B)[1];inv=_update(inv,z,gn-g);trust=_trust(trust,j,d,B)
            break
        if not done:fail("line_search","no guarded signed trial passed monotonically decreasing Armijo")
    if not _converged(_counts(active,B)):
        fail("step_budget","step budget reached before full Cartesian force convergence")
    audit={}
    # Reoptimize a fresh same-model doubled supercell, independent of the primary electronic density.
    audit["fold_initial"],initial_fold=pt(start,False,mesh)
    if steps:audit["fold_end"],end=pt(pos,False,mesh)
    else:
        audit["fold_end"]=audit["fold_initial"]
        end=initial_fold
    for key,v in _directions():
        for sign,tag in ((-1.,"m"),(1.,"p")):
            audit[f"e{key}{tag}"],_=pt(pos+sign*H*(B@v).reshape(2,3),False,mesh,end)
    audit["native_refined_endpoint"],_=pt(pos,True,refined)
    delta=(np.array(SHIFT)/mesh)@A;shifted=pos+delta
    lifted=(e.select(shifted,mesh,True)[0],root[1])
    audit["native_offgrid_endpoint"],_=pt(shifted,True,mesh,lifted,start+delta)
    return dict(task_sha256=C._digest(t),pyscf_version=C.PYSCF_VERSION,initial=initial,accepted_steps=steps,audit=audit,tables=e.tables,trials=trials)


def _verify_point(v,t,x,mesh,native,A,ai,tables):
    import numpy as np
    ck(type(v) is dict and set(v)=={"unwrapped_cartesian_bohr","state","model"} and
       np.asarray(v["unwrapped_cartesian_bohr"]).shape==(2,3) and
       mx(np.asarray(v["unwrapped_cartesian_bohr"])-x)<3e-11,"incorrect unwrapped signed position","E_COMPUTE")
    r=v["state"];p=v["model"];model=_kmodel(t)
    G._validate_record(r,K._base(model),("relaxation",x,mesh,native,None))
    ne=sum(C.CORE[q["symbol"]] for q in t["atoms"])
    nb=sum(C._table_ao_count(tables[q["symbol"]]["basis_shells"]) for q in t["atoms"])
    ck(nb==r["nao"],"wrong GTH AO count along ionic path","E_COMPUTE")
    fac=1 if native else 2;N=2 if native else 1;j=t["electronic_kmesh"].index(2)
    a=A.copy();m=list(mesh);k=np.zeros((N,3))
    f=(x@ai)%1;coords=f@a
    if native:k[1,j]=-.5
    else:
        coords=np.vstack((coords,coords+a[j]))
        a[j]*=2;m[j]*=2
    def close(u,w):
        u=np.asarray(u)
        return u.shape==w.shape and np.isfinite(u).all() and mx(u-w)<5e-11
    fields={"engine","actual_mesh","actual_cell_bohr","actual_atom_xyz_bohr","actual_scaled_k","actual_uniform_weights","total_atom_count",
            "actual_nao","total_cell_E_Ha","raw_k_electron_traces","signed_sector_occupied_overlap","actual_orbital_occupations","actual_orbital_eigenvalues_Ha"}
    unfold={"translation_permutation","folded_sector_eigenvalues_Ha","folded_sector_electrons",
            "folded_density_copy_symmetry","folded_fock_copy_symmetry","folded_overlap_copy_symmetry"}
    ck(type(p) is dict and set(p)==(fields if native else fields|unfold) and
       p["engine"]==("primitive-native-KRKS" if native else "doubled-supercell-Gamma-RKS") and
       p["actual_mesh"]==m and p["total_atom_count"]==2*fac and p["actual_nao"]==nb*fac and p["actual_uniform_weights"]==[1/N]*N and
       close(p["actual_cell_bohr"],a) and close(p["actual_atom_xyz_bohr"],coords) and
       close(p["actual_scaled_k"],k) and type(p["total_cell_E_Ha"]) in (int,float) and abs(p["total_cell_E_Ha"]/fac-r["E_Ha"])<1e-13,
       "wrong actual branch/FFT/repeated geometry or energy scale","E_COMPUTE")
    e=np.asarray(p["actual_orbital_eigenvalues_Ha"]);occ=np.asarray(p["actual_orbital_occupations"])
    qs=p["raw_k_electron_traces"];ov=p["signed_sector_occupied_overlap"]
    ck(e.shape==occ.shape==(N,nb*fac) and np.isfinite(e).all() and np.isin(occ,[0,2]).all() and (occ.sum(axis=1)==ne*fac).all()
       and C._numbers(qs,N) and max(abs(v-ne*fac) for v in qs)<G.LIMITS["electron_trace"] and C._numbers(ov,N)
       and all(G.LIMITS["occupied_overlap"]<=p<=1+1e-8 for p in ov)
       and abs(min(ov)-r["occupied_overlap"])<1e-14 and abs((e[occ==0].min()-e[occ==2].max())-r["gap_Ha"])<1e-13,
       "sampled gap/paired Bloch charge/root receipt failed","E_COMPUTE")
    if not native:
        K._fold_checks(p,ne)
        bands=np.asarray(p["folded_sector_eigenvalues_Ha"])
        ck(bands.shape==(2,nb) and np.isfinite(bands).all() and p["translation_permutation"]==list(range(nb,2*nb))+list(range(nb))
           and mx(np.sort(bands.ravel())-np.sort(e.ravel()))<2e-7,"doubled Gamma parity band certificate failed","E_COMPUTE")


def verify(t,q):
    import numpy as np
    A,ai,m,x0,B=space(t);mesh=t["mesh"]
    ck(type(q) is dict and set(q)=={"task_sha256","pyscf_version","initial","accepted_steps","audit","tables","trials"}
       and q["pyscf_version"]==C.PYSCF_VERSION and q["task_sha256"]==C._digest(t),"wrong ionic optimization identity","E_COMPUTE")
    T=q["tables"];S=set(v["symbol"] for v in t["atoms"])
    ck(type(T) is dict and set(T)==S,"missing or extra resolved GTH tables","E_COMPUTE")
    for k,w in T.items():
        ck(type(w) is dict and set(w)=={"basis_name","basis_shells","pseudo_name","pseudo_parameters","table_sha256"}
           and w["basis_name"]==t["basis"][k] and w["pseudo_name"]==t["pseudopotentials"][k]
           and w["table_sha256"]==C._digest([w["basis_shells"],w["pseudo_parameters"]])
           and sum(w["pseudo_parameters"][0])==C.CORE[k],"wrong ionic AO/pseudo provenance","E_COMPUTE")
    init=q["initial"];_verify_point(init,t,x0,mesh,True,A,ai,T);_geometry(x0,x0,A,ai)
    Hinv=np.eye(3)/.75
    tr=t["trust_radius_bohr"];loc=x0.copy();cur=init;trials=0
    sts=q["accepted_steps"];centers=[(m@loc/m.sum()).tolist()]
    ck(type(sts) is list and len(sts)<=t["max_steps"],"unverified optimizer step budget","E_COMPUTE")
    num_cross=0
    nets=[_full(cur,B)[3]]
    for step in sts:
        g=_full(cur,B)[1]
        ck(not _converged(_counts(cur,B)) and type(step) is dict and set(step)=={"used_trust_radius_bohr","unscaled_tangent_step","line_trials"}
          and abs(step["used_trust_radius_bohr"]-tr)<1e-14,"invalid step/trust continuation","E_COMPUTE")
        d=_direction(g,B,Hinv,tr)
        ck(C._numbers(step["unscaled_tangent_step"],3) and mx(np.asarray(step["unscaled_tangent_step"])-d)<3e-12 and
           type(step["line_trials"]) is list and 1<=len(step["line_trials"])<=7,"wrong all-direction BFGS proposal or line budget","E_COMPUTE")
        for j,h in enumerate(step["line_trials"]):
            trials+=1
            s=d*(.5**j);pos=loc+(B@s).reshape(2,3)
            ck(type(h) is dict and h.get("step_scale")==.5**j,"not the declared conservative signed backtrack sequence","E_COMPUTE")
            if h.get("kind")=="rejected_backend_or_geometry":
                ck(j+1<len(step["line_trials"]) and set(h)=={"kind","step_scale","reason"} and
                   isinstance(h["reason"],str),"bad declined signed trial receipt","E_COMPUTE")
                continue
            _geometry(pos,x0,A,ai)
            ck(set(h)=={"kind","step_scale","point"},"missing actual signed evaluation point","E_COMPUTE")
            nxt=h["point"];_verify_point(nxt,t,pos,mesh,True,A,ai,T)
            E=cur["state"]["E_Ha"];En=nxt["state"]["E_Ha"];slope=float(g@s)
            ok=En<E and En<=E+ARM*slope and slope<0
            if j+1<len(step["line_trials"]):
                ck(h["kind"]=="rejected_armijo" and not ok,"claimed rejected trial actually meets the line condition","E_COMPUTE")
                continue
            ck(h["kind"]=="accepted_armijo" and ok,"claimed accepted trial did not lower independently bound energy","E_COMPUTE")
            newg=_full(nxt,B)[1]
            Hinv=_update(Hinv,s,newg-g);tr=_trust(tr,j,d,B)
            num_cross+=int(np.sum(abs(np.floor(pos@ai)-np.floor(loc@ai))))
            loc=pos;cur=nxt
            nets.append(_full(cur,B)[3])
            centers.append((m@loc/m.sum()).tolist())
    ck(type(q["trials"]) is int and q["trials"]==trials and trials<=t["max_trials"],
       "invalid total trial accounting","E_COMPUTE")
    final=_counts(cur,B)
    ck(_converged(final),"unreleased budget/stall/partial relaxation does not meet full-force gate")
    cent=np.asarray(centers);drift=mx(cent-cent[0]);ck(drift<1e-11,"unwrapped mass-weighted center drift","E_COMPUTE")
    a=q["audit"];terms={f"e{k}{tag}" for k,_ in _directions() for tag in ("m","p")}
    ck(type(a) is dict and set(a)==terms|{"fold_initial","fold_end","native_refined_endpoint","native_offgrid_endpoint"},
       "not a complete independent folded scalar endpoint verification","E_COMPUTE")
    for label,p0 in (("fold_initial",x0),("fold_end",loc)):
        _verify_point(a[label],t,p0,mesh,False,A,ai,T)
    E=a["fold_end"]["state"]["E_Ha"];E0=a["fold_initial"]["state"]["E_Ha"]
    de=cur["state"]["E_Ha"]-init["state"]["E_Ha"]
    ef=E-E0
    ck((de<0 and ef<0) if sts else (de==0 and ef==0),"independent folded endpoint did not preserve no-op or energy decrease")
    le=0.;be=0.
    for u,v in ((init,a["fold_initial"]),(cur,a["fold_end"])):
        le=max(le,abs(u["state"]["E_Ha"]-v["state"]["E_Ha"]))
        U=np.asarray(u["model"]["actual_orbital_eigenvalues_Ha"])
        V=np.asarray(v["model"]["folded_sector_eigenvalues_Ha"])
        be=max(be,mx(np.sort(U,axis=-1)-np.sort(V,axis=-1)))
    ck(le<TOL["fold_center_energy"] and be<TOL["stable_fold_bands"],"actual doubled scalar branch does not match both native endpoints")
    slopes=[];e2={}
    for k,v in _directions():
        x=loc+H*(B@v).reshape(2,3);y=loc-H*(B@v).reshape(2,3)
        for pm,w in (("p",x),("m",y)):
            _geometry(w,x0,A,ai)
            _verify_point(a["e"+k+pm],t,w,mesh,False,A,ai,T)
        p=a["e"+k+"p"]["state"]["E_Ha"];n=a["e"+k+"m"]["state"]["E_Ha"]
        if len(k)==1:slopes.append((p-n)/(2*H))
        e2[k]=((p-E)+(n-E))/H**2
    Q=np.diag([e2[str(i)] for i in range(3)])
    for i,j in ((0,1),(0,2),(1,2)):Q[i,j]=Q[j,i]=e2[f"{i}{j}"]-(Q[i,i]+Q[j,j])/2
    grad,gz,_,_=_full(cur,B)
    cmp=mx(np.asarray(slopes)-gz)
    lo=float(np.linalg.eigvalsh(Q).min())
    ck(cmp<TOL["fold_signed_gradient"] and mx(np.asarray(slopes))<=TOL["internal_cartesian"]+TOL["fold_signed_gradient"]
       and lo>TOL["fold_endpoint_min_curvature"],"independent scalar endpoint slope or positive full tangent curvature failed")
    off=(np.array(SHIFT)/mesh)@A
    _geometry(loc+off,x0+off,A,ai)
    cov={}
    for label,w,p0 in (("native_refined_endpoint",t["refined_mesh"],loc),("native_offgrid_endpoint",mesh,loc+off)):
        p=a[label];_verify_point(p,t,p0,w,True,A,ai,T)
        g=_full(p,B)[0];mu=mx(g);v=mx(g-grad)
        ck(mu<TOL["grid_heldout_full_gradient"] and v<TOL["grid_heldout_gradient_change"],
           "refined mesh or off-grid endpoint stationarity control failed")
        cov[label]=dict(max_force_Ha_per_bohr=mu,change_Ha_per_bohr=v)
    f=loc@ai
    if sts:
        images=np.floor(f).astype(int);atoms=[dict(symbol=w["symbol"],fractional=(f[i]-images[i]).tolist()) for i,w in enumerate(t["atoms"])];images=images.tolist()
    else:
        images=t["image_shifts"];atoms=t["atoms"]
    return dict(ok=True,schema=RESULT,model=MODEL,task=t,fixed_cell=True,nuclear_pattern="q=Gamma of the supplied physical repeat",
          termination="full_cartesian_force_converged" if sts else "already_stationary_noop",
          whole_system_full_gradient_converged=True,accepted_steps=len(sts),trial_evaluations=trials,
          initial_energy_Ha_per_cell=init["state"]["E_Ha"],final_energy_Ha_per_cell=cur["state"]["E_Ha"],
          energy_change_Ha_per_cell=de,final_atoms_wrapped=atoms,final_image_shifts=images,final_atoms_unwrapped_fractional=f.tolist(),
          final_atoms_unwrapped_cartesian_bohr=loc.tolist(),raw_final_cartesian_forces_Ha_per_bohr=(-grad).reshape(2,3).tolist(),
          initial_force_gates=_counts(init,B),final_force_gates=final,
          full_net_translation_force_max_along_path_Ha_per_bohr=max(nets),allowed_full_tangent_dimension=3,
          weighted_center_max_drift_bohr=drift,periodic_face_crossings=num_cross,
          mass_scaled_tangent_basis=B.tolist(),folded_energy_change_Ha_per_cell=ef,max_native_folded_center_energy_delta_Ha=le,
          max_native_vs_folding_sector_band_delta_Ha=be,
          independent_folded_endpoint_signed_tangent_gradient_Ha_per_bohr=slopes,
          independent_folded_endpoint_tangent_hessian_Ha_per_bohr2=Q.tolist(),
          independent_folded_min_tangent_curvature_Ha_per_bohr2=lo,
          native_vs_folded_tangent_force_delta_Ha_per_bohr=cmp,heldout_grid_controls=cov,
          thresholds=dict(TOL),signed_receipt=q,
          limitations="local fixed-cell paired two-electronic-k PBE/GTH-SZV; finite sampled force accuracy and numerical local curvature only; no lattice, general optimizer, k convergence or dispersion; no automatic geometry writeback")


def _worker(a,b):
    try:r=dict(ok=True,data=solve(C._read_json(a)))
    except PBCError as e:
        r=dict(ok=False,error=dict(code=e.code,message=str(e)[:480]))
        if getattr(e,"diagnostics",None) is not None:r["error"]["diagnostics"]=e.diagnostics
    except ImportError:r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="pinned stock native periodic KRKS backend unavailable"))
    except (ValueError,RuntimeError,OSError,ArithmeticError,TypeError,IndexError,AttributeError,MemoryError) as e:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=f"periodic ionic local optimizer backend failed ({type(e).__name__})"))
    with Path(b).open("xb") as o:o.write(C._canonical(r))
    return 0 if r["ok"] else 1


def run(task,*,pyscf_python=None,timeout=900):
    from .standalone_backend import pyscf_executable
    ck(sys.platform.startswith("linux") and type(timeout) in (int,float) and 1<=timeout<=1800,
       "k-mesh ionic relaxation requires Linux CPU and a 1–1800 s timeout","E_USAGE")
    try:t=normalize(C._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except (OSError,ValueError,TypeError) as exc:
        if isinstance(exc,PBCError):raise
        raise PBCError("E_INPUT","cannot read bounded ionic relaxation task") from None
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,TypeError,OSError):raise PBCError("E_ENGINE_MISSING","selected pinned periodic CPU backend unavailable") from None
    with tempfile.TemporaryDirectory(prefix="molviz-bloch-ionic-") as d:
        P=Path(d);a=P/"input.json";b=P/"output.json";c=P/"pyscf_config.py"
        a.write_bytes(C._canonical(t));c.write_text("# pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(c),
                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:w=subprocess.run([py,"-IB",str(Path(__file__).resolve()),"_worker",str(a),str(b)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (ValueError,OSError):raise PBCError("E_ENGINE_MISSING","cannot launch pinned periodic relaxation backend") from None
        except subprocess.TimeoutExpired:raise PBCError("E_TIMEOUT","actual local ionic optimization timed out") from None
        ck(b.exists() and b.stat().st_size<=C.MAX_BYTES,"missing/oversized ionic local optimizer receipt","E_COMPUTE")
        try:r=C._read_json(b)
        except (OSError,ValueError):raise PBCError("E_COMPUTE","invalid local optimization receipt") from None
        ck(type(r) is dict and set(r) in ({"ok","data"},{"ok","error"}),"wrong local optimizer envelope","E_COMPUTE")
        if r["ok"] is True and w.returncode==0:
            try:return verify(t,r["data"])
            except PBCError:raise
            except (ValueError,ArithmeticError,TypeError,IndexError,KeyError,RuntimeError):raise PBCError("E_COMPUTE","invalid ionic endpoint certification") from None
        e=r.get("error")
        ck(r["ok"] is False and w.returncode!=0 and type(e) is dict and type(e.get("message")) is str
           and e.get("code") in ("E_INPUT","E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"),
           "invalid local optimizer error envelope","E_COMPUTE")
        diag=e.get("diagnostics")
        if diag is not None:
            ck(e["code"]=="E_NOCONV" and type(diag) is dict and set(diag)=={"max_full_cartesian_gradient_Ha_per_bohr",
              "max_internal_mass_scaled_gradient_Ha_per_bohr","raw_translation_force_sum_Ha_per_bohr","reason","accepted_steps",
              "trial_evaluations","energy_was_lowered"} and diag["reason"] in ("projected_stall_with_full_force","line_search","step_budget","trial_budget")
              and all(type(diag[k]) is int and diag[k]>=0 for k in ("accepted_steps","trial_evaluations")) and
              all(type(diag[k]) in (int,float) and math.isfinite(diag[k]) and diag[k]>=0 for k in (
                "max_full_cartesian_gradient_Ha_per_bohr","max_internal_mass_scaled_gradient_Ha_per_bohr","raw_translation_force_sum_Ha_per_bohr")) and
              type(diag["energy_was_lowered"]) is bool,"invalid or overbroad failure diagnostics","E_COMPUTE")
        raise RelaxError(e["code"],e["message"],diag)


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
