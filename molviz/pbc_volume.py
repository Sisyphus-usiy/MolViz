"""Constrained isotropic enthalpy minimum, frozen fractions and aspect ratio."""
from __future__ import annotations

import math
from pathlib import Path
import sys

if __package__:
    from . import pbc_stress as S
else:
    from importlib.util import spec_from_file_location, module_from_spec
    _s=spec_from_file_location("_molviz_stress",Path(__file__).with_name("pbc_stress.py"))
    S=module_from_spec(_s)
    _s.loader.exec_module(S)
K,C=S.K,S.C
PBCError=C.PBCError
_need=S._need
INPUT="molviz.pbc-pbe-fixed-aspect-volume/1"
RESULT="molviz.pbc-pbe-fixed-aspect-volume-result/1"
STEPS=(.004,.002)                     # absolute log(V/V0), not log(axis)
VOLUME_BRANCH_OVERLAP=.985
MIN_CURVATURE=1e-5                    # normalized d²H/dlog(V)²/V, Ha/bohr³
CURVATURE_DRIFT=1e-6
MIN_BRACKET_SLOPE=1e-7
TWIN_PRESSURE_TOL=5e-7
ORIGINAL_PRESSURE_TOL=5e-8
CROSS_PRESSURE_TOL=2e-8
MAX_TWIN_CURVATURE_CHANGE=5e-6
MAX_LOSS=2e-9
MAX_PAIRS=84
MAX_STEPS=22
ROWKEYS={"origin","x","lengths_angstrom","fractional_positions","mesh","energy",
         "energy_parts","nao","ne","ao_charge","grid_charge","grid_gram_defect",
         "solver_residual","gap","ao_overlap_min","occupied_branch_overlap","table_sha256"}


def _base(req):
    return dict({k:v for k,v in req.items() if k not in ("log_volume_bracket","target_pressure_gpa")},
                schema=S.INPUT)


def _shape(req,x,slot):
    scale=math.exp(x/3)
    lengths=[a*scale for a in req["cell_angstrom"]]
    offsets=[q/n for q,n in zip(S.ORIGIN_MESH_SHIFTS[slot],req["mesh"])]
    frac=[[(u+du)%1. for u,du in zip(a["fractional"],offsets)] for a in req["atoms"]]
    return lengths,frac


def _spec(req,x,slot):
    a,frac=_shape(req,x,slot)
    return S.normalize(dict(_base(req),cell_angstrom=a,
        atoms=[dict(symbol=w["symbol"],fractional=f) for w,f in zip(req["atoms"],frac)]))


def normalize(req):
    _need(type(req) is dict and set(req)==set(C._ARGB)|{"log_volume_bracket","target_pressure_gpa"}
          and req.get("schema")==INPUT,"bounded fixed-aspect volume requires its exact schema and keys","E_USAGE")
    lohi=req["log_volume_bracket"]
    p=req["target_pressure_gpa"]
    _need(C._numbers(lohi,2) and -.20<=lohi[0]<=-.015 and .015<=lohi[1]<=.20 and
          lohi[1]-lohi[0]>=.055 and C._finite(p) and 0<=p<=3.,
          "log(V/V0) bracket must enclose zero in bounded ±0.20 scope and pressure must be 0..3 GPa","E_USAGE")
    base=S.normalize(_base(req))
    out=dict(base,schema=INPUT,log_volume_bracket=list(map(float,lohi)),target_pressure_gpa=float(p))
    # Check the whole geometric envelope (positive scale preserves fractional
    # distances; extrema suffice) plus terminal test's wider nested log-axis nodes.
    for x in (lohi[0]-.012,lohi[1]+.012):
        _spec(out,x,0)
    return out


def _vol(req,x):
    return math.exp(x)*math.prod(a/C.BOHR_ANGSTROM for a in req["cell_angstrom"])


def _en(req,x,energy):
    # Subtract constant P_ext V0 analytically; keeps small variation stable.
    p=req["target_pressure_gpa"]/S.HA_BOHR3_TO_GPA
    return math.fsum((energy,p*_vol(req,0)*math.expm1(x)))


def _witness(req,ev):
    _need(type(ev) is dict and set(ev)=={"rows","bracket_search","final_x","final_rks_stress",
                  "translated_anchor_overlap","volume_primary_model"},
          "missing volume enthalpy witness")
    expect_model=dict(solver="unreduced single Gamma KRKS",xc="PBE",df="FFTDF",xc_grid="UniformGrids",
          pyscf=S.C.PYSCF_VERSION,scf_tol=S.SCF_TOL,scf_grad_tol=S.SCF_GRAD_TOL)
    _need(ev["volume_primary_model"]==expect_model,"primary finite-grid solver witness differs")
    lo,hi=req["log_volume_bracket"]
    x=ev["final_x"]
    _need(C._finite(x) and lo+2*STEPS[0]<x<hi-2*STEPS[0],
          "fixed-aspect enthalpy minimum hits the bracket boundary","E_NOCONV")
    overlap=ev["translated_anchor_overlap"]
    _need(C._finite(overlap) and VOLUME_BRANCH_OVERLAP<=overlap<=1.00000001,
          "shifted-origin scalar samples changed the transported occupied branch","E_NOCONV")
    terminal=ev["final_rks_stress"]
    _need(type(terminal) is dict and type(terminal.get("evidence")) is dict,
          "missing structured terminal RKS stress evidence")
    tables=terminal["evidence"].get("gth_tables")
    nao,ne=S._signature(tables,req)
    table={k:v["table_sha256"] for k,v in tables.items()}
    rows=ev["rows"]
    _need(type(rows) is list and 20<=len(rows)<=MAX_PAIRS,"incomplete or oversize enthalpy sample record")
    vals={}
    e_values={}
    for a in rows:
        _need(type(a) is dict and set(a)==ROWKEYS and type(a["origin"]) is int and a["origin"] in (0,1)
              and C._finite(a["x"]) and lo-.0040001<=a["x"]<=hi+.0040001
              and type(a["nao"]) is int and a["nao"]==nao and type(a["ne"]) is int and a["ne"]==ne
              and type(a["mesh"]) is list and all(type(y) is int for y in a["mesh"]) and a["mesh"]==req["mesh"]
              and a["table_sha256"]==table,"invalid isotropic trial model, basis or origin")
        s,t=a["origin"],a["x"]
        lengths,frac=_shape(req,t,s)
        _need(C._numbers(a["lengths_angstrom"],3) and a["lengths_angstrom"]==lengths
              and type(a["fractional_positions"]) is list
              and all(C._numbers(v,3) for v in a["fractional_positions"])
              and a["fractional_positions"]==frac and (s,t) not in vals,
              "trial cell did not keep common isotropic scale and fixed fractions or repeats a sample")
        parts=a["energy_parts"]
        _need(type(parts) is dict and set(parts)=={"one_electron","hartree_coulomb","pbe_xc","ionic_ewald"}
              and all(C._finite(v) for v in parts.values()) and C._finite(a["energy"])
              and abs(math.fsum(parts.values())-a["energy"])<=2e-9,"scalar enthalpy trial energy terms do not close")
        names=("ao_charge","grid_charge","grid_gram_defect","solver_residual","gap","ao_overlap_min",
               "occupied_branch_overlap")
        _need(all(C._finite(a[k]) for k in names)
              and abs(a["ao_charge"]-ne)<=2e-8 and abs(a["grid_charge"]-ne)<=2e-3*ne
              and 0<=a["grid_gram_defect"]<=S.GRID_GRAM_TOL and 0<=a["solver_residual"]<=S.MAX_GRAD
              and a["gap"]>=S.MIN_GAP and a["ao_overlap_min"]>=1e-7
              and VOLUME_BRANCH_OVERLAP<=a["occupied_branch_overlap"]<=1.00000001,
              "volume trial failed fixed-Gamma numerical charge/stable-branch quality","E_NOCONV")
        e_values[s,t]=a["energy"]
        vals[s,t]=_en(req,t,a["energy"])
    def value(s,t):
        _need((s,t) in vals,"missing exact required signed or center sample")
        return vals[s,t]

    def signed(s,t,h):
        return math.fsum((value(s,t+h),-value(s,t-h)))/(2*h*_vol(req,t))

    def rich(s,t):
        s0,s1=[signed(s,t,h) for h in STEPS]
        curr=value(s,t)
        k0,k1=[math.fsum((value(s,t+h),value(s,t-h),-2*curr))/(h*h*_vol(req,t)) for h in STEPS]
        return (4*s1-s0)/3,(4*k1-k0)/3,abs(s1-s0),abs(k1-k0),min(k0,k1)

    search=ev["bracket_search"]
    _need(type(search) is list and 3<=len(search)<=MAX_STEPS and search[:2]==[lo,hi] and x in search
          and all(C._finite(t) and lo<=t<=hi for t in search) and len(search)==len(set(search)),
          "trial-search trace missing true bracket or tested interior point")
    # Reconstruct all root-search pressures from their actual signed energies.
    primary_trace=[dict(log_volume_ratio=t,enthalpy_slope_per_volume=signed(0,t,STEPS[1])) for t in search]
    bracket=[[signed(s,t,STEPS[1]) for t in (lo,hi)] for s in (0,1)]
    _need(all(d[0]<-MIN_BRACKET_SLOPE and d[1]>MIN_BRACKET_SLOPE for d in bracket),
          "external pressure is not bracketed at both tested mesh origins","E_NOCONV")
    final_h=value(0,x); initial_h=value(0,0.)
    _need(all(value(s,x)<=value(s,0.)+MAX_LOSS and value(s,x)<min(value(s,lo),value(s,hi)) for s in (0,1)),
          "fixed-aspect endpoint failed to lower the sampled enthalpy at both origins","E_NOCONV")
    mids=[rich(s,x) for s in (0,1)]
    if not (abs(mids[0][0])<=ORIGINAL_PRESSURE_TOL and abs(mids[1][0])<=TWIN_PRESSURE_TOL):
        raise PBCError("E_NOCONV","fixed-aspect pressure residual not resolved at both tested origins "
             f"({mids[0][0]:.6g}, {mids[1][0]:.6g} Ha/bohr^3)")
    _need(all(m[1]>MIN_CURVATURE and m[4]>MIN_CURVATURE and m[2]<=2e-7 and m[3]<=CURVATURE_DRIFT for m in mids)
          and abs(mids[0][1]-mids[1][1])<=MAX_TWIN_CURVATURE_CHANGE,
          "positive resolved local enthalpy curvature did not survive the two meshes and step sizes","E_NOCONV")

    rks=S.verify(_spec(req,x,0),terminal)
    rs=rks["summary"]
    _need(abs(rs["energy_at_original_center_hartree"]-e_values[0,x])<=3e-8
          and abs(rs["energy_at_tested_shifted_origin_center_hartree"]-e_values[1,x])<=3e-8,
          "separate terminal Gamma RKS stress rerun did not match KRKS finite-grid energies","E_NOCONV")
    target=req["target_pressure_gpa"]/S.HA_BOHR3_TO_GPA
    sep=[rs["net_pressure_hartree_per_bohr3"],
         -math.fsum(rs["shifted_origin_check_normal_stress_hartree_per_bohr3"])/3]
    actual=[target-y[0] for y in mids]
    sep_delta=max(abs(a-b) for a,b in zip(actual,sep))
    _need(sep_delta<=CROSS_PRESSURE_TOL and abs(sep[0]-target)<=ORIGINAL_PRESSURE_TOL+CROSS_PRESSURE_TOL
          and abs(sep[1]-target)<=TWIN_PRESSURE_TOL+CROSS_PRESSURE_TOL,
          "independent Gamma RKS terminal pressure does not match bracketed KRKS pressure","E_NOCONV")
    _need(abs(rs["isotropic_check_trace_discrepancy_hartree_per_bohr3"])<S.ISO_CHECK_P_GATE,
          "terminal normal and isotropic stress checks disagree","E_NOCONV")
    lats,frac=_shape(req,x,0)
    asym_ratio=max(abs((a/b)/math.exp(x/3)-1.) for a,b in zip(lats,req["cell_angstrom"]))
    _need(asym_ratio<=5e-15 and frac==[a["fractional"] for a in req["atoms"]],
          "released geometry altered original aspect or fractional coordinates")
    return dict(
       scope="local numerical fixed-aspect minimum of E+P_ext*V on declared finite Gamma model",
       final_log_volume_ratio=x,uniform_lattice_scale=math.exp(x/3),
       original_cell_angstrom=req["cell_angstrom"],relaxed_cell_angstrom=lats,
       original_and_final_aspect_ratio_unchanged=True,frozen_fractional_positions=frac,
       original_volume_bohr3=_vol(req,0),relaxed_volume_bohr3=_vol(req,x),
       original_energy_hartree=e_values[0,0.],relaxed_energy_hartree=e_values[0,x],
       enthalpy_change_hartree=math.fsum((final_h,-initial_h)),
       bracket_log_volume=list(req["log_volume_bracket"]),signed_bracket_slopes_hartree_per_bohr3=bracket,
       tested_pressure_target_gpa=req["target_pressure_gpa"],
       signed_krks_pressure_residual_hartree_per_bohr3=[-a[0] for a in mids],
       original_and_shifted_krks_pressure_gpa=[x*S.HA_BOHR3_TO_GPA for x in actual],
       original_and_shifted_independent_rks_pressure_gpa=[x*S.HA_BOHR3_TO_GPA for x in sep],
       signed_terminal_rks_pressure_residual_hartree_per_bohr3=[x-target for x in sep],
       diagnostic_shift_fraction_of_grid_spacing=list(S.ORIGIN_MESH_SHIFTS[1]),
       max_cross_solver_pressure_difference_hartree_per_bohr3=sep_delta,
       positive_krks_local_enthalpy_curvature_per_volume_hartree_per_bohr3=[m[1] for m in mids],
       positive_curvature_definition="(1/V) d²(E+P_ext V)/d(log V)² on the fixed-shape frozen-ion path",
       original_and_shifted_curvature_step_differences_hartree_per_bohr3=[m[3] for m in mids],
       krks_trial_evaluations=len(rows),external_pressure_compression_positive=True,
       shape_or_ionic_relaxation=False,full_cell_optimization=False,
       basis_grid_kcell_convergence_certified=False,
       global_enthalpy_or_electronic_minimum_certified=False)


def verify(req,out):
    _need(type(out) is dict and set(out)=={"schema","ok","request","request_sha256","evidence","summary"}
          and out.get("schema")==RESULT and out.get("ok") is True and out.get("request")==req
          and out.get("request_sha256")==C._digest(req),"fixed-aspect volume report does not bind request")
    want=_witness(req,out["evidence"])
    _need(C._canonical(want)==C._canonical(out["summary"]),"reported volume does not reproduce signed actual samples")
    return out


def _physical(req):
    import numpy as np
    from scipy.optimize import brentq
    cache={}
    basis_digest=None
    anchors={}
    shifted_anchor=None
    traces=[]
    mesh=np.asarray(req["mesh"],dtype=int)

    def basis_on_grid(cell,mf,coords):
        occ=np.asarray(mf.mo_occ)[0]==2
        mat=np.asarray(mf.mo_coeff)[0][:,occ]
        X=(cell.eval_gto("PBCGTOval_sph",coords,kpt=np.zeros(3))@mat)*math.sqrt(cell.vol/len(coords))
        l,Q=np.linalg.eigh(X.conj().T@X)
        d=float(np.max(np.abs(l-1)))
        _need(d<=S.GRID_GRAM_TOL and min(l)>0,"volume trial occupied fractional-grid normalization failed","E_NOCONV")
        return (X@Q/np.sqrt(l))@Q.conj().T,d

    def sample(slot,x):
        nonlocal basis_digest,shifted_anchor
        x=float(x)
        if (slot,x) in cache:
            return cache[slot,x]
        _need(len(cache)<MAX_PAIRS,"bounded isotropic optimizer exhausted sample budget","E_NOCONV")
        spec=_spec(req,x,slot)
        model=K.normalize(dict({k:v for k,v in spec.items() if k!="kpoint"},schema=K.INPUT,kmesh=[1,1,1]))
        native,cell,mf=K._physical(model,after_reference=lambda a,b,c,_:(a,b,c),scf_tol=S.SCF_TOL,scf_grad_tol=S.SCF_GRAD_TOL)
        _need(np.array_equal(cell.mesh,mesh) and np.array_equal(mf.grids.mesh,mesh)
              and np.array_equal(mf.with_df.mesh,mesh) and len(mf.grids.coords)==math.prod(mesh),
              "KRKS FFT/XC point count changed during volume trial")
        tables=native["resolved_gth_tables"]
        d={k:v["table_sha256"] for k,v in tables.items()}
        if basis_digest is None:
            basis_digest=d
        _need(d==basis_digest,"resolved GTH model changed during volume trial")
        nao,ne=S._signature(tables,req)
        coords=np.asarray(mf.grids.coords)
        red=coords@np.linalg.inv(cell.a)
        Q,defect=basis_on_grid(cell,mf,coords)
        if x==0.:
            anchors[slot]=(Q,red)
            if slot==1:
                offset=(np.array(S.ORIGIN_MESH_SHIFTS[1])/mesh)@cell.a
                X,_=basis_on_grid(cell,mf,coords+offset)
                shifted_anchor=float(np.linalg.svd(anchors[0][0].conj().T@X,compute_uv=False)[-1])
        _need(np.max(np.abs(red-anchors[slot][1]))<=3e-13,"fractional periodic grid moved unexpectedly")
        ov=float(np.linalg.svd(anchors[slot][0].conj().T@Q,compute_uv=False)[-1])
        gap=native["sampled_global_frontier_gap_hartree"]
        res=native["orbital_gradient_norm_per_sqrt_k"]
        ao=native["ao_density_electrons_per_cell"];grid=native["uniform_grid_electrons_per_cell"]
        _need(ov>=VOLUME_BRANCH_OVERLAP and gap>=S.MIN_GAP and res<=S.MAX_GRAD and
              abs(ao-ne)<=2e-8 and abs(grid-ne)<=2e-3*ne,
              "volume trial failed to track the same insulating Gamma branch","E_NOCONV")
        E=native["energy_hartree_per_cell"]
        cache[slot,x]=dict(origin=slot,x=x,lengths_angstrom=spec["cell_angstrom"],
               fractional_positions=[p["fractional"] for p in spec["atoms"]],mesh=mesh.tolist(),
               energy=E,energy_parts=native["energy_components_hartree_per_cell"],nao=nao,ne=ne,
               ao_charge=ao,grid_charge=grid,grid_gram_defect=defect,solver_residual=res,gap=gap,
               ao_overlap_min=native["kpoint_checks"][0]["ao_overlap_min_eigenvalue"],
               occupied_branch_overlap=ov,table_sha256=d)
        return cache[slot,x]

    def slope(slot,x,h=STEPS[1]):
        p=_en(req,x+h,sample(slot,x+h)["energy"])
        m=_en(req,x-h,sample(slot,x-h)["energy"])
        return math.fsum((p,-m))/(2*h*_vol(req,x))
    lo,hi=req["log_volume_bracket"]
    sample(0,0.);sample(1,0.)
    _need(shifted_anchor is not None and shifted_anchor>=VOLUME_BRANCH_OVERLAP,
          "shifted-origin scalar samples changed transported grid state","E_NOCONV")
    # Genuine bracket in both origins, before any numerical root. Makes a
    # monotone/no-minimum request fail instead of returning a boundary point.
    for slot in (0,1):
        if not slope(slot,lo)<-MIN_BRACKET_SLOPE or not slope(slot,hi)>MIN_BRACKET_SLOPE:
            raise PBCError("E_NOCONV","external pressure not bracketed at both tested mesh origins")
    for slot in (0,1):
        sample(slot,lo);sample(slot,hi)
    def search(x):
        x=float(x)
        if x not in traces:
            traces.append(x)
        return slope(0,x)
    try:
        x=float(brentq(search,lo,hi,xtol=2e-7,rtol=1e-10,maxiter=MAX_STEPS-2))
    except (RuntimeError,ValueError) as err:
        if isinstance(err,PBCError):
            raise
        raise PBCError("E_NOCONV","fixed-aspect volume root did not converge") from None
    if x not in traces:
        traces.append(x)
    _need(lo+2*STEPS[0]<x<hi-2*STEPS[0],"fixed-aspect enthalpy minimum hits the bracket boundary","E_NOCONV")
    for slot in (0,1):
        sample(slot,x)
        for h in STEPS:
            sample(slot,x-h);sample(slot,x+h)
    # Terminal stress recomputed with the already accepted, independently
    # established conventional RKS normal-stress worker on this fixed model.
    terminal=S._physical(_spec(req,x,0))
    ev=dict(rows=list(cache.values()),bracket_search=traces,final_x=x,final_rks_stress=terminal,
            translated_anchor_overlap=shifted_anchor,
            volume_primary_model=dict(solver="unreduced single Gamma KRKS",xc="PBE",df="FFTDF",xc_grid="UniformGrids",
               pyscf=C.PYSCF_VERSION,scf_tol=S.SCF_TOL,scf_grad_tol=S.SCF_GRAD_TOL))
    return dict(schema=RESULT,ok=True,request=req,request_sha256=C._digest(req),evidence=ev,summary=_witness(req,ev))


def _worker(src,dst):
    try:
        result={"ok":True,"data":_physical(normalize(S._read(src)))}
    except ImportError:
        result={"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"selected Python lacks pinned periodic dependencies"}}
    except PBCError as exc:
        result={"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        result={"ok":False,"error":{"code":"E_COMPUTE","message":
            ("fixed-aspect volume worker: "+type(exc).__name__+": "+str(exc))[:480]}}
    Path(dst).write_bytes(C._canonical(result))
    return int(not result["ok"])


def run(task,*,pyscf_python=None,timeout=1200):
    _need(sys.platform.startswith(("linux", "win")) and C._finite(timeout) and 1<=timeout<=1800,
          "numerical fixed-aspect periodic volume is Linux/Windows CPU only; timeout 1..1800 s","E_USAGE")
    spec=normalize(S._read(task))
    return K._launch(spec,pyscf_python,timeout,__file__,verify)


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal PBC volume worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
