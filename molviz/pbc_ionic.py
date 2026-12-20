"""Verified fixed-cell ionic forces for an explicit finite Gamma PBE/GTH model.

The worker uses analytic one-k-point KRKS gradients, with fresh, conventional
single-point RKS scalar-energy stencils before releasing any force. It never
subtracts a uniform grid's translational (egg-box) force. Diatomic relaxation,
when selected, changes only one bond length at fixed midpoint and direction.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

if __package__:
    from . import pbc_kmesh as K
else:
    from importlib.util import spec_from_file_location, module_from_spec
    _s = spec_from_file_location("_molviz_pbc_kmesh",Path(__file__).with_name("pbc_kmesh.py"))
    K = module_from_spec(_s)
    _s.loader.exec_module(K)

C=K.common
PBCError=C.PBCError
INPUT="molviz.pbc-pbe-ionic/1"
RESULT="molviz.pbc-pbe-ionic-result/1"
OPERATIONS=("forces","relax_diatomic_stretch")
STEPS=(.004,.002)
MAX_N=3
MAX_AO=24
MIN_GAP=.025
CENTER_ORBITAL_RES=6e-8
SCALAR_ORBITAL_RES=6e-8
MAX_FORCE_DELTA=2e-6
MAX_STEP_DRIFT=2e-5
MAX_CENTER_ENERGY_DELTA=3e-8
MIN_OVERLAP=.999
RKS_TOL=1e-12
RKS_GRAD=5e-8
BRACKET_BOHR=.27
MIN_STRETCH_CURVATURE=.001
MAX_STRETCH_CURVATURE_DELTA=.002
MIN_ENERGY_DROP_TOL=1e-9
ROOT_TOL=3e-6
LARGE_TRANSLATION_DIAGNOSTIC=1e-3
MAX_TRANSLATED_BOND_DERIVATIVE_CHANGE=5e-4


def _need(ok,msg,code="E_COMPUTE"):
    if not ok:
        raise PBCError(code,msg)


def normalize(raw):
    _need(type(raw) is dict and set(raw)==set(C._ARGB)|{"operation"}
          and raw.get("schema")==INPUT and raw.get("operation") in OPERATIONS,
          "PBC ionic requires its explicit Gamma schema and operation","E_USAGE")
    base=C.normalize(dict({k:v for k,v in raw.items() if k!="operation"},schema=C.INPUT_SCHEMA))
    _need(len(base["atoms"])<=MAX_N and math.prod(base["mesh"])<=180_000,
          "ionic model accepts at most three atoms and 180000 FFT/XC points","E_USAGE")
    _need(raw["operation"]!="relax_diatomic_stretch" or len(base["atoms"])==2,
          "fixed-midpoint stretch requires exactly two atoms","E_USAGE")
    return dict(base,schema=INPUT,operation=raw["operation"])


def _lattice(spec):
    return [z/C.BOHR_ANGSTROM for z in spec["cell_angstrom"]]


def _positions(spec):
    a=_lattice(spec)
    return [[u*b for u,b in zip(atom["fractional"],a)] for atom in spec["atoms"]]


def _model(spec,positions=None):
    atoms=spec["atoms"]
    if positions is not None:
        a=_lattice(spec)
        atoms=[dict(symbol=row["symbol"],fractional=[float(x/i)%1. for x,i in zip(y,a)])
               for row,y in zip(atoms,positions)]
    d={k:v for k,v in spec.items() if k not in ("operation","kpoint")}
    return K.normalize(dict(d,schema=K.INPUT,kmesh=[1,1,1],atoms=atoms))


def _numeric_rows(center):
    n=len(center)
    for step in STEPS:
        for i in range(n):
            for axis in range(3):
                for sign in (-1,1):
                    positions=[list(r) for r in center]
                    positions[i][axis]+=sign*step
                    yield [i,axis,sign,step],positions


def _canonical_positions(spec,positions):
    a=_lattice(spec)
    return [[float(x/i)%1. for x,i in zip(y,a)] for y in positions]


def _frame(spec):
    a=_lattice(spec)
    u,v=_positions(spec)
    vec=[(b-x)-L*round((b-x)/L) for x,b,L in zip(u,v,a)]
    dist=math.hypot(*vec)
    _need(all(abs(x)<.43*L for x,L in zip(vec,a)) and 1.3<dist<5.,
          "initial minimum-image bond is ambiguous or outside 1.3..5 bohr","E_USAGE")
    d=[x/dist for x in vec]
    ct=[x+y/2 for x,y in zip(u,vec)]
    shorter,longer=dist-BRACKET_BOHR,dist+BRACKET_BOHR
    _need(shorter*C.BOHR_ANGSTROM>.55 and all(abs(q*longer)<.48*L for q,L in zip(d,a)),
          "diatomic relaxation bracket reaches contact or ambiguous image","E_USAGE")
    return {"midpoint_bohr":ct,"bond_axis_atom0_to_atom1":d,"initial_bond_bohr":dist,
            "search_bracket_bohr":[shorter,longer]}


def _point(frame,bond):
    return [[p+s*.5*bond*d for p,d in zip(frame["midpoint_bohr"],frame["bond_axis_atom0_to_atom1"])]
            for s in (-1,1)]


def _origin_probe(spec,positions):
    offset=[L/(2*n) for L,n in zip(_lattice(spec),spec["mesh"])]
    return [[x+y for x,y in zip(row,offset)] for row in positions]


def _slope(frame,gradient):
    return .5*math.fsum(d*(y-x) for d,x,y in zip(frame["bond_axis_atom0_to_atom1"],*gradient))


def _arr(x,n):
    return type(x) is list and len(x)==n and all(C._numbers(y,3) for y in x)


def _same(a,b,atol=2e-10):
    return C._finite(a) and C._finite(b) and abs(a-b)<=atol


def _ref_check(spec,row,positions):
    n=len(spec["atoms"])
    target=_canonical_positions(spec,positions)
    _need(type(row) is dict and set(row)=={"positions_fractional","energy_hartree_per_cell","orbital_gradient_norm",
         "gap_hartree","minimum_occupied_overlap","ao_density_electrons","uniform_grid_electrons"}
          and row["positions_fractional"]==target
          and all(C._finite(row[k]) for k in row if k!="positions_fractional"),
          "missing or misbound conventional-RKS signed sample")
    ne=sum(C.CORE[t["symbol"]] for t in spec["atoms"])
    _need(0<=row["orbital_gradient_norm"]<=SCALAR_ORBITAL_RES and row["gap_hartree"]>=MIN_GAP
          and MIN_OVERLAP<=row["minimum_occupied_overlap"]<=1+1e-8
          and abs(row["ao_density_electrons"]-ne)<=2e-8
          and abs(row["uniform_grid_electrons"]-ne)<=2e-3*ne,
          "independent scalar RKS electronic branch/charge validation failed","E_NOCONV")


def _analyze(spec,data):
    # Return only numbers derived from the explicit native/stencil receipt.
    n=len(spec["atoms"])
    b=data["final_bond_bohr"]
    if spec["operation"]=="relax_diatomic_stretch":
        frame=_frame(spec)
        lo,hi=frame["search_bracket_bohr"]
        _need(C._finite(b) and lo<b<hi and data["midpoint_and_axis"]==frame,
              "relaxed bond does not reproduce the fixed bracket/frame")
        center=_point(frame,b)
    else:
        _need(b is None and data["midpoint_and_axis"] is None and data["relaxation"] is None,
              "unrequested stretch optimization evidence")
        center=_positions(spec)
    actual=_model(spec,center)
    native=K.verify(actual,data["analytic_center"],scf_tol=RKS_TOL)
    _need(native["nao"]<=MAX_AO and native["sampled_global_frontier_gap_hartree"]>=MIN_GAP
          and native["orbital_gradient_norm_per_sqrt_k"]<=CENTER_ORBITAL_RES,
          "native Gamma KRKS root fails AO/gap/orbital-residual acceptance","E_NOCONV")
    J=data["analytic_gradient_hartree_per_bohr"]
    _need(_arr(J,n) and data["analytic_solver"]=="pyscf.pbc.grad.krks.Gradients",
          "native analytic force has invalid shape or method")
    ref=data["reference_center"]
    _ref_check(spec,ref,center)
    E=ref["energy_hartree_per_cell"]
    _need(_same(E,native["energy_hartree_per_cell"],MAX_CENTER_ENERGY_DELTA),
          "RKS and KRKS centers do not give the same finite-grid energy","E_NOCONV")
    points=data["reference_points"]
    plan=list(_numeric_rows(center))
    _need(type(points) is list and len(points)==len(plan),"missing signed Cartesian force stencil")
    values={}
    for obj,(key,x) in zip(points,plan):
        _need(type(obj) is dict and set(obj)=={"index","row"} and obj["index"]==key,
              "invalid signed Cartesian force stencil order")
        _ref_check(spec,obj["row"],x)
        values[tuple(key)]=obj["row"]["energy_hartree_per_cell"]
    diff=[[[math.fsum((values[i,j,1,h],-values[i,j,-1,h]))/(2*h) for j in range(3)]
           for i in range(n)] for h in STEPS]
    coarse,fine=diff
    gnum=[[(4*bb-aa)/3 for aa,bb in zip(x,y)] for x,y in zip(coarse,fine)]
    drift=max(abs(x-y) for a,c in zip(coarse,fine) for x,y in zip(a,c))
    delta=max(abs(x-y) for a,c in zip(J,gnum) for x,y in zip(a,c))
    _need(drift<=MAX_STEP_DRIFT and delta<=MAX_FORCE_DELTA,
          "analytic/independent RKS signed Cartesian force mismatch "
          f"(analytic delta={delta:.6g}; signed-step drift={drift:.6g} Ha/bohr)","E_NOCONV")
    net=[-math.fsum(row[i] for row in J) for i in range(3)]
    strong_translation=max(map(abs,net))>LARGE_TRANSLATION_DIAGNOSTIC
    fit=None
    if b is not None:
        _need(not strong_translation,
              "finite-grid translation artifact too large for a published stretch relaxation","E_NOCONV")
        d=data["relaxation"]
        _need(type(d) is dict and set(d)=={"initial_energy_hartree_per_cell","bracket_ionic_derivatives",
               "evaluations","independent_stretch_scalar","signed_initial_bond_gradient","shifted_origin_probe"},
               "missing diatomic optimization/curvature evidence")
        br=d["bracket_ionic_derivatives"]
        _need(C._numbers(br,2) and br[0]<0<br[1] and type(d["evaluations"]) is int
              and 3<=d["evaluations"]<=44 and C._finite(d["initial_energy_hartree_per_cell"])
              and C._finite(d["signed_initial_bond_gradient"])
              and native["energy_hartree_per_cell"]<=d["initial_energy_hartree_per_cell"]+MIN_ENERGY_DROP_TOL,
              "stretch endpoint was not bracketed or lowered","E_NOCONV")
        grad=_slope(frame,J)
        probe=d["shifted_origin_probe"]
        _need(type(probe) is dict and set(probe)=={"native","gradient_hartree_per_bohr","transported_occupied_overlap"},
              "missing translated-origin relaxation witness")
        translated=_model(spec,_origin_probe(spec,center))
        changed=K.verify(translated,probe["native"],scf_tol=RKS_TOL)
        G=probe["gradient_hartree_per_bohr"]
        _need(_arr(G,n) and changed["nao"]==native["nao"]
              and changed["resolved_gth_tables"]==native["resolved_gth_tables"]
              and C._finite(probe["transported_occupied_overlap"])
              and .99<probe["transported_occupied_overlap"]<=1+1e-8
              and changed["sampled_global_frontier_gap_hartree"]>=MIN_GAP
              and changed["orbital_gradient_norm_per_sqrt_k"]<=CENTER_ORBITAL_RES,
              "shifted-origin periodic reference changed model or electronic branch","E_NOCONV")
        shifted_delta=abs(_slope(frame,G)-grad)
        _need(shifted_delta<=MAX_TRANSLATED_BOND_DERIVATIVE_CHANGE
              and max(abs(math.fsum(row[i] for row in G)) for i in range(3))<=LARGE_TRANSLATION_DIAGNOSTIC,
              "half-mesh translation changes the force too much to publish relaxation","E_NOCONV")
        ro=d["independent_stretch_scalar"]
        _need(type(ro) is list and len(ro)==4,"missing independent diatomic curvature stencil")
        vals=[]
        for item,(h,sign) in zip(ro,((h,s) for h in STEPS for s in (-1,1))):
            _need(type(item) is dict and item.get("sign_step")==[sign,h],"incorrect signed bond sample")
            _ref_check(spec,item.get("row"),_point(frame,b+sign*h))
            vals.append(item["row"]["energy_hartree_per_cell"])
        curv=[math.fsum((vals[2*j],vals[2*j+1],-2*E))/h**2 for j,h in enumerate(STEPS)]
        ext=(4*curv[1]-curv[0])/3
        fd_gradient=math.fsum((vals[3],-vals[2]))/(2*STEPS[1])
        _need(abs(grad)<=ROOT_TOL and abs(fd_gradient)<=4e-6
              and abs(fd_gradient-grad)<=2e-6
              and min(curv)>MIN_STRETCH_CURVATURE and ext>MIN_STRETCH_CURVATURE
              and abs(curv[0]-curv[1])<=MAX_STRETCH_CURVATURE_DELTA,
              "diatomic stretch stationary positive curvature was not resolved","E_NOCONV")
        fit=dict(meaning="one-dimensional minimum at fixed cell, midpoint, and orientation",
                 initial_bond_bohr=frame["initial_bond_bohr"],final_bond_bohr=b,
                 signed_final_bond_gradient_hartree_per_bohr=grad,
                 scalar_final_bond_curvature_hartree_per_bohr2=ext,
                 explicit_half_mesh_origin_bond_derivative_change_hartree_per_bohr=shifted_delta,
                 original_and_half_mesh_max_net_force_gate_hartree_per_bohr=LARGE_TRANSLATION_DIAGNOSTIC,
                 half_mesh_origin_derivative_gate_hartree_per_bohr=MAX_TRANSLATED_BOND_DERIVATIVE_CHANGE)
    return dict(
        energy_hartree_per_cell=native["energy_hartree_per_cell"],
        atom_symbols=native["atom_symbols"], cell_vectors_angstrom=native["cell_vectors_angstrom"],
        final_fractional_positions=[row["fractional"] for row in actual["atoms"]],
        forces_hartree_per_bohr=[[-x for x in row] for row in J],
        numerical_force_reference_hartree_per_bohr=[[-x for x in row] for row in gnum],
        force_max_abs_crosscheck_hartree_per_bohr=delta, reference_mesh_step_drift_hartree_per_bohr=drift,
        total_force_hartree_per_bohr=net,
        preserves_raw_finite_grid_translation_force=True,
        large_finite_grid_translation_artifact=strong_translation,
        translation_artifact_advisory_threshold_hartree_per_bohr=LARGE_TRANSLATION_DIAGNOSTIC,
        recommends_explicit_mesh_refinement_for_physical_force=True,
        realspace_grid_convention="fixed cell-origin UniformGrids; identical mesh for FFTDF and PBE XC",
        analytic_ionic_force_solver="single-Gamma KRKS with FFTDF and fixed grid",
        numerical_reference_solver="independent single-point RKS, signed Cartesian energy Richardson",
        analytic_and_reference_scf_energy_tolerance_hartree=RKS_TOL,
        actual_reference_orbital_limit_hartree=SCALAR_ORBITAL_RES,
        stress_cell_relaxation_or_material_accuracy=False, relaxation=fit)


def verify(spec,data):
    keys={"analytic_center","analytic_gradient_hartree_per_bohr","analytic_solver","reference_center",
          "reference_points","final_bond_bohr","midpoint_and_axis","relaxation"}
    _need(type(data) is dict and set(data)=={"schema","ok","request","request_sha256","evidence","summary"}
          and data.get("schema")==RESULT and data.get("ok") is True
          and data.get("request")==spec and data.get("request_sha256")==C._digest(spec)
          and type(data.get("evidence")) is dict and set(data["evidence"])==keys,
          "periodic ionic request or witness provenance differs")
    want=_analyze(spec,data["evidence"])
    _need(C._canonical(want)==C._canonical(data["summary"]),
          "reported ionic forces or constrained endpoint do not reproduce the witness")
    return data


def _analytic(spec,positions):
    from pyscf.pbc.grad.krks import Gradients
    import numpy as np
    native,cell,mf=K._physical(_model(spec,positions),after_reference=lambda a,b,c,_:(a,b,c),
                               scf_tol=RKS_TOL,scf_grad_tol=RKS_GRAD)
    _need(native["nao"]<=MAX_AO and native["sampled_global_frontier_gap_hartree"]>=MIN_GAP
          and native["orbital_gradient_norm_per_sqrt_k"]<=CENTER_ORBITAL_RES,
          "Gamma KRKS reference is not within insulating force scope","E_NOCONV")
    grad=mf.nuc_grad_method()
    _need(type(grad) is Gradients and grad.grid_response is False and grad.grids is None,
          "unexpected periodic analytic force or moving grid")
    g=np.asarray(grad.kernel())
    _need(g.shape==(len(spec["atoms"]),3) and not np.iscomplexobj(g) and np.isfinite(g).all(),
          "nonfinite periodic analytic nuclear derivative")
    o=np.asarray(mf.mo_occ)[0]==2
    return native,g.tolist(),(cell,np.asarray(mf.mo_coeff)[0][:,o])


def _independent(spec,positions,reference,tables):
    from pyscf.pbc import gto,dft,df
    from pyscf.pbc.dft.gen_grid import UniformGrids
    import numpy as np
    cell0,O=reference
    frac=_canonical_positions(spec,positions)
    lat=np.array(_lattice(spec))
    q=np.array(frac)*lat
    cell=gto.Cell()
    cell.unit="Bohr"
    cell.a=np.diag(lat)
    syms=[r["symbol"] for r in spec["atoms"]]
    cell.atom=[(s,x.tolist()) for s,x in zip(syms,q)]
    cell.basis={s:tables[s]["basis_shells"] for s in sorted(set(syms))}
    cell.pseudo={s:tables[s]["pseudo_parameters"] for s in sorted(set(syms))}
    cell.dimension,cell.charge,cell.spin=3,0,0
    cell.cart=cell.symmetry=False
    cell.precision,cell.max_memory,cell.verbose=C.PRECISION,550,0
    cell.exp_to_discard=None
    cell.mesh=np.asarray(spec["mesh"],dtype=int)
    cell.build()
    _need(cell.nao_nr()==O.shape[0],"periodic finite-difference basis dimension changed")
    mf=dft.RKS(cell,kpt=np.zeros(3),xc="PBE",exxdiv=None)
    mf.with_df=df.FFTDF(cell,kpts=np.zeros((1,3)))
    mf.with_df.mesh=cell.mesh.copy()
    mf.grids=UniformGrids(cell)
    mf.grids.mesh=cell.mesh.copy()
    mf.small_rho_cutoff=0.
    mf.nlc=""
    mf.chkfile=None
    mf.max_cycle=120
    mf.init_guess="1e"
    mf.conv_tol,mf.conv_tol_grad=RKS_TOL,RKS_GRAD
    E=float(mf.kernel())
    _need(mf.converged and C._finite(E),"scalar periodic reference did not converge","E_NOCONV")
    o=mf.mo_occ==2
    _need(o.sum()==O.shape[1] and np.isin(mf.mo_occ,[0,2]).all() and np.isfinite(mf.mo_energy).all(),
          "scalar periodic occupancy changed","E_NOCONV")
    S=gto.intor_cross("int1e_ovlp",cell0,cell,kpt=np.zeros(3))
    s=float(np.linalg.svd(O.conj().T@S@mf.mo_coeff[:,o],compute_uv=False)[-1])
    P=mf.make_rdm1()
    trace=np.trace(P@mf.get_ovlp())
    charge=np.dot(mf.get_rho(dm=P),mf.grids.weights)
    _need(abs(trace.imag)<1e-9 and abs(charge.imag)<1e-9,"scalar reference evaluated nonreal charge")
    record=dict(positions_fractional=frac,energy_hartree_per_cell=E,
        orbital_gradient_norm=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ))),
        gap_hartree=float(mf.mo_energy[~o].min()-mf.mo_energy[o].max()),
        minimum_occupied_overlap=s,ao_density_electrons=float(trace.real),uniform_grid_electrons=float(charge.real))
    _ref_check(spec,record,positions)
    return record


def _physical(spec):
    import numpy as np
    frame=fit=bond=None
    if spec["operation"]=="relax_diatomic_stretch":
        from scipy.optimize import brentq
        frame=_frame(spec)
        ni,Gi,(ci,Oi)=_analytic(spec,_point(frame,frame["initial_bond_bohr"]))
        trials={}
        calls=0
        def fun(b):
            nonlocal calls
            k=float(b)
            if k not in trials:
                nr,gr,(c,O)=_analytic(spec,_point(frame,k))
                from pyscf.pbc import gto
                ss=gto.intor_cross("int1e_ovlp",ci,c,kpt=np.zeros(3))
                mm=float(np.linalg.svd(Oi.conj().T@ss@O,compute_uv=False)[-1])
                _need(mm>=.935,"diatomic potential samples changed the occupied electronic branch","E_NOCONV")
                trials[k]=_slope(frame,gr)
                calls+=1
            return trials[k]
        lo,hi=frame["search_bracket_bohr"]
        br=[fun(lo),fun(hi)]
        _need(br[0]<0<br[1],"no local minimum bracketed at fixed midpoint and orientation","E_NOCONV")
        bond=float(brentq(fun,lo,hi,xtol=8e-8,maxiter=40))
        center=_point(frame,bond)
        fit=dict(initial_energy_hartree_per_cell=ni["energy_hartree_per_cell"],
                 bracket_ionic_derivatives=br,evaluations=calls,signed_initial_bond_gradient=_slope(frame,Gi),
                 independent_stretch_scalar=[])
    else:
        center=_positions(spec)
    g,J,native=_analytic(spec,center)
    tables=g["resolved_gth_tables"]
    def rho(x):
        return _independent(spec,x,native,tables)
    refs=[dict(index=k,row=rho(x)) for k,x in _numeric_rows(center)]
    if fit is not None:
        fit["independent_stretch_scalar"]=[dict(sign_step=[s,h],row=rho(_point(frame,bond+s*h)))
                                           for h in STEPS for s in (-1,1)]
        tr,tg,(tc,TO)=_analytic(spec,_origin_probe(spec,center))
        # Compare to the center state's orbitals transported after translating
        # the entire physical geometry by precisely the tested grid offset.
        from pyscf.pbc import gto
        inherited=native[0].copy()
        wrapped=_canonical_positions(spec,_origin_probe(spec,center))
        inherited=inherited.set_geom_((np.asarray(wrapped)*np.asarray(_lattice(spec))),unit="Bohr",inplace=False)
        overlap=gto.intor_cross("int1e_ovlp",inherited,tc,kpt=np.zeros(3))
        alignment=float(np.linalg.svd(native[1].conj().T@overlap@TO,compute_uv=False)[-1])
        _need(alignment>.99, "translated-origin control left the same Gamma electronic branch","E_NOCONV")
        fit["shifted_origin_probe"]=dict(native=tr,gradient_hartree_per_bohr=tg,transported_occupied_overlap=alignment)
    e=dict(analytic_center=g,analytic_gradient_hartree_per_bohr=J,analytic_solver="pyscf.pbc.grad.krks.Gradients",
           reference_center=rho(center),reference_points=refs,
           final_bond_bohr=bond,midpoint_and_axis=frame,relaxation=fit)
    return dict(schema=RESULT,ok=True,request=spec,request_sha256=C._digest(spec),evidence=e,summary=_analyze(spec,e))


def _worker(in_path,out_path):
    try:
        result={"ok":True,"data":_physical(normalize(C._read_json(in_path)))}
    except ImportError:
        result={"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"selected Python lacks pinned periodic dependencies"}}
    except PBCError as e:
        result={"ok":False,"error":{"code":e.code,"message":str(e)}}
    except Exception as e:
        result={"ok":False,"error":{"code":"E_COMPUTE","message":("periodic ionic worker: "+type(e).__name__+": "+str(e))[:480]}}
    Path(out_path).write_bytes(C._canonical(result))
    return 0 if result["ok"] else 1


def run(task, *, pyscf_python=None, timeout=240):
    if not sys.platform.startswith(("linux", "win")) or not C._finite(timeout) or not 1<=timeout<=360:
        raise PBCError("E_USAGE","periodic ionic supports Linux/Windows CPU and a 1..360 second timeout")
    try:
        spec=normalize(C._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except PBCError:
        raise
    except (OSError,UnicodeError,ValueError,TypeError) as e:
        raise PBCError("E_INPUT",str(e)) from e
    return K._launch(spec,pyscf_python,timeout,__file__,verify)


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal PBC ionic worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))

