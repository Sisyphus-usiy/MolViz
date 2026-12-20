"""Numerical normal stress for a bounded fixed-fraction Gamma PBE/GTH cell."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import sys

if __package__:
    from . import pbc_kmesh as K
else:
    from importlib.util import spec_from_file_location, module_from_spec
    _s = spec_from_file_location("_molviz_pbc_kmesh", Path(__file__).with_name("pbc_kmesh.py"))
    K = module_from_spec(_s)
    _s.loader.exec_module(K)
C = K.common
PBCError = C.PBCError

INPUT = "molviz.pbc-pbe-diagonal-stress/1"
RESULT = "molviz.pbc-pbe-diagonal-stress-result/1"
STEPS = (.004,.002)
ORIGIN_MESH_SHIFTS = ((0.,0.,0.),(.5,1/3,.2))
HA_BOHR3_TO_GPA = 29421.0156965221
CAP_GRID = 150_000
MAX_ATOMS = 3
MAX_AO = 24
SCF_TOL = 2e-12
SCF_GRAD_TOL = 5e-8
MAX_GRAD = 7e-8
MIN_GAP = .025
MIN_GRID_OVERLAP = .995
GRID_GRAM_TOL = .003
STEP_P_GATE = 2e-6             # absolute Ha/bohr^3 at the original cell volume
ORIGIN_P_GATE = 2e-6
ISO_STEP_P_GATE = 4e-6
ISO_CHECK_P_GATE = 2e-7
AXES = ("x","y","z")
ROWS = {"shift_slot","mode","log_strain","lengths_angstrom","fractional_positions","mesh",
    "energy_hartree_per_cell","energy_components_hartree","num_ao","num_electrons",
    "orbital_residual_hartree","frontier_gap_hartree","ao_overlap_min_eigenvalue",
    "ao_electrons","grid_electrons","grid_gram_defect","branch_overlap"}


def _need(test,message,code="E_COMPUTE"):
    if not test:
        raise PBCError(code,message)


def _read(task):
    if type(task) is dict:
        return task
    _need(isinstance(task,(str,os.PathLike)), "stress task must be a JSON object or file","E_INPUT")
    def nonfinite(_):
        raise ValueError("nonfinite JSON constant")
    try:
        from .portable_input import open_regular
        with open_regular(task) as f:
            info = os.fstat(f.fileno())
            _need(stat.S_ISREG(info.st_mode) and info.st_size<=C.MAX_BYTES,
                  "stress input must be a regular JSON file of at most 128 KiB","E_INPUT")
            text=f.read(C.MAX_BYTES+1)
        _need(len(text)<=C.MAX_BYTES,"stress input exceeds 128 KiB","E_INPUT")
        return json.loads(text.decode("utf-8"),object_pairs_hook=C._unique_pairs,parse_constant=nonfinite)
    except PBCError:
        raise
    except (OSError,UnicodeError,ValueError,TypeError,OverflowError,RecursionError) as exc:
        raise PBCError("E_INPUT", "invalid stress JSON input: "+str(exc)[:180]) from None


def normalize(req):
    _need(type(req) is dict and set(req)==set(C._ARGB) and req.get("schema")==INPUT,
          "require the declared numerical Gamma diagonal-stress schema; no undeclared keys","E_USAGE")
    spec=C.normalize(dict(req,schema=C.INPUT_SCHEMA))
    _need(len(spec["atoms"])<=MAX_ATOMS and math.prod(spec["mesh"])<=CAP_GRID,
          "diagonal stress allows at most 3 atoms and 150000 FFT/XC grid points","E_USAGE")
    spec["schema"]=INPUT
    # Ensure every actual node lies in the existing cell/geometry scope, not just center.
    for slot,axis,h in _plan():
        a,frac=_geometry(spec,slot,axis,h)
        tmp=dict(spec,schema=C.INPUT_SCHEMA,cell_angstrom=a,
                 atoms=[dict(symbol=w["symbol"],fractional=x) for w,x in zip(spec["atoms"],frac)])
        C.normalize(tmp)
    return spec


def _plan():
    # A complete diagonal stencil at both origins; isotropic consistency at origin zero.
    for slot in range(2):
        yield slot,"center",0.
        for axis in AXES+(("xyz",) if slot==0 else ()):
            for h in STEPS:
                yield slot,axis,-h
                yield slot,axis,h


def _geometry(spec,slot,axis,h):
    a=[x*math.exp(h) if d in axis else x for x,d in zip(spec["cell_angstrom"],AXES)] if axis!="center" else list(spec["cell_angstrom"])
    shifts=[x/n for x,n in zip(ORIGIN_MESH_SHIFTS[slot],spec["mesh"])]
    frac=[[(f+x)%1. for f,x in zip(w["fractional"],shifts)] for w in spec["atoms"]]
    return a,frac


def _signature(tables,spec):
    species=set(a["symbol"] for a in spec["atoms"])
    _need(type(tables) is dict and set(tables)==species,"missing exact GTH model receipt")
    counts={}
    for symbol in species:
        t=tables[symbol]
        _need(type(t) is dict and set(t)=={"basis_name","pseudo_name","basis_shells",
                   "pseudo_parameters","table_sha256"} and t["basis_name"]==spec["basis"][symbol]
              and t["pseudo_name"]==spec["pseudopotentials"][symbol],
              "GTH table scope or label mismatches declared model")
        shells,pp=t["basis_shells"],t["pseudo_parameters"]
        counts[symbol]=C._table_ao_count(shells)
        _need(type(pp) is list and len(pp)>=5 and type(pp[0]) is list and bool(pp[0])
              and all(type(x) is int and x>=0 for x in pp[0]) and sum(pp[0])==C.CORE[symbol]
              and t["table_sha256"]==C._digest([shells,pp]),"GTH label/valence signature changed")
    nao=sum(counts[a["symbol"]] for a in spec["atoms"])
    ne=sum(C.CORE[a["symbol"]] for a in spec["atoms"])
    _need(0<ne//2<nao<=MAX_AO,"stress model outside occupied and virtual ≤24 AO scope","E_USAGE")
    return nao,ne


def _derive(spec,evidence):
    keys={"model","gth_tables","shifted_origin_translated_state_overlap","samples"}
    model=dict(xc="PBE",pyscf=C.PYSCF_VERSION,solver="conventional single Gamma RKS",
               df="FFTDF",xc_grid="UniformGrids",cell_precision=C.PRECISION,
               scf_energy_tolerance=SCF_TOL,scf_grad_tolerance=SCF_GRAD_TOL)
    _need(type(evidence) is dict and set(evidence)==keys and evidence["model"]==model,
          "missing or changed stress model witness")
    nao,ne=_signature(evidence["gth_tables"],spec)
    trans=evidence["shifted_origin_translated_state_overlap"]
    _need(C._finite(trans) and MIN_GRID_OVERLAP<=trans<=1.00000001,
          "shifted real-space grid left the reference occupied branch","E_NOCONV")
    points=evidence["samples"]
    plans=list(_plan())
    _need(type(points) is list and len(points)==len(plans),"incomplete signed strain witness")
    vals={}
    worst_res=0.
    min_overlap=trans
    for row,(slot,axis,h) in zip(points,plans):
        aa,ff=_geometry(spec,slot,axis,h)
        _need(type(row) is dict and set(row)==ROWS
              and type(row["shift_slot"]) is int and row["shift_slot"]==slot and row["mode"]==axis
              and type(row["log_strain"]) is float and row["log_strain"]==h
              and C._numbers(row["lengths_angstrom"],3) and row["lengths_angstrom"]==aa
              and type(row["fractional_positions"]) is list
              and all(C._numbers(x,3) for x in row["fractional_positions"])
              and row["fractional_positions"]==ff
              and type(row["mesh"]) is list and all(type(x) is int for x in row["mesh"]) and row["mesh"]==spec["mesh"]
              and type(row["num_ao"]) is int and row["num_ao"]==nao
              and type(row["num_electrons"]) is int and row["num_electrons"]==ne,
              "strain sample has wrong provenance, fixed fractional coordinates or grid counts")
        s=row["energy_components_hartree"]
        energies={"one_electron","hartree","xc","ion_ewald"}
        vals_=("energy_hartree_per_cell","orbital_residual_hartree","frontier_gap_hartree",
               "ao_overlap_min_eigenvalue","ao_electrons","grid_electrons","grid_gram_defect","branch_overlap")
        _need(type(s) is dict and set(s)==energies and all(C._finite(x) for x in s.values())
              and all(C._finite(row[key]) for key in vals_) and
              abs(math.fsum(s.values())-row["energy_hartree_per_cell"])<=2e-9,
              "invalid signed sample energy or per-term closure")
        _need(0<=row["orbital_residual_hartree"]<=MAX_GRAD and row["frontier_gap_hartree"]>=MIN_GAP
              and row["ao_overlap_min_eigenvalue"]>=1e-7 and abs(row["ao_electrons"]-ne)<=2e-8
              and abs(row["grid_electrons"]-ne)<=2e-3*ne and 0<=row["grid_gram_defect"]<=GRID_GRAM_TOL
              and MIN_GRID_OVERLAP<=row["branch_overlap"]<=1.00000001,
              "strain sample insulating root/charge/branch or mesh integration guard failed","E_NOCONV")
        worst_res=max(worst_res,row["orbital_residual_hartree"])
        min_overlap=min(min_overlap,row["branch_overlap"])
        vals[slot,axis,h]=row["energy_hartree_per_cell"]
    vol=math.prod(x/C.BOHR_ANGSTROM for x in spec["cell_angstrom"])
    def extrap(slot,axis):
        pair=[math.fsum((vals[slot,axis,h],-vals[slot,axis,-h]))/(2*h*vol) for h in STEPS]
        return (4*pair[1]-pair[0])/3,abs(pair[1]-pair[0])
    ex=[[extrap(slot,axis) for axis in AXES] for slot in range(2)]
    sigma,other=[[x[0] for x in y] for y in ex]
    drift=max(x[1] for y in ex for x in y)
    off_origin=max(abs(x-y) for x,y in zip(sigma,other))
    iso,idrift=extrap(0,"xyz")
    iso_diff=abs(iso-math.fsum(sigma))
    _need(drift<=STEP_P_GATE and idrift<=ISO_STEP_P_GATE and iso_diff<=ISO_CHECK_P_GATE,
          "strain derivative not resolved across step sizes or isotropic check "
          f"(diagonal {drift:.5g}, isotropic {idrift:.5g}, trace delta {iso_diff:.5g} Ha/bohr^3)", "E_NOCONV")
    _need(off_origin<=ORIGIN_P_GATE,
          f"grid-origin shift changes normal stress too much ({off_origin:.5g} Ha/bohr^3); refine mesh","E_NOCONV")
    p=-math.fsum(sigma)/3
    return dict(
        scope="numerical normal stress of declared finite Gamma grid; fixed fractional coordinates",
        stress_sign="positive tensile = (1/V0) dE/d(log lattice length); pressure = negative mean",
        normal_stress_axes=list(AXES),original_volume_bohr3=vol,
        net_pressure_hartree_per_bohr3=p,net_pressure_gpa=p*HA_BOHR3_TO_GPA,
        normal_stress_hartree_per_bohr3=sigma, normal_stress_gpa=[x*HA_BOHR3_TO_GPA for x in sigma],
        conversion_gpa_per_hartree_per_bohr3=HA_BOHR3_TO_GPA,
        pressure_from_isotropic_check_hartree_per_bohr3=-iso/3,
        isotropic_check_trace_discrepancy_hartree_per_bohr3=iso_diff,
        max_normal_signed_step_drift_hartree_per_bohr3=drift,
        isotropic_signed_step_drift_hartree_per_bohr3=idrift,
        shifted_origin_check_normal_stress_hartree_per_bohr3=other,
        max_tested_grid_origin_change_hartree_per_bohr3=off_origin,
        origin_shift_fraction_of_grid_spacing=list(ORIGIN_MESH_SHIFTS[1]),
        energy_at_original_center_hartree=vals[0,"center",0.],
        energy_at_tested_shifted_origin_center_hartree=vals[1,"center",0.],
        finest_and_coarse_absolute_log_step=sorted(STEPS),
        support_gates_hartree_per_bohr3=dict(diagonal_step_drift=STEP_P_GATE,
              isotropic_step_drift=ISO_STEP_P_GATE,isotropic_trace_delta=ISO_CHECK_P_GATE,grid_origin_delta=ORIGIN_P_GATE),
        spin_restricted_branch_minimum_tested_fractional_overlap=min_overlap,
        maximum_sample_orbital_residual_hartree=worst_res,
        resolved_sample_count=len(points),off_diagonal_stress_calculated=False,
        full_cell_relaxation_or_elastic_tensor=False,
        mesh_basis_k_convergence_certified=False,raw_original_grid_result_not_averaged_or_corrected=True)


def verify(spec,out):
    _need(type(out) is dict and set(out)=={"schema","ok","request","request_sha256","evidence","summary"}
          and out.get("schema")==RESULT and out.get("ok") is True and out.get("request")==spec
          and out.get("request_sha256")==C._digest(spec),"normal stress receipt/request mismatch")
    want=_derive(spec,out["evidence"])
    _need(C._canonical(want)==C._canonical(out["summary"]),"stress summary does not reproduce signed raw energies")
    return out


def _physical(spec):
    import numpy as np
    import pyscf
    from pyscf.pbc import df,dft,gto
    from pyscf.pbc.dft.gen_grid import UniformGrids
    from pyscf.pbc.dft.rks import RKS
    from pyscf.pbc.gto import basis,pseudo

    _need(pyscf.__version__==C.PYSCF_VERSION,"stress requires PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    symbols=[a["symbol"] for a in spec["atoms"]]
    b={s:basis.load(spec["basis"][s],s) for s in sorted(set(symbols))}
    ps={s:pseudo.load(spec["pseudopotentials"][s],s) for s in sorted(set(symbols))}
    tables={s:dict(basis_name=spec["basis"][s],pseudo_name=spec["pseudopotentials"][s],
                basis_shells=C._plain(b[s]),pseudo_parameters=C._plain(ps[s]),
                table_sha256=C._digest([C._plain(b[s]),C._plain(ps[s])])) for s in b}
    nao,ne=_signature(tables,spec)
    mesh=np.asarray(spec["mesh"],dtype=int)
    slots={}

    def subspace(cell,coords,occ):
        ao=cell.eval_gto("PBCGTOval_sph",coords,kpt=np.zeros(3))
        y=(ao@occ)*math.sqrt(cell.vol/len(coords))
        gram=y.conj().T@y
        lam,U=np.linalg.eigh(gram)
        err=float(np.max(np.abs(lam-1.)))
        _need(lam[0]>0 and err<=GRID_GRAM_TOL,"occupied grid basis failed normalization; refine mesh","E_NOCONV")
        qc=(y@U/np.sqrt(lam))@U.conj().T
        return qc,err,2*float(np.trace(gram).real)

    def overlap(p,q):
        return float(np.linalg.svd(p.conj().T@q,compute_uv=False)[-1])

    rows=[];trans=None
    for slot,axis,h in _plan():
        a,frac=_geometry(spec,slot,axis,h)
        cell=gto.Cell()
        cell.unit="Bohr"
        cell.a=np.diag(np.asarray(a)/C.BOHR_ANGSTROM)
        cell.atom=[(s,np.asarray(x)@cell.a) for s,x in zip(symbols,frac)]
        cell.basis,cell.pseudo=b,ps
        cell.dimension,cell.charge,cell.spin=3,0,0
        cell.cart=cell.symmetry=False
        cell.exp_to_discard=None
        cell.precision,cell.max_memory,cell.verbose=C.PRECISION,550,0
        cell.mesh=mesh.copy()
        cell.build()
        _need(cell.nao_nr()==nao and cell.nelectron==ne and np.array_equal(cell.mesh,mesh),
              "actual periodic basis, electrons or grid changed")
        for s in b:
            _need(C._digest([C._plain(cell._basis[s]),C._plain(cell._pseudo[s])])==tables[s]["table_sha256"],
                  "actual periodic basis/pseudopotential tables changed under strain")
        mf=dft.RKS(cell,kpt=np.zeros(3),xc="PBE",exxdiv=None)
        _need(type(mf) is RKS,"conventional single Gamma RKS not selected")
        mf.with_df=df.FFTDF(cell,kpts=np.zeros((1,3)))
        mf.with_df.mesh=mesh.copy()
        mf.grids=UniformGrids(cell)
        mf.grids.mesh=mesh.copy()
        mf.small_rho_cutoff=0.
        mf.nlc=""
        mf.chkfile=None
        mf.init_guess="1e"
        mf.max_cycle=140
        mf.conv_tol,mf.conv_tol_grad=SCF_TOL,SCF_GRAD_TOL
        e=float(mf.kernel())
        _need(mf.converged and math.isfinite(e) and np.array_equal(mf.grids.mesh,mesh)
              and np.array_equal(mf.with_df.mesh,mesh) and len(mf.grids.coords)==math.prod(mesh)
              and not np.any(mf.kpt),
              "periodic signed-strain RKS solve/grid not verified","E_NOCONV")
        occ=np.asarray(mf.mo_occ)
        eps=np.asarray(mf.mo_energy)
        o=occ==2
        _need(len(occ)==nao and o.sum()*2==ne and np.isin(occ,[0,2]).all() and
              np.isfinite(eps).all() and np.isrealobj(eps),
              "periodic stress requires integer insulating occupations","E_NOCONV")
        Cocc=np.asarray(mf.mo_coeff)[:,o]
        actual=np.asarray(mf.grids.coords)
        # Verify matching reduced coordinates under fixed-count deformations.
        red=actual@np.linalg.inv(cell.a)
        if axis!="center":
            _need(np.max(np.abs(red-slots[slot][1]))<=5e-13,"fractional XC grid changed under strain")
        Q,gram,quadrature_ne=subspace(cell,actual,Cocc)
        if axis=="center":
            slots[slot]=(Q,red)
        local_overlap=overlap(Q,slots[slot][0])
        if axis=="center" and slot==1:
            # Compare translated orbitals after pulling the shifted centroid back
            # to the original reference. FFT/XC integrations stayed at their
            # original coordinates; only this overlap diagnostic transports.
            displacement=np.asarray(ORIGIN_MESH_SHIFTS[slot])/mesh@cell.a
            Qtranslated,_,_=subspace(cell,actual+displacement,Cocc)
            trans=overlap(slots[0][0],Qtranslated)
        S=np.asarray(mf.get_ovlp())
        tr=np.trace(np.asarray(mf.make_rdm1())@S)
        _need(abs(tr.imag)<1e-9,"nonreal electronic filling")
        residual=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        frontier=float(eps[~o].min()-eps[o].max())
        _need(residual<=MAX_GRAD and frontier>=MIN_GAP and local_overlap>=MIN_GRID_OVERLAP
              and abs(float(tr.real)-ne)<=2e-8 and abs(quadrature_ne-ne)<=2e-3*ne,
              "strain sample insulating root/charge/branch or mesh integration guard failed","E_NOCONV")
        terms=mf.scf_summary
        rows.append(dict(shift_slot=slot,mode=axis,log_strain=h,lengths_angstrom=a,fractional_positions=frac,
              mesh=mesh.tolist(),energy_hartree_per_cell=e,energy_components_hartree=dict(
                   one_electron=float(terms["e1"]),hartree=float(terms["coul"]),
                   xc=float(terms["exc"]),ion_ewald=float(terms["nuc"])),
              num_ao=nao,num_electrons=ne,orbital_residual_hartree=residual,frontier_gap_hartree=frontier,
              ao_overlap_min_eigenvalue=float(np.linalg.eigvalsh(S).min()),
              ao_electrons=float(tr.real),grid_electrons=quadrature_ne,grid_gram_defect=gram,
              branch_overlap=local_overlap))
    ev=dict(model=dict(xc="PBE",pyscf=C.PYSCF_VERSION,solver="conventional single Gamma RKS",
               df="FFTDF",xc_grid="UniformGrids",cell_precision=C.PRECISION,
               scf_energy_tolerance=SCF_TOL,scf_grad_tolerance=SCF_GRAD_TOL),
            gth_tables=tables,shifted_origin_translated_state_overlap=trans,samples=rows)
    return dict(schema=RESULT,ok=True,request=spec,request_sha256=C._digest(spec),evidence=ev,summary=_derive(spec,ev))


def _worker(src,dst):
    try:
        result={"ok":True,"data":_physical(normalize(_read(src)))}
    except ImportError:
        result={"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"selected Python lacks pinned periodic dependencies"}}
    except PBCError as e:
        result={"ok":False,"error":{"code":e.code,"message":str(e)}}
    except Exception as e:
        result={"ok":False,"error":{"code":"E_COMPUTE","message":
            ("periodic stress worker: "+type(e).__name__+": "+str(e))[:480]}}
    Path(dst).write_bytes(C._canonical(result))
    return int(not result["ok"])


def run(task,*,pyscf_python=None,timeout=900):
    _need(sys.platform.startswith(("linux", "win")) and C._finite(timeout) and 1<=timeout<=1200,
          "numerical Gamma stress is Linux/Windows CPU only; timeout must be 1..1200 s","E_USAGE")
    spec=normalize(_read(task))
    return K._launch(spec,pyscf_python,timeout,__file__,verify)


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal PBC stress worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
