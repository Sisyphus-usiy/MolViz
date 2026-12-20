"""Bounded static CCSD(T) electronic response from fully relaxed field energies."""
from __future__ import annotations
import math
import sys
import time

if __package__:
    from . import rccsd_late_diis
else:
    import rccsd_late_diis

OPTION="ccsd_t_polarizability"
SCHEMA="molviz.ccsd-t-static-dipole-polarizability/1"
VERSION="2.15.1"
FIELD=0.002
FIELD_FINE=FIELD/2
SCF_TOL=1e-13
CC_TOL=5e-15
CC_AMP_TOL=1e-12
RHF_GRAD=1e-8
CC_FP=3e-10
CC_ESTEP=3e-13
GAP_MIN=.06
AO_MAX=16
ATOM_MAX=4
BOHR_ANGSTROM=0.52917721092
WALL_BUDGET=100
OVERLAP_MIN=.985
DRIFT_MAX=.05
TRIPLES_CORR_MAX=.20
POLISH_ITERATIONS=6
POLISH_AMPLITUDE_TRUST=1e-8
POLISH_TOTAL_TRUST=3e-12
DIRECTION_TAGS=("x","y","z","x+y","x-y","x+z","x-z","y+z","y-z")
_SHIFT=(.319,-.571,.137)

def requested(raw,job_type=None,method=None,engine=None):
    rccsd_late_diis.requested(raw)
    value=raw.get(OPTION,False)
    if type(value) is not bool:
        raise ValueError(OPTION+" must be true or false")
    if OPTION in raw and ((job_type is not None and job_type!="sp")
                         or (method is not None and str(method).strip().upper() not in {"CCSD(T)","CCSD-T"})
                         or (engine is not None and engine!="pyscf")):
        raise ValueError(OPTION+" requires PySCF method=CCSD(T), job_type=sp")
    return value

def task_settings(raw):
    if type(raw) is not dict or not requested(raw):
        raise ValueError("An explicit CCSD(T) field response request is required")
    permitted={OPTION,"device","df","allow_cpu_fallback","frozen_core","reference",rccsd_late_diis.OPTION}
    if (set(raw)-permitted or raw.get("df",False) is not False
            or raw.get("allow_cpu_fallback",False) is not False
            or type(raw.get("frozen_core",0)) is not int or raw.get("frozen_core",0)!=0
            or str(raw.get("device","cpu")).strip().lower()!="cpu"
            or str(raw.get("reference","RHF")).strip().upper()!="RHF"):
        raise ValueError("CCSD(T) field response requires conventional RHF, zero frozen orbitals, no fallback, and no other calculation options")
    native={OPTION:True,"df":False,"frozen_core":0}
    late=rccsd_late_diis.requested(raw)
    if late is not None:
        native[rccsd_late_diis.OPTION]=late
    return native

def scope(job_type,method,charge,mult,device,solvent,ecp,basis,natoms,nelec):
    if not (sys.platform.startswith(("linux", "win")) and job_type=="sp"
            and method in {"CCSD(T)","CCSD-T"} and device=="cpu"
            and type(charge) is int and charge==0 and type(mult) is int and mult==1
            and not solvent and not ecp and str(basis).lower() not in {"gen","genecp"}
            and type(natoms) is int and 2<=natoms<=ATOM_MAX
            and type(nelec) is int and 2<=nelec<2*AO_MAX and nelec%2==0):
        raise ValueError("CCSD(T) field response is neutral gas-phase all-electron CPU SP only (2–4 atoms)")

def _number(x):
    return type(x) in (int,float) and math.isfinite(x) and abs(x)<=1e6

def _vec(x):
    return type(x) is list and len(x)==3 and all(map(_number,x))

def _bounded(x,limit):
    return _number(x) and 0<=x<=limit

def _directions():
    t=1/math.sqrt(2)
    return [[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[t,t,0.],[t,-t,0.],
            [t,0.,t],[t,0.,-t],[0.,t,t],[0.,t,-t]]

def _schedule():
    return [(h,tag,sign,[sign*h*d for d in v])
            for h in (FIELD,FIELD_FINE) for tag,v in zip(DIRECTION_TAGS,_directions())
            for sign in (-1,1)]

def _difference_test(actual,expected,absolute,relative):
    return abs(actual-expected)<=absolute+relative*max(abs(actual),abs(expected))

def _point(record,field,nuc,nelec):
    keys={"field_au","rhf_electronic_field_energy_hartree","nuclear_field_term_hartree",
          "rhf_total_hartree","ccsd_corr_hartree","triples_hartree","total_hartree",
          "scf_converged","ccsd_converged","rhf_cycles","ccsd_cycles",
          "rhf_gradient_norm","ccsd_fixed_point_error","ccsd_correlation_step_delta_hartree",
          "min_orbital_gap_hartree","occupied_overlap_min","virtual_overlap_min","aligned_amplitude_delta",
          "prepolish_fixed_point_error","prepolish_energy_step_hartree","polish_steps",
          "polish_amplitude_displacement","polish_total_displacement_hartree"}
    if (type(record) is not dict or set(record)!=keys or record["field_au"]!=field
            or not _vec(record["field_au"]) or record["scf_converged"] is not True
            or record["ccsd_converged"] is not True):
        raise ValueError("Missing, reordered, or unconverged CCSD(T) field point")
    for key in ("rhf_cycles","ccsd_cycles"):
        if type(record[key]) is not int or not 1<=record[key]<=100:
            raise ValueError("Invalid field solver cycle count")
    for key,lim in (("rhf_gradient_norm",RHF_GRAD),("ccsd_fixed_point_error",CC_FP),
                    ("ccsd_correlation_step_delta_hartree",CC_ESTEP),("aligned_amplitude_delta",DRIFT_MAX)):
        if not _bounded(record[key],lim):
            raise ValueError("Field branch or stationary amplitude check failed: "+key)
    count=record["polish_steps"]
    olderr,oldE=record["prepolish_fixed_point_error"],record["prepolish_energy_step_hartree"]
    if (type(count) is not int or not 0<=count<=POLISH_ITERATIONS
            or not _bounded(olderr,1e6) or not _bounded(oldE,1e6)
            or not _bounded(record["polish_amplitude_displacement"],POLISH_AMPLITUDE_TRUST)
            or not _bounded(record["polish_total_displacement_hartree"],POLISH_TOTAL_TRUST)
            or (count==0 and (olderr!=record["ccsd_fixed_point_error"] or oldE!=record["ccsd_correlation_step_delta_hartree"]
                or record["polish_amplitude_displacement"]!=0 or record["polish_total_displacement_hartree"]!=0))
            or (count and olderr<=CC_FP and oldE<=CC_ESTEP)):
        raise ValueError("CCSD(T) bounded polishing evidence is incomplete")
    for k in ("occupied_overlap_min","virtual_overlap_min"):
        if not _number(record[k]) or not OVERLAP_MIN<=record[k]<=1+1e-9:
            raise ValueError("Field reference occupied/virtual spaces do not match zero field")
    if not _number(record["min_orbital_gap_hartree"]) or record["min_orbital_gap_hartree"]<GAP_MIN:
        raise ValueError("Small RHF/CCSD denominator gap")
    e,shift,hf,c,t,E=[record[k] for k in ("rhf_electronic_field_energy_hartree","nuclear_field_term_hartree",
                       "rhf_total_hartree","ccsd_corr_hartree","triples_hartree","total_hartree")]
    if not all(map(_number,(e,shift,hf,c,t,E))):
        raise ValueError("Nonfinite CCSD(T) field energy component")
    nuclear=-math.fsum(a*b for a,b in zip(field,nuc))
    if (abs(shift-nuclear)>1e-13 or abs(math.fsum((e,shift,-hf)))>2e-12
            or abs(math.fsum((hf,c,t,-E)))>2e-12 or c>1e-8
            or abs(t)>max(1e-10,TRIPLES_CORR_MAX*abs(c)) or (nelec==2 and abs(t)>1e-10)):
        raise ValueError("Field energy components, sign, or perturbative triples diagnostic fail")
    return hf,E

def _tensor(curves):
    d=[row for row in curves[:3]]
    result=[[d[i] if i==j else 0. for j in range(3)] for i in range(3)]
    for a,(i,j) in enumerate(((0,1),(0,2),(1,2))):
        qplus,qminus=curves[3+2*a:5+2*a]
        if not _difference_test(qplus+qminus,d[i]+d[j],5e-4,1e-3):
            raise ValueError("Mixed-field diagonal closure failed")
        result[i][j]=result[j][i]=(qplus-qminus)/2
    return result

def _curvature(samples,e0,level,key):
    h=(FIELD,FIELD_FINE)[level]
    pair=samples[level*18:(level+1)*18]
    values,odd=[],[]
    for a,b in zip(pair[::2],pair[1::2]):
        minus,plus=a[key],b[key]
        values.append(math.fsum((2*e0,-minus,-plus))/(h*h))
        odd.append((plus-minus)/(2*h))
    return values,odd

def summarize(origin,nuc,origin_error,zero,samples,nao,nelec):
    import numpy as np
    if (not _vec(origin) or not _vec(nuc) or not _bounded(origin_error,5e-10)
            or type(nao) is not int or type(nelec) is not int or nelec%2 or not 1<=nelec//2<nao<=AO_MAX
            or type(samples) is not list or len(samples)!=36):
        raise ValueError("Missing CCSD(T) finite-field model or complete symmetric stencil")
    h0,E0=_point(zero,[0.,0.,0.],nuc,nelec)
    if zero["occupied_overlap_min"]!=1 or zero["virtual_overlap_min"]!=1 or zero["aligned_amplitude_delta"]!=0:
        raise ValueError("Zero-field branch is not its own reference")
    for row,(_,_,_,field) in zip(samples,_schedule()):
        _point(row,field,nuc,nelec)
    def tensor(e0,key):
        coarse,eodd=_curvature(samples,e0,0,key)
        fine,fodd=_curvature(samples,e0,1,key)
        if (any(not _difference_test(a,b,3e-4,1.5e-3) for a,b in zip(coarse,fine))
                or any(not _difference_test(a,b,3e-5,1e-3) for a,b in zip(eodd,fodd))):
            raise ValueError("Field step halving failed to stabilize curvature or odd response")
        A,B=_tensor(coarse),_tensor(fine)
        rich=[[(4*B[i][j]-A[i][j])/3 for j in range(3)] for i in range(3)]
        if not all(_number(x) for row in rich for x in row) or min(np.linalg.eigvalsh(rich)) < -3e-4:
            raise ValueError("Extrapolated tensor failed the static positive-response tolerance")
        return A,B,rich,max(abs(a-b) for a,b in zip(coarse,fine))
    A,B,rich,dev=tensor(E0,"total_hartree")
    _,_,href,hdev=tensor(h0,"rhf_total_hartree")
    return dict(schema=SCHEMA,backend_version=VERSION,method="conventional-RHF-CCSD(T)-field-energies",
        derivative="negative-energy-hessian",units="au",extrapolation="richardson-o2",axis_order=["x","y","z"],
        field_coarse_au=FIELD,field_fine_au=FIELD_FINE,direction_order=list(DIRECTION_TAGS),
        origin_bohr=origin,nuclear_dipole_e_bohr=nuc,origin_translation_delta_bohr=list(_SHIFT),
        position_operator_translation_error_au=origin_error,nao=nao,total_electrons=nelec,
        tensor_au=rich,mean_au=math.fsum(rich[i][i] for i in range(3))/3,
        tensor_coarse_au=A,tensor_fine_au=B,max_directional_step_change_au=dev,
        rhf_reference_tensor_au=href,rhf_max_directional_step_change_au=hdev,
        zero_field=zero,field_samples=samples)

def verify(payload,energy,nao,nelec,origin=None,nuclear_dipole=None):
    import json
    if type(payload) is not dict or not _number(energy):
        raise ValueError("Missing CCSD(T) finite-field receipt or zero-field total")
    expected=summarize(payload.get("origin_bohr"),payload.get("nuclear_dipole_e_bohr"),
                payload.get("position_operator_translation_error_au"),payload.get("zero_field"),
                payload.get("field_samples"),nao,nelec)
    if (json.dumps(expected,sort_keys=True,allow_nan=False)!=json.dumps(payload,sort_keys=True,allow_nan=False)
            or expected["zero_field"]["total_hartree"]!=energy
            or (origin is not None and (not _vec(origin) or math.dist(origin,expected["origin_bohr"])>1e-7))
            or (nuclear_dipole is not None and (not _vec(nuclear_dipole)
                or math.dist(nuclear_dipole,expected["nuclear_dipole_e_bohr"])>1e-7))):
        raise ValueError("CCSD(T) tensor payload differs from energy stencil or zero-field request")
    return expected

def _polish_amplitudes(cc,t1,t2,eris,native_corr):
    """Bounded direct CC updates, never accept unless original gates pass."""
    import numpy as np
    initial=(t1.copy(),t2.copy())

    def packed_norm(a,b,c,d):
        return float(np.linalg.norm(cc.amplitudes_to_vector(a-c,b-d)))

    def observe(a,b):
        q=float(cc.energy(a,b,eris))
        an,bn=cc.update_amps(a,b,eris)
        if not all(np.isrealobj(x) and np.isfinite(x).all() for x in (a,b,an,bn)):
            raise ArithmeticError("Nonfinite CCSD amplitudes during fixed-point check")
        err=packed_norm(an,bn,a,b)
        dEc=abs(float(cc.energy(an,bn,eris))-q)
        if not _number(q) or not _number(err) or not _number(dEc):
            raise ArithmeticError("Nonfinite CCSD amplitude or energy-step diagnostic")
        return q,an,bn,err,dEc,max(err/CC_FP,dEc/CC_ESTEP)

    prior=observe(t1,t2)
    if abs(prior[0]-native_corr)>1e-13:
        raise ArithmeticError("Final native CCSD energy does not match its amplitudes")
    olderr,oldE=prior[3:5]
    steps=0
    while prior[5]>1 and steps<POLISH_ITERATIONS:
        accepted=None
        for beta in (1.,.5):
            a,b=t1+beta*(prior[1]-t1),t2+beta*(prior[2]-t2)
            if packed_norm(a,b,*initial)>POLISH_AMPLITUDE_TRUST:
                continue
            new=observe(a,b)
            # The final combined CCSD(T) energy is checked separately below.
            if abs(new[0]-native_corr)>POLISH_TOTAL_TRUST or new[5]>=prior[5]:
                continue
            if accepted is None or new[5]<accepted[2][5]:
                accepted=a,b,new
            if new[5]<=1:
                break
        if accepted is None:
            break
        t1,t2,prior=accepted
        steps+=1
    if prior[5]>1:
        raise ArithmeticError("CCSD fixed-point refinement failed original gates: "
            "initial amplitude %.3g, initial energy step %.3g Ha; "
            "final amplitude %.3g, final energy step %.3g Ha after %d bounded steps"
            % (olderr,oldE,prior[3],prior[4],steps))
    corr=prior[0] if steps else native_corr
    return (t1,t2,corr,prior[3],prior[4],initial,steps,olderr,oldE,
            packed_norm(t1,t2,*initial))


def solve(mol,*,late_diis_spec=None):
    import numpy as np
    import pyscf
    from pyscf import scf
    from pyscf.cc import rccsd
    if pyscf.__version__!=VERSION:
        raise ValueError("CCSD(T) field response requires pinned PySCF "+VERSION)
    pyscf.lib.num_threads(1)
    nao,nelec=int(mol.nao_nr()),int(mol.nelectron)
    n=nelec//2
    if not 1<=n<nao<=AO_MAX or mol.symmetry or mol.has_ecp():
        raise ValueError("Unsupported AO count, symmetry or core model for CCSD(T) response")
    if mol.max_memory<64:
        raise ValueError("CCSD(T) field response requires at least 64 MB configured memory")
    guard=None
    if late_diis_spec is not None:
        binding=rccsd_late_diis.native_preflight(late_diis_spec)
        if binding is None:
            raise ValueError("Missing explicit late-DIIS native solver request")
        guard=rccsd_late_diis.Controller(mol,binding,late_diis_spec["atoms"],DRIFT_MAX)
    mol.max_memory=min(mol.max_memory,256)
    origin=mol.atom_coords().mean(axis=0)
    nuc=np.asarray(mol.atom_charges())@(mol.atom_coords()-origin)
    S=np.asarray(scf.hf.get_ovlp(mol))
    H0=np.asarray(scf.hf.get_hcore(mol))
    def position(o):
        with mol.with_common_orig(o):
            return np.asarray(mol.intor_symmetric("int1e_r",comp=3))
    pos=position(origin)
    translated=position(origin+np.array(_SHIFT))
    origin_error=float(np.max(np.abs(translated-pos+np.array(_SHIFT)[:,None,None]*S)))
    if not _bounded(origin_error,5e-10):
        raise ArithmeticError("AO position failed same-model translated-origin check")
    common=None
    deadline=time.monotonic()+WALL_BUDGET
    def evaluate(f):
        nonlocal common
        if time.monotonic()>deadline:
            raise ArithmeticError("CCSD(T) field response exceeded fixed budget")
        fv=np.asarray(f)
        hcore=H0+np.einsum("x,xij->ij",fv,pos)
        ref=scf.RHF(mol)
        if type(ref) is not scf.hf.RHF or getattr(ref,"with_df",None) is not None:
            raise ValueError("Expected conventional field-perturbed RHF")
        ref.chkfile=None
        ref.get_hcore=lambda *a,**k:hcore
        ref.conv_tol,ref.conv_tol_grad,ref.max_cycle,ref.level_shift=SCF_TOL,1e-9,100,0.
        E0=float(ref.kernel(dm0=None if common is None else common[0].copy()))
        if not ref.converged or not _number(E0):
            raise ArithmeticError("Field RHF solver did not converge")
        C,eps,occ=map(np.asarray,(ref.mo_coeff,ref.mo_energy,ref.mo_occ))
        if (C.shape!=(nao,nao) or eps.shape!=(nao,) or not np.isrealobj(C) or not np.isrealobj(eps)
                or not np.isfinite(C).all() or not np.isfinite(eps).all()
                or not np.array_equal(occ,np.r_[np.full(n,2),np.zeros(nao-n)])
                or np.max(np.abs(C.T@S@C-np.eye(nao)))>1e-8):
            raise ArithmeticError("Unsupported field orbital rank, occupation, or overlap")
        grad=float(np.linalg.norm(ref.get_grad(C,occ)))
        gap=float(np.min(eps[n:])-np.max(eps[:n]))
        if not _bounded(grad,RHF_GRAD) or not _number(gap) or gap<GAP_MIN:
            raise ArithmeticError("Field RHF failed stationary and gap checks")
        occ_align,vir_align,drift=1.,1.,0.
        if common is not None:
            C0=common[1]
            U,d,V=np.linalg.svd(C0[:,:n].T@S@C[:,:n])
            occ_align=float(np.min(d)); PO=U@V
            U,d,V=np.linalg.svd(C0[:,n:].T@S@C[:,n:])
            vir_align=float(np.min(d)); PV=U@V
            if min(occ_align,vir_align)<OVERLAP_MIN:
                raise ArithmeticError("Field RHF orbital subspaces unlike initial branch")
        cc=rccsd.RCCSD(ref,frozen=0)
        cc.chkfile=None
        cc.diis_file=None
        cc.conv_tol,cc.conv_tol_normt,cc.max_cycle=CC_TOL,CC_AMP_TOL,100
        cc.level_shift,cc.cc2,cc.iterative_damping=0.,False,1.
        eris=cc.ao2mo()
        den=np.asarray(eris.mo_energy)
        if not np.isrealobj(den) or not np.isfinite(den).all() or np.min(den[n:])-np.max(den[:n])<GAP_MIN:
            raise ArithmeticError("Small CCSD(T) Fock denominator gap")
        diis_route=guard.attach(cc,center=common is None) if guard is not None else None
        corr,t1,t2=cc.kernel(eris=eris)
        corr=float(corr)
        if not cc.converged or not all(np.isrealobj(a) and np.isfinite(a).all() for a in (t1,t2)):
            raise ArithmeticError("Field CCSD solver did not converge")
        hf_error=abs(math.fsum((float(cc.e_tot),-E0,-corr)))
        if not _bounded(hf_error,2e-12):
            raise ArithmeticError("Field CCSD total/RHF/correlation energy convention failed")
        native_corr=corr
        try:
            t1,t2,corr,err,err_e,initial,steps,olderr,oldE,polish_amp = _polish_amplitudes(cc,t1,t2,eris,native_corr)
        except ArithmeticError as exc:
            raise ArithmeticError("field %s: %s" % (f,exc)) from None
        cc.t1,cc.t2,cc.e_corr=t1,t2,corr
        if common is not None:
            r1=PO@t1@PV.T
            r2=np.einsum("ip,jq,ar,bs,pqrs->ijab",PO,PO,PV,PV,t2,optimize=True)
            drift=float(np.linalg.norm(cc.amplitudes_to_vector(r1-common[2],r2-common[3])))
            if not _bounded(drift,DRIFT_MAX):
                raise ArithmeticError("Field CCSD amplitudes differ materially from zero-field branch")
        t=float(cc.ccsd_t(t1=t1.copy(),t2=t2.copy(),eris=eris))
        polish_total=0.
        if steps:
            native_t=float(cc.ccsd_t(t1=initial[0].copy(),t2=initial[1].copy(),eris=eris))
            polish_total=abs(math.fsum((corr,t,-native_corr,-native_t)))
            if not _bounded(polish_total,POLISH_TOTAL_TRUST):
                raise ArithmeticError("Bounded CCSD polishing changed total including (T) beyond trust threshold")
        shift=-math.fsum(x*float(y) for x,y in zip(f,nuc))
        hf=E0+shift
        E=math.fsum((hf,corr,t))
        row=dict(field_au=f,rhf_electronic_field_energy_hartree=E0,nuclear_field_term_hartree=shift,
                  rhf_total_hartree=hf,ccsd_corr_hartree=corr,triples_hartree=t,total_hartree=E,
                  scf_converged=True,ccsd_converged=True,rhf_cycles=int(ref.cycles),ccsd_cycles=int(cc.cycles),
                  rhf_gradient_norm=grad,ccsd_fixed_point_error=err,ccsd_correlation_step_delta_hartree=err_e,
                  min_orbital_gap_hartree=min(gap,float(np.min(den[n:])-np.max(den[:n]))),
                  occupied_overlap_min=occ_align,virtual_overlap_min=vir_align,aligned_amplitude_delta=drift,
                  prepolish_fixed_point_error=olderr,prepolish_energy_step_hartree=oldE,
                  polish_steps=steps,polish_amplitude_displacement=polish_amp,
                  polish_total_displacement_hartree=polish_total)
        _point(row,f,nuc.tolist(),nelec)
        if guard is not None:
            guard.record(row,diis_route)
        if common is None:
            common=(ref.make_rdm1().copy(),C.copy(),t1.copy(),t2.copy())
        if time.monotonic()>deadline:
            raise ArithmeticError("CCSD(T) field response exceeded fixed budget")
        return row
    zero=evaluate([0.,0.,0.])
    samples=[evaluate(f) for _,_,_,f in _schedule()]
    payload=summarize(origin.tolist(),nuc.tolist(),origin_error,zero,samples,nao,nelec)
    return (payload,guard.finish(payload)) if guard is not None else payload
