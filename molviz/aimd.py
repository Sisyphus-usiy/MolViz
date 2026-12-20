"""Small isolated Born–Oppenheimer RHF molecular-dynamics workflow (Linux)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

INPUT = "molviz.hf-bomd/1"
RESULT = "molviz.hf-bomd-result/1"
PYSCF_VERSION = "2.15.1"
BOHR_A = .529177210903       # CODATA 2018 Bohr radius in Angstrom
AU_TIME_FS = .024188843265857  # hbar / Hartree in fs
AMU_ELECTRON_MASS = 1822.888486209
TABLE = {"H":(1,1.008),"He":(2,4.002602),"C":(6,12.011),"N":(7,14.007),
         "O":(8,15.999),"F":(9,18.998403163),"Ne":(10,20.1797)}
BASIS = {"sto-3g","6-31g(d)"}
KEYS = {"schema","method","basis","charge","multiplicity","atoms","timestep_fs","steps"}
FIXED_FIELD = "fixed_point_charges"
FIELD_EVIDENCE = "embedded_energy_and_gradient"
FIELD_RESULT_TAGS = dict(angular_representation="spherical",external_sites_integrated=False,
    external_sites_time_independent=True,site_site_energy_included=False,mm_mechanics_included=False,
    qm_momentum_conservation_required=False,external_site_kinetic_energy_included=False,
    conserved_energy_model="QM nuclear kinetic + fully relaxed RHF energy with fixed external-site electrostatics")
FIELD_RESERVED_TOPLEVEL = frozenset(FIELD_RESULT_TAGS) | {FIXED_FIELD, FIELD_EVIDENCE, "fixed_field_sha256"}


GRAD_TOL = 1e-7
SCF_TOL = 1e-11
NET_FORCE_TOL = 3e-6
MAX_ABS_DRIFT_HA = 5e-4
MAX_BYTES = 128*1024


class AIMDError(ValueError):
    def __init__(self,code,message):
        super().__init__(message)
        self.code = code


def _number(x,limit=1e12):
    return type(x) in (float,int) and abs(x)<=limit


def _vec(x,limit=1e12):
    return isinstance(x,list) and len(x)==3 and all(_number(v,limit) for v in x)


def _arr(x,n,limit=1e12):
    return isinstance(x,list) and len(x)==n and all(_vec(v,limit) for v in x)


def _json(data):
    return json.dumps(data,allow_nan=False,ensure_ascii=True,sort_keys=True,
                      separators=(",",":")).encode("ascii")


def _digest(data):
    return hashlib.sha256(_json(data)).hexdigest()


def _pairs(pairs):
    out = {}
    for k,v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key: " + k)
        out[k] = v
    return out


def _read(path):
    with open(path,"rb") as f:
        raw = f.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES:
        raise ValueError("AIMD JSON exceeds size limit")
    return json.loads(raw,object_pairs_hook=_pairs)


def _separated(x,unit):
    return all(math.dist(r,u)*unit >= .5 for i,r in enumerate(x) for u in x[:i])


def _embedding():
    if __package__:
        from . import point_charge_embedding
    else:
        # -I worker may use a separate PySCF interpreter without MolViz.
        # Resolve only the actual installed adjacent package.
        root=str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0,root)
        from molviz import point_charge_embedding
    return point_charge_embedding


def _embedded_request(spec,positions_angstrom):
    ep=_embedding()
    return ep.normalize(dict(schema=ep.INPUT,method="RHF",basis=spec["basis"],charge=0,multiplicity=1,
        atoms=[dict(symbol=a["symbol"],position_angstrom=p) for a,p in zip(spec["atoms"],positions_angstrom)],
        point_charges=spec[FIXED_FIELD],gradients=True))


def normalize(raw):
    if not isinstance(raw,dict) or set(raw) not in (KEYS,KEYS|{FIXED_FIELD}):
        raise AIMDError("E_USAGE","AIMD JSON requires "+", ".join(sorted(KEYS))+"; optional fixed_point_charges")
    if (raw["schema"]!=INPUT or raw["method"] not in ("HF","RHF")
            or type(raw["charge"]) is not int or raw["charge"]!=0
            or type(raw["multiplicity"]) is not int or raw["multiplicity"]!=1):
        raise AIMDError("E_USAGE","AIMD supports explicit gas-phase neutral conventional HF/RHF singlet")
    basis = raw["basis"]
    if not isinstance(basis,str) or basis.lower() not in BASIS:
        raise AIMDError("E_USAGE","AIMD basis must be STO-3G or 6-31G(d)")
    dt,n = raw["timestep_fs"],raw["steps"]
    if not (_number(dt) and .01 <= dt <= .5 and type(n) is int and 1 <= n <= 20):
        raise AIMDError("E_USAGE","AIMD requires time step 0.01..0.5 fs and 1..20 steps")
    atoms = raw["atoms"]
    if not isinstance(atoms,list) or not 2 <= len(atoms) <= 8:
        raise AIMDError("E_USAGE","AIMD requires 2..8 supported atoms")
    out = []
    for a in atoms:
        if (not isinstance(a,dict) or set(a)!={"symbol","position_angstrom","velocity_angstrom_per_fs"}
                or not isinstance(a["symbol"],str) or a["symbol"] not in TABLE
                or not _vec(a["position_angstrom"],20.) or not _vec(a["velocity_angstrom_per_fs"],.3)):
            raise AIMDError("E_USAGE","each atom requires a supported element and 3-vectors in Å and Å/fs")
        out.append(dict(symbol=a["symbol"],position_angstrom=list(map(float,a["position_angstrom"])),
                        velocity_angstrom_per_fs=list(map(float,a["velocity_angstrom_per_fs"]))))
    if not _separated([r["position_angstrom"] for r in out],1.):
        raise AIMDError("E_USAGE","interatomic distances must be at least 0.5 Å")
    if sum(TABLE[a["symbol"]][0] for a in out)%2:
        raise AIMDError("E_USAGE","neutral restricted AIMD cannot have an odd electron count")
    spec=dict(raw,method="RHF",basis=basis.lower(),atoms=out,timestep_fs=float(dt))
    if FIXED_FIELD in spec:
        if [a["symbol"] for a in out]!=["H","H"] or dt>.20 or n>8:
            raise AIMDError("E_USAGE","fixed-field AIMD supports only H2, 1..8 steps, and dt ≤ 0.20 fs")
        coords=[a["position_angstrom"] for a in out]
        if not .60<=math.dist(*coords)<=1.10:
            raise AIMDError("E_USAGE","fixed-field AIMD requires a 0.60..1.10 Angstrom H2 bond")
        try:
            evidence=_embedded_request(spec,coords)
        except ValueError as exc:
            raise AIMDError("E_USAGE",str(exc)) from None
        if not all(abs(c["charge_e"])<=.35 for c in evidence["point_charges"]):
            raise AIMDError("E_USAGE","fixed external point charges must have |q| ≤ 0.35 e")
        spec[FIXED_FIELD]=evidence["point_charges"]
    return spec


def _initial(req):
    pos = [[v/BOHR_A for v in a["position_angstrom"]] for a in req["atoms"]]
    vel = [[v*AU_TIME_FS/BOHR_A for v in a["velocity_angstrom_per_fs"]] for a in req["atoms"]]
    m = [TABLE[a["symbol"]][1]*AMU_ELECTRON_MASS for a in req["atoms"]]
    return pos,vel,m,req["timestep_fs"]/AU_TIME_FS


def kinetic(vel,mass):
    return .5*math.fsum(m*math.fsum(c*c for c in u) for m,u in zip(mass,vel))


def _mechanics(spec,potential,*,initial=None):
    """Finite continuous-branch velocity-Verlet trace, with no ionic thermostat."""
    pos,vel,m,dt = _initial(spec)
    if initial is not None:
        pos,vel = initial
    output = []
    try:
        state = potential(pos)
        for i in range(spec["steps"]+1):
            k = kinetic(vel,m)
            e = state["potential_energy_hartree"]
            start = e+k if not output else output[0]["total_energy_hartree"]
            frame = dict(state,step=i,time_fs=i*spec["timestep_fs"],positions_bohr=pos,
                         velocities_bohr_per_atomic_time=vel,kinetic_energy_hartree=k,
                         total_energy_hartree=e+k,energy_change_hartree=e+k-start)
            if not _number(frame["energy_change_hartree"],MAX_ABS_DRIFT_HA):
                raise AIMDError("E_NOCONV","AIMD total-energy drift exceeded 5e-4 Ha at frame %d" % i)
            output.append(frame)
            if i==spec["steps"]:
                break
            old = state["forces_hartree_per_bohr"]
            half = [[v+.5*dt*f/mm for v,f in zip(u,force)] for u,force,mm in zip(vel,old,m)]
            pos = [[x+dt*v for x,v in zip(r,u)] for r,u in zip(pos,half)]
            if not _arr(pos,len(m),70.) or not _separated(pos,BOHR_A):
                raise AIMDError("E_NOCONV","AIMD atom displacement leaves the model scope at frame %d" % (i+1))
            state = potential(pos)
            vel = [[v+.5*dt*f/mm for v,f in zip(u,force)] for u,force,mm in
                   zip(half,state["forces_hartree_per_bohr"],m)]
    except AIMDError:
        # A failed integration never returns a successful partial trajectory.
        raise
    return output


def _trace_receipt(spec,frames,nao):
    result=dict(schema=RESULT,ok=True,request=spec,request_sha256=_digest(spec),pyscf_version=PYSCF_VERSION,
                method="conventional-restricted-HF",force_model="analytic-RHF-nuclear-gradient",
                solver="Born-Oppenheimer",integrator="velocity-Verlet",ensemble="NVE-no-thermostat",
                device="cpu",all_electron=True,scf_conv_tol_hartree=SCF_TOL,ao_count=nao,
                electron_count=sum(TABLE[a["symbol"]][0] for a in spec["atoms"]),
                bohr_angstrom=BOHR_A,atomic_time_fs=AU_TIME_FS,amu_in_electron_masses=AMU_ELECTRON_MASS,
                masses_amu=[TABLE[a["symbol"]][1] for a in spec["atoms"]],
                mass_model="pyscf-standard-isotope-average-amu",
                frames=frames,maximum_abs_energy_change_hartree=max(abs(f["energy_change_hartree"]) for f in frames))
    if FIXED_FIELD in spec:
        result.update(force_model="analytic-RHF-nuclear-gradient-in-fixed-point-charge-electrostatic-field",
                      **FIELD_RESULT_TAGS,fixed_field_sha256=_digest(spec[FIXED_FIELD]))
    return result


def _near(a,b,atol=2e-10):
    return _number(a) and math.isclose(a,b,rel_tol=0.,abs_tol=atol)


def _arr_near(a,b):
    return all(_near(x,y) for v,w in zip(a,b) for x,y in zip(v,w))


def verify(spec,data):
    """Validate scope, unit echoes, every force/energy frame and both Verlet equations."""
    if not isinstance(data,dict) or data.get("ok") is not True or data.get("request")!=spec:
        raise ValueError("missing or mismatched AIMD result")
    if FIXED_FIELD not in spec and FIELD_RESERVED_TOPLEVEL.intersection(data):
        raise ValueError("unrequested fixed-field AIMD top-level evidence")
    nao,frames = data.get("ao_count"),data.get("frames")
    ne = sum(TABLE[a["symbol"]][0] for a in spec["atoms"])
    if (not isinstance(frames,list) or len(frames)!=spec["steps"]+1
            or type(nao) is not int or not ne//2 < nao <= 50):
        raise ValueError("AIMD did not complete every requested frame or its AO scope is invalid")
    expect = _trace_receipt(spec,[{"energy_change_hartree":0.}],nao)
    if any(data.get(k)!=value for k,value in expect.items()
           if k not in ("frames","maximum_abs_energy_change_hartree")):
        raise ValueError("AIMD method, basis request, unit, mass or integrator receipt changed")
    r0,v0,mas,dt = _initial(spec)
    n = len(mas)
    for i,f in enumerate(frames):
        if (not isinstance(f,dict) or type(f.get("step")) is not int or f["step"]!=i
                or not _near(f.get("time_fs"),i*spec["timestep_fs"],1e-12)):
            raise ValueError("AIMD frame index or time is inconsistent")
        pos,vel,forces = (f.get(k) for k in ("positions_bohr","velocities_bohr_per_atomic_time",
                                             "forces_hartree_per_bohr"))
        gradient = f.get("analytic_gradient_hartree_per_bohr")
        e = f.get("potential_energy_hartree")
        gap = f.get("homo_lumo_gap_hartree")
        grad = f.get("orbital_gradient_norm")
        ovl = f.get("adjacent_occupied_space_overlap_min")
        if (not (_arr(pos,n,70.) and _arr(vel,n,1.) and _arr(forces,n,100.) and _arr(gradient,n,100.))
                or not _separated(pos,BOHR_A) or f.get("scf_converged") is not True
                or not all(_number(x) for x in (e,gap,grad,ovl))
                or not 0 <= grad <= GRAD_TOL or gap < .02 or not .95 <= ovl <= 1+1e-10
                or (i==0 and ovl!=1.)
                or any(force!=-g for fr,gr in zip(forces,gradient) for force,g in zip(fr,gr))
                or (FIXED_FIELD not in spec and
                    math.hypot(*(math.fsum(u[j] for u in forces) for j in range(3))) > NET_FORCE_TOL)):
            raise ValueError("AIMD frame has invalid force, geometry or SCF branch diagnostics")
        if FIXED_FIELD in spec:
            _verify_field_frame(spec,i,f,pos,gradient,forces,nao,frames[i-1] if i else None)
        elif any(k in f for k in (FIELD_EVIDENCE,"adjacent_occupied_mo_overlap",
                                   "embedded_occupied_mo_coefficients","adjacent_ao_overlap")):
            raise ValueError("unrequested fixed-field AIMD frame evidence")
        k = kinetic(vel,mas)
        if not (_near(f.get("kinetic_energy_hartree"),k) and _near(f.get("total_energy_hartree"),e+k)):
            raise ValueError("AIMD frame has inconsistent total or kinetic energy")
        delta = f.get("energy_change_hartree")
        if not _number(delta,MAX_ABS_DRIFT_HA) or not _near(delta,e+k-frames[0]["total_energy_hartree"]):
            raise ValueError("AIMD frame energy-change receipt or drift gate failed")
        if i==0:
            if not _arr_near(pos,r0) or not _arr_near(vel,v0):
                raise ValueError("AIMD initial position/velocity unit conversion does not match request")
        else:
            prev = frames[i-1]
            for atom,mm in enumerate(mas):
                for j in range(3):
                    x = prev["positions_bohr"][atom][j]
                    v = prev["velocities_bohr_per_atomic_time"][atom][j]
                    old = prev["forces_hartree_per_bohr"][atom][j]
                    new = forces[atom][j]
                    if (not _near(pos[atom][j],x+dt*v+.5*dt*dt*old/mm,5e-10)
                            or not _near(vel[atom][j],v+.5*dt*(old+new)/mm,5e-11)):
                        raise ValueError("AIMD frame does not satisfy velocity-Verlet position/velocity equations")
    drift = max(abs(f["energy_change_hartree"]) for f in frames)
    if not _near(data.get("maximum_abs_energy_change_hartree"),drift):
        raise ValueError("AIMD trajectory drift disagrees with its frame energies")
    return data


def _verify_field_frame(spec,index,frame,pos,gradient,forces,ao_count,previous):
    cp=_embedding()
    pos_angstrom=[[u*BOHR_A for u in xyz] for xyz in pos]
    if not .60<=math.dist(*pos_angstrom)<=1.10:
        raise ValueError("fixed-field AIMD trajectory left the H2 bond scope")
    request=_embedded_request(spec,pos_angstrom)
    checked=cp.verify(request,frame.get(FIELD_EVIDENCE))
    diag=checked["embedded_scf"]
    native=checked["analytic_gradients"]
    signed=frame.get("adjacent_occupied_mo_overlap")
    occupied=frame.get("embedded_occupied_mo_coefficients")
    density=native["embedded_density_ao"]
    if (not isinstance(occupied,list) or len(occupied)!=ao_count
            or not all(_number(u,1e5) for u in occupied)
            or any(not _near(density[i][j],2*u*v,2e-9) for i,u in enumerate(occupied) for j,v in enumerate(occupied))):
        raise ValueError("fixed-field AIMD occupied MO does not reconstruct the embedded RHF density")
    if previous is None:
        if "adjacent_ao_overlap" in frame:
            raise ValueError("fixed-field AIMD initial frame cannot have a previous AO overlap")
    else:
        old=previous["embedded_occupied_mo_coefficients"]
        cross=frame.get("adjacent_ao_overlap")
        if (not isinstance(cross,list) or len(cross)!=ao_count
                or any(not isinstance(row,list) or len(row)!=ao_count
                       or not all(_number(x,1+1e-10) for x in row) for row in cross)
                or not _near(signed,math.fsum(x*cross[i][j]*y for i,x in enumerate(old)
                     for j,y in enumerate(occupied)),2e-11)):
            raise ValueError("fixed-field AIMD occupied branch overlap cannot be reconstructed")
    if (checked["ao_count"]!=ao_count or checked["electron_count"]!=2
            or checked["request"]["point_charges"]!=spec[FIXED_FIELD]
            or not _number(signed,1+1e-10) or (index==0 and signed!=1.)
            or not _near(abs(signed),frame["adjacent_occupied_space_overlap_min"],1e-12)
            or not _near(diag["homo_lumo_gap_hartree"],frame["homo_lumo_gap_hartree"],1e-12)
            or not _near(diag["orbital_residual"],frame["orbital_gradient_norm"],1e-12)
            or not _near(native["energy_hartree"],frame["potential_energy_hartree"],1e-12)
            or not _arr_near(gradient,native["qm_total_gradient_hartree_per_bohr"])
            or not _arr_near(forces,native["qm_total_force_hartree_per_bohr"])):
        raise ValueError("fixed-field AIMD did not step on the original external-site Hamiltonian/energy gradient")


def _physical_fixed_field(spec):
    import numpy as np
    from pyscf import gto

    ep=_embedding()
    previous=None
    ao_count=None
    def evaluate(pos):
        nonlocal previous,ao_count
        coords=[[u*BOHR_A for u in xyz] for xyz in pos]
        if not .60<=math.dist(*coords)<=1.10:
            raise AIMDError("E_NOCONV","fixed-field AIMD trajectory left the 0.60..1.10 Angstrom H2 bond scope")
        try:
            request=_embedded_request(spec,coords)
        except ValueError as exc:
            raise AIMDError("E_NOCONV","fixed-site distance/scope quit before a force evaluation: "+str(exc)) from None
        try:
            evidence,mol,occupied=ep._physical(request,return_state=True)
        except ep.EmbeddingError as exc:
            raise AIMDError(exc.code,str(exc)) from None
        size=evidence["ao_count"]
        if ((ao_count is not None and size!=ao_count) or occupied.shape!=(size,1)
                or mol.atom_mass_list(isotope_avg=True).tolist()!=[TABLE["H"][1]]*2):
            raise AIMDError("E_COMPUTE","fixed-field AIMD AO, state dimension or mass changed between frames")
        ao_count=size
        signed=1.
        cross=None
        if previous is not None:
            old,old_occ=previous
            cross=gto.intor_cross("int1e_ovlp",old,mol)
            signed=float((old_occ.T@cross@occupied)[0,0])
        align=abs(signed)
        if not .95<=align<=1+1e-10:
            raise AIMDError("E_NOCONV","fixed-field AIMD left the accepted embedded occupied branch")
        previous=mol,occupied
        gradient=evidence["analytic_gradients"]
        diag=evidence["embedded_scf"]
        state=dict(scf_converged=True,potential_energy_hartree=gradient["energy_hartree"],
                   orbital_gradient_norm=diag["orbital_residual"],homo_lumo_gap_hartree=diag["homo_lumo_gap_hartree"],
                   adjacent_occupied_space_overlap_min=align,adjacent_occupied_mo_overlap=signed,
                   embedded_occupied_mo_coefficients=occupied[:,0].tolist(),
                   analytic_gradient_hartree_per_bohr=gradient["qm_total_gradient_hartree_per_bohr"],
                   forces_hartree_per_bohr=gradient["qm_total_force_hartree_per_bohr"],
                   **{FIELD_EVIDENCE:evidence})
        if cross is not None:
            state["adjacent_ao_overlap"]=cross.tolist()
        return state
    frames=_mechanics(spec,evaluate)
    return verify(spec,_trace_receipt(spec,frames,ao_count))


def _physical(spec,*,initial=None,anchor=None):
    if FIXED_FIELD in spec:
        if initial is not None:
            raise AIMDError("E_USAGE","AIMD exact restart supports gas phase only")
        return _physical_fixed_field(spec)
    import numpy as np
    import pyscf
    from pyscf import gto,scf
    from pyscf.grad.rhf import Gradients
    from pyscf.scf.hf import RHF

    if pyscf.__version__!=PYSCF_VERSION:
        raise AIMDError("E_ENGINE_MISSING","this AIMD candidate requires PySCF "+PYSCF_VERSION)
    pyscf.lib.num_threads(1)
    symbols = [r["symbol"] for r in spec["atoms"]]
    ne = sum(TABLE[s][0] for s in symbols)
    prev_mol=prev_occ=None
    ao_count = None
    frame_no = -1

    def evaluate(pos):
        nonlocal prev_mol,prev_occ,ao_count,frame_no
        frame_no += 1
        mol = gto.M(atom=list(zip(symbols,pos)),basis=spec["basis"],unit="Bohr",
                    spin=0,charge=0,symmetry=False,cart=False,verbose=0,max_memory=550,parse_arg=False)
        got = mol.atom_coords()
        nao = mol.nao_nr()
        if (mol.ecp or mol.nelectron!=ne or not ne//2 < nao <= 50
                or (ao_count is not None and nao!=ao_count)
                or [mol.atom_pure_symbol(i) for i in range(mol.natm)]!=symbols
                or not _arr_near(got.tolist(),pos)
                or mol.atom_mass_list(isotope_avg=True).tolist()!=[TABLE[s][1] for s in symbols]):
            raise AIMDError("E_USAGE","AIMD actual all-electron basis, masses or geometry differs from input scope")
        ao_count = int(nao)
        mf = scf.RHF(mol)
        if type(mf) is not RHF or getattr(mf,"with_df",None) is not None:
            raise AIMDError("E_COMPUTE","AIMD requires conventional RHF")
        mf.init_guess = "minao"
        mf.chkfile = None
        mf.conv_tol = SCF_TOL
        mf.conv_tol_grad = 1e-8
        mf.max_cycle = 100
        e = mf.kernel()
        if not mf.converged or not np.isfinite(e):
            raise AIMDError("E_NOCONV","AIMD RHF failed at frame %d" % frame_no)
        occ = np.asarray(mf.mo_occ)
        eps = np.asarray(mf.mo_energy)
        if (occ.shape!=(nao,) or eps.shape!=(nao,) or not np.isfinite(eps).all()
                or np.iscomplexobj(eps) or not np.isin(occ,[0,2]).all() or occ.sum()!=ne):
            raise AIMDError("E_NOCONV","AIMD occupations are not the expected restricted reference")
        coeff = mf.mo_coeff[:,occ==2]
        gap = float(eps[occ==0].min()-eps[occ==2].max())
        g_norm = float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        align = 1.
        if prev_mol is not None:
            cross = gto.intor_cross("int1e_ovlp",prev_mol,mol)
            align = float(np.linalg.svd(prev_occ.T@cross@coeff,compute_uv=False).min())
        if not (gap>=.02 and 0 <= g_norm <= GRAD_TOL and .95 <= align <= 1+1e-10):
            raise AIMDError("E_NOCONV","AIMD RHF branch or SCF residual rejected at frame %d" % frame_no)
        grad = np.asarray(Gradients(mf).kernel())
        if (grad.shape!=(len(symbols),3) or np.iscomplexobj(grad) or not np.isfinite(grad).all()
                or np.linalg.norm(grad.sum(axis=0))>NET_FORCE_TOL):
            raise AIMDError("E_COMPUTE","AIMD analytic force unavailable or inconsistent at frame %d" % frame_no)
        prev_mol,prev_occ = mol,coeff
        return dict(scf_converged=True,potential_energy_hartree=float(e),orbital_gradient_norm=g_norm,
                    homo_lumo_gap_hartree=gap,adjacent_occupied_space_overlap_min=align,
                    analytic_gradient_hartree_per_bohr=grad.tolist(),forces_hartree_per_bohr=(-grad).tolist())

    anchor_receipt = None
    if anchor is not None:
        anchor_receipt = {"previous":evaluate(anchor)}

    def continuation_potential(pos):
        state = evaluate(pos)
        if anchor_receipt is not None and "fresh_join_occupied_overlap_min" not in anchor_receipt:
            anchor_receipt["fresh_join_occupied_overlap_min"] = state["adjacent_occupied_space_overlap_min"]
            state = dict(state,adjacent_occupied_space_overlap_min=1.)
        return state

    frames = _mechanics(spec,continuation_potential if anchor_receipt is not None else evaluate,initial=initial)
    try:
        receipt = _trace_receipt(spec,frames,ao_count)
        if anchor_receipt is not None:
            receipt["exact_restart_anchor"] = anchor_receipt
        return verify(spec,receipt)
    except ValueError as exc:
        raise AIMDError("E_COMPUTE","AIMD trace rejected: "+str(exc)) from exc


def _worker(source,result):
    try:
        request = _read(source)
        initial = anchor = None
        if isinstance(request,dict) and set(request)=={"exact_au_initial","restart_previous_position","request"}:
            initial = request["exact_au_initial"]
            anchor = request["restart_previous_position"]
            request = request["request"]
        spec = normalize(request)
        if initial is not None:
            r,v,m,dt = _initial(spec)
            if (not isinstance(initial,list) or len(initial)!=2 or FIXED_FIELD in spec
                    or not _arr(initial[0],len(m),70.) or not _arr(initial[1],len(m),1.)
                    or not _arr(anchor,len(m),70.) or not _separated(anchor,BOHR_A)
                    or not _arr_near(initial[0],r) or not _arr_near(initial[1],v)):
                raise AIMDError("E_INPUT","AIMD exact endpoint differs from the restart request")
        envelope = {"ok":True,"data":_physical(spec,initial=initial,anchor=anchor)}
    except ImportError:
        envelope = {"ok":False,"error":{"code":"E_ENGINE_MISSING",
                                        "message":"selected Python lacks the requested PySCF backend"}}
    except AIMDError as exc:
        envelope = {"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        envelope = {"ok":False,"error":{"code":"E_COMPUTE",
                    "message":("AIMD worker failed: "+type(exc).__name__+": "+str(exc))[:500]}}
    Path(result).write_bytes(_json(envelope))
    return 0 if envelope["ok"] else 1


def _backend_executable(explicit):
    from .standalone_backend import pyscf_executable
    try:
        return pyscf_executable(explicit)
    except (OSError, ValueError, TypeError) as exc:
        raise AIMDError("E_ENGINE_MISSING","selected PySCF Python executable was not found or is not executable") from exc


def run(task, *, pyscf_python=None, timeout=120):
    return _run(task,pyscf_python=pyscf_python,timeout=timeout)


def _run(task, *, pyscf_python=None, timeout=120, initial=None, anchor=None):
    if not sys.platform.startswith(("linux", "win")):
        raise AIMDError("E_USAGE","AIMD is Linux/Windows CPU only")
    if not _number(timeout) or not 1 <= timeout <= 180:
        raise AIMDError("E_USAGE","AIMD timeout must be 1..180 seconds")
    try:
        spec = normalize(_read(task) if isinstance(task,(str,os.PathLike)) else task)
    except AIMDError:
        raise
    except (OSError,ValueError,UnicodeError) as exc:
        raise AIMDError("E_INPUT",str(exc)) from exc
    backend = _backend_executable(pyscf_python)
    script = str(Path(__file__).absolute())
    with tempfile.TemporaryDirectory(prefix="molviz-aimd-") as temp:
        source,result,conf = (Path(temp)/name for name in ("request.json","worker.json","pyscf_config.py"))
        source.write_bytes(_json(spec if initial is None else
                                  {"request":spec,"exact_au_initial":initial,"restart_previous_position":anchor}))
        conf.write_text("# Standalone model uses stock PySCF configuration.\n",encoding="utf-8")
        env = dict(os.environ,PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=temp,TMPDIR=temp,
                   OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            proc = subprocess.run([backend,"-I","-B",script,"--worker",str(source),str(result)],
                                  cwd=temp,env=env,timeout=timeout,capture_output=True,check=False)
        except subprocess.TimeoutExpired as exc:
            raise AIMDError("E_TIMEOUT","AIMD worker exceeded the timeout; no trajectory published") from exc
        except OSError as exc:
            raise AIMDError("E_ENGINE_MISSING","could not execute selected PySCF Python") from exc
        try:
            reply = _read(result)
            if (not isinstance(reply,dict) or type(reply.get("ok")) is not bool
                    or (proc.returncode==0) is not reply["ok"]):
                raise ValueError("AIMD worker and receipt disagree on success")
            if reply["ok"]:
                return verify(spec,reply.get("data"))
            err = reply.get("error")
            if not isinstance(err,dict) or not isinstance(err.get("message"),str):
                raise ValueError("AIMD worker sent invalid error receipt")
            code = err.get("code")
            raise AIMDError(code if code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE")
                            else "E_COMPUTE",err["message"][:500])
        except AIMDError:
            raise
        except (OSError,ValueError,UnicodeError,TypeError,KeyError) as exc:
            raise AIMDError("E_COMPUTE","AIMD worker receipt rejected: "+str(exc)) from exc


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal AIMD worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
