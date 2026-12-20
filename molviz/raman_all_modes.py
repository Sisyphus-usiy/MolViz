"""Complete bounded Placzek activities from one conventional RHF Hessian."""
from __future__ import annotations
import hashlib
import json
import math
import re

if __package__:
    from . import static_raman,static_alpha,raman_analytic
else:
    import static_raman,static_alpha,raman_analytic

OPTION=FIELD="raman_all_modes"
SCHEMA="molviz.rhf-static-nonresonant-raman-all-modes/1"
RAW_SCHEMA="molviz.rhf-static-nonresonant-raman-all-modes-evidence/2"
PUBLIC={OPTION,"device","allow_cpu_fallback","df","conv_tol","max_cycle","freq_method"}
SOLVER=raman_analytic.SOLVER
# Pinned native isotope-average table, not a molecular whitelist.
ELEMENTS="H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar".split()
Z={s:i for i,s in enumerate(ELEMENTS,1)}
MASS=dict(zip(ELEMENTS,(1.008,4.002602,6.94,9.0121831,10.81,12.011,14.007,15.999,
          18.998403163,20.1797,22.98976928,24.305,26.9815385,28.084,30.973761998,
          32.06,35.45,39.948)))
AO_COUNTS={"STO-3G":(1,)*2+(5,)*8+(9,)*8,
           "6-31G":(2,)*2+(9,)*8+(13,)*8}
MAX_ATOMS=6
STABILITY_SCHEMA="molviz.rhf-finite-basis-spin-orbital-stability/1"
CURVATURE_FLOOR_HA=1e-4
CURVATURE_MAX_CONDITION=1e6
SECTORS=("singlet_A_plus_B","singlet_A_minus_B","triplet_A_plus_B","triplet_A_minus_B")
# These are the pinned PySCF 2.15.1 nist.py conventions used by harmonic_analysis.
HBAR=6.626070040e-34/(2*math.pi)
BOHR_M=static_raman.BOHR_ANGSTROM*1e-10
HARTREE_J=HBAR**2/(9.10938356e-31*BOHR_M**2)
AMU_KG=1e-3/6.022140857e23
FREQUENCY_UNIT=math.sqrt(HARTREE_J/(AMU_KG*BOHR_M**2))/(2*math.pi*299792458.)*.01
GRAM_TOL=2e-7
PROJECTED_HESS_TOL=2e-8
HESS_SKEW_LIMIT=2e-6


def requested(opts,engine,job,method):
    flag=opts.get(OPTION,False)
    if type(flag) is not bool:
        raise ValueError("raman_all_modes must be a boolean")
    if flag and (engine!="pyscf" or job!="freq" or str(method).strip().upper() not in ("HF","RHF")):
        raise ValueError("raman_all_modes requires native PySCF HF/RHF freq")
    return flag


def native(conv_tol,max_cycle):
    return {OPTION:True,"df":False,"freq_method":"analytic","ir":False,
            "grad_max_tol":static_raman.GRAD_MAX,"grad_rms_tol":static_raman.GRAD_MAX,
            "conv_tol":conv_tol,"max_cycle":max_cycle}


def scope(opts,platform,device,solvent,ecp,basis,charge,mult,atoms,env_cache,*,raw=True):
    if (not platform.startswith(("linux", "win")) or device!="cpu" or solvent or ecp or env_cache
            or type(charge) is not int or charge!=0 or type(mult) is not int or mult!=1
            or str(basis).strip().upper() not in ("STO-3G","6-31G")):
        raise ValueError("Raman all modes requires neutral gas CPU RHF STO-3G/6-31G and a fresh Hessian")
    base=native(static_alpha.SCF_TOL,100)
    keys=PUBLIC if raw else PUBLIC|set(base)
    if set(opts)-keys:
        raise ValueError("unsupported Raman all-mode options: "+", ".join(sorted(set(opts)-keys)))
    if (opts.get("df",False) is not False or opts.get("allow_cpu_fallback",False) is not False
            or opts.get("freq_method","analytic")!="analytic"):
        raise ValueError("Raman all modes requires conventional RHF analytic frequency without fallback")
    if not raw and any(opts.get(k,v)!=v or type(opts.get(k,v)) is not type(v)
                       for k,v in base.items() if k not in ("conv_tol","max_cycle")):
        raise ValueError("Raman all-mode native minimum/Hessian controls differ")
    if (not isinstance(atoms,(list,tuple)) or not 2<=len(atoms)<=MAX_ATOMS
            or any(not isinstance(a,(list,tuple)) or len(a)!=4 or not isinstance(a[0],str) or a[0] not in Z
                   or not all(static_raman._num(x,100.) for x in a[1:]) for a in atoms)):
        raise ValueError("Raman all modes requires 2–6 H–Ar all-electron centres in bounded finite coordinates")
    syms=[a[0] for a in atoms]; xyz=[list(map(float,a[1:])) for a in atoms]
    if any(math.dist(a,b)<.4 for i,a in enumerate(xyz) for b in xyz[:i]):
        raise ValueError("Raman all modes rejects close or coincident nuclei")
    name=str(basis).strip().upper()
    n=sum(AO_COUNTS[name][Z[s]-1] for s in syms)
    ne=sum(Z[s] for s in syms)
    o=ne//2
    max_n,max_d=raman_analytic.analytic_alpha.limits(SOLVER)
    if not (ne%2==0 and 0<o<n<=max_n and 0<o*(n-o)<=max_d):
        raise ValueError("Raman all modes requires occupied and virtual RHF orbitals within 24 AO and 144 rotations")
    masses=[MASS[s] for s in syms]
    rank=inertia_rank(xyz,masses)
    return dict(symbols=syms,coordinates_angstrom=xyz,masses_amu=masses,
                modes_expected=3*len(syms)-rank,rigid_rank=rank,nelec=ne,nao=n,
                basis_name=name,angular_representation="spherical" if name=="STO-3G" else "cartesian")


def inertia_rank(xyz,masses):
    """Independently resolve the 3 translations and 2 or 3 rotations.

    Clearly linear and clearly nonlinear cases only; do not let a
    near-linear inertia eigenvalue silently lose an internal mode.
    """
    import numpy as np
    r=np.asarray(xyz,dtype=float)/static_raman.BOHR_ANGSTROM
    m=np.asarray(masses,dtype=float)
    r=r-np.average(r,weights=m,axis=0)
    c=r.T@(m[:,None]*r)
    e=np.linalg.eigvalsh(np.eye(3)*np.trace(c)-c)
    lo,mid,hi=map(float,e)
    if not (0<mid<=hi):
        raise ValueError("invalid rigid rotation span")
    if abs(lo)<=5e-10 and abs(lo)<=1e-11*hi and abs(mid-hi)<=1e-9*hi:
        return 5
    if lo>=1e-7 and lo>=1e-6*hi:
        return 6
    raise ValueError("ambiguous near-linear rotor: refuse rather than dropping or inventing an internal mode")


def verify_stability(proof,dim):
    if (not isinstance(proof,dict) or set(proof)!={"schema","dimension","orbital_bounds_hartree",
            "operator_asymmetry_max_hartree"} or proof.get("schema")!=STABILITY_SCHEMA
            or type(proof.get("dimension")) is not int or proof["dimension"]!=dim
            or not static_raman._num(proof["operator_asymmetry_max_hartree"]) or
            not 0<=proof["operator_asymmetry_max_hartree"]<=1e-9):
        raise ValueError("missing dense local RHF orbital stability evidence")
    blocks=proof["orbital_bounds_hartree"]
    if not isinstance(blocks,dict) or set(blocks)!=set(SECTORS):
        raise ValueError("missing singlet or triplet spin-block curvature")
    for v in blocks.values():
        if (not isinstance(v,list) or len(v)!=2 or not all(map(static_raman._num,v))
                or not CURVATURE_FLOOR_HA<=v[0]<=v[1] or v[1]/v[0]>CURVATURE_MAX_CONDITION):
            raise ValueError("Raman reference has unstable or ill-conditioned RHF orbital curvature")
    return proof


def orbital_stability(mf):
    """All stable finite-basis spin/real-imaginary blocks, not a global theorem."""
    import numpy as np
    from pyscf.tdscf import rhf as td
    n=int(mf.mol.nao_nr()); o=int(mf.mol.nelectron)//2; d=o*(n-o)
    a,b=td.get_ab(mf,singlet=True)
    c,f=td.get_ab(mf,singlet=False)
    blocks={}
    asym=0.
    for key,H in zip(SECTORS,(a+b,a-b,c+f,c-f)):
        H=H.reshape(d,d)
        if np.iscomplexobj(H) or not np.isfinite(H).all():
            raise ValueError("nonreal or nonfinite RHF orbital rotation block")
        asym=max(asym,float(np.max(abs(H-H.T))))
        values=np.linalg.eigvalsh((H+H.T)*.5)
        blocks[key]=[float(values[0]),float(values[-1])]
    return verify_stability(dict(schema=STABILITY_SCHEMA,dimension=d,
                                 orbital_bounds_hartree=blocks,
                                 operator_asymmetry_max_hartree=asym),d)


def basis_fingerprint(native_basis):
    payload=json.dumps(native_basis,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def center_evidence(center,H,force_constants,mode_vectors,frequencies,want):
    """Check the complete internal vibrational span, not just each norm."""
    import numpy as np
    n=len(want["symbols"]); N=want["modes_expected"]
    if (not isinstance(center,dict) or center.get("symbols")!=want["symbols"]
            or center.get("masses_amu")!=want["masses_amu"]
            or center.get("basis_name")!=want["basis_name"]
            or center.get("angular_representation")!=want["angular_representation"]
            or center.get("pyscf_version")!=raman_analytic.analytic_alpha.PIN
            or not isinstance(center.get("basis_shells_sha256"),str)
            or not re.fullmatch("[0-9a-f]{64}",center["basis_shells_sha256"])
            or not static_raman._rows(center.get("coordinates_angstrom"),n,1e4)
            or not static_raman._same_coords(center["coordinates_angstrom"],want["coordinates_angstrom"])
            or not isinstance(frequencies,list) or len(frequencies)!=N
            or any(not static_raman._num(x,1e5) or x<static_raman.MIN_FREQUENCY for x in frequencies)
            or any(not u<v or v-u<max(static_raman.MIN_SEPARATION,1e-4*v)
                   for u,v in zip(frequencies[:-1],frequencies[1:]))
            or not isinstance(mode_vectors,list) or len(mode_vectors)!=N):
        raise ValueError("matching, complete, positive and nondegenerate normal-mode table required")
    for i,v in enumerate(mode_vectors):
        static_raman.center_check(dict(**center,mode=i+1,frequency_cm1=frequencies[i],
            mode_vector_amu_inv_sqrt=v),i+1,frequencies,want["symbols"],want["coordinates_angstrom"])
    if (not isinstance(H,list) or len(H)!=3*n or
            any(not isinstance(r,list) or len(r)!=3*n or not all(static_raman._num(x,1e6) for x in r) for r in H)
            or not isinstance(force_constants,list) or len(force_constants)!=N
            or not all(static_raman._num(x,1e6) and x>0 for x in force_constants)):
        raise ValueError("missing one fresh Cartesian Hessian or native projected force constants")
    if inertia_rank(center["coordinates_angstrom"],center["masses_amu"])!=want["rigid_rank"]:
        raise ValueError("native rigid-coordinate rank changed")
    o=want["nelec"]//2
    verify_stability(center.get("orbital_stability"),o*(want["nao"]-o))
    a=np.asarray(H); u=np.asarray(mode_vectors).reshape(N,3*n)
    mass=np.repeat(want["masses_amu"],3)
    skew=float(np.max(abs(a-a.T)))
    gram=float(np.max(abs((u*mass)@u.T-np.eye(N))))
    res=float(np.max(abs(u@((a+a.T)/2)@u.T-np.diag(force_constants))))
    wav=float(np.max(abs(FREQUENCY_UNIT*np.sqrt(force_constants)-np.asarray(frequencies))))
    if skew>HESS_SKEW_LIMIT or gram>GRAM_TOL or res>PROJECTED_HESS_TOL or wav>2e-6:
        raise ValueError("Hessian symmetry, mass orthogonality, projected eigenvectors or frequency conversion failed")
    return dict(mass_gram_residual_max=gram,projected_eigen_residual_max_ha_bohr2_per_amu=res,
                hessian_asymmetry_max_ha_bohr2=skew,frequency_conversion_residual_max_cm1=wav)


def summarize(raw,frequencies,want,scf_tol,nao):
    if (not isinstance(raw,dict) or raw.get("schema")!=RAW_SCHEMA
            or raw.get("alpha_solver")!=SOLVER or raw.get("center_native_hessian_evaluations")!=1
            or raw.get("center_harmonic_analyses")!=1 or raw.get("hessian_reuse")!="same-native-frequency-object"):
        raise ValueError("Raman all modes requires one native fresh analytic center and one harmonic analysis")
    center=raw.get("center");rows=raw.get("mode_evidence")
    if type(nao) is not int or nao!=want["nao"]:
        raise ValueError("Raman native AO dimensions differ from bounded built-in basis")
    N=want["modes_expected"]
    o=want["nelec"]//2
    d=o*(nao-o)
    if not isinstance(rows,list) or len(rows)!=N or any(not isinstance(r,dict) for r in rows):
        raise ValueError("Raman table must include all harmonic modes")
    vec=[r.get("mode_vector_amu_inv_sqrt") for r in rows]
    checks=center_evidence(center,raw.get("hessian_cartesian_ha_bohr2"),raw.get("force_constants_au_per_amu"),
                           vec,frequencies,want)
    accepted=[]
    for i,row in enumerate(rows,1):
        if any(row.get(k)!=center[k] for k in center):
            raise ValueError("Raman records do not share the same stationary center")
        check=raman_analytic.summarize(row,i,frequencies,want["symbols"],want["coordinates_angstrom"],
                                      scf_tol,solver=SOLVER,nao=nao,nelec=want["nelec"])
        for r,v in zip(row["samples"],check["displacement_samples"]):
            if (r.get("basis_shells_sha256")!=center["basis_shells_sha256"]
                    or r.get("angular_representation")!=center["angular_representation"]
                    or r.get("masses_amu")!=center["masses_amu"]):
                raise ValueError("displaced Raman response changed basis or isotope model")
            v.update(basis_shells_sha256=r["basis_shells_sha256"],
                     angular_representation=r["angular_representation"],masses_amu=r["masses_amu"],
                     orbital_stability=verify_stability(r.get("orbital_stability"),d))
        accepted.append(check)
    return dict(schema=SCHEMA,alpha_solver=SOLVER,model="static-nonresonant-harmonic-Placzek",
                stationary_geometry=True,complete=True,experimental_intensities=False,
                center_native_hessian_evaluations=1,center_harmonic_analyses=1,
                response_geometry_points=4*N,displaced_electric_field_scf_points=0,
                center=center,mode_count=N,frequencies_cm1=list(frequencies),**checks,
                hessian_cartesian_ha_bohr2=raw["hessian_cartesian_ha_bohr2"],
                force_constants_au_per_amu=raw["force_constants_au_per_amu"],modes=accepted)
