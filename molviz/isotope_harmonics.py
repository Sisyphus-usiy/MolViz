"""Mass-only isotope harmonic frequencies and ZPE from one fresh electronic Hessian."""
from __future__ import annotations
import hashlib
import json
import math
import re

OPTION=FIELD="isotope_frequency"
SCHEMA="molviz.rhf-harmonic-isotope-frequency/1"
RAW_SCHEMA="molviz.rhf-harmonic-isotope-frequency-evidence/1"
PYSCF="2.15.1"
BOHR_A=.52917721092
# Evaluated isolated neutral atomic masses, in unified atomic mass units.
MASS={"H":{1:1.00782503223,2:2.01410177812},"O":{16:15.99491461957,18:17.99915961286}}
COMMON={"H":1,"O":16}
AVERAGE={"H":1.008,"O":15.999}  # PySCF 2.15.1 atom_mass_list(isotope_avg=True)
PUBLIC={OPTION,"device","allow_cpu_fallback","df","freq_method","conv_tol","max_cycle"}
SCF_TOL=1e-12
GRAD_MAX=5e-5
MIN_FREQ=100.
HESS_SKEW_LIMIT=2e-6
# Pinned nist.py conventions used by native PySCF harmonic analysis.
PLANCK=6.626070040e-34
LIGHT=299792458.
HBAR=PLANCK/(2*math.pi)
BOHR_M=BOHR_A*1e-10
HARTREE_J=HBAR**2/(9.10938356e-31*BOHR_M**2)
AMU_KG=1e-3/6.022140857e23
FREQ_UNIT=math.sqrt(HARTREE_J/(AMU_KG*BOHR_M**2))/(2*math.pi*LIGHT)*.01
WAVENUMBER_PER_HARTREE=.01*HARTREE_J/(PLANCK*LIGHT)


def num(x,limit=1e12):
    return type(x) in (int,float) and abs(x)<=limit


def requested(opts,engine,job,method):
    if OPTION not in opts:
        return None
    if engine!="pyscf" or job!="freq" or str(method).strip().upper() not in ("HF","RHF"):
        raise ValueError("isotope_frequency requires native PySCF HF/RHF freq")
    spec=opts[OPTION]
    if (not isinstance(spec,dict) or set(spec)!={"mass_numbers"} or not isinstance(spec["mass_numbers"],list)
            or not 2<=len(spec["mass_numbers"])<=3 or any(type(x) is not int or x not in (1,2,16,18)
                                                      for x in spec["mass_numbers"])):
        raise ValueError("isotope_frequency needs one explicit per-atom list of mass numbers 1/2/16/18")
    return {"mass_numbers":list(spec["mass_numbers"])}


def native(setting,conv_tol,max_cycle):
    return {OPTION:setting,"df":False,"freq_method":"analytic","ir":False,
            "grad_max_tol":GRAD_MAX,"grad_rms_tol":GRAD_MAX,"conv_tol":conv_tol,"max_cycle":max_cycle}


def scope(opts,setting,platform,device,solvent,ecp,basis,charge,mult,atoms,cache,*,raw=True):
    if (not platform.startswith(("linux", "win")) or device!="cpu" or solvent or ecp or cache
            or type(charge) is not int or charge!=0 or type(mult) is not int or mult!=1
            or str(basis).strip().upper() not in ("STO-3G","6-31G")):
        raise ValueError("isotope frequency requires a fresh gas neutral CPU RHF STO-3G/6-31G Hessian")
    base=native(setting,SCF_TOL,100)
    if set(opts)-(PUBLIC if raw else PUBLIC|set(base)):
        raise ValueError("unsupported isotope frequency option (no Raman/IR or other derivative selectors)")
    if (opts.get("df",False) is not False or opts.get("allow_cpu_fallback",False) is not False
            or opts.get("freq_method","analytic")!="analytic"):
        raise ValueError("isotope frequency requires exact RHF integrals, analytic Hessian and no fallback")
    if not raw and any(opts.get(k,v)!=v or type(opts.get(k,v)) is not type(v)
                       for k,v in base.items() if k not in (OPTION,"conv_tol","max_cycle")):
        raise ValueError("isotope native Hessian/minimum controls differ")
    if (not isinstance(atoms,(tuple,list)) or len(atoms) not in (2,3)
            or any(not isinstance(a,(tuple,list)) or len(a)!=4 or not isinstance(a[0],str) or a[0] not in MASS
                   or not all(num(x,100.) for x in a[1:]) for a in atoms)):
        raise ValueError("isotope frequencies currently require H2 or nonlinear H2O geometry")
    s=[a[0] for a in atoms];x=[list(map(float,a[1:])) for a in atoms]
    if sorted(s) not in (["H","H"],["H","H","O"]):
        raise ValueError("isotope frequencies currently require H2 or nonlinear H2O")
    if any(math.dist(a,b)<.4 for i,a in enumerate(x) for b in x[:i]):
        raise ValueError("isotope frequencies reject near-coincident nuclei")
    if len(s)==3:
        o=x[s.index("O")];u,v=[[j-i for j,i in zip(x[k],o)] for k,el in enumerate(s) if el=="H"]
        cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        if math.hypot(*cross)<=1e-3*math.hypot(*u)*math.hypot(*v):
            raise ValueError("isotope frequencies require strictly nonlinear water")
    isotopes=setting["mass_numbers"]
    common=[COMMON[el] for el in s]
    if len(isotopes)!=len(s) or any(a not in MASS[el] for a,el in zip(isotopes,s)) or isotopes==common:
        raise ValueError("specify the allowed isotope for each atom in order, with at least one substitution")
    name=str(basis).strip().upper()
    return dict(symbols=s,coordinates_angstrom=x,basis_name=name,mode_count=1 if len(s)==2 else 3,
                angular_representation="spherical" if name=="STO-3G" else "cartesian",
                atom_mass_numbers_reference=common,atom_mass_numbers_variant=isotopes)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
                          .encode("ascii")).hexdigest()


def _row(geometry,H,mass,expected_modes,labels=None):
    import numpy as np
    xyz=np.asarray(geometry,dtype=float); masses=np.asarray(mass,dtype=float)
    n=len(xyz); m3=np.repeat(masses,3)
    R=xyz-np.average(xyz,weights=masses,axis=0)
    rigid=[np.broadcast_to(u,(n,3)).ravel() for u in np.eye(3)]
    rigid.extend(np.cross(u,R).ravel() for u in np.eye(3))
    tm=np.sqrt(m3)[:,None]*np.asarray(rigid).T
    U,s,_=np.linalg.svd(tm,full_matrices=True)
    rank=int(np.sum(s>max(1.,float(s[0]))*1e-9))
    if rank!=3*n-expected_modes:
        raise ValueError("isotope harmonic rigid-motion rank differs from molecular geometry")
    B=U[:,rank:]
    metric=H/np.sqrt(np.outer(m3,m3))
    projected=B.T@metric@B
    lam=np.linalg.eigvalsh((projected+projected.T)*.5)
    if lam.shape!=(expected_modes,) or not np.isfinite(lam).all() or lam[0]<=0:
        raise ValueError("isotope harmonic model did not produce a positive internal spectrum")
    freq=FREQ_UNIT*np.sqrt(lam)
    if freq[0]<MIN_FREQ:
        raise ValueError("isotope harmonic model contains a mode below the 100 cm-1 minimum")
    zpe=float(freq.sum()/(2*WAVENUMBER_PER_HARTREE))
    return dict(atom_labels=labels,masses_amu=mass,rigid_rank=rank,frequencies_cm1=freq.tolist(),
                projected_force_constants_ha_bohr2_per_amu=lam.tolist(),harmonic_zpe_hartree=zpe)


def summarize(raw,want,ordinary_freqs,energy):
    """Recompute all substates solely from one verified model/geometry/Hessian."""
    import numpy as np
    n=len(want["symbols"]); N=want["mode_count"]
    if (not isinstance(raw,dict) or raw.get("schema")!=RAW_SCHEMA or raw.get("pyscf_version")!=PYSCF
            or type(raw.get("native_hessian_evaluations")) is not int
            or raw["native_hessian_evaluations"]!=1 or raw.get("method")!="RHF"
            or raw.get("basis_name")!=want["basis_name"] or not num(energy) or raw.get("energy_hartree")!=energy
            or raw.get("angular_representation")!=want["angular_representation"]
            or raw.get("symbols")!=want["symbols"] or raw.get("array_order")!="atom-major xyz"
            or not isinstance(raw.get("basis_shells_sha256"),str)
            or not re.fullmatch("[0-9a-f]{64}",raw["basis_shells_sha256"])):
        raise ValueError("missing approved native isotope harmonic geometry/Hessian model")
    def mat(a,rows,cols):
        return isinstance(a,list) and len(a)==rows and all(isinstance(r,list) and len(r)==cols
                                                           and all(num(x) for x in r) for r in a)
    X=raw.get("coordinates_angstrom")
    if not mat(X,n,3) or not np.allclose(X,want["coordinates_angstrom"],rtol=0,atol=2e-8):
        raise ValueError("isotope mass comparison moved the electronic geometry")
    grad=raw.get("gradient_ha_bohr")
    if not mat(grad,n,3) or float(np.max(np.linalg.norm(grad,axis=1)))>GRAD_MAX:
        raise ValueError("isotope harmonic analysis requires a tightly stationary geometry")
    H=raw.get("hessian_cartesian_ha_bohr2")
    if not mat(H,3*n,3*n) or raw.get("hessian_sha256")!=_digest(H):
        raise ValueError("missing authentic shared Cartesian Hessian fingerprint")
    matrix=np.asarray(H)
    skew=float(np.max(abs(matrix-matrix.T)))
    if skew>HESS_SKEW_LIMIT:
        raise ValueError("Cartesian Hessian symmetry insufficient for isotope harmonics")
    Hs=(matrix+matrix.T)*.5
    symbols=want["symbols"]
    natural=[AVERAGE[s] for s in symbols]
    if raw.get("natural_average_masses_amu")!=natural:
        raise ValueError("ordinary supported isotope-average model does not match the native masses")
    natural_result=_row(X,Hs,natural,N)
    if (not isinstance(ordinary_freqs,list) or len(ordinary_freqs)!=N or not all(num(x,1e5) for x in ordinary_freqs)
            or not np.allclose(natural_result["frequencies_cm1"],ordinary_freqs,rtol=0,atol=2e-6)):
        raise ValueError("independent isotope-average projection does not reproduce native harmonic frequencies")
    c=want["atom_mass_numbers_reference"];iso=want["atom_mass_numbers_variant"]
    if len(c)!=n or len(iso)!=n or iso==c:
        raise ValueError("no matched same-order paired isotopologue specification")
    c_mass=[MASS[s][i] for s,i in zip(symbols,c)]; iso_mass=[MASS[s][i] for s,i in zip(symbols,iso)]
    c_result=_row(X,Hs,c_mass,N,[f"{i}{s}" for s,i in zip(symbols,c)])
    i_result=_row(X,Hs,iso_mass,N,[f"{i}{s}" for s,i in zip(symbols,iso)])
    check=None
    if n==2:
        def scale(r):
            x,y=r["masses_amu"]
            return r["frequencies_cm1"][0]*math.sqrt(x*y/(x+y))
        delta=max(abs(scale(x)-scale(c_result)) for x in (natural_result,i_result))
        if delta>2e-6:
            raise ValueError("isotope diatomic reduced-mass law failed")
        check=float(delta)
    return dict(schema=SCHEMA,model="shared Born-Oppenheimer harmonic Hessian; explicit nuclear masses only",
                basis_name=want["basis_name"],pyscf_version=PYSCF,geometry_angstrom=X,symbols=symbols,
                angular_representation=want["angular_representation"],method="RHF",energy_hartree=energy,
                stationary_gradient_ha_bohr=grad,hessian_cartesian_ha_bohr2=H,hessian_sha256=raw["hessian_sha256"],
                hessian_array_order="atom-major xyz",
                basis_shells_sha256=raw["basis_shells_sha256"],native_hessian_evaluations=1,
                additional_electronic_solves=0,ordinary_average_control=natural_result,
                all_common_isotopes=c_result,isotope_variant=i_result,mode_count=N,
                hessian_asymmetry_max_ha_bohr2=skew,
                harmonic_zpe_variant_minus_common_hartree=i_result["harmonic_zpe_hartree"]-c_result["harmonic_zpe_hartree"],
                diatomic_reduced_mass_law_max_residual_cm1_sqrtamu=check,
                mode_correspondence_claimed=False)
