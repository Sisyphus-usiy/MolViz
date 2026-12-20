"""H2-only physical-state-tracked EOM-EE-CCSD bond derivative prototype.

Values are finite differences of native EOM total energies, *not* analytic
nuclear gradients. The independent full singlet two-electron AO calculation
validates the native state and the cross-geometry physical overlap.
"""
from __future__ import annotations
import math
import sys
import time

if __package__:
    from . import eom_ee as eom
else:
    import eom_ee as eom

OPTION="eom_bond_derivative_root"
FIELD="eom_bond_derivative"
SCHEMA="molviz.h2-eom-ee-bond-derivative/1"
METHOD="EOM-EE-CCSD"
FAMILY="native-EOM-EE-CCSD with independent two-electron spin-singlet state tracking"
H1,H2=.004,.002
POINTS=(0.,-H1,H1,-H2,H2)
MATCH_ENERGY=1.5e-8
MATCH_SEP=1e-4
MATCH_OVERLAP=.985
MATCH_REMAINDER=.015
MAX_STEP_DRIFT=5e-4
MAX_METHOD_GRAD_DIFF=1.2e-5
BOND_LIMITS=(1.12,2.12)
DEADLINE=65.

def _n(x):
    return type(x) in (int,float) and math.isfinite(x)

def requested(raw):
    if raw is None or OPTION not in raw:
        return None
    x=raw[OPTION]
    if type(x) is not int or not 1<=x<=5 or type(raw.get(eom.KEY)) is not int or x>raw[eom.KEY]:
        raise ValueError("declare eom_bond_derivative_root from 1 through requested eom_nroots")
    if raw.get(eom.strength.OPTION,False) is not False:
        raise ValueError("H2 EOM bond derivative cannot be combined with oscillator strengths")
    eom.settings({k:v for k,v in raw.items() if k!=OPTION})
    return x

def scope(job,method,charge,mult,device,solvent,ecp,basis,symbols):
    if (not sys.platform.startswith(("linux", "win")) or job!="sp"
            or str(method or "").strip().upper()!=METHOD or device!="cpu"
            or type(charge) is not int or charge!=0
            or type(mult) is not int or mult!=1 or solvent or ecp
            or str(basis or "").strip().casefold() not in {"sto-3g","6-31g"}
            or tuple(symbols)!=("H","H")):
        raise ValueError("EOM bond derivative supports only CPU neutral H2/STO-3G or H2/6-31G")

def _coords(x):
    import numpy as np
    x=np.asarray(x)
    if x.shape!=(2,3) or not np.isrealobj(x) or not np.isfinite(x).all():
        raise ValueError("invalid H2 coordinates")
    v=x[1]-x[0]
    R=float(np.linalg.norm(v))
    if not BOND_LIMITS[0]<=R<=BOND_LIMITS[1]:
        raise ValueError("base bond distance outside the vetted finite-basis H2 domain")
    return x,v/R,R

def _shifts(center):
    import numpy as np
    x,u,d=_coords(center)
    return [x+np.asarray((-.5*offset*u,.5*offset*u)) for offset in POINTS]

def _max(a):
    import numpy as np
    a=np.asarray(a)
    if not np.isrealobj(a) or not np.isfinite(a).all() or not a.size:
        raise ArithmeticError("nonfinite independent molecular check")
    return float(np.max(np.abs(a)))

def singlet2e_from_ao(ovlp,hcore,eri):
    """No PySCF HF, CC, EOM or FCI; exact symmetric spatial pair construction."""
    import numpy as np
    from itertools import combinations_with_replacement
    S,h,g=map(np.asarray,(ovlp,hcore,eri))
    n=len(S)
    if (n not in (2,4) or S.shape!=(n,n) or h.shape!=S.shape or g.shape!=(n,n,n,n)
            or _max(S-S.T)>1e-10 or _max(h-h.T)>1e-10):
        raise ArithmeticError("unexpected two-electron AO tensors")
    se,U=np.linalg.eigh(S)
    if se[0]<1e-6:
        raise ArithmeticError("overlap rank nearly singular")
    C=(U/np.sqrt(se))@U.T
    if _max(C.T@S@C-np.eye(n))>1e-10:
        raise ArithmeticError("orthogonalized AO map failed")
    h=C.T@h@C
    g=np.einsum("ap,bq,cr,ds,abcd->pqrs",C,C,C,C,g,optimize=True)
    I=np.eye(n)
    H=np.kron(h,I)+np.kron(I,h)+g.transpose(0,2,1,3).reshape(n*n,n*n)
    Q=np.zeros((n*n,(n*(n+1))//2))
    for k,(i,j) in enumerate(combinations_with_replacement(range(n),2)):
        if i==j:
            Q[i*n+j,k]=1.
        else:
            Q[i*n+j,k]=Q[j*n+i,k]=math.sqrt(.5)
    X=Q.T@H@Q
    if _max(X-X.T)>1e-10 or _max(H@Q-Q@X)>1e-10:
        raise ArithmeticError("Hamiltonian does not preserve symmetric spatial singlets")
    eig,U=np.linalg.eigh(X)
    if _max(X@U-U*eig)>1e-10 or _max(U.T@U-np.eye(len(eig)))>1e-10:
        raise ArithmeticError("independent two-electron eigenproblem failed closure")
    coeff=(Q@U).T.reshape((-1,n,n))
    return eig,C,coeff

def get_fci(mol):
    import numpy as np
    n=mol.nao_nr()
    eig,C,A=singlet2e_from_ao(mol.intor_symmetric("int1e_ovlp"),
        mol.intor_symmetric("int1e_kin")+mol.intor_symmetric("int1e_nuc"),
        mol.intor("int2e",aosym="s1").reshape((n,)*4))
    return eig+mol.energy_nuc(),C,A

def cross_squared(C0,A0,Cj,Aj,cross_ao):
    import numpy as np
    M=C0.T@cross_ao@Cj
    sv=np.linalg.svd(M,compute_uv=False)
    if not np.all(np.isfinite(sv)) or sv[-1]<.995 or sv[0]>1+2e-10:
        raise ArithmeticError("cross-geometry AO overlap is not a close contraction")
    B=np.einsum("aij,ik,bkl,jl->ab",A0,M,Aj,M,optimize=True)
    s=B**2
    if _max(np.sum(s,axis=0))>1+2e-10 or _max(np.sum(s,axis=1))>1+2e-10:
        raise ArithmeticError("cross-geometry singlet overlaps exceed projected norm")
    return s,float(sv[-1]),float(sv[0])

def _difference(values,h):
    return (values[1]-values[0])/(2*h)

def summarize(rank, centers, data):
    """Reconstruct numeric derivative and reject changed model / crossings."""
    import numpy as np
    x,_,R=_coords(centers)
    if type(rank) is not int or not 1<=rank<=5 or type(data) is not list or len(data)!=len(POINTS):
        raise ValueError("missing complete two-scale physical-state stencil")
    shift_ref=_shifts(x)
    outputs={}
    keys={"offset_bohr","geometry_bohr","nuclear_distance_bohr","ccsd_ground_ha","eom_gaps_ha",
          "full_singlet_energies_ha","fci_overlap_from_center_squared","fci_overlap_to_center_squared",
          "cross_ao_min_sv","cross_ao_max_sv"}
    target_count=None
    for ii,(offset,y,point) in enumerate(zip(POINTS,shift_ref,data)):
        if (type(point) is not dict or set(point)!=keys or not _n(point["offset_bohr"])
                or point["offset_bohr"]!=offset
                or np.asarray(point["geometry_bohr"]).shape!=(2,3)
                or _max(np.asarray(point["geometry_bohr"])-y)>2e-9
                or not _n(point["nuclear_distance_bohr"])
                or abs(point["nuclear_distance_bohr"]-(R+offset))>2e-9):
            raise ValueError("finite differences do not match the required symmetric bond geometry")
        ground=point["ccsd_ground_ha"]
        gap=point["eom_gaps_ha"]
        exact=point["full_singlet_energies_ha"]
        if (not _n(ground) or type(gap) is not list or type(exact) is not list
                or len(exact) not in (3,10) or not rank<=len(gap)<=min(5,len(exact)-1)
                or not all(map(_n,gap+exact)) or min(gap)<=0):
            raise ValueError("missing native gaps and full finite-basis singlet spectrum")
        if target_count is None: target_count=(len(gap),len(exact))
        if target_count!=(len(gap),len(exact)):
            raise ValueError("EOM and FCI spin-space dimensions changed across geometry")
        if (any(b<a for a,b in zip(exact,exact[1:])) or any(b<=a for a,b in zip(gap,gap[1:]))
                or exact[1]-exact[0]<MATCH_SEP
                or min(abs(v-exact[rank]) for j,v in enumerate(exact) if j!=rank)<MATCH_SEP
                or abs(ground-exact[0])>MATCH_ENERGY
                or max(abs((ground+g)-q) for g,q in zip(gap,exact[1:]))>MATCH_ENERGY):
            raise ArithmeticError("EOM ground or requested root does not match uniquely isolated exact singlet energies")
        p,q=point["fci_overlap_from_center_squared"],point["fci_overlap_to_center_squared"]
        if (not all(type(w) is list and len(w)==len(exact) and all(map(_n,w)) for w in (p,q))
                or not all(_n(point[k]) for k in ("cross_ao_min_sv","cross_ao_max_sv"))
                or not .995<=point["cross_ao_min_sv"]<=point["cross_ao_max_sv"]<=1+2e-10
                or any(min(w)<0 or sum(w)>1+2e-10 or w[rank]<MATCH_OVERLAP
                    or max(a for j,a in enumerate(w) if j!=rank)>MATCH_REMAINDER for w in (p,q))
                or abs(p[rank]-q[rank])>1e-11):
            raise ArithmeticError("not the same uniquely matched physical singlet root in both geometry directions")
        if ii==0 and (not np.array_equal(p,np.eye(len(exact))[rank]) or p!=q
                or point["cross_ao_min_sv"]!=1. or point["cross_ao_max_sv"]!=1.):
            raise ValueError("center physical-state overlap must be the exact self identity")
    variables={
       "vertical_gap": [z["eom_gaps_ha"][rank-1] for z in data],
       "ccsd_ground_total": [z["ccsd_ground_ha"] for z in data],
       "eom_excited_total": [math.fsum((z["ccsd_ground_ha"],z["eom_gaps_ha"][rank-1])) for z in data],
       "independent_fci_ground_total": [z["full_singlet_energies_ha"][0] for z in data],
       "independent_fci_excited_total": [z["full_singlet_energies_ha"][rank] for z in data],
       "independent_fci_vertical_gap": [z["full_singlet_energies_ha"][rank]-z["full_singlet_energies_ha"][0] for z in data]}
    for k,v in variables.items():
        a,b=_difference(v[1:3],H1),_difference(v[3:5],H2)
        if not all(map(math.isfinite,(a,b))) or abs(a-b)>MAX_STEP_DRIFT:
            raise ArithmeticError("bond finite-difference derivative did not stabilize under step halving")
        outputs[k]=dict(coarse=a,fine=b,richardson=(4*b-a)/3,step_change=abs(a-b))
    for k,j in (("eom_excited_total","independent_fci_excited_total"),
                ("ccsd_ground_total","independent_fci_ground_total"),
                ("vertical_gap","independent_fci_vertical_gap")):
        if abs(outputs[k]["richardson"]-outputs[j]["richardson"])>MAX_METHOD_GRAD_DIFF:
            raise ArithmeticError("native EOM and independent two-electron energy derivatives disagree")
    if abs(outputs["eom_excited_total"]["richardson"]-math.fsum((outputs["vertical_gap"]["richardson"],
                       outputs["ccsd_ground_total"]["richardson"])))>1e-10:
        raise ArithmeticError("excited total / ground / gap derivative decomposition fails")
    return dict(schema=SCHEMA,method=METHOD,algorithm=FAMILY,
       domain="H2 closed-shell singlet, all-electron finite AO basis",
       target="scalar derivative with respect to internuclear distance",
       numerical_method="two central differences with Richardson estimate",
       root=rank,units="hartree/bohr",center_geometry_bohr=x.tolist(),center_bond_bohr=R,
       steps_bohr=[H1,H2],derivatives=outputs,stencil_points=data)

def verify(payload, options, center_native, prepared_geometry_bohr):
    import json
    rank=requested(options)
    if (rank is None or type(payload) is not dict or payload.get("schema")!=SCHEMA):
        raise ValueError("missing state-specific EOM bond derivative receipt")
    truth=summarize(rank,prepared_geometry_bohr,payload.get("stencil_points"))
    z=truth["stencil_points"][0]
    if (type(center_native) is not dict or center_native.get("ccsd_ground_energy_hartree")!=z["ccsd_ground_ha"]
            or [a["gap_hartree"] for a in center_native.get("roots",[])]!=z["eom_gaps_ha"]):
        raise ValueError("EOM center derivative does not agree with its normal native spectrum")
    if json.dumps(truth,allow_nan=False,sort_keys=True)!=json.dumps(payload,allow_nan=False,sort_keys=True):
        raise ValueError("modified EOM derivative receipt or misreported units")
    return truth

def solve(mol,options):
    import numpy as np
    import pyscf
    from pyscf import gto
    rank=requested(options)
    if rank is None:
        raise ValueError("explicit EOM bond derivative root is required")
    scope("sp",METHOD,int(mol.charge),int(mol.spin)+1,"cpu",None,mol.has_ecp(),
          mol.basis,[mol.atom_pure_symbol(i) for i in range(mol.natm)])
    if (pyscf.__version__!=eom.VERSION or mol.nelectron!=2 or mol.nao_nr() not in (2,4) or mol.symmetry
            or any(mol.bas_angular(i)>0 for i in range(mol.nbas))
            or not 64<=mol.max_memory):
        raise ValueError("unsupported H2 EOM numerical derivative backend, symmetry or resources")
    mol.max_memory=min(mol.max_memory,256)
    pyscf.lib.num_threads(1)
    xyz=mol.atom_coords()
    geometry=_shifts(xyz)
    native_opts={k:v for k,v in options.items() if k!=OPTION}
    deadline=time.monotonic()+DEADLINE
    records=[]
    base=None
    for i,(off,x) in enumerate(zip(POINTS,geometry)):
        if time.monotonic()>=deadline:
            raise ArithmeticError("bounded H2 EOM derivative exhausted its time budget")
        moved=mol if i==0 else mol.set_geom_(x,unit="Bohr",inplace=False)
        ev,mfcycles=eom.solve(moved,native_opts)
        eig,C,A=get_fci(moved)
        if i==0:
            base=(C,A)
            first,cycles=ev,mfcycles
            p=q=np.eye(len(eig))[rank]
            smin=smax=1.
        else:
            cross=gto.intor_cross("int1e_ovlp",mol,moved)
            full,smin,smax=cross_squared(*base,C,A,cross)
            p,q=full[rank],full[:,rank]
        coords=moved.atom_coords()
        records.append(dict(offset_bohr=off,geometry_bohr=coords.tolist(),
            nuclear_distance_bohr=float(np.linalg.norm(coords[1]-coords[0])),
            ccsd_ground_ha=ev["ccsd_ground_energy_hartree"],eom_gaps_ha=[t["gap_hartree"] for t in ev["roots"]],
            full_singlet_energies_ha=eig.tolist(),fci_overlap_from_center_squared=p.tolist(),
            fci_overlap_to_center_squared=q.tolist(),cross_ao_min_sv=smin,cross_ao_max_sv=smax))
    if time.monotonic()>=deadline:
        raise ArithmeticError("bounded H2 EOM derivative exhausted its time budget")
    result=summarize(rank,xyz,records)
    verify(result,options,first,xyz)
    return first,cycles,result