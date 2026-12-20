"""Static solute-only clamped-nuclei C-PCM/RHF electronic response."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from molviz import pcm_fixed_cavity as base
    from molviz.pyscf_source_id import source_sha256
else:
    from . import pcm_fixed_cavity as base
    from .pyscf_source_id import source_sha256

INPUT = "molviz.rhf-cpcm-solute-static-polarizability-task/1"
OUTPUT = "molviz.rhf-cpcm-solute-static-polarizability-result/1"
PIN = "2.15.1"
RHF_SHA = "2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738"
PCM_SHA = "5082f69b3b51bf0814772cc15aca46639ee0c50e0c1ba4df243e02e38c7a1b23"
BASE_SHA = "8c2c814fa7eb22eb9d0bba42f29b9c0575771c503ee171fe3513b5ce32062602"
MAX_ATOMS, MAX_AO, MAX_DIM, MAX_UNPRUNED = 4, 24, 96, 500
STAB_FLOOR, CURV_COND = 1e-4, 1e6
BOUND_COND = 1e9
SCF_TOL, SCF_GRAD = 1e-13, 1e-9
RES_TOL, CANON_TOL = 2e-9, 3e-8
IDENTITY_TOL = 5e-8
ERR = ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING", "E_COMPUTE", "E_NOCONV", "E_TIMEOUT")
SECTORS = ("singlet_A_plus_B", "triplet_A_plus_B", "A_minus_B")


class CpcmPolarizabilityError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def need(cond, msg, code="E_COMPUTE"):
    if not cond:
        raise CpcmPolarizabilityError(code, msg)


def _num(x):
    return type(x) in (int,float) and abs(x) <= 1e100 and math.isfinite(x)


def _keys(x, wanted):
    return type(x) is dict and set(x) == set(wanted)


def _row(x, n):
    return type(x) is list and len(x) == n and all(map(_num,x))


def _mat(x, m, n):
    return type(x) is list and len(x) == m and all(_row(r,n) for r in x)


def _json(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(x):
    return hashlib.sha256(_json(x)).hexdigest()


def _pin(module, sha):
    need(source_sha256(module.__spec__.origin)==sha,
         "fixed-cavity or canonical RHF backend identity does not match this solver", "E_ENGINE_MISSING")


def _read(path, cap, *, private=False):
    flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
             | (getattr(os, "O_NOFOLLOW", 0) if private else 0))
    with os.fdopen(os.open(path,flags),"rb") as s:
        st=os.fstat(s.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size>cap:
            raise ValueError("C-PCM response accepts only bounded regular JSON files")
        b=s.read(cap+1)
    if len(b)>cap:
        raise ValueError("request/receipt exceeded its size bound")
    quoted=escaped=False
    depth=0
    for c in b:
        if quoted:
            if escaped: escaped=False
            elif c==92: escaped=True
            elif c==34: quoted=False
        elif c==34: quoted=True
        elif c in (91,123):
            depth+=1
            if depth>24: raise ValueError("C-PCM response JSON is too deeply nested")
        elif c in (93,125):
            depth-=1
    def pairs(rows):
        d=dict(rows)
        if len(d)!=len(rows): raise ValueError("duplicate JSON key")
        return d
    def flt(x):
        if len(x)>80: raise ValueError("float literal too long")
        v=float(x)
        if not _num(v): raise ValueError("nonfinite or out-of-domain floating point")
        return v
    def integer(x):
        if len(x)>80: raise ValueError("integer literal too long")
        return int(x)
    return json.loads(b.decode("utf-8-sig"),object_pairs_hook=pairs,parse_float=flt,parse_constant=flt,
                      parse_int=integer)


def normalize(x):
    _pin(base,BASE_SHA)
    need(_keys(x,("schema","basis","atoms","dielectric","radii_angstrom","lebedev_points"))
         and x["schema"]==INPUT and type(x["basis"]) is str and _num(x["dielectric"])
         and 1<=x["dielectric"]<=120 and type(x["lebedev_points"]) is int,
         "expected neutral RHF C-PCM field-response schema and dielectric in [1,120]","E_USAGE")
    assert isinstance(x,dict)
    raw=x["atoms"]
    need(type(raw) is list and 1<=len(raw)<=MAX_ATOMS and len(raw)*x["lebedev_points"]<=MAX_UNPRUNED,
         "supply 1–4 H–Ar centres and at most 500 unpruned angular patches","E_USAGE")
    atoms=[]
    for r in raw:
        need(_keys(r,("symbol","position_angstrom")) and type(r["symbol"]) is str and r["symbol"] in base.Z
             and _row(r["position_angstrom"],3) and max(map(abs,r["position_angstrom"]))<=25,
             "bounded finite all-electron H–Ar coordinates required","E_USAGE")
        atoms.append([r["symbol"],*map(float,r["position_angstrom"])])
    rad=x["radii_angstrom"]
    need(type(rad) is dict and all(type(k) is str and _num(v) and .8<=v<=3.5 for k,v in rad.items()),
         "explicit finite element radii from 0.8 to 3.5 Å required","E_USAGE")
    b={"radii_angstrom":rad,"lebedev_points":x["lebedev_points"]}
    s={"model":"C-PCM","eps":float(x["dielectric"])}
    opts={"pcm_fixed_cavity":b,"solvent":s}
    try:
        c=base.request(opts,"pyscf","sp","RHF")
        w=base.scope(opts,c,s,sys.platform,"cpu",x["basis"],0,1,atoms)
    except (ValueError,TypeError,KeyError,OverflowError) as exc:
        raise CpcmPolarizabilityError("E_USAGE",str(exc)[:400]) from None
    n=w["nao"]; o=w["nelec"]//2; dim=o*(n-o)
    need(2<=n<=MAX_AO and 1<=dim<=MAX_DIM,
         "electronic response limited to 24 spherical AO and 96 occupied-virtual pairs","E_USAGE")
    spec=dict(schema=INPUT,basis=w.get("basis","STO-3G"),dielectric=s["eps"],radii_angstrom=c["radii_angstrom"],
              lebedev_points=c["lebedev_points"],atoms=[dict(symbol=r[0],position_angstrom=r[1:]) for r in atoms])
    return spec,w


def header(spec,w):
    n=w["nao"];o=w["nelec"]//2
    return dict(schema=OUTPUT,ok=True,request=spec,request_sha256=_sha(spec),pyscf_version=PIN,
                pcm_source_sha256=PCM_SHA,rhf_source_sha256=RHF_SHA,cavity_source_sha256=BASE_SHA,
                device="cpu",method="conventional-neutral-all-electron-spherical-RHF/C-PCM",
                model="fixed-SWIG-cavity/equilibrium-charges/static-clamped-nuclei",
                field_coupling="solute-only: electronic +F.r, nuclear -F.R, no direct apparent-charge coupling",
                property="electronic solute dipole response; excludes macroscopic solvent/local-field response",
                tensor_units="e^2*bohr^2/hartree",d_free_dimension=o*(n-o),nao=n,electrons=w["nelec"],
                bohr_angstrom=base.BOHR_A)


def _tensor(b,x):
    return [[4*math.fsum(u[i]*v[j] for u,v in zip(b,x)) for j in range(3)] for i in range(3)]


def _diff(A,B):
    return max(abs(x-y) for a,b in zip(A,B) for x,y in zip(a,b))


def _maxabs(A):
    return max(abs(x) for r in A for x in r)


def _matrix_symmetry(A):
    return max(abs(A[i][j]-A[j][i]) for i in range(len(A)) for j in range(len(A)))


def _bounded_bounds(a, floor, cond):
    return _row(a,2) and floor<=a[0]<=a[1] and a[1]/a[0]<=cond


def _verify_point(r,d,origin,*,screened):
    caps=dict(canonical_fock_residual_hartree=CANON_TOL,metric_orthogonality_max=CANON_TOL,
              density_projector_error=CANON_TOL,operator_raw_asymmetry_hartree=RES_TOL,
              native_action_consistency_max=RES_TOL,dipole_origin_translation_error=CANON_TOL)
    need(_keys(r,(*caps,"energy_hartree","operator_bounds_hartree","canonical_gap_hartree","origin_bohr",
                  "rhs_position_mo","minus_orbital_field_derivative","orbital_operator_action",
                  "alpha_au","mean_alpha_au","screened")),
         "missing independent operators, canonical density or tensor evidence")
    need(r["screened"] is screened and _num(r["energy_hartree"]) and _row(r["origin_bohr"],3)
         and math.dist(r["origin_bohr"],origin)<1e-9 and _num(r["canonical_gap_hartree"])
         and r["canonical_gap_hartree"]>=.02 and
         all(_num(r[k]) and 0<=r[k]<=lim for k,lim in caps.items()),"invalid settled RHF orbitals or operator residuals")
    j=r["operator_bounds_hartree"]
    need(_keys(j,SECTORS) and all(_bounded_bounds(x,STAB_FLOOR,CURV_COND) for x in j.values()),
         "missing positive finite-basis RHF curvature evidence")
    b,x,u=(r[k] for k in ("rhs_position_mo","minus_orbital_field_derivative","orbital_operator_action"))
    need(all(_mat(q,d,3) for q in (b,x,u)) and _diff(b,u)<=RES_TOL,
         "orbital linear residual or response evidence missing")
    a=r["alpha_au"]
    z=_tensor(b,x)
    need(_mat(a,3,3) and _matrix_symmetry(a)<=RES_TOL and _diff(a,z)<=RES_TOL
         and _num(r["mean_alpha_au"]) and
         abs(r["mean_alpha_au"]-math.fsum(a[i][i] for i in range(3))/3)<=2e-10,
         "Cartesian dipole response, factor-of-four or tensor symmetry failed")
    return a


def verify(spec,data):
    spec,w=normalize(spec)
    h=header(spec,w)
    need(_keys(data,(*h,"cavity_reference","gas","equilibrium","equilibrium_minus_gas_au",
                       "fixed_cavity_boundary","dielectric_one_tensor_max_difference_au")),
         "invalid response receipt or missing fixed-cavity evidence")
    need(all(type(data[k]) is type(h[k]) and _json(data[k])==_json(h[k]) for k in h),
         "response receipt does not bind the exact request, units and scientific model")
    cav=data["cavity_reference"]
    need(isinstance(cav,dict) and _num(cav.get("cpcm_energy_hartree")),"missing self-consistent cavity point")
    base.verify(cav,w,cav["cpcm_energy_hartree"])
    b=data["fixed_cavity_boundary"]
    need(_keys(b,("surface_sha256","patch_count","screening_factor","equilibrated_S_eigenvalue_bounds",
                   "boundary_linear_residual_max","cpcm_kernel_symmetry_max_hartree",
                   "screening_kernel_eigenvalue_bounds_hartree","entered_external_surface_field","charges_relaxed")),
         "uncommitted fixed-cavity orbital response evidence")
    surface=cav["surface"]; patches=len(surface["coordinates_bohr"])
    need(b["surface_sha256"]==_sha(surface) and type(b["patch_count"]) is int and b["patch_count"]==patches
         and 0<patches<=MAX_UNPRUNED and _num(b["screening_factor"])
         and b["screening_factor"]==1-1/spec["dielectric"] and b["entered_external_surface_field"] is False
         and b["charges_relaxed"] is True
         and _bounded_bounds(b["equilibrated_S_eigenvalue_bounds"],1e-10,BOUND_COND)
         and all(_num(b[k]) and 0<=b[k]<=RES_TOL for k in ("cpcm_kernel_symmetry_max_hartree","boundary_linear_residual_max"))
         and _row(b["screening_kernel_eigenvalue_bounds_hartree"],2)
         and b["screening_kernel_eigenvalue_bounds_hartree"][0]<=b["screening_kernel_eigenvalue_bounds_hartree"][1]<=2e-10,
         "invalid finite fixed-cavity operator or sign of charge response")
    origin=[math.fsum(a["position_angstrom"][i] for a in spec["atoms"])/len(spec["atoms"])/base.BOHR_A
            for i in range(3)]
    g=_verify_point(data["gas"],h["d_free_dimension"],origin,screened=False)
    e=_verify_point(data["equilibrium"],h["d_free_dimension"],origin,screened=True)
    need(abs(data["gas"]["energy_hartree"]-cav["vacuum_energy_hartree"])<=base.ETOL and
         abs(data["equilibrium"]["energy_hartree"]-cav["cpcm_energy_hartree"])<=base.ETOL,
         "canonical response has no matching accepted gas and equilibrated C-PCM ground state")
    delta=data["equilibrium_minus_gas_au"]
    need(_mat(delta,3,3) and _diff(delta,[[a-t for a,t in zip(u,v)] for u,v in zip(e,g)])<=2e-10,
         "screened-minus-vacuum tensor difference not reproducible")
    r=data["dielectric_one_tensor_max_difference_au"]
    if spec["dielectric"]==1:
        need(_num(r) and 0<=r<=IDENTITY_TOL and abs(r-_maxabs(delta))<=2e-10
             and max(map(abs,b["screening_kernel_eigenvalue_bounds_hartree"]))<=2e-10,
             "dielectric 1 did not recover the vacuum tensor")
    else:
        need(r is None,"the dielectric-1 identity cannot be claimed at nonzero screening")
    return data


def solve(spec,w):
    import numpy as np
    import pyscf
    from scipy import linalg
    from pyscf import ao2mo,df,gto,lib,scf
    from pyscf.solvent import pcm
    need(pyscf.__version__==PIN,"pinned PySCF 2.15.1 is required","E_ENGINE_MISSING")
    _pin(pcm,PCM_SHA); _pin(scf.hf,RHF_SHA)
    lib.num_threads(1)
    symbols,xyz=w["symbols"],w["coordinates_angstrom"]
    mol=gto.M(atom=list(zip(symbols,xyz)),basis=spec["basis"],unit="Angstrom",spin=0,charge=0,
              cart=False,symmetry=False,verbose=0,parse_arg=False,max_memory=400)
    n=w["nao"];ne=w["nelec"];o=ne//2;v=n-o;d=o*v
    need(mol.nao_nr()==n and mol.nelectron==ne and not mol.has_ecp() and mol.charge==0 and mol.spin==0,
         "basis/neutral reference dimensions changed")
    scf_g=scf.RHF(mol); scf_c=pcm.pcm_for_scf(scf.RHF(mol))
    scf_c.with_solvent.method="C-PCM";scf_c.with_solvent.eps=spec["dielectric"]
    try:
        ref=base.solve(scf_c,mol,w)
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        raise CpcmPolarizabilityError("E_NOCONV","unqualified PCM ground state: "+str(exc)[:350]) from None
    scf_g.conv_tol=SCF_TOL;scf_g.conv_tol_grad=SCF_GRAD;scf_g.max_cycle=base.MAX_CYCLE;scf_g.chkfile=None
    scf_g.kernel()
    # Tighten the already-qualified immersed center to the same response tolerance;
    # the fixed cavity surface and its electrostatic definition must stay identical.
    scf_c.conv_tol=SCF_TOL;scf_c.conv_tol_grad=SCF_GRAD
    e_old=float(scf_c.e_tot)
    old_density=np.asarray(ref["relaxed_density"]["density_ao"])
    scf_c.kernel(dm0=old_density.copy())
    need(scf_g.converged and scf_c.converged and abs(float(scf_c.e_tot)-e_old)<=base.ETOL
         and np.max(abs(scf_c.make_rdm1()-old_density))<=2e-6
         and np.max(abs(scf_g.make_rdm1()-np.asarray(ref["vacuum_density"]["density_ao"])))<=2e-6,
         "tighter canonical C-PCM reference changed the occupied branch or energy","E_NOCONV")
    ws=scf_c.with_solvent
    need(_sha(base._surface(ws))==_sha(ref["surface"]) and ws.frozen is False and ws.equilibrium_solvation is True,
         "fixed surface or equilibrium-charge model changed")
    def ma(x): return float(np.max(abs(x),initial=0.))
    origin=mol.atom_coords().mean(axis=0)
    with mol.with_common_orig(origin):
        r=mol.intor_symmetric("int1e_r",comp=3)
    with mol.with_common_orig(origin+np.array([-.13,.27,.39])):
        r2=mol.intor_symmetric("int1e_r",comp=3)
    ov=scf_g.get_ovlp()
    need(float(linalg.eigvalsh(ov)[0])>=1e-6,"ill-conditioned canonical orbital overlap","E_NOCONV")
    eri=scf_c._eri if scf_c._eri is not None else mol.intor("int2e",aosym="s8")
    f=1-1/spec["dielectric"]
    surf_n=len(ref["surface"]["coordinates_bohr"])
    S=np.asarray(ws._intermediates["S"])
    need(S.shape==(surf_n,surf_n) and np.isfinite(S).all() and not np.iscomplexobj(S)
         and np.diag(S).min()>0 and ma(S-S.T)<=1e-12 and ma(S-ws._intermediates["K"])<=1e-12
         and ma(ws._intermediates["R"]+f*np.eye(surf_n))<=2e-12 and surf_n<=MAX_UNPRUNED,
         "wrong discrete map: not a symmetric C-PCM conductor-like boundary")
    z=1/np.sqrt(np.diagonal(S))
    equ=z[:,None]*S*z[None,:]
    eig=linalg.eigvalsh((equ+equ.T)*.5)
    bnd=[float(eig[0]),float(eig[-1])]
    need(_bounded_bounds(bnd,1e-10,BOUND_COND),"diagonally equilibrated SWIG boundary is ill-conditioned","E_NOCONV")
    cf=linalg.cho_factor((equ+equ.T)*.5)
    fake=gto.fakemol_for_charges(ws.surface["grid_coords"],expnt=np.asarray(ws.surface["charge_exp"])**2)
    T=df.incore.aux_e2(mol,fake,intor="int3c2e_sph",aosym="s1").reshape(n,n,surf_n)
    need(np.isfinite(T).all() and ma(T-T.transpose(1,0,2))<=2e-10,
         "invalid AO-to-surface potential map")
    boundary={}

    def response(mf,screened):
        C=np.asarray(mf.mo_coeff); eps=np.asarray(mf.mo_energy)
        need(mf.converged and C.shape==(n,n) and eps.shape==(n,) and np.isfinite(C).all()
            and np.isfinite(eps).all() and not np.iscomplexobj(C) and not np.iscomplexobj(eps)
            and mf.mo_occ.tolist()==[2.]*o+[0.]*v and getattr(mf,"with_df",None) is None,
            "conventional restricted canonical reference unavailable","E_NOCONV")
        co,cv=C[:,:o],C[:,o:]
        gap=float(eps[o:].min()-eps[:o].max())
        need(gap>=.02,"small canonical RHF orbital gap","E_NOCONV")
        D0=mf.make_rdm1()
        if screened:
            F0=scf_g.get_fock(dm=D0)+ws.kernel(D0)[1]
        else:
            F0=scf_g.get_fock(dm=D0)
        eclosure=ma(C.T@F0@C-np.diag(eps))
        orth=ma(C.T@ov@C-np.eye(n))
        idem=ma(D0@ov@D0-2*D0)
        need(max(eclosure,orth,idem)<=CANON_TOL,
             "canonical density/Fock stationarity check failed","E_NOCONV")
        dip=lambda op: np.einsum("pa,kpq,qi->aik",cv,op,co,optimize=True).reshape(d,3)
        b=dip(r)
        dipshift=ma(dip(r2)-b)
        J=ao2mo.incore.general(eri,(cv,co,cv,co),compact=False).reshape(v,o,v,o)
        X=ao2mo.incore.general(eri,(cv,cv,co,co),compact=False).reshape(v,v,o,o).transpose(0,2,1,3)
        Y=J.transpose(0,3,2,1)
        gapvec=(eps[o:,None]-eps[None,:o])
        gapmat=np.diag(gapvec.ravel())
        H=gapmat+(4*J-X-Y).reshape(d,d)
        M=gapmat+(-X-Y).reshape(d,d)
        N=gapmat+(-X+Y).reshape(d,d)
        if screened:
            U=np.einsum("pa,pqk,qi->kai",cv,T,co,optimize=True).reshape(surf_n,d)
            Us=z[:,None]*linalg.cho_solve(cf,z[:,None]*U)
            Hs=-4*f*(U.T@Us)
            anti=ma(Hs-Hs.T)
            vmin,vmax=map(float,linalg.eigvalsh((Hs+Hs.T)*.5)[[0,-1]])
            r0=ma(S@Us-U)
            need(anti<=RES_TOL and vmax<=2e-10 and r0<=RES_TOL,"bad signed C-PCM orbital-response kernel","E_NOCONV")
            H=H+(Hs+Hs.T)*.5
            boundary.update(surface_sha256=_sha(ref["surface"]),patch_count=surf_n,screening_factor=f,
                  equilibrated_S_eigenvalue_bounds=bnd,boundary_linear_residual_max=r0,
                  cpcm_kernel_symmetry_max_hartree=anti,screening_kernel_eigenvalue_bounds_hartree=[vmin,vmax],
                  entered_external_surface_field=False,charges_relaxed=True)
        asym=max(ma(A-A.T) for A in (H,M,N))
        bounds={}
        for name,A in zip(SECTORS,(H,M,N)):
            eig=linalg.eigvalsh((A+A.T)*.5)
            ab=[float(eig[0]),float(eig[-1])]
            need(asym<=RES_TOL and _bounded_bounds(ab,STAB_FLOOR,CURV_COND),
                 "unstable, asymmetric or ill-conditioned "+name,"E_NOCONV")
            bounds[name]=ab
        H=(H+H.T)*.5
        a=linalg.cho_solve(linalg.cho_factor(H),b)
        t=4*b.T@a
        xa=a.T.reshape(3,v,o)
        P=2*np.einsum("pa,kai,qi->kpq",cv,xa,co,optimize=True)
        dm=P+P.transpose(0,2,1)
        j,k=scf.hf.dot_eri_dm(eri,dm,hermi=1)
        vm=j-.5*k
        if screened:
            vm+=ws._B_dot_x(dm)
        actual=(gapvec[None,:,:]*xa+np.einsum("pa,kpq,qi->kai",cv,vm,co,optimize=True)).reshape(3,d).T
        consistency=max(ma(actual-H@a),ma(actual-b))
        need(consistency<=RES_TOL and dipshift<=CANON_TOL and ma(t-t.T)<=RES_TOL,
             "response failed independent AO/native cavity action or reciprocity","E_NOCONV")
        return dict(energy_hartree=float(mf.e_tot),canonical_gap_hartree=gap,origin_bohr=origin.tolist(),
                    canonical_fock_residual_hartree=eclosure,metric_orthogonality_max=orth,density_projector_error=idem,
                    operator_raw_asymmetry_hartree=asym,native_action_consistency_max=consistency,
                    dipole_origin_translation_error=dipshift,operator_bounds_hartree=bounds,
                    rhs_position_mo=b.tolist(),minus_orbital_field_derivative=a.tolist(),
                    orbital_operator_action=actual.tolist(),alpha_au=((t+t.T)*.5).tolist(),
                    mean_alpha_au=float(np.trace(t)/3),screened=screened)

    gas=response(scf_g,False); eq=response(scf_c,True)
    delta=(np.asarray(eq["alpha_au"])-gas["alpha_au"]).tolist()
    return verify(spec,dict(header(spec,w),cavity_reference=ref,gas=gas,equilibrium=eq,
                equilibrium_minus_gas_au=delta,fixed_cavity_boundary=boundary,
                dielectric_one_tensor_max_difference_au=_maxabs(delta) if spec["dielectric"]==1 else None))


def _worker(ip,op):
    try:
        value=solve(*normalize(_read(ip,32*1024)))
        out=dict(ok=True,data=value)
    except CpcmPolarizabilityError as exc:
        out=dict(ok=False,error=dict(code=exc.code,message=str(exc)[:500]))
    except ImportError:
        out=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="pinned PySCF/NumPy/SciPy CPU backend is missing"))
    except (ValueError,TypeError,ArithmeticError,RuntimeError,IndexError,KeyError,OSError,MemoryError) as exc:
        out=dict(ok=False,error=dict(code="E_COMPUTE",message=("C-PCM response worker refused: "+type(exc).__name__)[:500]))
    Path(op).write_bytes(_json(out))
    return 0 if out["ok"] else 1


def run(task, *,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    need(sys.platform.startswith(("linux", "win")) and _num(timeout) and 1<=timeout<=180,
         "isolated C-PCM polarizability requires CPU and a 1–180 s timeout","E_USAGE")
    try:
        spec,_=normalize(_read(task,32*1024) if isinstance(task,(str,os.PathLike)) else task)
    except CpcmPolarizabilityError:
        raise
    except (ValueError,OSError,TypeError,RecursionError) as exc:
        raise CpcmPolarizabilityError("E_INPUT",str(exc)[:500]) from None
    try:
        py=pyscf_executable(pyscf_python)
    except (OSError,ValueError,TypeError):
        raise CpcmPolarizabilityError("E_ENGINE_MISSING","cannot execute pinned PySCF interpreter") from None
    with tempfile.TemporaryDirectory(prefix="molviz-cpcm-alpha-") as w:
        root=Path(w)
        ip,op,conf=(root/n for n in ("input.json","output.json","pyscf_config.py"))
        ip.write_bytes(_json(spec));conf.write_text("# stock PySCF",encoding="ascii")
        env=dict(PATH=os.environ.get("PATH",os.defpath),HOME=w,TMPDIR=w,PYSCF_TMPDIR=w,PYSCF_CONFIG_FILE=str(conf),
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:
            p=subprocess.run([py,"-I","-B",str(Path(__file__).resolve()),"--worker",str(ip),str(op)],
                 cwd=w,env=env,timeout=timeout,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise CpcmPolarizabilityError("E_TIMEOUT","equilibrium C-PCM response worker timed out") from None
        except OSError:
            raise CpcmPolarizabilityError("E_ENGINE_MISSING","C-PCM response worker cannot launch") from None
        try:
            out=_read(op,1024*1024,private=True)
            if p.returncode==0 and _keys(out,("ok","data")) and out["ok"] is True:
                return verify(spec,out["data"])
            need(p.returncode==1 and _keys(out,("ok","error")) and out["ok"] is False and
                 _keys(out["error"],("code","message")) and out["error"]["code"] in ERR and
                 type(out["error"]["message"]) is str and 0<len(out["error"]["message"])<=500,
                 "no committed verified C-PCM response")
            raise CpcmPolarizabilityError(out["error"]["code"],out["error"]["message"])
        except CpcmPolarizabilityError:
            raise
        except (ValueError,OSError,TypeError,KeyError,IndexError,ArithmeticError,RecursionError):
            raise CpcmPolarizabilityError("E_COMPUTE","malformed/unverified C-PCM response") from None


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("use molviz cpcm-polarizability")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
