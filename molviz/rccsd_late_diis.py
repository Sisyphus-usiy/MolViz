"""Explicit, scoped native late-DIIS solver for neutral compact H4.

This changes only nonzero-field late DIIS arithmetic, not the energy model
or convergence rules. No environment selector, copied solver, or exec.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

try:
    from .pyscf_source_id import source_sha256
except ImportError:
    from pyscf_source_id import source_sha256

OPTION="ccsd_t_polarizability_solver"
TOKEN="late-native-diis-v1"
RECEIPT="ccsd_t_alpha_solver"
CHECK="ccsd_t_alpha_solver_verified"
SCHEMA="molviz.ccsd-t-alpha-late-native-diis/1"
SCOPE="neutral-H4-STO-3G-separated-dimers-v1"
NATIVE_CUT=1e-14
NATIVE_SPACE=6
PINS={
    "cc/rccsd.py":"363521e19daf7a8ff906601f5225810ec55736fca512a65f15ff764047991d38",
    "cc/ccsd.py":"787903f1300901dd4e245fd13421069d01943372e242db3a023b4d6322d4e222",
    "cc/ccsd_t.py":"9a025b4b6c2b3b5f535a345883fc9632877ab48e6212590884f44cc194e3f0cc",
    "cc/rintermediates.py":"c7f3311b15c3482315bc5c8aaf570334dd71170c4b9a901ad6968bd97c903666",
    "scf/hf.py":"2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738",
    "lib/diis.py":"ccb9fdd8219047cb2dda449cd4c3e3ed2a2a1821e58602619bc821bf181d5a3c",
    "lib/linalg_helper.py":"ea94c37c7e03b19d07cbfd05da56550f72befb9c11e88bed6773dff3d21adc69",
    "lib/libcc.so":"f9db28ac8996e7006d3d77cf8be160e5f608ab337d9460fa52f3aeab2851cc35",
}
if sys.platform=="win32":
    del PINS["lib/libcc.so"]
    PINS["lib/libcc.dll"]="adf0c7f147452bb78a3b649bb3dc7c86dbf1ab6e2c0cef92705d030a299d0abe"
PYSCF_VERSION="2.15.1"

def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":")).encode("ascii")

def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()

def requested(raw):
    if OPTION not in raw:
        return None
    value=raw[OPTION]
    if type(value) is not str or value!=TOKEN or raw.get("ccsd_t_polarizability") is not True:
        raise ValueError(OPTION+" requires "+TOKEN+" and ccsd_t_polarizability: true")
    return value

def model(basis,spherical,nproc,atoms):
    if (not sys.platform.startswith(("linux", "win")) or type(nproc) is not int or nproc!=1
            or str(basis).strip().lower()!="sto-3g" or spherical is not True
            or not isinstance(atoms,(list,tuple)) or len(atoms)!=4):
        raise ValueError(TOKEN+" requires single-thread spherical neutral H4/STO-3G")
    rows=[]
    for a in atoms:
        if (not isinstance(a,(list,tuple)) or len(a)!=4 or a[0]!="H"
            or any(type(v) not in (float,int) or not math.isfinite(v) or abs(v)>1e4 for v in a[1:])):
            raise ValueError(TOKEN+" requires four valid hydrogen coordinates")
        rows.append(["H",*map(float,a[1:])])
    xyz=[a[1:] for a in rows]
    ds={(i,j):math.dist(xyz[i],xyz[j]) for i in range(4) for j in range(i+1,4)}
    pairs=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
    good=[M for M in pairs if (all(.70<=ds[m]<=1.10 for m in M)
          and all(1.20<=r<=2.20 for k,r in ds.items() if k not in M))]
    if len(good)!=1:
        raise ValueError(TOKEN+" requires two distinct H-H pairs (0.70–1.10 Å), cross-distances 1.20–2.20 Å")
    return digest(rows)

def native_preflight(spec):
    s=requested(spec.get("options") or {})
    if s is None:
        return None
    if (spec.get("device")!="cpu" or spec.get("solvent") or type(spec.get("charge")) is not int
            or spec["charge"]!=0 or type(spec.get("mult")) is not int or spec["mult"]!=1
            or spec.get("job_type")!="sp" or spec.get("method") not in ("CCSD(T)","CCSD-T")
            or any(k in spec for k in ("gen_basis","gen_ecp","ecp","x2c","pseudo","pseudopotential","relativistic"))):
        raise ValueError(TOKEN+" requires an all-electron gas-phase neutral singlet CCSD(T) CPU single point")
    return model(spec.get("basis"),spec.get("spherical"),spec.get("nproc"),spec.get("atoms"))

def _hash_is(x):
    return type(x) is str and len(x)==64 and all(a in "0123456789abcdef" for a in x)

def _finite_bound(x,limit):
    return type(x) in (int,float) and math.isfinite(x) and 0<=x<=limit

def verify(receipt,property_record,expected_geometry_digest):
    """Audit public receipt separately from the unchanged 37-field schema."""
    if not _hash_is(expected_geometry_digest):
        raise ValueError("Missing prepared late-DIIS geometry binding")
    keys={"schema","solver","scope","geometry_sha256","property_sha256","pyscf_version",
          "threads","packed_amplitude_count","diis_space","native_gram_trace_cutoff",
          "summed_native_iterations","normalized_steps","fields"}
    if (type(receipt) is not dict or set(receipt)!=keys or receipt["schema"]!=SCHEMA
        or receipt["solver"]!=TOKEN or receipt["scope"]!=SCOPE or receipt["pyscf_version"]!=PYSCF_VERSION
        or receipt["geometry_sha256"]!=expected_geometry_digest or receipt["property_sha256"]!=digest(property_record)
        or property_record["backend_version"]!=PYSCF_VERSION or property_record["nao"]!=4
        or property_record["total_electrons"]!=4 or type(receipt["threads"]) is not int or receipt["threads"]!=1
        or type(receipt["packed_amplitude_count"]) is not int or receipt["packed_amplitude_count"]!=14
        or type(receipt["diis_space"]) is not int or receipt["diis_space"]!=NATIVE_SPACE
        or receipt["native_gram_trace_cutoff"]!=NATIVE_CUT
        or type(receipt["fields"]) is not list or len(receipt["fields"])!=37):
        raise ValueError("Unverified native late-DIIS solver scope or binding")
    want={"field_au","native_cycles","diis_extrapolations","normalized_steps","zero_gram_steps",
          "first_normalized_cycle","max_affine_coeff_l1"}
    active=0;ncy=0
    for j,(a,b) in enumerate(zip(receipt["fields"],[property_record["zero_field"],*property_record["field_samples"]])):
        if type(a) is not dict or set(a)!=want or a["field_au"]!=b["field_au"]:
            raise ValueError("Misaligned late-DIIS field evidence")
        n,d,k,z,u=(a[x] for x in ("native_cycles","diis_extrapolations","normalized_steps",
                                   "zero_gram_steps","first_normalized_cycle"))
        l1=a["max_affine_coeff_l1"]
        if (type(n) is not int or n!=b["ccsd_cycles"] or not 1<=n<=100 or type(d) is not int
            or d!=(n-1 if j else 0) or type(k) is not int or type(z) is not int or not 0<=k+z<=d
            or not 0<=k or not 0<=z or not _finite_bound(l1,1/math.sqrt(sys.float_info.epsilon))
            or (k and (j==0 or type(u) is not int or not 3<=u<=n or not 1-1e-12<=l1))
            or (not k and (u is not None or l1!=0.))):
            raise ValueError("Invalid runtime late-DIIS iteration evidence")
        ncy+=n;active+=k
    if (type(receipt["summed_native_iterations"]) is not int or receipt["summed_native_iterations"]!=ncy
          or type(receipt["normalized_steps"]) is not int or receipt["normalized_steps"]!=active or active==0):
        raise ValueError("Requested late-DIIS solver did not supply verified active iterations")
    return receipt

def inspect_kkt(H,nd,np):
    if type(nd) is not int or not 1<=nd<=NATIVE_SPACE:
        raise ArithmeticError("Invalid native DIIS subspace size")
    z=np.asarray(H)[:nd+1,:nd+1]
    if (z.shape!=(nd+1,nd+1) or z.dtype!=np.float64 or not np.isfinite(z).all()
            or not np.array_equal(z,z.T) or z[0,0]!=0 or not np.all(z[0,1:]==1)):
        raise ArithmeticError("Native DIIS did not supply its pinned real symmetric KKT matrix")
    diag=z.diagonal()[1:]
    if np.any(diag<0):
        raise ArithmeticError("Native DIIS supplied a negative Gram diagonal")
    trace=math.fsum(diag)
    maximum=float(np.max(diag))
    if not math.isfinite(trace):
        raise ArithmeticError("Nonfinite native DIIS Gram trace")
    if maximum==0.:
        if np.any(z[1:,1:]!=0.):
            raise ArithmeticError("Zero native DIIS Gram diagonal with nonzero entries")
        decision="zero-native"
    elif nd>=2 and trace<=NATIVE_CUT:
        decision="normalize"
    else:
        decision="late-one-native" if trace<=NATIVE_CUT else "early-native"
    return z,trace,maximum,decision

def normalized_coeff(z,maximum,np):
    """Native eigentruncation/solve, applied to the normalized augmented KKT."""
    import scipy.linalg
    h=z.copy()
    h[1:,1:]/=maximum  # common positive scale, not independent residual weights
    if not np.isfinite(h).all():
        raise ArithmeticError("Invalid normalized DIIS Gram")
    g=np.zeros(len(h),dtype=np.float64);g[0]=1.
    w,v=scipy.linalg.eigh(h)
    if np.any(np.abs(w)<NATIVE_CUT):
        i=np.abs(w)>NATIVE_CUT
        cfull=np.dot(v[:,i]*(1./w[i]),np.dot(v[:,i].T.conj(),g))
    else:
        cfull=np.linalg.solve(h,g)
    c=cfull[1:]
    if not np.isfinite(c).all():
        raise ArithmeticError("Nonfinite normalized native DIIS coefficients")
    norm=math.fsum(abs(x) for x in c)
    # Gross ill-conditioning is refusal, not a different convergence method.
    eps=np.finfo(np.float64).eps
    if norm>1/math.sqrt(eps) or abs(math.fsum(c)-1)>256*eps*max(1.,norm):
        raise ArithmeticError("Normalized DIIS affine constraint/conditioning failed")
    return c

def _subclass(native,np,trust):
    class LateGramDIIS(native):
        def __init__(self,cc):
            if (type(cc.diis) is not bool or not cc.diis or cc.diis_space!=NATIVE_SPACE
                    or cc.diis_start_cycle!=0 or cc.diis_start_energy_diff!=1e9
                    or cc.iterative_damping!=1. or cc.diis_file is not None or cc.callback is not None):
                raise ValueError("RCCSD active native DIIS defaults drifted")
            super().__init__(cc,cc.diis_file,incore=cc.incore_complete)
            self.space=cc.diis_space
            self._lab_calls=0
            self._lab_late=0
            self._lab_zero=0
            self._lab_normalized=0
            self._lab_first_late=None
            self._lab_max_coeff_l1=0.
        def extrapolate(self,nd=None):
            if nd is None:
                nd=self.get_num_vec()
            z,tr,s,decision=inspect_kkt(self._H,nd,np)
            self._lab_calls+=1
            if decision=="normalize":
                self._lab_late+=1
                if self._lab_first_late is None:
                    self._lab_first_late=self._lab_calls+1  # native CC step; first push not extrapolated
            if decision=="zero-native":
                self._lab_zero+=1
            if decision!="normalize":
                return super().extrapolate(nd)
            c=normalized_coeff(z,s,np)
            self._lab_max_coeff_l1=max(self._lab_max_coeff_l1,math.fsum(abs(x) for x in c))
            xnew=None
            for i,ci in enumerate(c):
                xi=self.get_vec(i)
                if type(xi) is not np.ndarray or xi.dtype!=np.float64 or xi.shape!=(14,):
                    raise ArithmeticError("Native DIIS did not supply 14 in-core RCCSD coordinates")
                if xnew is None:
                    xnew=np.zeros(xi.size,c.dtype)
                xnew+=xi*ci  # same order as stock; no blocking needed at length 14
            last=self.get_vec(self._head-1)
            if (xnew is None or not np.isfinite(xnew).all()
                    or float(np.linalg.norm(xnew-last))>trust):
                raise ArithmeticError("Normalized DIIS extrapolation exceeded existing local branch scale")
            self._lab_normalized+=1
            return xnew
        def side(self):
            result=dict(extrapolations=self._lab_calls,eligible_trace_cut=self._lab_late,
                        zero_native=self._lab_zero,normalized_calls=self._lab_normalized,
                        first_projected_cut_cycle=self._lab_first_late,max_affine_coeff_l1=self._lab_max_coeff_l1)
            return result
    return LateGramDIIS



class Controller:
    def __init__(self,mol,geometry,declared_atoms,trust):
        if (not _hash_is(geometry) or mol.natm!=4 or mol.nao_nr()!=4 or mol.nelectron!=4
            or bool(mol.cart) or mol.has_ecp() or mol.symmetry or mol.charge!=0 or mol.spin!=0
            or type(mol.basis) is not str or mol.basis.lower()!="sto-3g"
            or any(mol.atom_charge(i)!=1 for i in range(4))):
            raise ValueError("Late-DIIS model differs from its prepared H4 scope")
        import numpy as np
        if np.max(np.abs(mol.atom_coords(unit="Angstrom")-np.asarray([a[1:] for a in declared_atoms])))>1e-12:
            raise ValueError("Built H4 coordinates differ from their prepared late-DIIS model")
        import pyscf
        from pyscf.lib.diis import DIIS
        root=Path(pyscf.__file__).resolve().parent
        try:
            pinned=(pyscf.__version__==PYSCF_VERSION and pyscf.lib.num_threads()==1
               and all(source_sha256(root/k)==v for k,v in PINS.items()))
        except OSError as exc:
            raise ValueError("Cannot verify pinned late-DIIS backend") from exc
        if not pinned:
            raise ValueError("Unsupported backend build for explicit late-DIIS route")
        self._class=_subclass(DIIS,np,trust)
        self._geometry=geometry
        self._rows=[]
    def attach(self,cc,*,center):
        if center:
            return None  # stock zero-field is not even instrumented
        from pyscf.cc.rccsd import RCCSD
        if type(cc) is not RCCSD or cc.vector_size()!=14:
            raise ValueError("Unexpected native RCCSD amplitude model")
        D=self._class(cc)
        cc.diis=D
        return D
    def record(self,row,D):
        if D is None:
            self._rows.append(dict(field_au=list(row["field_au"]),native_cycles=row["ccsd_cycles"],
                diis_extrapolations=0,normalized_steps=0,zero_gram_steps=0,first_normalized_cycle=None,max_affine_coeff_l1=0.))
            return
        s=D.side()
        if s["eligible_trace_cut"]!=s["normalized_calls"]:
            raise ArithmeticError("Requested native normalization did not process eligible steps")
        self._rows.append(dict(field_au=list(row["field_au"]),native_cycles=row["ccsd_cycles"],
            diis_extrapolations=s["extrapolations"],normalized_steps=s["normalized_calls"],zero_gram_steps=s["zero_native"],
            first_normalized_cycle=s["first_projected_cut_cycle"],max_affine_coeff_l1=s["max_affine_coeff_l1"]))
    def finish(self,prop):
        receipt=dict(schema=SCHEMA,solver=TOKEN,scope=SCOPE,geometry_sha256=self._geometry,
             property_sha256=digest(prop),pyscf_version=PYSCF_VERSION,threads=1,packed_amplitude_count=14,
             diis_space=NATIVE_SPACE,native_gram_trace_cutoff=NATIVE_CUT,
             summed_native_iterations=sum(a["native_cycles"] for a in self._rows),
             normalized_steps=sum(a["normalized_steps"] for a in self._rows),fields=self._rows)
        return verify(receipt,prop,self._geometry)

