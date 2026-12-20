"""Scoped shared numeric-FREQ/IR: same native B3LYP displaced SCFs, no CPKS."""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import sys

if __package__:
    from . import rhf_analytic_ir as common
    from .pyscf_source_id import source_sha256
else:
    import rhf_analytic_ir as common
    from pyscf_source_id import source_sha256

OPTION="ir_solver"
SOLVER="shared-b3lyp-numeric-displacements-v1"
RECEIPT="shared_numeric_ir_evidence"
CHECK="shared_numeric_ir_verified"
SCHEMA="molviz.shared-b3lyp-numeric-ir/2"
MAX_SCF_TOL=1e-13
RESIDUAL_KIND="pyscf-final-native-fock-2CvTFCo-L2-hartree"
TOL_PROVENANCE="explicit-caller-SCF-energy-tolerance"
STEP_BOHR=.005
PIN="2.15.1"
FREQ_TOL=.02
METRIC_TOL=2e-8
OVERLAP_MIN=.98
GAP_MIN=.06
FACTOR=42.2561
BACKEND={
"lib/misc.py":"aedc2bf4dcce62c04147b6dd5e3ee0de16d41c97f00b914d982149479e52f5cc",
"scf/hf.py":"2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738",
"dft/rks.py":"879e9737126afd1b322b5b681e210431a54b2b4a3efe473c5e4dc0addd74dde3",
"grad/rks.py":"b7905056657f0dac2d57f895b51d6a846d041c681127dc0d3647dd7ecdfc7a34",
}
def selected(raw):
    return type(raw.get(OPTION)) is str and raw[OPTION]==SOLVER

def strict_tol(raw):
    x=raw.get("conv_tol")
    if type(x) not in (float,int) or not common._small(x,MAX_SCF_TOL) or x<=0:
        raise ValueError("Explicit numeric options.conv_tol in (0, 1e-13] Hartree required; no automatic tightening or retry")
    return float(x)

def requested(raw,engine,job,method):
    if not selected(raw):return None
    if (engine!="pyscf" or job!="freq" or str(method or "").strip().upper()!="B3LYP"
        or raw.get("ir") is not True or raw.get("df") is not False or raw.get("freq_method")!="numeric"
        or type(raw.get("grid")) is not int or raw["grid"] not in (3,4,5)
        or raw.get("allow_cpu_fallback",False) is not False
        or raw.get("reference") not in (None,"auto","AUTO")
        or any(k in raw and raw[k] not in (None,False,"") for k in common._EXCLUSIVE)):
        raise ValueError(SOLVER+" needs B3LYP numeric PySCF FREQ, ir:true, df:false, explicit grid 3..5 and no alternative response or Hessian-grid/cache override")
    strict_tol(raw)
    return SOLVER

def native_scope(spec,cache_env):
    raw=spec.get("options") or {}
    if requested(raw,"pyscf",spec.get("job_type"),spec.get("method")) is None:return None
    return common.binds(spec.get("basis"),spec.get("nproc"),spec.get("charge"),spec.get("mult"),spec.get("device"),
                 spec.get("solvent") or raw.get("solvent"),
                 spec.get("gen_basis") or spec.get("gen_ecp") or spec.get("ecp") or spec.get("pseudo"),
                 spec.get("atoms"),cache_env)

def _policy(mf):
    g=mf.grids
    return (int(g.level),g.atom_grid,g.prune,g.radi_method,g.becke_scheme,g.radii_adjust,
            int(g.alignment),float(mf.small_rho_cutoff))

class Capture:
    def __init__(self,mf,mol,bind,spec):
        import numpy as np
        import pyscf
        from pyscf.dft.rks import RKS
        root=Path(pyscf.__file__).resolve().parent
        try:
            if (pyscf.__version__!=PIN or pyscf.lib.num_threads()!=1
             or any(source_sha256(root/k)!=v for k,v in BACKEND.items())):
                raise ValueError("Unsupported source/build for shared numeric IR")
        except OSError as e:raise ValueError("Could not verify native B3LYP backend") from e
        self.mf,self.mol=mf,mol
        self.binding=bind
        self.grid=spec["options"]["grid"]
        self.tol=strict_tol(spec["options"])
        self.pending=None
        _native_tol(mf,self.tol)
        self.N=int(mol.natm)
        self.n=int(mol.nao_nr())
        self.ne=int(mol.nelectron)
        self.class_=RKS
        self.center=mol.atom_coords(unit="Bohr")
        if (not common._hash(bind) or not 2<=self.N<=common.ATOM_MAX or not 2<=self.n<=common.AO_MAX
            or not 2<=self.ne<2*self.n or self.ne%2 or mol.charge or mol.spin or mol.symmetry or mol.pseudo
            or mol.has_ecp() or not np.isfinite(self.center).all()
            or common._max(mol.atom_coords(unit="Angstrom")-np.asarray([a[1:] for a in spec["atoms"]]))>1e-12):
            raise ValueError("Unsupported or mismatched conventional B3LYP native IR model")
        self.policy=_policy(mf)
        if self.policy[0]!=self.grid:raise ValueError("Native B3LYP grid differs from declared shared stencil")
        self.Co,self.center_gap=self._coeff(mf,mol)
        self.rows=[]
        self.hessian_sha=None

    def _coeff(self,mf,mol):
        import numpy as np
        if (type(mf) is not self.class_ or mf.mol is not mol or mf.converged is not True
            or str(mf.xc).strip().lower()!="b3lyp" or getattr(mf,"with_df",None) is not None
            or getattr(mf,"with_x2c",None) is not None or mf.do_disp() or mf.do_gcp()
            or mf.grids.mol is not mol or _policy(mf)!=self.policy
            or mol.charge or mol.spin or mol.symmetry or mol.pseudo or mol.has_ecp()
            or mol.nelectron!=self.ne or mol.nao_nr()!=self.n or mol.natm!=self.N
            or bool(mol.cart)!=bool(self.mol.cart) or mol._basis!=self.mol._basis
            or not np.array_equal(mol.atom_charges(),self.mol.atom_charges())):
            raise ArithmeticError("Shared numeric IR native displaced model or convergence differs")
        C=common._array(mf.mo_coeff,(self.n,self.n),"displaced RKS orbitals")
        E=common._array(mf.mo_energy,(self.n,),"displaced RKS orbital energies")
        O=common._array(mf.mo_occ,(self.n,),"displaced RKS occupation")
        o=self.ne//2
        if not np.array_equal(O,np.r_[np.full(o,2.),np.zeros(self.n-o)]):
            raise ArithmeticError("Shared numeric IR closed-shell occupation differs")
        S=common._array(mol.intor_symmetric("int1e_ovlp"),(self.n,self.n),"displaced overlap")
        Co=C[:,:o]
        gap=float(E[o:].min()-E[:o].max())
        if common._max(Co.T@S@Co-np.eye(o))>METRIC_TOL or not GAP_MIN<=gap<=1e4:
            raise ArithmeticError("Shared numeric IR displaced occupied metric/gap failed")
        return Co,gap

    def displaced_scf(self,mf,dm):
        # Called only on the exact new RKS instance before the single stock solve.
        from pyscf import lib
        _native_tol(mf,self.tol)
        before=mf.post_kernel
        if (type(mf) is not self.class_ or self.pending is not None
            or "post_kernel" in vars(mf) or getattr(before,"__func__",None) is not lib.StreamObject.post_kernel):
            raise ArithmeticError("Unsupported native last-Fock witness hook")
        def observe_state(env):
            before(env)
            if env.get("mf") is not mf or self.pending is not None:
                raise ArithmeticError("Invalid final native RKS SCF witness")
            self.pending=(mf,*_fock_residual(env,self.n,self.ne//2))
        mf.post_kernel=observe_state
        try:
            mf.kernel(dm0=dm)
        finally:
            del mf.post_kernel
        if self.pending is None:
            raise ArithmeticError("Missing last native RKS SCF Fock")
        _native_tol(mf,self.tol)

    def observe(self,a,k,sign,delta,mf,mol,xyz,gradient):
        import numpy as np
        from pyscf import gto,scf
        j=len(self.rows)
        if (delta!=STEP_BOHR or j>=6*self.N
                or (a,k,sign)!=(j//6,(j//2)%3,1.0 if j%2==0 else -1.0)):
            raise ArithmeticError("Shared numeric IR native Hessian stencil order/step changed")
        target=self.center.copy();target[a,k]+=sign*STEP_BOHR
        Y=common._array(mol.atom_coords(unit="Bohr"),(self.N,3),"displaced coordinates")
        if not np.array_equal(xyz,target) or common._max(Y-target)>2e-13:
            raise ArithmeticError("Shared numeric IR dipole source is not actual Hessian geometry")
        common._array(gradient,(self.N,3),"native Hessian gradient")
        Co,gap=self._coeff(mf,mol)
        if (self.pending is None or self.pending[0] is not mf
            or self.pending[1]!=common.bits(mf.mo_coeff)
            or self.pending[2]!=common.bits(mf.mo_occ)):
            raise ArithmeticError("Final native orbital-gradient witness is not the returned displacement state")
        residual=self.pending[3]
        self.pending=None
        cross=gto.intor_cross("int1e_ovlp",self.mol,mol)
        o=float(np.linalg.svd(self.Co.T@cross@Co,compute_uv=False).min())
        if not OVERLAP_MIN<=o<=1+1e-8 or not math.isfinite(float(mf.e_tot)):
            raise ArithmeticError("Shared numeric IR native displacement left the central RKS branch")
        P=common._array(mf.make_rdm1(),(self.n,self.n),"actual RKS displaced density")
        dip=common._array(scf.hf.dip_moment(mol,P,unit="Debye",origin=(0,0,0),verbose=0),
                          (3,),"actual RKS displaced dipole")
        self.rows.append(dict(atom=a,nuclear_axis=k,sign=int(sign),geometry_bohr=Y.tolist(),
            dipole_debye=dip.tolist(),energy_hartree=float(mf.e_tot),minimum_overlap=o,
            min_gap_hartree=gap,scf_cycles=int(mf.cycles),grid=self.grid,converged=True,
            scf_conv_tol_hartree=self.tol,scf_orbital_gradient_l2_hartree=residual))

    def finish(self,hess):
        if len(self.rows)!=6*self.N:
            raise ArithmeticError("Shared numeric IR did not capture all actual displaced Hessian SCFs")
        self.hessian_sha=common.bits(common._array(hess,(self.N,self.N,3,3),"shared native numeric Hessian"))

def _native_tol(mf,tol):
    if (type(mf.conv_tol) not in (float,int) or mf.conv_tol!=tol
        or mf.conv_tol_grad is not None or mf.conv_check is not True
        or mf.check_convergence is not None or mf.callback is not None):
        raise ArithmeticError("Actual RKS convergence settings differ from strict matching native scope")

def _fock_residual(env,n,o):
    import numpy as np
    C=common._array(env.get("mo_coeff"),(n,n),"final SCF orbitals")
    O=common._array(env.get("mo_occ"),(n,),"final SCF occupations")
    F=common._array(env.get("fock"),(n,n),"final non-DIIS Fock")
    if not 0<o<n or not np.array_equal(O,np.r_[np.full(o,2.),np.zeros(n-o)]):
        raise ArithmeticError("Strict RKS final SCF occupations unsupported")
    residual=float(np.linalg.norm(2.0*(C[:,o:].T@(F@C[:,:o]))))
    if not math.isfinite(residual):
        raise ArithmeticError("Nonfinite final native orbital-gradient diagnostic")
    return common.bits(C),common.bits(O),residual

def result(capture,hess,combined,analysis):
    import numpy as np
    from pyscf.data import nist
    if capture.hessian_sha!=common.bits(hess):
        raise ArithmeticError("Shared numeric IR belongs to different Hessian")
    d=_reconstruct(capture.rows,capture.center,capture.grid,nist.BOHR,capture.tol)
    z=analysis.analyze(capture.mol,hess,dipole_derivs=d)
    freqs=np.asarray(z["frequencies"],dtype=float);M=len(freqs)
    m=capture.mol.atom_mass_list(isotope_avg=True)
    m=np.asarray(m,dtype=np.float64)
    U=np.repeat(m**-.5,3)[:,None]*z["modes"][:,:M]
    I=np.asarray(z["ir_intensity"],dtype=float)
    if (M<1 or M!=len(combined["frequencies"]) or not np.isfinite(freqs).all()
          or common._max(freqs-np.asarray(combined["frequencies"]))>FREQ_TOL):
        raise ArithmeticError("Shared numeric IR and published Hessian modes differ")
    return dict(schema=SCHEMA,solver=SOLVER,backend_version=PIN,geometry_sha256=capture.binding,
        hessian_sha256=capture.hessian_sha,hessian_backend="numerical-gradient-central-difference",
        dipole_backend="same-relaxed-B3LYP-displaced-SCFs",grid=capture.grid,
        scf_conv_tol_hartree=capture.tol,scf_conv_tol_provenance=TOL_PROVENANCE,
        orbital_gradient_diagnostic=RESIDUAL_KIND,
        max_scf_orbital_gradient_l2_hartree=max(row["scf_orbital_gradient_l2_hartree"] for row in capture.rows),
        shared_displaced_scf_count=len(capture.rows),additional_ir_scf_count=0,step_bohr=STEP_BOHR,
        step_angstrom=STEP_BOHR*nist.BOHR,derivative_units="Debye/Angstrom",intensity_units="km/mol",
        center_bohr=capture.center.tolist(),samples=capture.rows,derivative=d.tolist(),mass_amu=m.tolist(),
        cartesian_modes=U.tolist(),frequencies=freqs.tolist(),intensities=I.tolist())

def _reconstruct(a,center,grid,bohr,tol):
    import numpy as np
    N=len(center)
    if type(a) is not list or len(a)!=6*N:
        raise ValueError("Shared numeric IR misses an actual Hessian displacement")
    keys={"atom","nuclear_axis","sign","geometry_bohr","dipole_debye","energy_hartree","minimum_overlap",
          "min_gap_hartree","scf_cycles","grid","converged","scf_conv_tol_hartree",
          "scf_orbital_gradient_l2_hartree"}
    dipoles=[]
    for j,row in enumerate(a):
        atom,axis,sign=j//6,(j//2)%3,1 if j%2==0 else -1
        if (type(row) is not dict or set(row)!=keys
            or any(type(row[k]) is not int for k in ("atom","nuclear_axis","sign","grid","scf_cycles"))
            or (row["atom"],row["nuclear_axis"],row["sign"],row["grid"])!=(atom,axis,sign,grid)
            or row["converged"] is not True or not 1<=row["scf_cycles"]<=1000
            or strict_tol({"conv_tol":row["scf_conv_tol_hartree"]})!=tol
            or type(row["scf_orbital_gradient_l2_hartree"]) not in (float,int)
            or not math.isfinite(row["scf_orbital_gradient_l2_hartree"])
            or row["scf_orbital_gradient_l2_hartree"]<0
            or type(row["energy_hartree"]) not in (float,int) or not math.isfinite(row["energy_hartree"])
            or not common._small(row["minimum_overlap"],1+1e-8) or row["minimum_overlap"]<OVERLAP_MIN
            or not common._small(row["min_gap_hartree"],1e4) or row["min_gap_hartree"]<GAP_MIN):
            raise ValueError("Invalid shared numeric IR field receipt")
        z=center.copy();z[atom,axis]+=sign*STEP_BOHR
        Y=common._array(row["geometry_bohr"],(N,3),"actual displaced geometry receipt")
        if common._max(Y-z)>2e-13:
            raise ValueError("Shared numeric IR actual displaced geometry does not match Hessian stencil")
        dipoles.append(common._array(row["dipole_debye"],(3,),"dipole receipt"))
    arr=np.asarray(dipoles)
    return ((arr[0::2]-arr[1::2])/(2*STEP_BOHR*bohr)).T

def verify(receipt,N,binding,expected_xyz_angstrom,grid,native_f,ir_f,ir_I,*,expected_tol):
    import numpy as np
    # Fixed current physics package's coordinate convention; verified in installed backend.
    bohr=.52917721092
    keys={"schema","solver","backend_version","geometry_sha256","hessian_sha256","hessian_backend","dipole_backend",
          "grid","shared_displaced_scf_count","additional_ir_scf_count","step_bohr","step_angstrom",
          "derivative_units","intensity_units","center_bohr","samples","derivative","mass_amu",
          "cartesian_modes","frequencies","intensities","scf_conv_tol_hartree","scf_conv_tol_provenance",
          "orbital_gradient_diagnostic","max_scf_orbital_gradient_l2_hartree"}
    if (type(receipt) is not dict or set(receipt)!=keys or receipt["schema"]!=SCHEMA or receipt["solver"]!=SOLVER
        or receipt["backend_version"]!=PIN or receipt["hessian_backend"]!="numerical-gradient-central-difference"
        or receipt["dipole_backend"]!="same-relaxed-B3LYP-displaced-SCFs" or receipt["geometry_sha256"]!=binding
        or not common._hash(binding) or not common._hash(receipt["hessian_sha256"])
        or type(N) is not int or not 2<=N<=common.ATOM_MAX or type(grid) is not int or grid not in (3,4,5)
        or type(receipt["grid"]) is not int or receipt["grid"]!=grid
        or type(receipt["shared_displaced_scf_count"]) is not int or receipt["shared_displaced_scf_count"]!=6*N
        or type(receipt["additional_ir_scf_count"]) is not int or receipt["additional_ir_scf_count"]!=0
        or receipt["derivative_units"]!="Debye/Angstrom" or receipt["intensity_units"]!="km/mol"
        or strict_tol({"conv_tol":expected_tol})!=strict_tol({"conv_tol":receipt["scf_conv_tol_hartree"]})
        or receipt["scf_conv_tol_provenance"]!=TOL_PROVENANCE
        or receipt["orbital_gradient_diagnostic"]!=RESIDUAL_KIND
        or receipt["step_bohr"]!=STEP_BOHR or abs(receipt["step_angstrom"]-STEP_BOHR*bohr)>1e-15):
        raise ValueError("Missing exact native shared numeric IR receipt")
    C=common._array(receipt["center_bohr"],(N,3),"center receipt")
    if common._max(C*bohr-common._array(expected_xyz_angstrom,(N,3),"expected input"))>1e-12:
        raise ValueError("Shared numeric IR native center is not the prepared geometry")
    D=_reconstruct(receipt["samples"],C,grid,bohr,expected_tol)
    worst=receipt["max_scf_orbital_gradient_l2_hartree"]
    if (type(worst) not in (float,int)
        or worst!=max(row["scf_orbital_gradient_l2_hartree"] for row in receipt["samples"])):
        raise ValueError("Missing consistent final native orbital-gradient diagnostic")
    if common._max(D-common._array(receipt["derivative"],(3,3*N),"native derivative"))>2e-11:
        raise ValueError("Shared numeric IR signed dipole derivatives do not reproduce")
    M=len(native_f)
    if not 1<=M<=3*N:raise ValueError("Shared numeric IR expected modes missing")
    m=common._array(receipt["mass_amu"],(N,),"masses")
    U=common._array(receipt["cartesian_modes"],(3*N,M),"Cartesian mass-scaled modes")
    W=common._array(receipt["frequencies"],(M,),"IR modal frequencies")
    I=common._array(receipt["intensities"],(M,),"IR intensities")
    Q=np.repeat(np.sqrt(m),3)[:,None]*U if np.all(m>0) else np.array([np.nan])
    if (not np.isfinite(Q).all() or common._max(Q.T@Q-np.eye(M))>2e-8
        or common._max(W-common._array(native_f,(M,),"harmonic frequencies"))>FREQ_TOL
        or common._max(FACTOR*np.sum((D@U)**2,axis=0)-I)>1e-8 or np.any(I<0)
        or [round(float(z),4) for z in W]!=ir_f or [round(float(z),4) for z in I]!=ir_I):
        raise ValueError("Shared numeric IR projection or frequency evidence does not reproduce")
    return receipt

