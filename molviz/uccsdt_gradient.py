"""Narrow analytic Cartesian gradient for conventional real UHF-CCSD(T).

The PySCF public UCCSD nuc_grad_method returns plain UCCSD. This opt-in
route calls exactly pyscf.grad.uccsd_t.Gradients with explicit verified
triples-Lagrangian multipliers. No finite difference, CCSD-only or ROHF
fallback. Internal source-level response checks are pinned to PySCF.
"""
import math
import threading
import time
from types import SimpleNamespace

METHOD = "UCCSD(T)"
FIELD = "uccsd_t_gradient"
SCHEMA = "molviz.uccsd-t-gradient/2"
VERSION = "2.15.1"
GRAD_METHOD = "analytic_uccsd_t"
MODEL = "canonical-real-conventional-UHF-CCSD(T)"
NATIVE_CLASS = "pyscf.grad.uccsd_t.Gradients"
NATIVE_LAMBDA = "pyscf.cc.uccsd_t_lambda"
SPIN_TOL = .05
ORBITAL_RES_TOL = 5e-8
ORB_GAP_MIN = 1e-3
RIGHT_AMP_TOL = 3e-10
RIGHT_E_TOL = 3e-12
LAMBDA_TOL = 3e-9
RESPONSE_MATRIX_MIN = 1e-5
RESPONSE_KERNEL_TOL = 2e-10
RESPONSE_RES_TOL = 2e-11
RESPONSE_ROOT_TOL = 2e-9
STOCK_RESPONSE_RES_TOL = 1e-5
STOCK_RESPONSE_ROOT_TOL = 1e-4
RESPONSE_PROVIDER = "dense-ao-verified-canonical-ucphf"
NOETHER_TOL = 3e-7
WALL_BUDGET = 70.
MAX_ATOMS, MAX_AO, MAX_ELECTRONS = 3,12,11
_PROBE_LOCK = threading.Lock()

def requested(method):
    return isinstance(method,str) and method.strip().upper()==METHOD

def settings(raw):
    if (not isinstance(raw,dict) or set(raw)-{"gradient","device","df","reference","frozen_core",
                               "allow_cpu_fallback"}
        or raw.get("gradient") is not True or raw.get("device","cpu")!="cpu"
        or raw.get("df",False) is not False or raw.get("reference","UHF")!="UHF"
        or type(raw.get("frozen_core",0)) is not int or raw.get("frozen_core",0)!=0
        or raw.get("allow_cpu_fallback",False) is not False):
        raise ValueError("UCCSD(T) requires explicit SP gradient=true, conventional UHF CPU, all electrons, no fallback or other options")
    return dict(gradient=True,device="cpu",df=False,reference="UHF",frozen_core=0,
                allow_cpu_fallback=False)

def scope(platform,job,charge,mult,device,solvent,ecp,basis,natoms):
    if (not platform.startswith(("linux", "win")) or job!="sp" or type(charge) is not int or charge!=0
        or type(mult) is not int or mult!=2 or device!="cpu" or solvent or ecp
        or not isinstance(basis,str) or basis.strip().lower() not in {"sto-3g","6-31g"}
        or type(natoms) is not int or not 2<=natoms<=MAX_ATOMS):
        raise ValueError("UCCSD(T) analytic gradient is CPU, neutral gas doublet, conventional all-electron STO-3G/6-31G, 2-3 atoms only")

def label(basis):
    return f"UCCSD(T)/{basis}"

def _number(x):
    return type(x) in (int,float) and math.isfinite(x)

def _within(x, upper):
    return _number(x) and 0.<=x<=upper

def dims(nao,na,nb):
    if (type(nao) is not int or type(na) is not int or type(nb) is not int
        or not 1<=nb<na<nao<=MAX_AO or na-nb!=1 or na+nb>MAX_ELECTRONS
        or max(nao-na,nao-nb)<2):
        raise ValueError("UCCSD(T) gradient exceeds small spin-resolved orbital scope")
    return na*(nao-na)+nb*(nao-nb)

def _maxabs(x):
    import numpy as np
    if np.iscomplexobj(x) or not np.all(np.isfinite(x)):
        raise ArithmeticError("nonfinite or complex response data")
    return float(np.max(np.abs(x)))

def _checked_ucphf(native_solve, mf, output):
    """A wrapper bound only to grad.uccsd's names in a dedicated worker."""
    def checked(fvind, mo_energy, mo_occ, h1, s1=None, **kwargs):
        import numpy as np
        if output or s1 is not None or kwargs!={"max_cycle":30}:
            raise ArithmeticError("unexpected PySCF UCCSD(T) orbital-response call")
        occ = np.asarray(mo_occ)
        m = np.asarray(mo_energy)
        C = np.asarray(mf.mo_coeff)
        bits = occ==1
        if (occ.ndim!=2 or occ.shape[0]!=2 or m.shape!=occ.shape
                or not np.array_equal(occ,mf.mo_occ) or _maxabs(m-mf.mo_energy)>5e-8):
            raise ArithmeticError("orbital response changed spin orbitals")
        Co = [C[s][:,bits[s]] for s in range(2)]
        Cv = [C[s][:,~bits[s]] for s in range(2)]
        boxes = [(Cv[s].shape[1],Co[s].shape[1]) for s in range(2)]
        edge = boxes[0][0]*boxes[0][1]
        if any(np.asarray(h1[s]).shape!=boxes[s] for s in range(2)):
            raise ArithmeticError("unexpected spin response packing")
        def flat(xs):
            return np.hstack((xs[0].ravel(),xs[1].ravel()))
        def split(x):
            return [x[:edge].reshape(boxes[0]),x[edge:].reshape(boxes[1])]
        d = flat([m[s][~bits[s],None]-m[s][bits[s]] for s in range(2)])
        rhs = flat(h1)
        def ao_induced(x):
            rotations = split(x)
            Y = [Cv[s]@rotations[s]@Co[s].T for s in range(2)]
            D = np.array([a+a.T for a in Y])
            j,k = mf.get_jk(mf.mol,D,hermi=1)
            J = j[0]+j[1]
            return flat([Cv[s].T@(J-k[s])@Co[s] for s in range(2)])
        eye = np.eye(len(d))
        A = np.diag(d)+np.column_stack([ao_induced(x) for x in eye])
        net_native = np.column_stack([np.asarray(fvind(x[None,:])).reshape(d.shape) for x in eye])
        ae = _maxabs(A-A.T)
        ke = _maxabs(A-np.diag(d)-net_native)
        if max(ae,ke)>RESPONSE_KERNEL_TOL:
            raise ArithmeticError("native UHF response operator disagrees with independent AO J/K map")
        min_eval = float(np.linalg.eigvalsh((A+A.T)*.5)[0])
        if not min_eval>=RESPONSE_MATRIX_MIN:
            raise ArithmeticError("UHF spin-preserving orbital Hessian is unstable or near-singular")
        got = native_solve(fvind,mo_energy,mo_occ,h1,s1=s1,**kwargs)
        if (type(got) is not tuple or len(got)!=2 or got[1] is not None
            or any(np.asarray(got[0][s]).shape!=boxes[s] for s in range(2))):
            raise ArithmeticError("native UHF response packing changed")
        stock = flat(got[0])
        reference_A = np.diag(d)+net_native
        # Solve the exact same canonical orbital-response equation twice:
        # the provided integral contraction and independently rebuilt AO J/K.
        independent = np.linalg.solve(A,-rhs)
        sol = np.linalg.solve(reference_A,-rhs)
        residual = max(_maxabs(A@sol+rhs),_maxabs(reference_A@sol+rhs))
        drift = _maxabs(sol-independent)
        before = max(_maxabs(A@stock+rhs),_maxabs(reference_A@stock+rhs))
        before_drift = _maxabs(stock-sol)
        if residual>RESPONSE_RES_TOL or drift>RESPONSE_ROOT_TOL:
            raise ArithmeticError("dense UHF orbital response disagrees with independent exact-equation solve")
        # Stock Krylov is a continuity diagnostic, not the returned source.
        # Gross mismatch still stops the job; there is no numerical fallback.
        if before>STOCK_RESPONSE_RES_TOL or before_drift>STOCK_RESPONSE_ROOT_TOL:
            raise ArithmeticError("stock UHF orbital response is inconsistent with its analytic equation")
        output.update(response_dimension=len(d),response_asymmetry=ae,
                      response_kernel_error=ke,response_min_eigenvalue=min_eval,
                      response_solver=RESPONSE_PROVIDER,response_residual=residual,
                      response_root_error=drift,stock_response_residual=before,
                      stock_response_root_error=before_drift)
        return (tuple(split(sol)), None)
    return checked

def _gradient(mf,cc,eris,t1,t2,l1,l2):
    from pyscf.grad import uccsd, uccsd_t
    from pyscf.scf import ucphf
    if (uccsd.ucphf is not ucphf or uccsd_t.uccsd_grad is not uccsd
        or uccsd_t.Gradients.__module__!="pyscf.grad.uccsd_t"
        or uccsd_t.Gradients.grad_elec is not uccsd_t.grad_elec
        or threading.current_thread() is not threading.main_thread()
        or not _PROBE_LOCK.acquire(blocking=False)):
        raise ArithmeticError("verified UCCSD(T) analytic gradient requires an isolated pinned native worker")
    output={}
    original = uccsd.ucphf
    try:
        # The shared ucphf.solve function is not changed. Only this module's
        # reference is wrapped, and it is restored even on any exception.
        uccsd.ucphf = SimpleNamespace(solve=_checked_ucphf(original.solve,mf,output))
        g=uccsd_t.Gradients(cc).kernel(t1=t1,t2=t2,l1=l1,l2=l2,eris=eris,
                                      atmlst=list(range(mf.mol.natm)),verbose=0)
    finally:
        uccsd.ucphf = original
        _PROBE_LOCK.release()
    if not output:
        raise ArithmeticError("analytic UCCSD(T) gradient did not verify native orbital response")
    return g,output

def solve(mol, *, return_state=False):
    """Optionally expose state only to the serial internal curvature workflow."""
    import numpy as np
    import pyscf
    from pyscf import scf
    from pyscf.cc import uccsd,uccsd_t_lambda
    if (pyscf.__version__!=VERSION or mol.has_ecp() or mol.symmetry or mol.cart
          or mol.charge!=0 or mol.spin!=1 or not 2<=mol.natm<=MAX_ATOMS):
        raise ValueError("gradient requires vetted pinned spherical all-electron UHF")
    na,nb=(int(n) for n in mol.nelec)
    nao=int(mol.nao_nr())
    dim=dims(nao,na,nb)
    if not 64<=mol.max_memory:
        raise ValueError("UCCSD(T) gradient requires at least 64 MB configured memory")
    mol.max_memory=min(mol.max_memory,256)
    pyscf.lib.num_threads(1)
    deadline=time.monotonic()+WALL_BUDGET
    def tick():
        if time.monotonic()>deadline:
            raise ArithmeticError("bounded UCCSD(T) analytic gradient exhausted its native budget")
    mf = scf.uhf.UHF(mol)
    mf.chkfile=None
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle=1e-13,2e-9,120
    hf=float(mf.kernel())
    tick()
    if type(mf) is not scf.uhf.UHF or not mf.converged or not math.isfinite(hf):
        raise ArithmeticError("canonical UHF reference did not converge")
    S=np.asarray(mf.get_ovlp())
    C=np.asarray(mf.mo_coeff)
    occ=np.asarray(mf.mo_occ)
    energies=np.asarray(mf.mo_energy)
    if (C.shape!=(2,nao,nao) or occ.shape!=(2,nao) or energies.shape!=(2,nao)
        or not np.array_equal(occ, [np.arange(nao)<na,np.arange(nao)<nb])):
        raise ArithmeticError("UHF spin-resolved Aufbau occupation changed")
    F=mf.get_fock(dm=mf.make_rdm1())
    residual=max(_maxabs(C[s].T@F[s]@C[s]-np.diag(energies[s])) for s in range(2))
    ortho=max(_maxabs(C[s].T@S@C[s]-np.eye(nao)) for s in range(2))
    gaps=[float(energies[s][n]-energies[s][n-1]) for s,n in enumerate((na,nb))]
    if residual>ORBITAL_RES_TOL or ortho>1e-8 or not min(gaps)>=ORB_GAP_MIN:
        raise ArithmeticError("UHF reference is not real, canonical or separated by a spin gap")
    ss=float(mf.spin_square()[0])
    crossed=C[0,:,:na].T@S@C[1,:,:nb]
    ss_rebuilt=.75+nb-float(np.sum(crossed**2))
    if not (.75-1e-9<=ss<=.75+SPIN_TOL and abs(ss-ss_rebuilt)<=2e-9):
        raise ArithmeticError("UHF determinant fails the doublet spin diagnostic")
    cc=uccsd.UCCSD(mf,frozen=0)
    if type(cc) is not uccsd.UCCSD or tuple(cc.nocc)!=(na,nb):
        raise ArithmeticError("expected canonical all-electron UCCSD")
    cc.max_memory=mol.max_memory
    cc.conv_tol,cc.conv_tol_normt,cc.max_cycle=5e-15,1e-12,130
    eris=cc.ao2mo()
    ec,t1,t2=cc.kernel(eris=eris)
    cc_total=float(cc.e_tot)
    tick()
    if not cc.converged or not all(map(math.isfinite,(ec,cc_total))) or abs(cc_total-math.fsum((hf,ec)))>3e-11:
        raise ArithmeticError("UCCSD energy did not converge with consistent reference")
    tp=cc.update_amps(t1,t2,eris)
    rv=float(np.linalg.norm(cc.amplitudes_to_vector(*tp)-cc.amplitudes_to_vector(t1,t2)))
    rE=abs(float(cc.energy(*tp,eris))-float(ec))
    corr_again=abs(float(cc.energy(t1,t2,eris))-float(ec))
    if not (rv<=RIGHT_AMP_TOL and rE<=RIGHT_E_TOL and corr_again<=RIGHT_E_TOL):
        raise ArithmeticError("UCCSD right state failed the original fixed-point test")
    T=float(cc.ccsd_t(t1=t1,t2=t2,eris=eris))
    total=math.fsum((hf,ec,T))
    if not (math.isfinite(total) and ec<=1e-8 and abs(T)<=max(1e-9,.5*abs(ec))):
        raise ArithmeticError("unresolved perturbative triples energy")
    conv,l1,l2=uccsd_t_lambda.kernel(cc,eris,t1,t2,max_cycle=120,tol=1e-11,verbose=0)
    tick()
    if not conv:
        raise ArithmeticError("explicit UCCSD(T) Lagrangian multipliers did not converge")
    imds=uccsd_t_lambda.make_intermediates(cc,t1,t2,eris)
    try:
        lnext=uccsd_t_lambda.update_lambda(cc,t1,t2,l1,l2,eris,imds)
        lv=cc.amplitudes_to_vector(l1,l2)
        lr=float(np.linalg.norm(cc.amplitudes_to_vector(*lnext)-lv))
        ln=float(np.linalg.norm(lv))
    finally:
        del imds
    if not (lr<=LAMBDA_TOL and ln<=20.):
        raise ArithmeticError("UCCSD(T) Lagrangian multipliers fail true-update residual")
    tick()
    g,resp=_gradient(mf,cc,eris,t1,t2,l1,l2)
    tick()
    g=np.asarray(g)
    if g.shape!=(mol.natm,3):
        raise ArithmeticError("invalid analytic gradient dimensions")
    _maxabs(g)
    coords=np.asarray(mol.atom_coords())
    trans=_maxabs(g.sum(axis=0))
    torque=_maxabs(np.cross(coords-coords.mean(axis=0),g).sum(axis=0))
    if trans>NOETHER_TOL or torque>NOETHER_TOL:
        raise ArithmeticError("analytic gradient fails translational or rotational invariance")
    assert dim==resp["response_dimension"]
    receipt=dict(schema=SCHEMA,pyscf_version=VERSION,model=MODEL,native_gradient=NATIVE_CLASS,
        lambda_solver=NATIVE_LAMBDA,units="hartree/bohr",charge=0,multiplicity=2,
        population=[na,nb],nao=nao,scf_cycles=int(mf.cycles),ccsd_cycles=int(cc.cycles),
        uhf_spin_square=ss,uhf_spin_rebuild_error=abs(ss-ss_rebuilt),
        reference_orbital_gap=list(gaps),reference_canonical_residual=residual,
        reference_orthogonality_error=ortho,
        uhf_energy_hartree=hf,uccsd_corr_hartree=float(ec),uccsd_energy_hartree=cc_total,
        triples_hartree=T,total_hartree=total,right_residual=rv,right_energy_step_hartree=rE,
        right_energy_recheck_hartree=corr_again,triples_lambda_converged=True,
        triples_lambda_residual=lr,triples_lambda_norm=ln,gradient=g.tolist(),
        translation_residual=trans,rotation_residual=torque,**resp)
    if return_state:
        return receipt,dict(orbital_coefficients=C.copy(),ao_overlap=S.copy(),
            right=(tuple(v.copy() for v in t1),tuple(v.copy() for v in t2)),
            triples_lambda=(tuple(v.copy() for v in l1),tuple(v.copy() for v in l2)))
    return receipt

RECEIPT_KEYS = frozenset("""schema pyscf_version model native_gradient lambda_solver units
charge multiplicity population nao scf_cycles ccsd_cycles uhf_spin_square uhf_spin_rebuild_error
reference_orbital_gap reference_canonical_residual reference_orthogonality_error
uhf_energy_hartree uccsd_corr_hartree uccsd_energy_hartree triples_hartree total_hartree
right_residual right_energy_step_hartree right_energy_recheck_hartree triples_lambda_converged
triples_lambda_residual triples_lambda_norm gradient translation_residual rotation_residual
response_dimension response_asymmetry response_kernel_error response_min_eigenvalue
response_residual response_root_error response_solver stock_response_residual
stock_response_root_error""".split())

def verify(p,geom_bohr,expect_nelec,data):
    """Validate strict numeric receipt against the prepared all-electron task."""
    import numpy as np
    if (type(p) is not dict or set(p)!=RECEIPT_KEYS
        or tuple(p[k] for k in ("schema","pyscf_version","model","native_gradient","lambda_solver","units"))
            !=(SCHEMA,VERSION,MODEL,NATIVE_CLASS,NATIVE_LAMBDA,"hartree/bohr")
        or p["triples_lambda_converged"] is not True
        or p["response_solver"]!=RESPONSE_PROVIDER
        or any(type(p[k]) is not int for k in ("charge","multiplicity","scf_cycles","ccsd_cycles","response_dimension"))
        or p["charge"]!=0 or p["multiplicity"]!=2 or not 1<=p["scf_cycles"]<=120
        or not 1<=p["ccsd_cycles"]<=130):
        raise ValueError("missing analytic canonical UCCSD(T) Lagrangian provenance")
    if (type(p["population"]) is not list or len(p["population"])!=2
        or not all(type(x) is int for x in p["population"])
        or sum(p["population"])!=expect_nelec
        or p["response_dimension"]!=dims(p["nao"],*p["population"])):
        raise ValueError("UCCSD(T) receipt has inconsistent spin population or response dimension")
    limits=dict(uhf_spin_rebuild_error=2e-9,reference_canonical_residual=ORBITAL_RES_TOL,
        reference_orthogonality_error=1e-8,right_residual=RIGHT_AMP_TOL,right_energy_step_hartree=RIGHT_E_TOL,
        right_energy_recheck_hartree=RIGHT_E_TOL,triples_lambda_residual=LAMBDA_TOL,triples_lambda_norm=20.,
        translation_residual=NOETHER_TOL,rotation_residual=NOETHER_TOL,response_asymmetry=RESPONSE_KERNEL_TOL,
        response_kernel_error=RESPONSE_KERNEL_TOL,response_residual=RESPONSE_RES_TOL,
        response_root_error=RESPONSE_ROOT_TOL,stock_response_residual=STOCK_RESPONSE_RES_TOL,
        stock_response_root_error=STOCK_RESPONSE_ROOT_TOL)
    if (any(not _within(p[k],bound) for k,bound in limits.items())
        or not _number(p["uhf_spin_square"]) or not .75-1e-9<=p["uhf_spin_square"]<=.75+SPIN_TOL
        or not _number(p["response_min_eigenvalue"]) or p["response_min_eigenvalue"]<RESPONSE_MATRIX_MIN
        or not isinstance(p["reference_orbital_gap"],list) or len(p["reference_orbital_gap"])!=2
        or any(not _number(gap) or gap<ORB_GAP_MIN for gap in p["reference_orbital_gap"])):
        raise ValueError("UCCSD(T) gradient lost stationary UHF/CC/(T) Lagrangian evidence")
    keys=("uhf_energy_hartree","uccsd_corr_hartree","uccsd_energy_hartree","triples_hartree","total_hartree")
    if not all(_number(p[k]) for k in keys):
        raise ValueError("nonfinite UCCSD(T) energy decomposition")
    hf,corr,Ecc,T,total=(p[k] for k in keys)
    if (abs(math.fsum((hf,corr,-Ecc)))>3e-11 or abs(math.fsum((Ecc,T,-total)))>3e-11
        or corr>1e-8 or abs(T)>max(1e-9,.5*abs(corr))):
        raise ValueError("UCCSD(T) total does not match its UHF, CCSD, and (T) terms")
    g=p["gradient"]
    if (not isinstance(g,list) or len(g)!=len(geom_bohr) or not 2<=len(g)<=MAX_ATOMS
        or any(type(row) is not list or len(row)!=3 or not all(map(_number,row)) for row in g)):
        raise ValueError("missing full Cartesian nuclear gradient")
    geo=np.asarray(geom_bohr,dtype=float)
    if geo.shape!=(len(g),3) or not np.all(np.isfinite(geo)):
        raise ValueError("invalid requested geometry for analytic gradient")
    gt=np.asarray(g)
    if (abs(_maxabs(gt.sum(axis=0))-p["translation_residual"])>1e-10
        or abs(_maxabs(np.cross(geo-geo.mean(axis=0),gt).sum(axis=0))-p["rotation_residual"])>1e-10):
        raise ValueError("analytic gradient does not match retained invariance diagnostics")
    if (data.get("method")!=METHOD or data.get("scf_method")!="UHF"
        or data.get("gradient_method")!=GRAD_METHOD or data.get("gradient_units")!="hartree/bohr"
        or data.get("gradient")!=g or data.get("energy")!=total
        or data.get("scf_converged") is not True or data.get("ccsd_converged") is not True
        or data.get("spin_square")!=p["uhf_spin_square"] or data.get("nao")!=p["nao"]
        or any(data.get(k) is not None for k in ("derivative_delta_bohr","derivative_points","hessian_kind"))):
        raise ValueError("public analytic gradient result does not match the native UCCSD(T) proof")
    return p