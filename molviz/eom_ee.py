"""Bounded fixed-geometry CPU singlet EOM-EE-CCSD energy gaps."""
import math
import sys
if __package__:
    from . import eom_ee_strength as strength
else:
    import eom_ee_strength as strength

METHOD = "EOM-EE-CCSD"
SCHEMA = "molviz.eom-ee-ccsd-singlet/1"
ALGORITHM = "pyscf-restricted-singlet-matvec-dense"
VERSION = "2.15.1"
KEY = "eom_nroots"
HA_TO_EV = 27.21138602
MAX_PAIR = 16
MAX_AO = MAX_PAIR + 1
MIN_GAP = 1e-6
SEP = 1e-6
ROOT_RESIDUAL = 1e-8
MAX_COND = 1e4
SIMILARITY_DEFECT = 1e-8

def requested(method):
    return str(method or "").strip().upper() == METHOD

def settings(raw):
    if type(raw) is not dict or set(raw) - {KEY, strength.OPTION, "device", "df", "allow_cpu_fallback"}:
        raise ValueError("Unsupported EOM-EE-CCSD options")
    n = raw.get(KEY)
    if type(n) is not int or not 1 <= n <= 5:
        raise ValueError("EOM-EE-CCSD requires an explicit integer eom_nroots from 1 through 5")
    if (raw.get("df", False) is not False or raw.get("allow_cpu_fallback", False) is not False
            or str(raw.get("device", "cpu")).strip().lower() != "cpu"):
        raise ValueError("EOM-EE-CCSD requires conventional CPU integrals and no fallback")
    result = {KEY: n, "df": False}
    if strength.OPTION in raw:
        if type(raw[strength.OPTION]) is not bool:
            raise ValueError("eom_oscillator_strengths must be a boolean")
        result[strength.OPTION]=raw[strength.OPTION]
    return result

def scope(job_type, charge, mult, device, solvent, ecp, basis, natoms):
    if not (sys.platform.startswith(("linux", "win")) and job_type == "sp" and
            type(charge) is int and charge == 0 and type(mult) is int and mult == 1 and
            device == "cpu" and not solvent and not ecp and
            str(basis).strip().lower() not in {"gen", "genecp"} and 2 <= natoms <= 12):
        raise ValueError("EOM-EE-CCSD requires CPU neutral gas-phase all-electron singlet SP with 2–12 atoms and a built-in basis")

def label(basis):
    return "CCSD ground state/%s" % basis

def basis_dimensions(total_electrons, nao, nroots):
    if (type(total_electrons) is not int or total_electrons < 2 or total_electrons % 2
            or type(nao) is not int or nao > MAX_AO):
        raise ValueError("Expected a small conventional closed-shell MO space")
    nocc = total_electrons//2
    nvir = nao-nocc
    npair = nocc*nvir
    if not 1 <= npair <= MAX_PAIR:
        raise ValueError("EOM-EE-CCSD requires 1–16 occupied-virtual MO pairs")
    dim = npair + npair*(npair+1)//2
    if nroots > dim:
        raise ValueError("Requested more EOM roots than the singlet singles+doubles space contains")
    return nocc, nvir, dim

def _number(value):
    return type(value) in (float,int) and math.isfinite(value)

def verify(record, options, result):
    accepted=settings(options)
    nroots=accepted[KEY]
    want_strength=accepted.get(strength.OPTION,False)
    if (type(record) is not dict or record.get("schema") != SCHEMA
            or record.get("backend_version") != VERSION or record.get("algorithm") != ALGORITHM
            or record.get("target") != "vertical-singlet-excitation"
            or record.get("ccsd_converged") is not True or record.get("frozen_orbitals") != 0
            or type(record["frozen_orbitals"]) is not int
            or record.get("oscillator_strengths_computed") is not want_strength
            or (not want_strength and "length_gauge_absorption" in record)):
        raise ValueError("Missing EOM-EE-CCSD method and convergence evidence")
    if (result.get("job_type") != "sp" or result.get("device") != "cpu"
            or result.get("method") != METHOD or result.get("scf_method") != "RHF"
            or result.get("scf_converged") is not True or result.get("ecp_core") != {}
            or result.get("ecp") != {} or result.get("charge") != 0 or result.get("mult") != 1
            or result.get("scf_integral_model") != {"kind": "conventional"}
            or any(key in result for key in ("oscillator_strength", "excitations", "td_all_excitations"))):
        raise ValueError("Unsupported or unverified EOM reference and result model")
    nocc,nvir,dim = basis_dimensions(record.get("total_electrons"), result.get("nao"), nroots)
    for key, val in (("nocc",nocc),("nvir",nvir),("jacobian_dimension",dim),("requested_roots",nroots)):
        if type(record.get(key)) is not int or record[key] != val:
            raise ValueError("EOM root-space mismatch: " + key)
    if type(record.get("ccsd_iterations")) is not int or not 1 <= record["ccsd_iterations"] <= 80:
        raise ValueError("Unverified CCSD iteration count")
    for key, val in (("rhf_gradient_norm",1e-7),("ccsd_fixed_point_norm",1e-8),
                     ("max_spectrum_imag_hartree",1e-10),("similarity_defect_inf_hartree",SIMILARITY_DEFECT)):
        x = record.get(key)
        if not _number(x) or not 0 <= x <= val:
            raise ValueError("Failed EOM numerical gate: " + key)
    cx = record.get("eigenvector_condition_2")
    if not _number(cx) or not 1.0-1e-12 <= cx <= MAX_COND:
        raise ValueError("Ill-conditioned EOM eigendecomposition")
    ee, eh, ec = (record.get(k) for k in ("ccsd_ground_energy_hartree","rhf_energy_hartree",
                                          "ccsd_correlation_energy_hartree"))
    if (not all(_number(v) for v in (ee,eh,ec,result.get("energy"))) or ee != result["energy"]
            or ec > 1e-8 or abs(ee-eh-ec) > 1e-9):
        raise ValueError("EOM ground-state CCSD and RHF energies are inconsistent")
    roots = record.get("roots")
    if type(roots) is not list or len(roots) != nroots:
        raise ValueError("Wrong number of certified EOM roots")
    last = None
    for i, row in enumerate(roots,1):
        keys = {"root","gap_hartree","gap_ev","right_residual_hartree","nearest_root_separation_hartree"}
        if (type(row) is not dict or set(row) != keys or type(row["root"]) is not int or row["root"] != i
                or not all(_number(row[k]) for k in keys-{"root"})):
            raise ValueError("Incomplete energy-only EOM root")
        gap = row["gap_hartree"]
        if (gap < MIN_GAP or (last is not None and gap-last < SEP)
                or abs(row["gap_ev"] - gap*HA_TO_EV) > 1e-9
                or not 0 <= row["right_residual_hartree"] <= ROOT_RESIDUAL
                or row["nearest_root_separation_hartree"] < SEP):
            raise ValueError("EOM gap, unit, root separation or residual failed acceptance")
        last = gap
    # Publish only known energy-model fields; don't pass through response properties.
    keys = ("schema","backend_version","algorithm","target","ccsd_converged","frozen_orbitals",
            "oscillator_strengths_computed","total_electrons","nocc","nvir","jacobian_dimension",
            "requested_roots","ccsd_iterations","rhf_gradient_norm","ccsd_fixed_point_norm",
            "max_spectrum_imag_hartree","similarity_defect_inf_hartree","eigenvector_condition_2",
            "ccsd_ground_energy_hartree","rhf_energy_hartree","ccsd_correlation_energy_hartree","roots")
    result={k:record[k] for k in keys}
    if want_strength:
        result["length_gauge_absorption"]=strength.verify(record.get("length_gauge_absorption"),roots)
    return result

def diagonalize(jac, matvec, nroots, capture=None):
    """Strict finite-dimensional non-Hermitian ground-to-excited gap checks."""
    import numpy as np
    J = np.asarray(jac)
    if (J.ndim != 2 or J.shape[0] != J.shape[1] or J.shape[0] < max(2,nroots)
            or not np.isrealobj(J) or not np.isfinite(J).all()):
        raise ArithmeticError("Invalid real singlet EOM Jacobian")
    eig, V = np.linalg.eig(J)
    idx = np.argsort(eig.real)
    eig, V = eig[idx], V[:,idx]
    imag, cond = float(np.max(np.abs(eig.imag))), float(np.linalg.cond(V))
    if (not np.isfinite(eig).all() or not np.isfinite(V).all() or eig[0].real < MIN_GAP
            or not math.isfinite(imag) or imag > 1e-10 or not math.isfinite(cond) or cond > MAX_COND):
        raise ArithmeticError("Unstable, nonpositive, materially complex or ill-conditioned EOM spectrum")
    defect = float(np.linalg.norm(np.linalg.solve(V,J@V - V*eig),ord=np.inf))
    if not math.isfinite(defect) or defect > SIMILARITY_DEFECT:
        raise ArithmeticError("EOM eigendecomposition failed its similarity-space check")
    rows, right = [], []
    for i in range(nroots):
        gap = float(eig[i].real)
        sep = float(np.min(np.abs(np.delete(eig.real,i)-gap)))
        if not math.isfinite(sep) or sep < SEP:
            raise ArithmeticError("Requested EOM root is not isolated")
        v = V[:,i]
        k = int(np.argmax(np.abs(v)))
        v = v * np.conj(v[k]/abs(v[k]))
        if float(np.linalg.norm(v.imag)) > 1e-8:
            raise ArithmeticError("Requested EOM root has no verified real eigenvector")
        v = np.ascontiguousarray(v.real/np.linalg.norm(v.real))
        out = np.asarray(matvec(v.copy()))
        if out.shape != v.shape or not np.isrealobj(out) or not np.isfinite(out).all():
            raise ArithmeticError("Native EOM matvec failed on selected root")
        res = float(np.linalg.norm(out-gap*v))
        if not math.isfinite(res) or res > ROOT_RESIDUAL:
            raise ArithmeticError("Native EOM right eigenvector residual too large")
        if capture is not None:
            right.append(v.copy())
        rows.append(dict(root=i+1,gap_hartree=gap,gap_ev=gap*HA_TO_EV,
                         right_residual_hartree=res,nearest_root_separation_hartree=sep))
    if capture is not None:
        # Newer NumPy can return complex dtype for exactly real eigenpairs.
        # Remove arbitrary column phases and test numerical imaginary parts.
        js=np.arange(V.shape[1])
        pivot=V[np.argmax(np.abs(V),axis=0),js]
        phase=np.conj(pivot/np.abs(pivot))
        V_realish=V*phase
        Vr=V_realish.real
        if (imag>1e-12 or np.max(np.abs(V_realish.imag))>1e-10
                or float(np.linalg.norm(J@Vr - Vr*eig.real,ord=np.inf))>1e-8):
            raise ArithmeticError("Length-gauge left eigenvectors require a real, nondefective full EOM spectrum")
        capture.update(full_right=Vr.copy(),right=np.asarray(right))
    return rows,dict(max_spectrum_imag_hartree=imag,eigenvector_condition_2=cond,
                     similarity_defect_inf_hartree=defect)

def solve(mol, options):
    import numpy as np
    import pyscf
    from pyscf import scf, cc
    from pyscf.cc import ccsd, eom_rccsd
    if pyscf.__version__ != VERSION:
        raise ValueError("EOM-EE-CCSD initial implementation requires PySCF " + VERSION)
    accepted=settings(options)
    nroots=accepted[KEY]
    want_strength=accepted.get(strength.OPTION,False)
    nelec,nao = int(mol.nelectron),int(mol.nao_nr())
    no,nv,d = basis_dimensions(nelec,nao,nroots)
    mf = scf.RHF(mol)
    if type(mf) is not scf.hf.RHF or getattr(mf,"with_df",None) is not None or mol.symmetry:
        raise ValueError("Expected symmetry-off conventional RHF")
    mf.chkfile = None
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle,mf.level_shift = 1e-12,1e-8,100,0.0
    ehf = float(mf.kernel())
    if not mf.converged:
        raise ArithmeticError("EOM RHF reference did not converge")
    C,eps,occ = map(np.asarray,(mf.mo_coeff,mf.mo_energy,mf.mo_occ))
    if (C.shape != (nao,nao) or eps.shape != (nao,) or not np.isrealobj(C) or not np.isrealobj(eps)
            or not np.isfinite(C).all() or not np.isfinite(eps).all() or not math.isfinite(ehf)
            or not np.array_equal(occ,np.r_[np.full(no,2),np.zeros(nv)])
            or np.min(eps[no:]) - np.max(eps[:no]) < 1e-5
            or np.max(np.abs(C.T@mf.get_ovlp()@C - np.eye(nao))) > 1e-8):
        raise ArithmeticError("Unsupported RHF occupation, rank, orthogonality or orbital gap")
    rhfgrad = float(np.linalg.norm(mf.get_grad(C,occ)))
    if not math.isfinite(rhfgrad) or rhfgrad > 1e-7:
        raise ArithmeticError("Final RHF orbital-gradient check failed")
    c = cc.RCCSD(mf,frozen=0)
    if type(c) is not ccsd.CCSD or c.nocc != no or c.nmo != nao:
        raise ValueError("Expected full-space conventional RCCSD")
    c.chkfile = None
    c.diis_file = None
    c.conv_tol,c.conv_tol_normt,c.max_cycle = 1e-11,1e-9,80
    c.level_shift,c.cc2,c.iterative_damping = 0.0,False,1.0
    eris = c.ao2mo()
    corr,t1,t2 = c.kernel(eris=eris)
    if not c.converged or not all(np.isrealobj(t) and np.isfinite(t).all() for t in (t1,t2)):
        raise ArithmeticError("Ground-state RCCSD did not converge")
    step = c.amplitudes_to_vector(*c.update_amps(t1,t2,eris))-c.amplitudes_to_vector(t1,t2)
    norm = float(np.linalg.norm(step))
    if not math.isfinite(norm) or norm > 1e-8:
        raise ArithmeticError("Final RCCSD amplitude fixed-point check failed")
    ground,corr = float(c.e_tot),float(corr)
    if (not math.isfinite(ground) or not math.isfinite(corr) or corr > 1e-8
            or abs(ground-ehf-corr) > 1e-9 or abs(float(c.energy(t1,t2,eris))-corr) > 1e-9):
        raise ArithmeticError("Final RCCSD energy consistency failed")
    eom = eom_rccsd.EOMEESinglet(c)
    eom.partition = None
    if eom.vector_size() != d:
        raise ArithmeticError("Native singlet EOM packed dimension mismatch")
    imds = eom.make_imds(eris)
    def act(vec):
        return eom.matvec(vec, imds)
    jac = np.column_stack([act(row.copy()) for row in np.eye(d)])
    capture={} if want_strength else None
    rows, check = diagonalize(jac,act,nroots,capture=capture)
    answer = dict(schema=SCHEMA,backend_version=VERSION,algorithm=ALGORITHM,
        target="vertical-singlet-excitation",ccsd_converged=True,frozen_orbitals=0,
        oscillator_strengths_computed=want_strength,total_electrons=nelec,nocc=no,nvir=nv,
        jacobian_dimension=d,requested_roots=nroots,ccsd_iterations=int(c.cycles),
        rhf_gradient_norm=rhfgrad,ccsd_fixed_point_norm=norm,
        ccsd_ground_energy_hartree=ground,rhf_energy_hartree=ehf,ccsd_correlation_energy_hartree=corr,
        roots=rows, **check)
    if want_strength:
        answer["length_gauge_absorption"]=strength.solve(eom,imds,eris,rows,
                                      capture["full_right"],capture["right"])
    return answer,int(mf.cycles)
