"""Opt-in fixed-geometry CPU RHF-referenced singlet CASSCF."""
import math
import sys

if __package__:
    from . import casscf_nevpt2 as nevpt
else:
    import casscf_nevpt2 as nevpt

KEYS = ("casscf_active_electrons", "casscf_active_orbitals")
MAX_AO = 64
VERSION = "2.15.1"
SCHEMA = "molviz.casscf-sp/1"
SCF_TOL = 1e-11
MC_TOL = 1e-10
MC_GRAD = 2e-6
CI_RES = 1e-8
CI_GAP = 1e-7

def requested(method):
    return str(method or "").strip().upper() == "CASSCF"

def settings(options, nelec=None):
    if type(options) is not dict:
        raise ValueError("CASSCF options must be an object")
    want=nevpt.requested(options,"CASSCF","sp","pyscf")
    if set(options) - set((*KEYS, "df", "device", "allow_cpu_fallback",nevpt.OPTION)):
        raise ValueError("Unsupported CASSCF option; only explicit active orbitals and electrons are supported")
    if (options.get("df", False) is not False or options.get("allow_cpu_fallback", False) is not False
            or str(options.get("device", "cpu")).strip().lower() != "cpu"):
        raise ValueError("CASSCF requires conventional CPU integrals and no fallback")
    n, ids = (options.get(k) for k in KEYS)
    if (type(n) is not int or n < 2 or n % 2 or type(ids) is not list
            or not 2 <= len(ids) <= 6 or n >= 2*len(ids)
            or any(type(i) is not int or not 1 <= i <= MAX_AO for i in ids)
            or ids != sorted(set(ids))):
        raise ValueError("Supply even active electrons and 2–6 sorted distinct 1-based RHF MO indices with both occupied and virtual orbitals")
    if nelec is not None and (type(nelec) is not int or nelec % 2 or n > nelec
                             or sum(i <= nelec//2 for i in ids) != n//2):
        raise ValueError("Selected RHF orbital indices do not contain the requested active electrons")
    raw={KEYS[0]: n, KEYS[1]: ids.copy(), "df": False}
    if want:
        raw[nevpt.OPTION]=True
    return raw

def scope(job_type, charge, mult, device, solvent, ecp, basis, natoms):
    if not (sys.platform.startswith(("linux", "win")) and job_type == "sp" and
            type(charge) is int and charge == 0 and type(mult) is int and mult == 1 and
            device == "cpu" and not solvent and not ecp and
            str(basis).strip().lower() not in {"gen", "genecp"} and 2 <= natoms <= 12):
        raise ValueError("CASSCF requires CPU neutral gas-phase all-electron singlet SP with 2–12 atoms and a built-in basis")

def label(raw_options, basis):
    return "CASSCF(%d,%d)/%s" % (raw_options[KEYS[0]], len(raw_options[KEYS[1]]), basis)

def verify(record, opts, result):
    if type(record) is not dict:
        raise ValueError("Missing CASSCF receipt")
    if (result.get("job_type") != "sp" or result.get("device") != "cpu"
            or result.get("method") != "CASSCF" or result.get("scf_method") != "RHF"
            or result.get("scf_converged") is not True or result.get("ecp_core") != {}
            or result.get("ecp") != {} or result.get("charge") != 0 or result.get("mult") != 1
            or result.get("scf_integral_model") != {"kind": "conventional"}):
        raise ValueError("CASSCF receipt lacks the requested conventional RHF reference")
    n, ids = opts[KEYS[0]], opts[KEYS[1]]
    nelec, nao = record.get("total_electrons"), result.get("nao")
    settings(opts, nelec)
    if (record.get("schema") != SCHEMA or record.get("backend_version") != VERSION
            or record.get("converged") is not True or record.get("root") != 0
            or type(record.get("root")) is not int or type(nelec) is not int
            or type(nao) is not int or not len(ids) <= nao <= MAX_AO or ids[-1] > nao
            or record.get("active_electrons") != n or type(record.get("active_electrons")) is not int
            or record.get("initial_rhf_orbitals") != ids
            or any(type(i) is not int for i in record["initial_rhf_orbitals"])
            or record.get("inactive_doubly_occupied") != (nelec-n)//2
            or type(record.get("inactive_doubly_occupied")) is not int):
        raise ValueError("CASSCF active-space or convergence evidence does not match")
    limits = {"ci_residual_hartree": CI_RES, "orbital_gradient_norm": MC_GRAD,
              "ci_norm_error": 1e-9, "active_density_trace_error": 1e-8,
              "abs_spin_squared": 1e-7, "lowest_ms0_energy_error_hartree": CI_RES,
              "rhf_gradient_norm": 1e-7}
    for key, high in limits.items():
        x = record.get(key)
        if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= high:
            raise ValueError("Failed CASSCF numerical gate: " + key)
    es = [record.get(k) for k in ("energy_hartree", "rhf_energy_hartree", "first_ms0_gap_hartree")]
    if (not all(type(x) in (int,float) and math.isfinite(x) for x in es)
            or type(result.get("energy")) not in (int,float) or es[0] != result["energy"]
            or es[0] > es[1]+CI_RES or es[2] < CI_GAP):
        raise ValueError("CASSCF energy mismatch, nonvariational result or ambiguous lowest M_s=0 root")
    nevpt.verify(record,opts.get(nevpt.OPTION,False),result["energy"],result.get("basis_name"),nao)
    return record

def solve(mol, opts, *, gradient_state=False):
    """Pinned PySCF path. Import backend only when asked to run the method."""
    import numpy as np
    import pyscf
    from pyscf import scf, mcscf
    from pyscf.fci import direct_spin0, direct_spin1, spin_op
    if pyscf.__version__ != VERSION:
        raise ValueError("CASSCF initial implementation requires PySCF " + VERSION)
    n, ids = opts[KEYS[0]], opts[KEYS[1]]
    nelec, nao = int(mol.nelectron), int(mol.nao_nr())
    settings(opts, nelec)
    if ids[-1] > nao or nao > MAX_AO:
        raise ValueError("Requested active RHF orbitals exceed the actual (at most 64) AO count")
    mf = scf.RHF(mol)
    if type(mf) is not scf.hf.RHF or getattr(mf, "with_df", None) is not None or mol.symmetry:
        raise ValueError("Expected symmetry-off conventional RHF")
    mf.chkfile = None
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = SCF_TOL, 1e-8, 100
    ehf = float(mf.kernel())
    if not mf.converged:
        raise ArithmeticError("CASSCF RHF reference did not converge")
    C, eps, occ = map(np.asarray, (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    if (C.shape != (nao,nao) or not np.isrealobj(C) or not np.isfinite(C).all()
            or not np.isfinite(eps).all() or not math.isfinite(ehf)
            or not np.array_equal(occ, np.r_[np.full(nelec//2,2), np.zeros(nao-nelec//2)])):
        raise ArithmeticError("CASSCF reference has an unsupported occupation or AO rank")
    rhf_grad = float(np.linalg.norm(mf.get_grad(C, occ)))
    selected = np.array([i in ids for i in range(1,nao+1)])
    masks = (selected[:nelec//2], selected[nelec//2:])
    slices = (eps[:nelec//2], eps[nelec//2:])
    for m, v in zip(masks, slices):
        if m.any() and (~m).any() and np.min(np.abs(v[m,None]-v[~m])) < 1e-7:
            raise ArithmeticError("Degenerate RHF orbital group straddles the active-space selection")
    if nelec//2 and nelec//2 < nao and eps[nelec//2] - eps[nelec//2-1] < 1e-7:
        raise ArithmeticError("Ambiguous RHF occupied-virtual boundary")
    mc = mcscf.CASSCF(mf, len(ids), (n//2,n//2), ncore=(nelec-n)//2)
    mc.chkfile = None
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = MC_TOL, MC_GRAD, 50
    if gradient_state:
        mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-12, 3e-8, 120
    mc.fcisolver = direct_spin0.FCI(mol)
    mc.fcisolver.spin, mc.fcisolver.nroots, mc.fcisolver.conv_tol = 0, 1, 1e-11
    mo0 = mc.sort_mo(ids, mo_coeff=C, base=1)
    energy, _, ci, mo, _ = mc.kernel(mo_coeff=mo0)
    if not mc.converged:
        raise ArithmeticError("CASSCF orbital optimization did not converge")
    energy = float(energy)
    ncomb = math.comb(len(ids), n//2)
    ci = np.asarray(ci)
    if ci.shape != (ncomb,ncomb) or not np.isrealobj(ci) or not np.isfinite(ci).all():
        raise ArithmeticError("CASSCF CI vector is invalid")
    mo = np.asarray(mo)
    if (mo.shape != (nao,nao) or not np.isrealobj(mo) or not np.isfinite(mo).all()
            or np.max(np.abs(mo.T@mf.get_ovlp()@mo-np.eye(nao))) > 1e-8):
        raise ArithmeticError("CASSCF orbitals are invalid or nonorthogonal")
    h1, ecore = mc.get_h1eff(mo)
    h2 = mc.get_h2eff(mo)
    ne = (n//2,n//2)
    if gradient_state:
        # The final orbital canonicalization can leave a CI residual above
        # the analytic derivative gate despite a converged scalar energy.
        # Re-diagonalize the same active Hamiltonian at the final orbitals.
        ec, cc = mc.fcisolver.kernel(h1,h2,len(ids),ne,ecore=ecore)
        cc=np.asarray(cc)
        if (cc.shape!=ci.shape or not np.isrealobj(cc) or not np.isfinite(cc).all() or
                not math.isfinite(ec)):
            raise ArithmeticError("fresh CASSCF CI state is nonfinite or malformed")
        polish_delta=abs(float(ec)-energy)
        polish_overlap=abs(float(np.vdot(cc,ci)))
        if polish_delta>1e-9 or polish_overlap<.9999:
            raise ArithmeticError("CASSCF CI re-diagonalization changed the optimized state")
        ci=cc
        energy=float(ec)
    # Recompute the eigenpair and root check from the unpenalized M_s=0 Hamiltonian.
    addr, H = direct_spin1.pspace(h1,h2,len(ids),ne,np=ncomb**2)
    vec = ci.ravel()
    if (not np.array_equal(addr, np.arange(len(vec))) or not np.isfinite(H).all()
            or np.max(np.abs(H-H.T)) > 1e-10):
        raise ArithmeticError("Invalid recomputed active-space Hamiltonian")
    eig = np.linalg.eigvalsh(H)
    rdm = mc.fcisolver.make_rdm12(ci, len(ids), ne)
    evidence = dict(schema=SCHEMA, backend_version=VERSION, converged=True, root=0,
        energy_hartree=energy, rhf_energy_hartree=ehf, total_electrons=nelec,
        active_electrons=n, initial_rhf_orbitals=ids, inactive_doubly_occupied=int(mc.ncore),
        ci_residual_hartree=float(np.linalg.norm(H@vec-(energy-ecore)*vec)),
        ci_norm_error=abs(float(np.linalg.norm(ci))-1.0),
        abs_spin_squared=abs(float(spin_op.spin_square0(ci,len(ids),ne)[0])),
        first_ms0_gap_hartree=float(eig[1]-eig[0]),
        lowest_ms0_energy_error_hartree=abs(float(energy-ecore-eig[0])),
        active_density_trace_error=abs(float(np.trace(rdm[0]))-n),
        orbital_gradient_norm=float(np.linalg.norm(mc.get_grad(mo, rdm))),
        rhf_gradient_norm=rhf_grad)
    if gradient_state:
        evidence.update(ci_rediagonalized_at_final_orbitals=True,
                        ci_rediagonalization_energy_shift_hartree=polish_delta,
                        ci_rediagonalization_overlap=polish_overlap)
    if opts.get(nevpt.OPTION):
        nevpt.check_scope([[mol.atom_symbol(i),*v] for i,v in enumerate(mol.atom_coords(unit="angstrom"))],
                          mol.basis,n,ids)
        # Verify the same unperturbed state before requesting the native correction.
        verify(evidence,{k:v for k,v in opts.items() if k!=nevpt.OPTION},
               dict(energy=energy,nao=nao,job_type="sp",device="cpu",method="CASSCF",
                    scf_method="RHF",scf_converged=True,ecp={},ecp_core={},charge=0,mult=1,
                    scf_integral_model={"kind":"conventional"}))
        evidence[nevpt.FIELD]=nevpt.solve(mc,mol,mo,ci,energy,mol.basis)
    result = evidence, int(mf.cycles)
    return (*result, mf, mc, mo0, mo, ci) if gradient_state else result
