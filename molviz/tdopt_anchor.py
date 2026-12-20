"""Optional, bounded, full-space spectral audit for RHF singlet TDA optimization.

The molecule is not selected from a fixture list. Dense A provides candidate
vectors; a native matrix-free solve must return the requested positive roots.
The cross-step criterion is the exact many-electron singlet CIS overlap with
the requested state and an upper bound on any other single-excitation overlap.
This cannot certify continuity in between samples or a stationary minimum.
"""
import math
import sys

OPTION = "tdopt_dense_anchor"
KEY = "tdopt_anchor"
CHECK = "tdopt_dense_anchor_verified"
MAX_AO = 24
MAX_OV = 64
GAP = 1.e-4
TOL = 2.e-8


def requested(options, engine, job_type, method):
    choice = options.get(OPTION, False)
    if type(choice) is not bool:
        raise ValueError(OPTION + " must be true or false")
    if choice:
        if not (sys.platform.startswith(("linux", "win")) and engine == "pyscf" and job_type == "tdopt"
                and str(method).strip().upper() in ("HF", "RHF") and options.get("td_solver") == "tda"):
            raise ValueError(OPTION + " requires PySCF RHF/TDA tdopt")
        tol = options.get("conv_tol", 1.e-9)
        if type(tol) not in (int, float) or not 0 < tol <= 1.e-9:
            raise ValueError(OPTION + " requires a positive SCF tolerance <= 1e-9")
    return choice


def dimensions(mol):
    n, no = mol.nao_nr(), mol.nelectron // 2
    ov = no * (n - no)
    if (mol.spin != 0 or mol.has_ecp() or mol.symmetry or not 2 <= n <= MAX_AO
            or not 1 <= ov <= MAX_OV):
        raise ValueError("RHF/TDA dense anchor requires all-electron singlet, 2..24 AOs, 1..64 excitations")
    return no, n - no


def _check(test, why):
    if not test:
        raise ArithmeticError("TDA anchor: " + why)


def _matrix(x, shape):
    import numpy as np
    a = np.asarray(x)
    _check(a.shape == shape and a.dtype.kind == 'f' and np.isfinite(a).all(),
           "unexpected matrix shape, type or non-finite entries")
    return a


def solve(mf, td, mol, root):
    import numpy as np
    from pyscf.scf.hf import RHF
    from pyscf.tdscf.rhf import TDA
    no, nv = dimensions(mol)
    dim, n = no * nv, no + nv
    _check(type(mf) is RHF and type(td) is TDA and td._scf is mf and td.singlet is True
           and getattr(mf, 'with_df', None) is None and getattr(mf, 'with_solvent', None) is None
           and td.frozen is None and mf.converged and td.nstates == min(root + 3, dim),
           "wrong reference or response model")
    _check(np.asarray(mf.mo_occ).tolist() == [2.] * no + [0.] * nv, "wrong occupation")
    c = _matrix(mf.mo_coeff, (n, n))
    en = _matrix(mf.mo_energy, (n,))
    _check(en[no:].min() - en[:no].max() > 1.e-5, "reference orbital gap")
    _check(np.max(abs(c.T @ mf.get_ovlp() @ c - np.eye(n))) <= 1.e-8, "nonorthogonal reference")
    a, b = [_matrix(v, (no, nv, no, nv)).reshape(dim, dim) for v in td.get_ab()]
    _check(max(np.max(abs(x - x.T)) for x in (a, b)) <= 1.e-9, "asymmetric response")
    val, vec = np.linalg.eigh(a)
    stability = float(np.linalg.eigvalsh(a + b)[0])
    _check(np.isfinite(val).all() and val[0] > max(GAP, td.positive_eig_threshold + 1.e-6)
           and stability > 1.e-5, "collapsed TDA or singular singlet response")
    sep = float(min(abs(np.delete(val, root) - val[root]))) if dim > 1 else None
    _check(sep is None or sep > GAP, "selected state is not isolated")
    # Check the *entire* operator, not just a few converged roots.
    action, _ = td.gen_vind(mf)
    op = _matrix(action(np.eye(dim)), (dim, dim)).T
    gap = float(np.max(abs(op - a)))
    _check(gap <= 1.e-9, "dense and matrix-free operators differ")
    td.kernel(x0=vec[:, :td.nstates].T.copy(order="C"))
    return (a, val, vec, stability, sep, gap)


def _track(prev, mol, occupied, virtual, modes, root):
    import numpy as np
    from pyscf import gto
    old_mol, old_occ, old_vir, old_x, _ = prev
    overlap = gto.intor_cross('int1e_ovlp', old_mol, mol)
    mat = np.column_stack((old_occ, old_vir)).T @ overlap @ np.column_stack((occupied, virtual))
    no, nv = old_x.shape
    cols = list(range(no))
    ex = np.array([cols[:i] + [a] + cols[i+1:] for i in cols for a in range(no, no+nv)])
    # Replacement in-place includes the determinant sign; singlet has two
    # same-spin products and two crossed products, each with weight 1/2.
    s00 = np.linalg.det(mat[:no, :no])
    left = np.linalg.det(mat[ex, :no])
    right = np.linalg.det(mat.T[ex, :no])
    weights = np.empty(len(ex))
    u = old_x.ravel()
    for j, q in enumerate(ex):
        column = np.linalg.det(mat[ex[:, :, None], q[None, None, :]])
        weights[j] = u @ (s00 * column + left * right[j])
    overlaps = weights @ modes
    match = float(abs(overlaps[root]))
    competitors = float(np.linalg.norm(np.delete(overlaps, root)))
    _check(math.isfinite(match) and math.isfinite(competitors)
           and match*match + competitors*competitors <= 1 + 2.e-8
           and match >= .65 and match - competitors >= .10, "ambiguous many-electron continuation")
    return match, competitors


def certify(context, td, energies, response, root, prev, mol, occupied, virtual):
    import numpy as np
    a, val, vec, stability, sep, gap = context
    n = td.nstates
    _check(len(energies) == n and len(response) == n and all(np.all(np.asarray(y) == 0) for _, y in td.xy),
           "wrong root count or nonzero Y")
    x = np.stack([v.ravel() for v in response])
    residual = float(np.max(abs(x @ a - energies[:, None] * x)))
    orth = float(np.max(abs(x @ x.T - np.eye(n))))
    error = float(np.max(abs(val[:n] - energies)))
    alignment = float(abs(x[root] @ vec[:, root]))
    _check(max(residual, orth, error) <= TOL and abs(alignment - 1.) <= 1.e-7,
           "native roots differ from full-space audit")
    match, rivals = (None, None) if prev is None else _track(prev, mol, occupied, virtual, vec, root)
    return dict(schema="molviz.tdopt-rhf-tda-anchor/1", nao=mol.nao_nr(), nocc=occupied.shape[1],
                state=root + 1, eigenvalues_hartree=val.tolist(), native_roots=n,
                min_singlet_response_hartree=stability, target_isolation_hartree=sep,
                action_error_hartree=gap, residual_max_hartree=residual, orthogonality_max=orth,
                root_error_max_hartree=error, target_alignment=alignment,
                previous_overlap=match, competing_subspace_norm=rivals)


def verify(frame, state, nao, first):
    """Adapter checks the receipt, target binding and thresholds on every frame."""
    def number(x):
        return type(x) in (int, float) and -1.e12 < x < 1.e12
    p = frame.get(KEY)
    if not isinstance(p, dict) or p.get('schema') != 'molviz.tdopt-rhf-tda-anchor/1':
        raise ValueError("missing or malformed dense anchor receipt")
    no = p.get('nocc')
    if (type(nao) is not int or type(p.get('nao')) is not int or p['nao'] != nao
            or not 2 <= nao <= MAX_AO or type(no) is not int or not 1 <= no < nao
            or type(p.get('state')) is not int or p['state'] != state):
        raise ValueError("invalid dense anchor dimensions or state")
    dim = no * (nao - no)
    val = p.get('eigenvalues_hartree')
    if not (state <= dim <= MAX_OV and isinstance(val, list) and len(val) == dim
            and all(number(v) and v > GAP for v in val) and val == sorted(val)
            and type(p.get("native_roots")) is int and p['native_roots'] == min(state+2,dim)):
        raise ValueError("invalid dense anchor spectrum")
    root = state - 1
    if abs(val[root] - (frame['energy'] - frame['scf_energy'])) > TOL + 1.e-9:
        raise ValueError("dense anchor energy not bound to trajectory")
    gap = p.get("target_isolation_hartree")
    if dim == 1:
        if gap is not None:
            raise ValueError("single-state anchor cannot report competitors")
    elif not number(gap) or gap <= GAP or abs(gap - min(abs(v - val[root]) for i,v in enumerate(val) if i != root)) > 1.e-12:
        raise ValueError("dense anchor is not isolated")
    for k, limit in (("action_error_hartree", 1.e-9), ("residual_max_hartree", TOL),
                     ("orthogonality_max", TOL), ("root_error_max_hartree", TOL)):
        if not number(p.get(k)) or not 0 <= p[k] <= limit:
            raise ValueError("dense anchor failed " + k)
    if (not number(p.get("min_singlet_response_hartree")) or p["min_singlet_response_hartree"] <= 1.e-5
            or not number(p.get("target_alignment")) or abs(p["target_alignment"] - 1.) > 1.e-7):
        raise ValueError("dense anchor response or state projection failed")
    match, rivals = p.get("previous_overlap"), p.get("competing_subspace_norm")
    if first:
        if match is not None or rivals is not None:
            raise ValueError("initial frame has no previous overlap")
    elif not (number(match) and number(rivals) and rivals >= 0 and match >= .65
              and match - rivals >= .10 and match*match + rivals*rivals <= 1 + 2.e-8):
        raise ValueError("dense anchor continuation ambiguous")
