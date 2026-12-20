"""Audited spin-summed active natural occupations for tiny SA-CASSCF.

The worker already has all native 1-RDMs in *one* optimized active basis.
Do not rotate its MOs or average eigenvalues.  CI and the small, unshifted
determinant Hamiltonian are retained for a no-PySCF receipt replay.
"""
from __future__ import annotations
import math

OPTION = "casscf_natural_occupations"
FIELD = "active_natural_occupations"
SCHEMA = "molviz.sa-casscf-active-natural-occupations/1"
ORDER = "alpha-major,beta-minor;ascending fixed-population bit strings;orbital 0 is LSB"
MODEL = "spin-summed 1-RDM;shared optimized active spatial orbitals;descending eigenvalues"
RULE = "diagonalize weighted active 1-RDM in shared basis"
TOL = 1e-9


def _need(ok, message):
    if not ok:
        raise ValueError("SA-CASSCF occupations: " + message)


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _array(row, m, k=None):
    import numpy as np
    _need(type(row) is list and len(row) == m, "invalid row count")
    if k is None:
        _need(all(_number(x) for x in row), "invalid real entries")
    else:
        _need(all(type(v) is list and len(v) == k and all(_number(x) for x in v)
                  for v in row), "invalid matrix entries")
    return np.asarray(row, dtype=float)


def _space(m, n):
    """Per-spin determinant strings in the direct_spin1 full pspace order."""
    bits = [z for z in range(1 << m) if z.bit_count() == n // 2]
    return [a | (b << m) for a in bits for b in bits]


def _remove(d, i):
    bit = 1 << i
    return d ^ bit, (-1 if (d & (bit - 1)).bit_count() % 2 else 1)


def _singlets(space, m, n):
    # In M_S=0, null(S+) is the spin-zero subspace. This is independent
    # of the backend's spin-square action and its choice of eigenbasis.
    import numpy as np
    high = {a | (b << m) for a in range(1 << m) if a.bit_count() == n//2+1
            for b in range(1 << m) if b.bit_count() == n//2-1}
    row = {d:i for i,d in enumerate(sorted(high))}
    R = np.zeros((len(row), len(space)))
    for j,d in enumerate(space):
        for i in range(m):
            if d & (1 << (i+m)) and not d & (1 << i):
                r, s = _remove(d, i+m)
                f, t = _remove(r, i)  # insertion: same parity, vacant bit
                R[row[f],j] += s*t
    _,sing,vh = np.linalg.svd(R, full_matrices=True)
    _need(len(sing) == len(row) and min(sing) > 1e-8, "spin raising rank")
    return R, vh[len(row):].T


def _contract(v, space, m):
    """D[i,j] = sum_s <a_is psi | a_js psi> in a common N-1 space."""
    import numpy as np
    out = np.zeros((m, m))
    for off in (0, m):
        discarded = {}
        for d, c in zip(space, v):
            for i in range(m):
                if d & (1 << (off+i)):
                    r, sign = _remove(d, off+i)
                    discarded.setdefault(r, np.zeros(m))[i] += sign*c
        a = np.asarray(list(discarded.values()))
        out += a.T @ a
    return out


def _spectrum(d, m, n):
    import numpy as np
    _need(d.shape == (m,m) and np.isrealobj(d) and np.isfinite(d).all()
          and np.max(abs(d-d.T)) <= 1e-10 and abs(float(np.trace(d))-n) <= 1e-8,
          "active density is not real symmetric with required trace")
    vals = np.linalg.eigvalsh((d+d.T)/2)[::-1]
    _need(np.isfinite(vals).all() and vals[0] <= 2+TOL and vals[-1] >= -TOL
          and abs(float(np.sum(vals))-n) <= 1e-8, "occupations outside spin-summed bounds")
    return vals  # no clipping, rounding, or trace renormalization


def build(record, h, ecore, flat, dm1, weighted):
    import numpy as np
    m = len(record["initial_rhf_orbitals"])
    n = record["active_electrons"]
    def entry(D):
        d = np.asarray(D)
        return dict(occupations=_spectrum(d,m,n).tolist(), active_1rdm=d.tolist())
    states = [dict(root=r["root"], weight=r["weight"], energy_hartree=r["energy_hartree"],
                   ci_coefficients=v.tolist(), **entry(d))
              for r, v, d in zip(record["roots"], flat, dm1)]
    return dict(schema=SCHEMA, model=MODEL, ensemble_rule=RULE, determinant_order=ORDER,
                active_electrons=n, active_orbitals=m, roots=states, ensemble=entry(weighted),
                active_hamiltonian_hartree=np.asarray(h).tolist(),
                common_energy_offset_hartree=float(ecore))


def verify(record, enabled, tol_ci, tol_spin, gap):
    """Replay the exact tiny active-space witnesses; no SCF/CI optimizer invoked."""
    if not enabled:
        _need(FIELD not in record, "unrequested result")
        return
    import numpy as np
    try:
        _verify(record, tol_ci, tol_spin, gap)
    except (TypeError, KeyError, IndexError, OverflowError, np.linalg.LinAlgError) as exc:
        raise ValueError("Invalid SA-CASSCF occupation witness") from exc


def _verify(record, tol_ci, tol_spin, gap):
    import numpy as np
    m, n = len(record["initial_rhf_orbitals"]), record["active_electrons"]
    rows = record["roots"]
    p = record[FIELD]
    fields = {"schema", "model", "ensemble_rule", "determinant_order", "active_electrons",
              "active_orbitals", "roots", "ensemble", "active_hamiltonian_hartree",
              "common_energy_offset_hartree"}
    _need(type(p) is dict and set(p) == fields and p["schema"] == SCHEMA and
          p["model"] == MODEL and p["ensemble_rule"] == RULE and p["determinant_order"] == ORDER
          and type(p["active_electrons"]) is type(p["active_orbitals"]) is int
          and (p["active_electrons"],p["active_orbitals"]) == (n,m)
          and type(p["roots"]) is list and len(p["roots"]) == len(rows), "wrong model or roots")
    space = _space(m, n)
    z = len(space)
    H = _array(p["active_hamiltonian_hartree"],z,z)
    e0 = p["common_energy_offset_hartree"]
    _need(_number(e0) and np.max(abs(H-H.T)) <= 1e-10, "invalid CAS operator")
    R, Q = _singlets(space,m,n)
    Hs = Q.T @ H @ Q
    _need(Q.shape[1] == record["singlet_dimension"] and
          np.linalg.norm(H@Q-Q@Hs,ord=np.inf) <= 1e-9, "singlet subspace mismatch")
    values = np.linalg.eigvalsh(Hs)
    _need(np.isfinite(values).all(), "unusable singlet spectrum")

    def check_density(state, expected):
        d = _array(state["active_1rdm"],m,m)
        occ = _array(state["occupations"],m)
        _need(np.max(abs(d-expected)) <= TOL and
              np.max(abs(occ-_spectrum(d,m,n))) <= 1e-10 and
              np.all(occ[:-1] >= occ[1:]) and min(occ)>=-TOL and max(occ)<=2+TOL
              and abs(float(np.sum(occ))-n) <= 1e-8, "density or occupation mismatch")
        return d, occ

    dens_keys = {"active_1rdm", "occupations"}
    root_keys = dens_keys | {"root","weight","energy_hartree","ci_coefficients"}
    vectors = []
    weighted = np.zeros((m,m))
    mixed_eigs = np.zeros(m)
    for i,(row, state) in enumerate(zip(rows,p["roots"])):
        _need(type(state) is dict and set(state)==root_keys and type(state["root"]) is int
              and state["root"] == i+1 and _number(state["weight"]) and state["weight"] == row["weight"]
              and _number(state["energy_hartree"]) and state["energy_hartree"] == row["energy_hartree"],
              "root, weight or total energy mismatch")
        ci = _array(state["ci_coefficients"],z)
        energy = row["energy_hartree"]-e0
        nearest = float(np.min(abs(np.delete(values,i)-values[i])))
        _need(abs(energy-values[i]) <= TOL and nearest >= gap
              and abs(nearest-row["nearest_singlet_separation_hartree"]) <= TOL
              and np.linalg.norm(R@ci) <= tol_spin
              and np.linalg.norm(H@ci-energy*ci) <= tol_ci, "wrong singlet eigenpair or order")
        vectors.append(ci)
        D, occ = check_density(state, _contract(ci,space,m))
        weighted += row["weight"]*D
        mixed_eigs += row["weight"]*occ
    V = np.asarray(vectors)
    _need(np.max(abs(V@V.T-np.eye(len(rows)))) <= TOL, "nonorthogonal CI roots")
    _need(type(p["ensemble"]) is dict and set(p["ensemble"])==dens_keys, "invalid ensemble")
    _, occ = check_density(p["ensemble"], weighted)
    # Ky Fan: leading ensemble sums cannot exceed the weighted leading sums.
    _need(np.all(np.cumsum(occ-mixed_eigs) <= 1e-8), "ensemble spectral bound")
    _need(abs(math.fsum(r["weight"]*float(values[i]+e0) for i,r in enumerate(rows))
              - record["weighted_objective_hartree"]) <= TOL, "variational objective mismatch")
