# -*- coding: utf-8 -*-
"""按共价半径自动判定化学键。"""

import numpy as np

from . import elements


def infer(mol, tol=0.45, min_dist=0.35):
    """距离 < r_i + r_j + tol（Å）则视为成键，返回键列表。"""
    n = mol.n_atoms()
    if n < 2:
        return []
    c = mol.coords()
    d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1)
    r = np.array([elements.cov(a.sym) for a in mol.atoms])
    cut = r[:, None] + r[None, :] + tol
    mask = (d < cut) & (d > min_dist)
    np.fill_diagonal(mask, False)
    iu = np.triu_indices(n, 1)
    return [(int(i), int(j)) for i, j in zip(*iu) if mask[i, j]]


def apply(mol, tol=0.45):
    mol.bonds = infer(mol, tol=tol)
    mol.bonds_from_file = False
    return mol.bonds
