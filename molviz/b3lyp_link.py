"""Pinned RKS model for the opt-in, generation-linked B3LYP harmonic route."""

import hashlib
import struct

CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-8
GRID = 4
LIBXC = "7.1.2"
STEP_BOHR = 0.005
# A failure gates only this opt-in route; ordinary FREQ is unchanged.
MAX_ASYMMETRY = 1e-4
MIN_FREQ_THERMO = 50.0  # cm^-1; below this, report modes without RRHO publication
MIN_GAP = 1e-3  # Ha: refuses unresolved orbital root/occupation crossings
MIN_DISPLACED_OCCUPIED_OVERLAP = 0.9995
GRID_POLICY = "treutler-bragg-becke-nwchem-no-density-pruning-v1"
MODEL = "B3LYP"


def selected(options):
    return ("b3lyp_opt_checkpoint" in options or "b3lyp_opt_source" in options)


def pin_grid(mol):
    from pyscf.dft import gen_grid, radi

    grid = gen_grid.Grids(mol)
    grid.atomic_radii = radi.BRAGG_RADII
    grid.radii_adjust = radi.treutler_atomic_radii_adjust
    grid.radi_method = radi.treutler
    grid.becke_scheme = gen_grid.original_becke
    grid.prune = gen_grid.nwchem_prune
    grid.atom_grid = {}
    grid.alignment = gen_grid.ALIGNMENT_UNIT
    grid.cutoff = gen_grid.CUTOFF
    grid.level = GRID
    return grid


def configure(mf):
    """Explicit settings; do not inherit pruning, XC backend or grids from site config."""
    from pyscf.dft import libxc, numint

    mf.xc = "b3lyp"
    mf.nlc = 0
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.grids = pin_grid(mf.mol)
    mf._numint = numint.NumInt()
    mf._numint.libxc = libxc
    # The SCF/optimizer scanners copy this flag to each displaced geometry.
    mf._molviz_b3lyp_link = True


def gradient(mf):
    """Both endpoint, optimizer and displaced gradients use moving-grid response."""
    from pyscf.grad.rks import Gradients

    grad = mf.nuc_grad_method()
    if type(grad) is not Gradients:
        raise ValueError("B3LYP split needs an ordinary RKS gradient")
    grad.grid_response = True
    return grad


def _fingerprint(grid):
    import numpy as np

    xyz, w = np.asarray(grid.coords), np.asarray(grid.weights)
    if xyz.shape != (len(w), 3) or not np.isfinite(xyz).all() or not np.isfinite(w).all() or not len(w):
        raise ValueError("B3LYP split RKS quadrature is missing or invalid")
    digest = hashlib.sha256(b"molviz-b3lyp-linked-scf-grid-v1\x00")
    digest.update(struct.pack("<Q", len(w)))
    digest.update(np.ascontiguousarray(xyz, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(w, dtype="<f8").tobytes())
    return {"policy": GRID_POLICY, "level": GRID, "points": len(w), "sha256": digest.hexdigest()}


def grid_matches(mf, *, rebuild):
    from pyscf.dft import libxc, numint, rks
    import numpy as np

    mol = mf.mol
    chain = type(mf).__mro__
    if (rks.RKS not in chain or not all(
            c.__module__ in ("pyscf.scf.hf", "pyscf.dft.rks", "pyscf.lib.misc")
            for c in chain[:chain.index(rks.RKS)])
        or getattr(mf, "with_df", None) is not None or getattr(mf, "with_solvent", None) is not None
        or mf.xc != "b3lyp" or mf.do_nlc() or mf.nlc != 0 or mf.small_rho_cutoff != 0.0
        or mf.conv_tol != CONV_TOL or mf.conv_tol_grad != CONV_TOL_GRAD or mf.max_cycle != 100
        or type(mf._numint) is not numint.NumInt or mf._numint.libxc is not libxc
        or libxc.__version__ != LIBXC):
        raise ValueError("B3LYP split is not the pinned native conventional RKS/libxc model")
    hybrid, terms = libxc.parse_xc(mf.xc)
    if (tuple(float(x) for x in hybrid) != (0.0, 0.0, 0.0)
            or tuple((int(i), float(v)) for i, v in terms) != ((402, 1.0),)
            or float(libxc.hybrid_coeff(mf.xc)) != 0.2):
        raise ValueError("B3LYP split hybrid functional identity differs")
    expected = pin_grid(mol)
    actual = mf.grids
    if (type(actual) is not type(expected) or actual.mol is not mol or actual.symmetry is not False
            or any(getattr(actual, k) is not getattr(expected, k) for k in
                   ("radii_adjust", "radi_method", "becke_scheme", "prune"))
            or any(getattr(actual, k) != getattr(expected, k) for k in
                   ("level", "atom_grid", "alignment", "cutoff"))
            or not np.array_equal(actual.atomic_radii, expected.atomic_radii)):
        raise ValueError("B3LYP split actual quadrature settings differ")
    observed = _fingerprint(actual)
    if rebuild:
        expected.build(with_non0tab=True)
        if observed != _fingerprint(expected):
            raise ValueError("B3LYP split actual grid does not equal a fresh grid at its exact geometry")
    return observed


def electronic_gap(mf):
    import numpy as np
    eps, occ = np.asarray(mf.mo_energy), np.asarray(mf.mo_occ)
    if (eps.ndim != 1 or eps.shape != occ.shape or not np.isfinite(eps).all()
        or not np.all((occ == 2) | (occ == 0)) or not np.any(occ==2) or not np.any(occ==0)):
        raise ValueError("B3LYP split needs a complete gapped restricted occupation")
    gap = float(np.min(eps[occ==0]) - np.max(eps[occ==2]))
    if gap < MIN_GAP:
        raise ValueError("B3LYP split orbital gap is below the reproducibility floor")
    return gap


def occupation_continuity(center, displaced):
    """Check principal angles in the intergeometry AO cross-overlap metric."""
    import numpy as np
    from pyscf import gto
    left = np.asarray(center.mo_coeff)[:, np.asarray(center.mo_occ)==2]
    right = np.asarray(displaced.mo_coeff)[:, np.asarray(displaced.mo_occ)==2]
    cross = gto.intor_cross("int1e_ovlp", center.mol, displaced.mol)
    if left.shape != right.shape or not np.isfinite(cross).all():
        raise ValueError("B3LYP split displaced AO or occupation dimensions changed")
    overlap = float(np.min(np.linalg.svd(left.T @ cross @ right, compute_uv=False)))
    if not np.isfinite(overlap) or not MIN_DISPLACED_OCCUPIED_OVERLAP <= overlap <= 1+5e-9:
        raise ValueError("B3LYP split displaced occupied overlap %.9g is outside its %.9g..%.9g guard"
                         % (overlap, MIN_DISPLACED_OCCUPIED_OVERLAP, 1+5e-9))
    return overlap


def rebase(mf, spec, source, near_atoms):
    """Use the source's exact floating-point Bohr geometry after matching submitted Å."""
    import numpy as np

    mol = mf.mol
    bohr = np.asarray(source["receipt"]["atoms_bohr"], dtype=float)
    if bohr.shape != (mol.natm, 3) or not np.isfinite(bohr).all():
        raise ValueError("invalid B3LYP exact source geometry")
    exact = mol.set_geom_(bohr, unit="Bohr", inplace=False)
    expected = [[exact.atom_pure_symbol(i), *row]
                for i, row in enumerate(exact.atom_coords(unit="Angstrom").tolist())]
    if not (np.array_equal(exact.atom_coords(), bohr) and near_atoms(expected, spec["atoms"])):
        raise ValueError("B3LYP exact source geometry differs from archived input")
    mf.reset(exact)
    if mf.mol is not exact or mf.grids.mol is not exact or mf.grids.coords is not None:
        raise ValueError("B3LYP split source geometry could not be applied before SCF")
    return exact
