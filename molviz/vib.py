"""CPU harmonic vibration analysis for PySCF Mole objects."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from operator import index

import numpy as np
from pyscf import dft, lib, scf
from pyscf.data import nist

# H is in Eh/Bohr**2 and the mass weights use unified atomic mass units.
WAVENUMBER_PER_SQRT_CURVATURE = (
    np.sqrt(nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2))
    / (2 * np.pi * nist.LIGHT_SPEED_SI * 100)
)
HARTREE_PER_WAVENUMBER = nist.PLANCK * nist.LIGHT_SPEED_SI * 100 / nist.HARTREE2J


def _mass_coordinates(mol):
    masses = np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)
    coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=float)
    if (masses.shape != (mol.natm,) or coords.shape != (mol.natm, 3) or mol.natm < 1
            or not np.isfinite(masses).all() or not np.all(masses > 0)
            or not np.isfinite(coords).all()):
        raise ValueError("Expected at least one atom with positive mass and finite coordinates")
    return masses, coords


def _rigid_basis(masses, coords):
    """Return orthonormal rigid and vibrational columns in mass-weighted space."""
    centered = coords - np.average(coords, weights=masses, axis=0)
    root_mass = np.sqrt(masses)[:, None, None]
    translations = root_mass * np.broadcast_to(np.eye(3), (len(masses), 3, 3))
    rotations = root_mass * np.cross(np.eye(3)[None, :, :], centered[:, None, :]).transpose(0, 2, 1)
    rotation_scale = np.linalg.norm(rotations)
    if rotation_scale:
        rotations /= rotation_scale
    translations /= np.sqrt(masses.sum())
    displacements = np.column_stack((translations.reshape(-1, 3), rotations.reshape(-1, 3)))
    basis, values, _ = np.linalg.svd(displacements, full_matrices=True)
    rank = int(np.count_nonzero(values > values[0] * 1e-8))
    return basis[:, :rank], basis[:, rank:]


def _cartesian_hessian(hess, natm):
    hess = np.asarray(hess)
    if np.iscomplexobj(hess):
        raise ValueError("Expected a real Cartesian Hessian")
    hess = hess.astype(float, copy=False)
    if hess.shape == (natm, natm, 3, 3):
        hess = hess.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm)
    elif hess.shape != (3 * natm, 3 * natm):
        raise ValueError("Expected PySCF (N,N,3,3) or Cartesian (3N,3N) Hessian")
    if not np.isfinite(hess).all():
        raise ValueError("Hessian must contain only finite values")
    return (hess + hess.T) * 0.5


def analyze(mol, hess, *, dipole_derivs=None, method="b3lyp", basis=None,
            charge=0, mult=1, dm=None) -> dict:
    """Analyze a Hessian in Eh/Bohr**2 without running SCF.

    Columns of modes are orthonormal in mass-weighted space. The first
    len(frequencies) columns are vibrations in signed frequency order.
    Remaining columns span rigid motion and have no frequency entries.
    """
    masses, coords = _mass_coordinates(mol)
    weights = np.repeat(masses**-0.5, 3)
    hessian = _cartesian_hessian(hess, mol.natm)
    weighted_hessian = weights[:, None] * hessian * weights[None, :]
    rigid, vibrations = _rigid_basis(masses, coords)
    curvatures, projected = np.linalg.eigh(vibrations.T @ weighted_hessian @ vibrations)
    frequencies = np.sign(curvatures) * np.sqrt(np.abs(curvatures)) * WAVENUMBER_PER_SQRT_CURVATURE
    vibration_modes = vibrations @ projected
    # Set the phase by the largest coordinate to make repeat displays consistent.
    largest = np.argmax(np.abs(vibration_modes), axis=0)
    sign = np.sign(vibration_modes[largest, np.arange(len(frequencies))])
    vibration_modes *= sign
    cart_modes = weights[:, None] * vibration_modes
    reduced_mass = 1 / np.sum(cart_modes**2, axis=0)
    zpe = HARTREE_PER_WAVENUMBER * 0.5 * np.sum(frequencies[frequencies > 0])
    return {
        "frequencies": frequencies.tolist(),
        "modes": np.column_stack((vibration_modes, rigid)),
        "imaginary": frequencies[frequencies < -1.0].tolist(),
        "imag_threshold_cm": -1.0,
        "zpe_hartree": float(zpe),
        "ir_intensity": (None if dipole_derivs is None
                         else _intensities(dipole_derivs, cart_modes, mol.natm)),
        "reduced_mass": reduced_mass.tolist(),
    }


IR_KM_PER_MOL = 42.2561  # Debye**2 / (Angstrom**2 * amu) to km/mol.


def _intensities(derivatives, cartesian_modes, natm):
    derivatives = np.asarray(derivatives)
    if np.iscomplexobj(derivatives):
        raise ValueError("Dipole derivatives must be real")
    if derivatives.shape == (natm, 3, 3):
        derivatives = derivatives.reshape(3 * natm, 3).T
    if derivatives.shape != (3, 3 * natm) or not np.isfinite(derivatives).all():
        raise ValueError("Expected finite dipole derivatives (3,3N) or (N,3,3)")
    normal_derivatives = derivatives @ cartesian_modes
    return (IR_KM_PER_MOL * np.sum(normal_derivatives**2, axis=0)).tolist()


def _new_scf(mol, method):
    label = method.strip().lower()
    if label in {"hf", "rhf", "uhf"}:
        if label == "rhf" and mol.spin:
            raise ValueError("RHF requires a closed-shell Mole")
        mf = scf.UHF(mol) if mol.spin or label == "uhf" else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.xc = method
        mf.grids.level = 3
    mf.chkfile = None
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 100
    return mf


def _dipole_derivatives(mol, method, basis, dm, step, nproc, progress=None,
                        scf_factory=None):
    if not np.isfinite(step) or step <= 0 or nproc < 1:
        raise ValueError("Expected a positive displacement and worker count")
    if scf_factory is None and basis is not None:
        mol = mol.copy().build(dump_input=False, parse_arg=False, basis=basis)
    coords = mol.atom_coords(unit="Angstrom")
    if dm is not None:
        dm = np.asarray(dm)
        nao = mol.nao_nr()
        unrestricted = mol.spin or method.strip().lower() == "uhf"
        expected = (2, nao, nao) if unrestricted else (nao, nao)
        if dm.shape != expected or not np.isfinite(dm).all():
            raise ValueError(f"Initial density must be finite with shape {expected}")

    def derivative(component):
        atom, axis = divmod(component, 3)
        dipoles = []
        for direction in (1, -1):
            displaced = coords.copy()
            displaced[atom, axis] += direction * step
            moved = mol.set_geom_(displaced, unit="Angstrom", symmetry=False, inplace=False)
            mf = _new_scf(moved, method) if scf_factory is None else scf_factory(moved)
            mf.kernel(dm0=None if dm is None else dm.copy())
            if not mf.converged:
                sign = "+" if direction == 1 else "-"
                raise RuntimeError(
                    f"IR SCF did not converge for atom {atom + 1} "
                    f"axis {'xyz'[axis]} ({sign} step)")
            dipole = mf.dip_moment(unit="Debye", origin=(0, 0, 0), verbose=0)
            if not np.isfinite(dipole).all():
                raise RuntimeError(f"IR SCF returned a non-finite dipole for coordinate {component}")
            dipoles.append(dipole)
        return (dipoles[0] - dipoles[1]) / (2 * step)

    components = list(range(3 * mol.natm))
    values = [None] * len(components)
    if nproc == 1:
        with lib.with_omp_threads(1):
            for done, component in enumerate(components, 1):
                values[component] = derivative(component)
                if progress is not None:
                    progress(done, len(components))
    else:
        with ThreadPoolExecutor(max_workers=min(nproc, len(components)),
                                initializer=lib.num_threads, initargs=(1,)) as pool:
            futures = {pool.submit(derivative, component): component
                       for component in components}
            for done, future in enumerate(as_completed(futures), 1):
                values[futures[future]] = future.result()
                if progress is not None:
                    progress(done, len(components))
    return np.asarray(values).T


def ir_intensities(mol, modes, *, method="b3lyp", basis=None, dm=None,
                   step=0.005, nproc=4, progress=None, scf_factory=None) -> list[float]:
    """Get km/mol for each supplied mass-weighted mode column.

    The full basis from analyze produces 3N values, with trailing rigid
    contributions set to zero. Vibrational subsets are accepted as columns.
    A supplied scf_factory builds the caller's model on each displaced Mole.
    In that case the input Mole's basis, ECP and angular convention are retained.
    """
    masses, coords = _mass_coordinates(mol)
    modes = np.asarray(modes)
    if (modes.ndim != 2 or modes.shape[0] != 3 * mol.natm or np.iscomplexobj(modes)
            or not np.isfinite(modes).all()):
        raise ValueError("Expected finite mass-weighted mode columns of length 3N")
    if not np.allclose(np.linalg.norm(modes, axis=0), 1, rtol=1e-7, atol=1e-8):
        raise ValueError("Mass-weighted mode columns must have unit norm")
    _, vibrations = _rigid_basis(masses, coords)
    vibrational = np.linalg.norm(vibrations.T @ modes, axis=0) > 1e-8
    intensities = np.zeros(modes.shape[1])
    if vibrational.any():
        derivatives = _dipole_derivatives(mol, method, basis, dm, step, index(nproc),
                                           progress=progress, scf_factory=scf_factory)
        weights = np.repeat(masses**-0.5, 3)
        intensities[vibrational] = _intensities(
            derivatives, weights[:, None] * modes[:, vibrational], mol.natm,
        )
    return intensities.tolist()


def frames(mol, mode, *, amplitude=0.15, count=12) -> list[np.ndarray]:
    """Generate one sine cycle in Angstrom from a mass-weighted mode column."""
    nframes = index(count)
    if nframes < 3 or not np.isfinite(amplitude) or amplitude < 0:
        raise ValueError("Expected count >= 3 and a finite, nonnegative amplitude")
    masses, _ = _mass_coordinates(mol)
    mode = np.asarray(mode)
    if (mode.shape not in {(3 * mol.natm,), (mol.natm, 3)} or np.iscomplexobj(mode)
            or not np.isfinite(mode).all()):
        raise ValueError("Expected one finite mass-weighted mode with 3N components")
    displacement = mode.reshape(mol.natm, 3) / np.sqrt(masses)[:, None]
    max_norm = np.linalg.norm(displacement, axis=1).max()
    if max_norm == 0:
        raise ValueError("Cannot scale a zero mode")
    positions = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
    phases = np.sin(2 * np.pi * np.arange(nframes) / nframes)
    phases[0] = 0
    if nframes % 2 == 0:
        phases[nframes // 2] = 0
    phases /= np.max(np.abs(phases))
    displacement *= amplitude / max_norm
    return [positions + phase * displacement for phase in phases]

