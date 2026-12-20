"""Permanent immutable snapshots of the stock PySCF B3LYP quadrature."""
from __future__ import annotations

import hashlib
import numpy as np

if __package__:
    from . import rks_static_alpha as contract
else:
    import rks_static_alpha as contract


def _reject(*args, **kwargs):
    raise ValueError("B3LYP finite-field quadrature cannot be rebuilt, reset or density-pruned")


def freeze_array(a):
    if type(a) is not np.ndarray or not (a.flags.c_contiguous or a.flags.f_contiguous) or not a.flags.aligned:
        raise ValueError("unrecognized grid array layout")
    order = "C" if a.flags.c_contiguous else "F"
    blob = a.tobytes(order=order)
    # Bytes, not a mutable owner with WRITEABLE toggled, make NumPy aliases
    # read-only even if a consumer attempts .setflags(write=True).
    frozen = np.frombuffer(blob,dtype=a.dtype).reshape(a.shape,order=order)
    if frozen.flags.writeable or not frozen.flags.aligned:
        raise ValueError("cannot give numerical integrator an immutable aligned grid")
    return frozen


def _descriptor(a):
    order = "C" if a.flags.c_contiguous else "F"
    return dict(dtype=a.dtype.str,shape=list(a.shape),order=order,
                sha256=hashlib.sha256(a.tobytes(order=order)).hexdigest())


class FrozenGrid:
    def __init__(self, center, mol, level):
        from pyscf import __version__
        from pyscf.dft import gen_grid, libxc, numint, radi, rks
        from pyscf.gto.eval_gto import BLKSIZE

        if (__version__ != contract.PYSCF_VERSION or not 3 <= level <= 5
                or mol.symmetry or mol.nucprop or type(center) is not rks.RKS):
            raise ValueError("B3LYP static alpha requires the pinned stock RKS/Grid implementation")
        self.mol,self.level,self.classes = mol,level,(rks.RKS,numint.NumInt,gen_grid.Grids)
        self.xc_lib = libxc
        self._check_reference(center)

        # Make one explicitly configured geometry quadrature. No SCF or density
        # participates in building these coordinates, weights, partition or mask.
        grid = gen_grid.Grids(mol)
        grid.level = level
        grid.atom_grid = {}
        grid.atomic_radii = radi.BRAGG_RADII.copy()
        grid.radii_adjust = radi.treutler_atomic_radii_adjust
        grid.radi_method = radi.treutler
        grid.becke_scheme = gen_grid.original_becke
        grid.prune = gen_grid.nwchem_prune
        grid.cutoff = gen_grid.CUTOFF
        grid.alignment = gen_grid.ALIGNMENT_UNIT
        grid.build(with_non0tab=True)
        if grid.non0tab is not grid.screen_index:
            raise ValueError("unrecognized stock AO screening convention")
        self.arrays = {name:freeze_array(getattr(grid,name)) for name in contract.ARRAYS
                       if name != "screen_index"}
        self.arrays["screen_index"] = self.arrays["non0tab"]
        n = self.arrays["weights"].size
        if any(not np.isfinite(self.arrays[name]).all() for name in ("coords","weights","quadrature_weights")):
            raise ValueError("nonfinite frozen B3LYP grid coordinates or weights")
        self.grid_cutoff,self.alignment = float(grid.cutoff),int(grid.alignment)
        self.receipt = dict(schema=contract.GRID_SCHEMA,recipe=contract.RECIPE,
                            pyscf_version=__version__,xc_library=contract.LIBRARY,
                            xc_library_version=str(libxc.__version__),xc_name="b3lyp",
                            global_exchange_fraction=.2,level=level,point_count=n,
                            ao_shell_count=int(mol.nbas),ao_screen_block_size=int(BLKSIZE),
                            density_pruning=False,grid_rebuild_allowed=False,density_fitting=False,
                            small_rho_cutoff=0.,ao_screen_cutoff=self.grid_cutoff,
                            arrays={name:_descriptor(a) for name,a in self.arrays.items()})
        self.receipt["sha256"] = contract.signature(self.receipt)
        contract.verify_grid(self.receipt,level)

    def _check_reference(self, solver):
        if (type(solver) is not self.classes[0] or type(solver._numint) is not self.classes[1]
                or solver._numint.libxc is not self.xc_lib or solver.mol is not self.mol
                or type(solver.grids) is not self.classes[2]
                or solver.grids.mol is not self.mol
                or solver.xc.lower()!="b3lyp" or solver.do_nlc() or solver.do_disp()
                or getattr(solver,"second_grids",None) is not None
                or getattr(solver,"with_df",None) is not None
                or getattr(solver,"with_solvent",None) is not None):
            raise ValueError("non-stock B3LYP RKS, XC library, grid, or integral settings")
        omega, alpha, hyb = solver._numint.rsh_and_hybrid_coeff(solver.xc,0)
        if float(omega)!=0. or abs(float(alpha)-.2)>1e-14 or abs(float(hyb)-.2)>1e-14:
            raise ValueError("B3LYP LibXC hybrid definition did not match the pinned model")

    def bind(self, solver):
        self._check_reference(solver)
        target = solver.grids
        if target.coords is not None:
            raise ValueError("B3LYP finite-field SCF already has a numerical grid")
        target.level = self.level
        target.cutoff = self.grid_cutoff
        target.alignment = self.alignment
        for name,a in self.arrays.items():
            setattr(target,name,a)
        target.reset = target.build = target.prune_by_density_ = _reject
        solver.small_rho_cutoff = 0.
        self.check(solver,target)
        return target

    def check(self, solver, target):
        self._check_reference(solver)
        if (solver.grids is not target or solver.small_rho_cutoff != 0.
                or target.level!=self.level or target.cutoff!=self.grid_cutoff
                or target.alignment!=self.alignment
                or any(getattr(target,method) is not _reject for method in
                       ("reset","build","prune_by_density_"))
                or any(getattr(target,name) is not a or a.flags.writeable
                       or _descriptor(a)!=self.receipt["arrays"][name]
                       for name,a in self.arrays.items())):
            raise ValueError("SCF replaced, modified or unguarded a frozen B3LYP numerical grid")
        return self.receipt["sha256"]

    def new_solver(self):
        solver = self.classes[0](self.mol, xc="b3lyp")
        return solver,self.bind(solver)
