# Third-party components and data

This source distribution contains the MolViz implementation, a small water example and the finite four-k silicon reference dataset. It does not bundle third-party runtime packages or proprietary quantum chemistry executables. The MolViz project license does not grant rights to external software, services or separately installed dependencies.

| Component | Role | Upstream |
| --- | --- | --- |
| Python and Tk | Runtime and optional desktop interface | [Python](https://www.python.org/) · [Tk](https://www.tcl-lang.org/) |
| NumPy | Array operations | [NumPy](https://numpy.org/) |
| PySCF, SciPy, geomeTRIC | Optional electronic structure, numerical methods and geometry optimization | [PySCF](https://pyscf.org/) · [SciPy](https://scipy.org/) · [geomeTRIC](https://github.com/leeping/geomeTRIC) |
| GPU4PySCF and CuPy | Optional GPU execution | [GPU4PySCF](https://github.com/pyscf/gpu4pyscf) · [CuPy](https://cupy.dev/) |
| psutil | Optional process information | [psutil](https://github.com/giampaolo/psutil) |
| setuptools and wheel | Build tools | [setuptools](https://setuptools.pypa.io/) · [wheel](https://wheel.readthedocs.io/) |

Consult the exact versions installed in your environment for their notices and licenses. External Gaussian adapters require a separately obtained compatible installation. No third-party commercial software, vendor calculation logs or commercial backend licenses are supplied. Optional online AI features use a separately configured service and are subject to its terms.

## Reference data

The water geometry and input specification are from the MolViz examples. The files under `molviz/periodic_tools/fourk_reference` come from the MolViz finite-sampling silicon calculation and audit supplied in the project's Linux 38 U1 source package. They include numerical records, retained inputs and project reproducibility scripts. The nested archive `inputs/prior-sampling-audit.zip` is preserved byte for byte. Its `METHODS_EN.md` and `DEPENDENCIES_verified.txt` describe the PySCF workflow and the underlying references. The archive records package versions and checksums, not the upstream binaries.

Pinned SHA-256 for the prior-sampling archive is `e9e237ca76205870709bb15d3f926640ad79f9f123b49673fc0424d5711064c9`. These records describe a controlled finite model, not an experimental dataset. Examples and test fixtures derived from external calculation logs are omitted from this distribution.
