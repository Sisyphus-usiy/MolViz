"""Small offline acceptance checks. Run in the source root with unittest."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from molviz import uff
from molviz.structure import Molecule


ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "molviz", *args],
        cwd=ROOT, capture_output=True, check=True, timeout=60,
    ).stdout


class PreviewTests(unittest.TestCase):
    def test_render_water(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "water.png"
            cli("render", "examples/05-render-png/input/water.xyz", "-o", str(image))
            self.assertEqual(image.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_incomplete_uff_keeps_coordinates(self):
        mol = Molecule()
        for symbol, pos in [("O", (0.13, -0.21, 0.06)),
                            ("H", (1.14, -0.11, 0.09)),
                            ("H", (-0.24, 0.69, -0.03))]:
            mol.add_atom(symbol, pos)
        mol.add_bond(0, 1)
        mol.add_bond(0, 2)
        before = np.array(mol.coords(), copy=True)
        result = uff.relax(mol, maxsteps=1, inplace=True)
        self.assertFalse(result["converged"])
        self.assertFalse(result["committed"])
        np.testing.assert_array_equal(mol.coords(), before)

    def test_fixed_reference_is_available(self):
        data = json.loads(cli("pbc-fourk-isotope-reference", "--masses", "28", "29", "--json"))
        self.assertTrue(data["ok"])
        self.assertEqual(data["requested_mass_amu"], [28, 29])
        self.assertEqual(len(data["signed_modes"]), 6)


if __name__ == "__main__":
    unittest.main()
