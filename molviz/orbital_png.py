"""Render the signed orbital field and its embedded atoms with MolViz."""
import argparse
import math

from . import bonds, orbital, raster, render
from .camera import Camera
from .structure import Molecule


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cube")
    p.add_argument("output", help="New PNG file, never overwritten")
    p.add_argument("--iso", type=float, default=.046)
    p.add_argument("--opacity", type=float, default=.66)
    p.add_argument("--yaw", type=float, default=-10.)
    p.add_argument("--pitch", type=float, default=-27.)
    p.add_argument("--size", type=int, default=1200)
    a = p.parse_args(argv)
    if not (128 <= a.size <= 4096 and 0 < a.opacity <= 1 and a.iso > 0
            and all(map(math.isfinite, (a.iso, a.yaw, a.pitch)))):
        p.error("Check iso > 0, opacity in (0, 1], angles and size (128 to 4096)")
    cube = orbital.read_cube(a.cube)
    mol = Molecule()
    for sym, xyz in cube.atoms:
        mol.add_atom(sym, xyz)
    if not mol.atoms:
        p.error("No atoms in this CUBE")
    bonds.apply(mol)
    layers = orbital.display_meshes(cube, a.iso, a.opacity)
    if not any(len(layer["faces"]) for layer in layers):
        p.error("No surface at this isovalue")
    cam = Camera()
    cam.fit(mol)
    cam.yaw, cam.pitch, cam.zoom = a.yaw, a.pitch, .59
    ops, _ = render.build(mol, cam, a.size, a.size, style=render.STYLE_BALL,
                          show_labels="none", meshes=layers)
    img = raster.render_ops(ops, a.size, a.size, bg=(10, 14, 23), ss=1)
    try:
        with open(a.output, "xb") as f:
            f.write(raster.png_bytes(img))
    except FileExistsError:
        p.error("Output already exists")


if __name__ == "__main__":
    main()
