# -*- coding: utf-8 -*-
"""轨道 / 电子密度 CUBE 读取与等值面提取（纯 NumPy，CPU）。

MolViz 的 GUI 与 CLI 共用这一层：把 Gaussian / PySCF 风格的 CUBE 文本读成以
[x, y, z] 索引的 float64 标量场，再用 marching cubes 抽出正、负两个相位的
三角网格（Å）。不依赖 skimage / scipy，也不写 OBJ / PNG——那些属于预览脚本。

单位约定
--------
* 长度单位由网格点数的符号决定（Gaussian 规范）：三行全正 = Bohr，全负 = Å。
  读入后 origin、axes、原子坐标一律换成 Å；Cube.source_length_unit 保留来源
  单位，方便报告和排查。
* 返回值里的顶点、法线、包围盒、面积都是 Å。

索引约定
--------
Cube.values[i, j, k] 对应 origin + i*axes[0] + j*axes[1] + k*axes[2]，与文件
注释里 OUTER / MIDDLE / INNER LOOP 的声明一致；没有声明时按 Gaussian 默认的
x 外层、z 最快（"xyz"）解释。轴不要求正交，允许斜网格。

相位约定
--------
phase=+1 取 f = +iso 的等值面（内部是 f > +iso），phase=-1 取 f = -iso
（内部是 f < -iso）；iso 是幅值，必须非负。法线指向相位内部的外侧：正相沿
-∇f，负相沿 +∇f。电子密度只有正相位，负相自然为空网格。

网格约定
--------
* 顶点按 lattice 边去重（不是按浮点坐标去重），相邻体元共用同一顶点。
* 三角绕序先由场梯度符号定成朝外，法线再由面积加权的面法线累加并归一化。
* 恰好落在等值面上的格点会被焊到同一个顶点，避免出现退化细缝。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

__all__ = [
    "BOHR_TO_ANGSTROM",
    "PHASE_COLORS",
    "Cube",
    "Mesh",
    "CubeError",
    "read_cube",
    "extract",
    "both_phases", "display_meshes", "phase_layers",
    "stats",
]

# CODATA 2018 的 Bohr 半径；与原型一致，避免和 PySCF / Gaussian 的换算差一位。
BOHR_TO_ANGSTROM = 0.529177210903
# 两相位默认配色（正相蓝、负相橙），与原型 stats.json / GUI 计划一致。
PHASE_COLORS = {1: (18, 199, 247), -1: (255, 101, 31)}


def display_meshes(cube, iso=0.02, opacity=0.45):
    """Build both signed surfaces for the same view in the GUI and PNG exports."""
    return phase_layers(both_phases(cube, iso), opacity)


def phase_layers(pair, opacity):
    """Attach presentation metadata without changing vertices, faces or normals."""
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    return [dict(vertices=m.vertices, faces=m.faces, normals=m.normals,
                 color=PHASE_COLORS[phase], opacity=opacity, cull=False,
                 material="orbital")
            for phase, m in zip((1, -1), pair, strict=True)]

# 立方体 8 个角点的局部坐标，位序即 masks 的 bit 序。
CORNERS = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
     (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
)
# 12 条棱，按 (起点, 终点) 的角点位序。
EDGES = np.array(
    [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
     (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)],
)
# 六个面按“同一轴向的两个面使用同一绕行方向”排列——相邻体元在共享面上
# 看到的四个角点顺序因此完全一致，棋盘格面的配对不会左右打架。
FACE_CORNERS = (
    (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
    (3, 2, 6, 7), (0, 3, 7, 4), (1, 2, 6, 5),
)
FACE_EDGES = (
    (0, 1, 2, 3), (4, 5, 6, 7), (0, 9, 4, 8),
    (2, 10, 6, 11), (3, 11, 7, 8), (1, 10, 5, 9),
)
EDGE_AXIS = np.argmax(np.abs(CORNERS[EDGES[:, 1]] - CORNERS[EDGES[:, 0]]), axis=1)

# 原子序数 → 元素符号。元素表放在本模块里而不是 elements.py：后者只收录了
# 常用元素，CUBE 里出现过渡金属时不能退回 FALLBACK。
_ELEMENT_SYMBOLS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)


class CubeError(ValueError):
    """CUBE 文件格式或数值错误；出错时不返回半成品。"""


@dataclass(frozen=True, eq=False)
class Cube:
    """一个 CUBE 标量场。

    values 是以 [x, y, z] 索引、单位为 Å 的 float64 数组；origin / axes 也是
    Å（axes 的每一行是一条网格步长向量，可以是斜的）。atoms 是
    [(元素符号, (x, y, z)), ...]，Å；order 是外层→内层的轴顺序；
    source_length_unit 记录文件原本用 bohr 还是 angstrom。
    """

    values: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    atoms: list = field(default_factory=list)
    order: str = "xyz"
    dataset_id: int | None = None
    source_length_unit: str = "angstrom"
    path: str | None = None


@dataclass(frozen=True, eq=False)
class Mesh:
    """一张三角网格：顶点 Å（float32, N×3）、面 int32（M×3）、单位法线 float32。"""

    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray

    @property
    def array_bytes(self) -> int:
        return int(self.vertices.nbytes + self.faces.nbytes + self.normals.nbytes)


# ---------------------------------------------------------------- CUBE 读取


def _symbol(atomic_number):
    if atomic_number == 0:
        return "X"  # 鬼原子 / 虚原子
    if 1 <= atomic_number <= len(_ELEMENT_SYMBOLS):
        return _ELEMENT_SYMBOLS[atomic_number - 1]
    raise CubeError("原子序数 %d 超出周期表范围" % atomic_number)


def _read_rows(stream, count, fields, what):
    rows = []
    for index in range(count):
        line = stream.readline()
        if not line:
            raise CubeError("CUBE 在%s第 %d 行处提前结束" % (what, index + 1))
        row = line.split()
        if len(row) != fields:
            raise CubeError(
                "CUBE %s第 %d 行应有 %d 个字段，实际 %d 个"
                % (what, index + 1, fields, len(row))
            )
        rows.append(row)
    return rows


def read_cube(path, order="auto", dataset=0):
    """读取 CUBE 文件，返回以 [x, y, z] 索引的 Cube。

    order："auto" 读注释里的 OUTER/MIDDLE/INNER LOOP 声明，没有声明时按
    "xyz"；也可显式给 "xyz" / "zyx" / "x-fastest" / "z-fastest"。
    dataset 是 0 起的标量通道号（多数据集 CUBE）。
    """
    source = Path(path)
    try:
        dataset = int(dataset)
    except (TypeError, ValueError) as exc:
        raise CubeError("dataset 必须是整数，收到 %r" % (dataset,)) from exc
    # utf-8-sig 吃掉 BOM，newline=None 把 CRLF/CR 统一成换行。
    try:
        with source.open("r", encoding="utf-8-sig", newline=None) as stream:
            return _parse_cube(stream, source, order, dataset)
    except UnicodeDecodeError as exc:
        raise CubeError("%s: 不是 UTF-8 文本 CUBE 文件" % source) from exc


def _parse_cube(stream, source, order, dataset):
    comments = [stream.readline(), stream.readline()]
    header_line = stream.readline()
    if not header_line:
        raise CubeError("%s: 不是完整的 CUBE 文件（缺第三行头）" % source)
    header = header_line.split()
    if len(header) not in (4, 5):
        raise CubeError(
            "CUBE 第三行应为“原子数 原点x 原点y 原点z [NVAL]”，实际 %d 个字段"
            % len(header)
        )
    try:
        signed_atoms = int(header[0])
        origin = np.array([float(token) for token in header[1:4]], dtype=np.float64)
        channels = int(header[4]) if len(header) == 5 else 1
    except ValueError as exc:
        raise CubeError("CUBE 第三行含非数字字段") from exc
    if channels < 1:
        raise CubeError("NVAL 必须 ≥ 1，实际 %d" % channels)
    if abs(signed_atoms) > 1000000:
        raise CubeError("原子数 %d 明显不合理，拒绝读取" % signed_atoms)

    counts, steps = [], []
    for row in _read_rows(stream, 3, 4, "网格轴"):
        try:
            counts.append(int(row[0]))
            steps.append([float(token) for token in row[1:4]])
        except ValueError as exc:
            raise CubeError("CUBE 网格轴行含非数字字段：%r" % (row,)) from exc
    if not (all(count > 0 for count in counts) or all(count < 0 for count in counts)):
        raise CubeError("三条网格轴的点数必须同号（全正 = Bohr，全负 = Å）")
    if min(abs(count) for count in counts) < 2:
        raise CubeError("网格每个方向至少要有 2 个点")
    shape = tuple(abs(count) for count in counts)

    unit = "angstrom" if counts[0] < 0 else "bohr"
    scale = 1.0 if unit == "angstrom" else BOHR_TO_ANGSTROM
    axes = np.asarray(steps, dtype=np.float64) * scale
    origin = origin * scale  # 头里的原点与网格步长同单位，一起换成 Å
    if not np.isfinite(axes).all() or not np.isfinite(origin).all():
        raise CubeError("CUBE 头含 NaN/Inf 坐标")
    volume = float(np.prod(np.linalg.norm(axes, axis=1)))
    if volume <= 0.0 or abs(float(np.linalg.det(axes))) < 1e-9 * volume:
        raise CubeError("网格轴退化（行列式接近 0），无法建立可逆索引")

    atoms = []
    for index, row in enumerate(_read_rows(stream, abs(signed_atoms), 5, "原子")):
        try:
            atomic_number = int(row[0])
            xyz = np.array([float(token) for token in row[2:5]], dtype=np.float64) * scale
        except ValueError as exc:
            raise CubeError(
                "CUBE 第 %d 个原子行含非数字字段：%r" % (index + 1, row)
            ) from exc
        if not np.isfinite(xyz).all():
            raise CubeError("CUBE 第 %d 个原子坐标为 NaN/Inf" % (index + 1))
        atoms.append(
            (_symbol(atomic_number), (float(xyz[0]), float(xyz[1]), float(xyz[2])))
        )

    dataset_id = None
    if signed_atoms < 0:
        line = stream.readline()
        if not line:
            raise CubeError("CUBE 声明了负原子数，但缺少数据集编号行")
        fields = line.split()
        try:
            channels = int(fields[0])
            ids = [int(token) for token in fields[1:]]
        except (ValueError, IndexError) as exc:
            raise CubeError("CUBE 数据集编号行含非数字字段") from exc
        while len(ids) < channels:
            line = stream.readline()
            if not line:
                raise CubeError(
                    "CUBE 数据集编号只有 %d 个，应为 %d 个" % (len(ids), channels)
                )
            try:
                ids.extend(int(token) for token in line.split())
            except ValueError as exc:
                raise CubeError("CUBE 数据集编号行含非数字字段") from exc
        if channels < 1 or len(ids) != channels:
            raise CubeError("CUBE 数据集编号数量与声明不符")
        if not 0 <= int(dataset) < channels:
            raise CubeError("dataset=%s 超出 0..%d" % (dataset, channels - 1))
        dataset_id = ids[int(dataset)]
    if not 0 <= int(dataset) < channels:
        raise CubeError("dataset=%s 超出 0..%d" % (dataset, channels - 1))

    if order == "auto":
        declared = dict(
            re.findall(
                r"(OUTER|MIDDLE|INNER)\s+LOOP\s*:\s*([XYZ])",
                "".join(comments).upper(),
            )
        )
        order = (
            "".join(declared[key].lower() for key in ("OUTER", "MIDDLE", "INNER"))
            if len(declared) == 3
            else "xyz"
        )
    elif order == "x-fastest":
        order = "zyx"  # x 在最内层 → 外层是 z, y, x
    elif order == "z-fastest":
        order = "xyz"
    elif order not in ("xyz", "xzy", "yxz", "yzx", "zxy", "zyx"):
        raise CubeError("无效的 CUBE 轴顺序：%r" % (order,))

    payload = stream.read().replace("D", "E").replace("d", "e")
    try:
        data = np.fromstring(payload, sep=" ", dtype=np.float64)
    except ValueError as exc:  # 旧版 NumPy 对坏 token 会抛
        raise CubeError("CUBE 数据段无法解析为浮点数") from exc
    expected = int(np.prod(shape, dtype=np.int64)) * channels
    if data.size != expected:
        raise CubeError(
            "CUBE 数据点数量不符：按网格应为 %d 个，实际解析到 %d 个"
            % (expected, data.size)
        )
    if not np.isfinite(data).all():
        raise CubeError("CUBE 数据含 NaN/Inf")

    axes_order = tuple("xyz".index(axis) for axis in order)
    # 文件里的存储维序就是 order（外层→内层）；先按原样 reshape，再用 argsort
    # 把存储维映射回 xyz。两层都按 order 走，斜网格或 zyx 都不会错位。
    storage = data.reshape(tuple(shape) + (channels,))
    values = np.ascontiguousarray(
        storage[..., int(dataset)].transpose(np.argsort(axes_order))
    )
    return Cube(
        values=values,
        origin=origin,
        axes=axes,
        atoms=atoms,
        order=order,
        dataset_id=dataset_id,
        source_length_unit=unit,
        path=str(source),
    )


# ---------------------------------------------------------------- marching cubes


@lru_cache(maxsize=16384)
def _case_triangles(mask, decisions):
    """把一组闭合棱环三角化；decisions 的每一位决定一个棋盘格面的配对。"""
    neighbors = {}
    for face, edges in enumerate(FACE_EDGES):
        corners = FACE_CORNERS[face]
        signs = [(mask >> corner) & 1 for corner in corners]
        crossed = [edges[i] for i in range(4) if signs[i] != signs[(i + 1) % 4]]
        if len(crossed) == 2:
            pairs = [crossed]
        elif len(crossed) == 4:
            a, b, c, d = crossed
            pairs = [(a, b), (c, d)] if (decisions >> face) & 1 else [(a, d), (b, c)]
        else:
            continue
        for edge_a, edge_b in pairs:
            neighbors.setdefault(edge_a, []).append(edge_b)
            neighbors.setdefault(edge_b, []).append(edge_a)

    triangles = []
    visited = set()
    for first in neighbors:
        if first in visited:
            continue
        loop = [first]
        previous, current = first, neighbors[first][0]
        while current != first:
            loop.append(current)
            one, two = neighbors[current]
            previous, current = current, two if one == previous else one
        visited.update(loop)

        # 选一个尽量不让扇心对角线落在共享面上的起点，减轻细长三角。
        def face_diagonals(offset):
            root = loop[offset]
            return sum(
                any(root in face and loop[(offset + i) % len(loop)] in face for face in FACE_EDGES)
                for i in range(2, len(loop) - 1)
            )

        if len(loop) > 3:
            root = min(range(len(loop)), key=face_diagonals)
            loop = loop[root:] + loop[:root]
        triangles.extend((loop[0], loop[i], loop[i + 1]) for i in range(1, len(loop) - 1))
    return np.asarray(triangles, dtype=np.int32).reshape(-1, 3)


def _empty_mesh():
    return Mesh(
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.int32),
        np.empty((0, 3), dtype=np.float32),
    )


def extract(cube, iso=0.02, phase=1):
    """抽出 phase * iso 的等值面，返回 Å 单位的 Mesh（float32 顶点 / 法线）。"""
    field = np.asarray(cube.values, dtype=np.float64)
    if field.ndim != 3 or min(field.shape) < 2:
        raise ValueError("extract 需要至少 2×2×2 的三维标量场")
    field = np.ascontiguousarray(field)
    if not np.isfinite(field).all():
        raise ValueError("标量场含 NaN/Inf")
    if phase not in (-1, 1):
        raise ValueError("phase 只能是 +1 或 -1")
    phase = int(phase)
    iso = float(iso)
    if not np.isfinite(iso) or iso < 0.0:
        raise ValueError("iso 必须是有限非负数（幅值，符号由 phase 决定）")
    origin = np.asarray(cube.origin, dtype=np.float64).reshape(3)
    axes = np.asarray(cube.axes, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(origin).all() or not np.isfinite(axes).all():
        raise ValueError("cube 的 origin / axes 含 NaN/Inf")
    try:
        inverse_axes = np.linalg.inv(axes)
    except np.linalg.LinAlgError as exc:
        raise ValueError("cube 的网格轴退化，无法求逆") from exc

    level = phase * iso
    shape = field.shape
    inside = field > level if phase == 1 else field < level

    masks = np.zeros(tuple(count - 1 for count in shape), dtype=np.uint8)
    for bit, (dx, dy, dz) in enumerate(CORNERS):
        masks |= (
            inside[
                dx:dx + masks.shape[0],
                dy:dy + masks.shape[1],
                dz:dz + masks.shape[2],
            ].astype(np.uint8)
            << bit
        )

    active = (masks != 0) & (masks != 255)
    cells = np.argwhere(active)
    if not len(cells):
        return _empty_mesh()

    corners = cells[:, None, :] + CORNERS[None, :, :]
    samples = field[tuple(corners.transpose(2, 0, 1))] - level
    cases = masks[active].astype(np.uint16)
    # 棋盘格面用双线性判别式决定配对；相邻体元在同一面上的四个采样点顺序一致。
    for face, (a, b, c, d) in enumerate(FACE_CORNERS):
        sign_a = phase * samples[:, a] > 0
        sign_b = phase * samples[:, b] > 0
        sign_c = phase * samples[:, c] > 0
        sign_d = phase * samples[:, d] > 0
        ambiguous = (sign_a == sign_c) & (sign_b == sign_d) & (sign_a != sign_b)
        pairing = samples[:, a] * samples[:, c] >= samples[:, b] * samples[:, d]
        cases |= (ambiguous & pairing).astype(np.uint16) << (8 + face)

    starts, ends, edge_axes = [], [], []
    for key in np.unique(cases):
        local_faces = _case_triangles(int(key) & 255, int(key) >> 8)
        if not len(local_faces):
            continue
        edge_ids = local_faces.ravel()
        group = corners[cases == key]
        starts.append(group[:, EDGES[edge_ids, 0]].reshape(-1, 3))
        ends.append(group[:, EDGES[edge_ids, 1]].reshape(-1, 3))
        edge_axes.append(np.tile(EDGE_AXIS[edge_ids], len(group)))
    if not starts:
        return _empty_mesh()
    a, b = np.concatenate(starts), np.concatenate(ends)
    lattice_a = np.ravel_multi_index(a.T, shape)
    lattice_b = np.ravel_multi_index(b.T, shape)
    flat = field.reshape(-1)
    va, vb = flat[lattice_a], flat[lattice_b]

    ids = np.minimum(lattice_a, lattice_b) * 4 + np.concatenate(edge_axes)
    on_a = va == level
    on_b = vb == level
    # 恰好落在等值面上的格点焊到格点自身；两端都恰好命中时保留棱的独立顶点。
    ids = np.where(on_a & ~on_b, lattice_a * 4 + 3, ids)
    ids = np.where(on_b & ~on_a, lattice_b * 4 + 3, ids)
    _, first, vertex_ids = np.unique(ids, return_index=True, return_inverse=True)

    a, b = a[first], b[first]
    va, vb = va[first], vb[first]
    denominator = vb - va
    t = np.full(len(va), 0.5, dtype=np.float64)
    valid = denominator != 0.0
    t[valid] = (level - va[valid]) / denominator[valid]
    vertices = origin + (a + t[:, None] * (b - a)) @ axes

    gradients = np.gradient(field)
    ga = np.column_stack([component[tuple(a.T)] for component in gradients])
    gb = np.column_stack([component[tuple(b.T)] for component in gradients])
    direction = -phase * (ga + t[:, None] * (gb - ga)) @ inverse_axes.T

    faces = vertex_ids.reshape(-1, 3).astype(np.int64)
    points = vertices[faces]
    geometric = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    keep = np.einsum("ij,ij->i", geometric, geometric) > 0.0
    faces, geometric = faces[keep], geometric[keep]
    if not len(faces):
        return _empty_mesh()

    flip = np.einsum("ij,ij->i", geometric, direction[faces].sum(axis=1)) < 0.0
    faces[flip] = faces[flip][:, ::-1]
    geometric[flip] *= -1.0

    normals = np.zeros_like(vertices)
    for column in faces.T:
        np.add.at(normals, column, geometric)
    lengths = np.linalg.norm(normals, axis=1)
    zero = lengths <= 0.0
    if zero.any():
        normals[zero] = direction[zero]
        lengths = np.linalg.norm(normals, axis=1)
    nonzero = lengths > 0.0
    normals[nonzero] /= lengths[nonzero, None]

    used = np.unique(faces)
    if used.size != len(vertices):
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[used] = np.arange(used.size, dtype=np.int64)
        vertices = vertices[used]
        normals = normals[used]
        faces = remap[faces]

    return Mesh(
        vertices.astype(np.float32),
        faces.astype(np.int32),
        normals.astype(np.float32),
    )


def both_phases(cube, iso=0.02):
    """正、负相位各抽一次，返回 (Mesh_pos, Mesh_neg)；电子密度等负相为空。"""
    return extract(cube, iso, +1), extract(cube, iso, -1)


def stats(mesh):
    """返回 n_vertices / n_faces / bbox / area（Å、Å²）；空网格 bbox 为全 0。"""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_vertices = int(vertices.shape[0])
    n_faces = int(faces.shape[0])
    if n_vertices:
        low = vertices.min(axis=0)
        high = vertices.max(axis=0)
        bbox = [[float(value) for value in low], [float(value) for value in high]]
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    area = 0.0
    if n_faces:
        points = vertices[faces]
        cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        area = 0.5 * float(np.linalg.norm(cross, axis=1).sum())
    return {
        "n_vertices": n_vertices,
        "n_faces": n_faces,
        "bbox": bbox,
        "area": area,
    }
