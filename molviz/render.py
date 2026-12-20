# -*- coding: utf-8 -*-
"""把分子投影成一组绘制指令（与具体绘图后端无关）。"""

import math

import numpy as np

from . import elements

BG = (16, 18, 23)
LIGHT = np.array([-0.35, 0.45, 0.82])

STYLE_BALL = "ballstick"
STYLE_STICK = "stick"
STYLE_SPACE = "spacefill"


def _clamp(v):
    return max(0, min(255, int(round(v))))


def _mix(c1, c2, t):
    return (_clamp(c1[0] + (c2[0] - c1[0]) * t),
            _clamp(c1[1] + (c2[1] - c1[1]) * t),
            _clamp(c1[2] + (c2[2] - c1[2]) * t))


def _scale_color(c, k):
    return (_clamp(c[0] * k), _clamp(c[1] * k), _clamp(c[2] * k))


STICK_R = 0.055  # 棍的半径（Å），细一点才像球棍


def base_radius(sym, style):
    """球棍模型：球半径 = 0.25 × 范德华半径，棍半径固定 0.12 Å。

    这样球永远明显粗于棍（H 也有球），才是标准的球棍外观；
    用共价半径乘系数会把 H 压得比棍还细，看起来像"火柴棍顶着珠子"。
    """
    if style == STYLE_SPACE:
        return elements.vdw(sym) * 0.92
    if style == STYLE_STICK:
        return STICK_R * 1.15
    return max(0.26, elements.vdw(sym) * 0.25)


def _project_xyz(c, cam, w, h, rmol):
    """把任意世界坐标 (N,3) 投到屏幕：原子和网格共用同一套 cam / rmol / 透视。

    抽出来是为了网格能拿到"和原子完全一样"的投影，同时保留 project() 的
    原有数值（同样的运算顺序，结果逐位一致）。
    """
    c = np.asarray(c, dtype=float).reshape(-1, 3)
    rmol = max(float(rmol), 1.0)
    base = cam.zoom * min(w, h) / (1.95 * rmol)
    q = (c - cam.center) @ cam.rotation().T
    z = q[:, 2]
    d = max(cam.dist, rmol * 2.0)
    denom = np.maximum(d - z, d * 0.55)
    f = d / denom
    sx = w * 0.5 + cam.panx + q[:, 0] * f * base
    sy = h * 0.5 + cam.pany - q[:, 1] * f * base
    return sx, sy, z, f, base


def project(mol, cam, w, h):
    """返回 (sx, sy, z, f, base)：屏幕坐标、深度、透视因子、像素/Å。"""
    c = mol.coords()
    if not len(c):
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), 1.0
    return _project_xyz(c, cam, w, h, mol.radius())


def _ball_ops(cx, cy, r, rgb, z, rings=True, world_r=None):
    """实心小球 + 两圈抗锯齿边缘。

    Tk 的 canvas 没有抗锯齿，单画一个圆边缘是硬台阶（看着"粗糙"）；
    这里在圆的外面补两圈与背景混合的颜色，向内逐渐变实，
    等于手工做了 1 像素的羽化，圆看起来就光滑了。

    world_r：球的真实半径（Å）。深度缓冲要把"屏幕像素到球心的距离"换算成
    Å 才能和网格比深度，所以主球带上它；没有它就只能按平面近似（旧行为）。
    """
    ops = []
    for grow, t in (((1.0, 0.28), (0.45, 0.62)) if rings else ()):
        rr = r + grow
        # deco=True：这两圈只是给 Tk 的硬边缘补羽化；离屏光栅化自带超采样，
        # 不需要它们，raster 会直接跳过（省掉三分之二的球面绘制开销）。
        ops.append(dict(kind="oval", box=(cx - rr, cy - rr, cx + rr, cy + rr),
                        fill=_mix(BG, rgb, t), outline=None, z=z - 1e-6, deco=True))
    ball = dict(kind="oval", box=(cx - r, cy - r, cx + r, cy + r),
                fill=rgb, outline=None, z=z)
    if world_r is not None:
        ball["_rad"] = float(world_r)
    ops.append(ball)
    return ops


def _label_color(rgb, style=STYLE_BALL):
    """原子标签的颜色：亮球用深字，暗球用浅字，保证白氢球上也能看见 H。"""
    if style == STYLE_SPACE:
        return (240, 243, 250) if _luminance(rgb) < 0.35 else (18, 22, 30)
    lum = _luminance(rgb)
    return (18, 22, 30) if lum > 0.45 else (240, 243, 250)


def _luminance(rgb):
    r, g, b = (c / 255.0 for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _dash(p, fill, width, z, dash=6.0, gap=5.0):
    """把一条线切成虚线段（用于氢键）。"""
    x0, y0, x1, y1 = p
    dx, dy = x1 - x0, y1 - y0
    ln = math.hypot(dx, dy)
    if ln < 1e-6:
        return []
    ux, uy = dx / ln, dy / ln
    out = []
    t = 0.0
    while t < ln:
        t2 = min(ln, t + dash)
        out.append(dict(kind="line",
                        p=(x0 + ux * t, y0 + uy * t, x0 + ux * t2, y0 + uy * t2),
                        fill=fill, width=width, z=z))
        t = t2 + gap
    return out


# 标签模式：不显示 / 只看元素 / 只看序号 / 两者都看
LABEL_NONE = "none"
LABEL_ELEM = "elem"
LABEL_INDEX = "index"
LABEL_BOTH = "both"
LABEL_MODES = (LABEL_NONE, LABEL_ELEM, LABEL_INDEX, LABEL_BOTH)


def label_mode(show_labels):
    """把 True/False/字符串统一成四种模式之一。

    兼容老调用：show_labels=True 等于只看元素，False 等于不显示。
    """
    if isinstance(show_labels, str):
        s = show_labels.strip().lower()
        return s if s in LABEL_MODES else LABEL_NONE
    return LABEL_ELEM if show_labels else LABEL_NONE


def _label_text(mode, i, sym):
    if mode == LABEL_ELEM:
        return sym
    if mode == LABEL_INDEX:
        return str(i + 1)
    if mode == LABEL_BOTH:
        return "%s%d" % (sym, i + 1)
    return ""


def _glow_ops(cx, cy, r, z):
    """选中原子的外发光：三层由外到内加深的黄色圆盘，压在球下面。"""
    ops = []
    for k, (grow, t) in enumerate(((0.85, 0.10), (0.45, 0.17), (0.18, 0.26))):
        rr = r * (1.0 + grow) + 2.0
        ops.append(dict(kind="oval",
                        box=(cx - rr, cy - rr, cx + rr, cy + rr),
                        fill=_mix(BG, (255, 214, 64), t), outline=None, width=0,
                        z=z - 100.0 + k * 0.004,
                        # 深度缓冲里光晕要"贴在球所在的位置"参与遮挡判断，
                        # 否则它按 z-100 会被网格整片挡掉；它是装饰，不写深度。
                        _ztest=float(z), _nodepth=True))
    return ops


# ---------------------------------------------------------------- 三角网格
# 轨道/密度等值面：三角网格和球、棍走同一个深度缓冲（见 raster.render_ops）。
MESH_AMBIENT = 0.45           # 环境光
MESH_DIFFUSE = 0.70           # 漫反射系数（0.45 + 0.70 = 1.15 是亮度上限）
MESH_SCALE_MIN = 0.25         # 亮度下限：背光面也别糊成纯黑
MESH_SCALE_MAX = 1.15         # 亮度上限：正对光的那面留一点过曝层次
MESH_LIGHT = np.array([-0.35, 0.45, 0.82])   # 视空间光方向：左上前方
MESH_CLOSED_AGREE = 0.9       # 绕序一致度 ≥ 它才敢做背面剔除
MESH_DEFAULT_COLOR = (150, 160, 175)


def mesh_face_normals(vertices, faces):
    """每个三角的单位面法向（世界坐标）；退化面退回 (0,0,1)。"""
    p0, p1, p2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(n, axis=1)
    thin = ln < 1e-12
    if np.any(thin):
        n[thin] = (0.0, 0.0, 1.0)
        ln[thin] = 1.0
    return n / ln[:, None]


def mesh_is_closed(faces):
    """闭合网格：每条无向边刚好被两个三角共用。

    只有闭合网格才允许背面剔除（开放面剔掉背面会露出"内壁"）；
    判断是 O(M log M)，结果按 id(faces) 缓存在 _MESH_INFO 里，避免每帧重算。
    """
    if len(faces) < 4:
        return False
    e = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    e.sort(axis=1)
    key = e[:, 0] * (int(faces.max()) + 1) + e[:, 1]
    key.sort()
    if key.size % 2:
        return False
    return bool(np.all(key[0::2] == key[1::2])) and bool(np.all(key[0::2][1:] != key[0::2][:-1]))


_MESH_INFO = {}


def _mesh_closure(faces):
    """缓存的闭合性判断（GUI 每帧都会 build，别每次都排序 57k 条边）。"""
    key = (id(faces), faces.shape)
    got = _MESH_INFO.get(key)
    if got is None:
        if len(_MESH_INFO) > 64:
            _MESH_INFO.clear()
        got = mesh_is_closed(faces)
        _MESH_INFO[key] = got
    return got


def _mesh_outward(fnorm, vertices, faces):
    """判断绕序是朝外还是朝内：面法向和"形心 → 面心"的一致度。

    返回 (sign, 一致度)。sign=+1 表示按当前绕序算出的法向朝外。
    只对近似星形（等值面基本都满足）成立，所以一致度低于 0.9 时不做剔除。
    """
    centre = vertices.mean(axis=0)
    radial = vertices[faces].mean(axis=1) - centre
    dot = np.einsum("ij,ij->i", fnorm, radial)
    live = np.abs(radial).sum(axis=1) > 1e-9
    if not np.any(live):
        return 1.0, 0.0
    frac = float(np.mean(dot[live] > 0.0))
    return (1.0 if frac >= 0.5 else -1.0), max(frac, 1.0 - frac)


def _mesh_stride_value(v):
    """mesh_stride / lod 归一化：整数=每 N 个三角取一个，0<v≤1=保留比例。"""
    if v is None:
        return 1
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 1
    if v <= 0:
        return 1
    if v < 1.0:
        return max(1, int(round(1.0 / v)))
    return max(1, int(round(v)))


def _mesh_ops(meshes, cam, w, h, rmol, stride):
    """把 meshes 列表变成 kind="mesh" 的批量图元（每个网格一条）。

    网格项：{"vertices": (N,3) Å, "faces": (M,3) int, "normals": (N,3) 或 None,
            "color": (r,g,b), "opacity": 1.0, "cull": None/True/False}
    返回 (ops, 三角总数)。
    """
    out = []
    total = 0
    if not meshes:
        return out, total
    light = MESH_LIGHT / float(np.linalg.norm(MESH_LIGHT))
    R = cam.rotation()
    dist = max(float(cam.dist), max(float(rmol), 1.0) * 2.0)
    for m in meshes:
        if not m:
            continue
        try:
            verts = np.asarray(m.get("vertices"), dtype=float).reshape(-1, 3)
            faces = np.asarray(m.get("faces"), dtype=np.int64).reshape(-1, 3)
        except (TypeError, ValueError):
            continue
        if len(verts) < 3 or len(faces) == 0 or not np.isfinite(verts).all():
            continue
        ok = ((faces >= 0) & (faces < len(verts))).all(axis=1)
        if not ok.all():
            faces = faces[ok]
        if stride > 1 and len(faces) > 1:
            faces = faces[::stride]
        if len(faces) == 0:
            continue

        sx, sy, z, _f, _base = _project_xyz(verts, cam, w, h, rmol)
        fnorm = mesh_face_normals(verts, faces)          # 世界坐标
        fn_view = fnorm @ R.T                            # 视空间
        sign, agree = _mesh_outward(fnorm, verts, faces)
        opacity = m.get("opacity", 1.0)
        opacity = 1.0 if opacity is None else max(0.0, min(1.0, float(opacity)))
        cull = m.get("cull")
        if cull is None:
            cull = (opacity >= 0.999 and agree >= MESH_CLOSED_AGREE
                    and _mesh_closure(faces))
        if cull:
            front = (sign * fn_view[:, 2]) > 0.0
            if not front.all():
                faces = faces[front]
                fn_view = fn_view[front]
                if len(faces) == 0:
                    continue

        # 光照：ambient + diffuse·|n·L|（两面都点亮的 abs，网格没有"内壁"问题）
        shade_f = np.clip(MESH_AMBIENT + MESH_DIFFUSE * np.abs(fn_view @ light),
                          MESH_SCALE_MIN, MESH_SCALE_MAX).astype(np.float32)
        nrm = m.get("normals")
        shade_v = None
        gloss = None
        if nrm is not None:
            try:
                nrm = np.asarray(nrm, dtype=float).reshape(-1, 3)
            except (TypeError, ValueError):
                nrm = None
            if nrm is not None and len(nrm) == len(verts) and np.isfinite(nrm).all():
                nv = nrm @ R.T
                ln = np.linalg.norm(nv, axis=1)
                nv = nv / np.maximum(ln, 1e-12)[:, None]
                shade_v = np.clip(MESH_AMBIENT + MESH_DIFFUSE * np.abs(nv @ light),
                                  MESH_SCALE_MIN, MESH_SCALE_MAX).astype(np.float32)
                if m.get("material") == "orbital":
                    # Two-sided view-space key, softbox reflection and grazing light.
                    normal = nv * np.where(nv[:, 2:] < 0, -1., 1.)
                    nz = np.clip(normal[:, 2], 0., 1.)
                    key = np.maximum(0., normal @ light)
                    shade_v = (.55 + .55 * key + .12 * nz).astype(np.float32)
                    half = light + np.array([0., 0., 1.])
                    half /= np.linalg.norm(half)
                    spec = np.clip(normal @ half, 0., 1.) ** 32
                    gloss = (.83 * spec + .36 * (1. - nz) ** 3).astype(np.float32)

        color = m.get("color", MESH_DEFAULT_COLOR)
        try:
            color = tuple(_clamp(c) for c in tuple(color)[:3])
        except (TypeError, ValueError):
            color = MESH_DEFAULT_COLOR
        if len(color) != 3:
            color = MESH_DEFAULT_COLOR

        # z 只用于 ops 排序：
        #   不透明网格 -> 排在最前（谁近谁远由深度缓冲决定，顺序无所谓）；
        #   半透明网格 -> 排在最后，必须在所有不透明几何之后画，
        #                 否则它会先铺好颜色，后面的原子再把颜色盖掉，
        #                 看起来就像原子浮在表面前面。
        if len(z):
            order_z = (float(np.min(z)) - 1e6) if opacity >= 0.999 \
                else (float(np.max(z)) + 1e6)
        else:
            order_z = 0.0
        op = dict(kind="mesh",
                  sx=sx.astype(np.float32), sy=sy.astype(np.float32),
                  vz=z.astype(np.float32),       # 每顶点世界深度（Å）
                  tris=faces.astype(np.int32),
                  color=color, opacity=opacity,
                  flat=shade_v is None,
                  shade=shade_v, gloss=gloss,
                  tri_shade=(None if shade_v is not None else shade_f),
                  _dist=dist,                    # 透视距离，raster 换算 1/denom
                  _cull=bool(cull),
                  z=order_z)                     # 只用于 ops 排序
        out.append(op)
        total += len(faces)
    return out, total


class _EmptyMol(object):
    """纯网格场景（没有原子）时的空分子替身：build 里所有原子循环都空转。"""

    atoms = ()
    bonds = ()

    def n_atoms(self):
        return 0

    def coords(self):
        return np.zeros((0, 3))

    def radius(self):
        return 1.0


def build(mol, cam, w, h, style=STYLE_BALL, show_labels=False,
          selection=(), show_cell=False, hbonds=(), quality=1.0,
          meshes=None, mesh_stride=1, lod=None, hidden=()):
    """生成绘制指令列表，已按深度从远到近排序。

    每个指令是 dict：
      oval: box=(x0,y0,x1,y1), fill=(r,g,b), outline=(r,g,b)|None, width
      line: p=(x0,y0,x1,y1), fill, width
      text: p=(x,y), text, fill, size
      mesh: sx/sy（屏幕坐标）, vz（每顶点深度）, tris, color, opacity,
            shade（逐顶点亮度）或 tri_shade（逐面亮度）

    meshes 为 None/空 时行为与旧版完全一致（连附加的深度提示字段都不写），
    保证无网格的离屏渲染逐像素不变。meshes 非空时，raster 会走统一深度缓冲：
    球/棍/网格互相正确遮挡。mesh_stride（或 lod）>1 时按 N 抽 1 降三角数，
    0<lod<1 表示保留比例，用于拖动等降级场景。

    hidden 里的原子不画（球、键、氢键、标签、选中圈都不画），但投影数组仍按
    原序号给出，调用方拿 meta 做拾取时可以自己决定要不要跳过这些原子。这只是
    显示层的过滤，不改分子本身，保存/导出仍然是全部原子。
    """
    if mol is None:
        mol = _EmptyMol()      # 只有网格、没有分子（导出等值面图时就是这种）
    sx, sy, z, f, base = project(mol, cam, w, h)
    ops = []
    n = mol.n_atoms()
    hints = bool(meshes)
    hid = set(int(i) for i in (hidden or ()) if 0 <= int(i) < n)

    bond_w = max(2.0, 2.0 * STICK_R * base)

    col = [elements.color(a.sym) for a in mol.atoms]
    rad = [base_radius(a.sym, style) for a in mol.atoms]


    orders = getattr(mol, "bond_orders", None) or {}
    for (i, j) in mol.bonds:
        if i in hid or j in hid:
            continue
        zi, zj = z[i], z[j]
        mx = (sx[i] + sx[j]) * 0.5
        my = (sy[i] + sy[j]) * 0.5
        fm = (f[i] + f[j]) * 0.5
        # 淡出极远的键，减少视觉噪声
        shade = 1.0
        a, b = (dict(kind="line", p=(sx[i], sy[i], mx, my),
                     fill=_scale_color(col[i], shade), width=bond_w * fm,
                     z=(zi + zj) * 0.5 - 1e-3),
                dict(kind="line", p=(mx, my, sx[j], sy[j]),
                     fill=_scale_color(col[j], shade), width=bond_w * fm,
                     z=(zi + zj) * 0.5 - 1e-3))
        if hints:
            # 棍是圆柱：两端的深度分别给出，raster 沿杆做线性插值才能和网格比远近
            a["_za"], a["_zb"] = float(zi), float((zi + zj) * 0.5)
            b["_za"], b["_zb"] = float((zi + zj) * 0.5), float(zj)
        # Read explicit model orders only. Distance-inferred connectivity has none.
        # Spacefill keeps the original single connector behind its VDW spheres.
        order = orders.get((min(i, j), max(i, j)), 1)
        if style == STYLE_SPACE or order not in (2, 3):
            ops.extend((a, b))
            continue
        dx, dy = sx[j] - sx[i], sy[j] - sy[i]
        visible_length = math.hypot(dx, dy)
        if visible_length < 1.0:
            # A bond exactly down the sight line has no projected normal.
            ops.extend((a, b))
            continue
        nx, ny = -dy / visible_length, dx / visible_length
        # Keep strands attached at stick-sized atom caps. Limit separation for
        # foreshortened views so they converge smoothly rather than sprouting
        # conspicuous sideways ticks as the bond turns end-on.
        gap_ratio = 0.56 if style == STYLE_STICK else 0.95
        spacing = min(max(2.4, gap_ratio * bond_w * fm), 0.18 * visible_length)
        strand_w = max(1.0, bond_w * fm * (0.34 if style == STYLE_STICK else 0.46))
        # End spacings follow perspective; e.g. a near and a far atom at
        # different depths. The midpoint is exactly shared by the colored halves.
        for strand in range(int(order)):
            off = (strand - (order - 1) * 0.5) * spacing
            di, dj = off * f[i] / fm, off * f[j] / fm
            pa = (sx[i] + nx * di, sy[i] + ny * di)
            pm = (mx + nx * off, my + ny * off)
            pb = (sx[j] + nx * dj, sy[j] + ny * dj)
            ops.append(dict(a, p=pa + pm, width=strand_w))
            ops.append(dict(b, p=pm + pb, width=strand_w))

    # 氢键：画在最底层、淡青色虚线，避免干扰成键的实线
    for (oi, hi, _d) in hbonds:
        if 0 <= oi < n and 0 <= hi < n and oi not in hid and hi not in hid:
            ops.extend(_dash((sx[oi], sy[oi], sx[hi], sy[hi]),
                             fill=(126, 176, 222), width=max(1.0, 0.055 * base),
                             z=min(z[oi], z[hi]) - 0.5))

    # 拖动时（quality<0.7）不画羽化圈：少 2/3 的球面图元，Tk 重绘快一倍多，
    # 松手后的静止帧仍然走完整版本（Tk 或离屏光栅化）。
    rings = quality >= 0.7
    selset = set(i for i in selection if 0 <= i < n and i not in hid)
    for i in range(n):
        if i in hid:
            continue
        r = rad[i] * base * f[i]
        # 选中球先垫一圈黄光：白/灰球没法"提亮"，靠光晕才看得出来
        if i in selset:
            ops.extend(_glow_ops(sx[i], sy[i], r, z[i]))
        ops.extend(_ball_ops(sx[i], sy[i], r, col[i], z[i], rings=rings,
                             world_r=(rad[i] if hints else None)))

    # 选中：一圈亮黄 + 一圈淡黄光晕，暗背景上比单细线显眼得多
    for i in selection:
        if 0 <= i < n and i not in hid:
            r = rad[i] * base * f[i]
            # 注意别用 col 当循环变量：它会盖掉上面的逐原子颜色表，
            # 开了标签再选中原子就会 TypeError（旧版真踩过这个坑）。
            for grow, ring_col, wd, dz in ((7.0, _mix(BG, (255, 214, 64), 0.38), 2.0, 0.9),
                                           (2.5, (255, 214, 64), 2.6, 1.0)):
                rr = r + grow
                ring = dict(kind="oval",
                            box=(sx[i] - rr, sy[i] - rr, sx[i] + rr, sy[i] + rr),
                            fill=None, outline=ring_col, width=wd, z=z[i] + dz)
                if hints:
                    ring["_ztest"] = float(z[i])   # 线圈跟着球，不跟着 z+dz
                    ring["_nodepth"] = True
                ops.append(ring)

    mode = label_mode(show_labels)
    if mode != LABEL_NONE:
        both = mode == LABEL_BOTH
        for i in range(n):
            if i in hid:
                continue
            r = rad[i] * base * f[i]
            # 标签压在球心（旧版往右偏 0.9 倍半径，看起来像挂在球的右下角）
            ops.append(dict(kind="text", p=(sx[i], sy[i]),
                            text=_label_text(mode, i, mol.atoms[i].sym),
                            # 白氢球上写白字等于没写：按球色亮度自动换成深色字
                            fill=_label_color(col[i], style),
                            # 「元素+序号」比单元素长一倍，字稍微收小一点才不糊成一团
                            size=max(8, min(12 if both else 13,
                                            int(round(r * (0.62 if both else 0.85))))),
                            z=z[i] + 2.0))

    # 网格在最后追加：它的 ops 带 z=极小值，排序后自然落在最前面。
    # 它和球/棍的先后没关系——谁遮谁由 raster 的统一深度缓冲决定。
    mesh_ops = []
    n_tris = 0
    if meshes:
        stride = _mesh_stride_value(mesh_stride)
        if lod is not None and int(stride) <= 1:
            stride = _mesh_stride_value(lod)
        mesh_ops, n_tris = _mesh_ops(meshes, cam, w, h, mol.radius(), stride)
        if any(mesh.get("gloss") is not None for mesh in mesh_ops):
            for atom in ops:
                if atom.get("_rad"):
                    atom["_studio"] = True
        ops.extend(mesh_ops)

    ops.sort(key=lambda o: o["z"])
    meta = dict(sx=sx, sy=sy, z=z, f=f, base=base,
                radius=np.array([rad[i] * base * f[i] for i in range(n)]) if n else np.zeros(0),
                meshes=len(mesh_ops), triangles=int(n_tris))
    return ops, meta
