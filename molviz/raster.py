# -*- coding: utf-8 -*-
"""把 render.build 的绘制指令离屏光栅化成 PNG（用于导出图片、也用于无窗口自测）。"""

import struct
import zlib

import numpy as np


def _chunk(tag, data):
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def png_bytes(img):
    """把 (h, w, 3) uint8 数组编码成 PNG 字节串（不落盘，给 GUI 直接贴图用）。"""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    png = b"\x89PNG\r\n\x1a\n"
    png += _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(raw, 6))
    png += _chunk(b"IEND", b"")
    return png


def ppm_bytes(img):
    """PPM(P6) 字节串：Tk 能直接读，省掉 PNG 的 zlib 压缩（约省 8~10 ms）。"""
    h, w, _ = img.shape
    return b"P6\n%d %d\n255\n" % (w, h) + img.tobytes()


def write_png(path, img):
    with open(path, "wb") as fh:
        fh.write(png_bytes(img))


def _blend(canvas, mask, color, alpha=1.0):
    sub = canvas[mask]
    if sub.size == 0:
        return
    col = np.array(color, dtype=float)
    if alpha >= 0.999:
        canvas[mask] = col.astype(np.uint8)
    else:
        canvas[mask] = (sub * (1 - alpha) + col * alpha).astype(np.uint8)


def _oval(canvas, box, fill, outline, width, ss):
    """画椭圆；outline 的粗细按像素算（width 是屏幕像素，内部按 ss 放大）。"""
    h, w, _ = canvas.shape
    x0, y0, x1, y1 = [v * ss for v in box]
    ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    ix1, iy1 = min(w - 1, int(np.ceil(x1))), min(h - 1, int(np.ceil(y1)))
    if ix1 < ix0 or iy1 < iy0:
        return
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = max((x1 - x0) / 2.0, 0.5), max((y1 - y0) / 2.0, 0.5)
    # 用一维广播代替 meshgrid：少两次全尺寸临时数组，float32 够用
    dx = (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5) - np.float32(cx)
    dy = (np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5) - np.float32(cy)
    q = (dx[None, :] / np.float32(rx)) ** 2 + (dy[:, None] / np.float32(ry)) ** 2
    region = canvas[iy0:iy1 + 1, ix0:ix1 + 1].astype(np.float32)
    rmin = max(min(rx, ry), 0.6)
    if fill is not None:
        # 边缘 1 像素做覆盖率羽化，避免锯齿
        cov = np.clip(0.5 + (1.0 - q) * rmin * 0.5, 0.0, 1.0)[..., None]
        region = region * (1.0 - cov) + np.asarray(fill, dtype=np.float32) * cov
    if outline is not None:
        lw = max(1.0, float(width or 1) * ss)
        iax = max(rx - lw, 0.5)
        iay = max(ry - lw, 0.5)
        inner = (dx[None, :] / np.float32(iax)) ** 2 + (dy[:, None] / np.float32(iay)) ** 2
        ring = np.clip((q <= 1.0).astype(np.float32) - (inner <= 1.0).astype(np.float32), 0.0, 1.0)[..., None]
        region = region * (1.0 - ring) + np.asarray(outline, dtype=np.float32) * ring
    np.clip(region, 0, 255, out=region)
    canvas[iy0:iy1 + 1, ix0:ix1 + 1] = region.astype(np.uint8)


def _line(canvas, p, fill, width, ss):
    h, w, _ = canvas.shape
    x0, y0, x1, y1 = [v * ss for v in p]
    half = max(0.6, width * ss / 2.0)
    ix0 = max(0, int(np.floor(min(x0, x1) - half - 1)))
    ix1 = min(w - 1, int(np.ceil(max(x0, x1) + half + 1)))
    iy0 = max(0, int(np.floor(min(y0, y1) - half - 1)))
    iy1 = min(h - 1, int(np.ceil(max(y0, y1) + half + 1)))
    if ix1 < ix0 or iy1 < iy0:
        return
    gx = (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5)[None, :]
    gy = (np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5)[:, None]
    dx, dy = np.float32(x1 - x0), np.float32(y1 - y0)
    ln2 = dx * dx + dy * dy
    if ln2 < 1e-6:
        t = np.zeros((iy1 - iy0 + 1, ix1 - ix0 + 1), dtype=np.float32)
    else:
        t = np.clip(((gx - np.float32(x0)) * dx + (gy - np.float32(y0)) * dy) / ln2, 0.0, 1.0)
    d = np.sqrt((gx - (np.float32(x0) + t * dx)) ** 2 + (gy - (np.float32(y0) + t * dy)) ** 2)
    cov = np.clip(half - d + 0.5, 0.0, 1.0)[..., None]
    region = canvas[iy0:iy1 + 1, ix0:ix1 + 1].astype(np.float32)
    region = region * (1.0 - cov) + np.asarray(fill, dtype=np.float32) * cov
    np.clip(region, 0, 255, out=region)
    canvas[iy0:iy1 + 1, ix0:ix1 + 1] = region.astype(np.uint8)


def _downsample(canvas, ss):
    """降采样：按 ss 步长取切片累加再整除，比 reshape+float mean 快 5 倍（差异 ≤1 灰阶）。"""
    acc = canvas[0::ss, 0::ss].astype(np.uint16)
    for i in range(ss):
        for j in range(ss):
            if i or j:
                acc += canvas[i::ss, j::ss]
    return (acc // (ss * ss)).astype(np.uint8)


def render_ops(ops, width, height, bg=(16, 18, 23), ss=3):
    """把绘制指令光栅化成 (h, w, 3) uint8。

    没有网格时走旧的画家算法路径（逐像素与旧版一致）；
    一旦出现 kind="mesh" 就切到统一深度缓冲，球/棍/网格互相正确遮挡。
    """
    for o in ops:
        if o.get("kind") == "mesh":
            return _render_depth(ops, width, height, bg, ss)
    return _render_painter(ops, width, height, bg, ss)


def _render_painter(ops, width, height, bg=(16, 18, 23), ss=3):
    canvas = np.empty((height * ss, width * ss, 3), dtype=np.uint8)
    canvas[:, :] = np.array(bg, dtype=np.uint8)
    for o in ops:
        # 超采样本身就有抗锯齿，Tk 用的羽化圈在这里既慢又多余
        if ss > 1 and o.get("deco"):
            continue
        k = o.get("kind")
        if k == "oval":
            _oval(canvas, o["box"], o.get("fill"), o.get("outline"),
                  o.get("width", 1), ss)
        elif k == "line":
            _line(canvas, o["p"], o["fill"], max(1.0, o.get("width", 1.0)), ss)
    return _downsample(canvas, ss)


# ------------------------------------------------------------ 统一深度缓冲
# 深度用 1/denom 表达（denom 和投影里的完全一致），越大越近。
# 好处：1/w 在屏幕空间里是线性的，三角、圆柱杆的深度可以直接插值，
# 而且球面/网格/棍能直接比数值，不用来回换算世界坐标。
_MESH_BUDGET = 500000      # 单批候选像素上限（临时数组 ~20 MB 以内）


def _invw(z, dist):
    """世界深度 → 1/denom（越大越近）。dist 为投影用的相机距离。"""
    return 1.0 / np.maximum(dist - np.asarray(z, dtype=np.float32), dist * 0.55)


def _put(region, dep_reg, cov, rgb, invw, write_depth):
    """按覆盖率 cov 把颜色混进 region，并做深度测试/写深度。

    region/dep_reg 都是 canvas 的切片视图，这里直接写穿到原图。
    """
    mask = (cov > 0.002) & (invw > dep_reg)
    if not mask.any():
        return
    a = cov[mask][:, None]
    col = np.asarray(rgb, dtype=np.float32)
    if col.ndim == 3:
        col = col[mask]
    sub = region[mask]
    region[mask] = sub * (1.0 - a) + col * a
    if write_depth:
        if np.ndim(invw):
            dep_reg[mask] = np.broadcast_to(invw, dep_reg.shape)[mask]
        else:
            dep_reg[mask] = invw


def _oval_depth(canvas, dep, o, ss, dist):
    """深度缓冲版 _oval：小球按球面算逐像素深度（不是平面圆片）。"""
    h, w, _ = canvas.shape
    x0, y0, x1, y1 = [v * ss for v in o["box"]]
    ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    ix1, iy1 = min(w - 1, int(np.ceil(x1))), min(h - 1, int(np.ceil(y1)))
    if ix1 < ix0 or iy1 < iy0:
        return
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = max((x1 - x0) / 2.0, 0.5), max((y1 - y0) / 2.0, 0.5)
    dx = (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5) - np.float32(cx)
    dy = (np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5) - np.float32(cy)
    q = (dx[None, :] / np.float32(rx)) ** 2 + (dy[:, None] / np.float32(ry)) ** 2
    region = canvas[iy0:iy1 + 1, ix0:ix1 + 1].astype(np.float32)
    dep_reg = dep[iy0:iy1 + 1, ix0:ix1 + 1]

    ztest = o.get("_ztest")
    if ztest is None:
        ztest = o.get("z", 0.0)
    write_depth = not o.get("_nodepth", False)
    rad_w = o.get("_rad")
    if rad_w:
        # 球面：像素到球心的距离换算成 Å，再补 sqrt(r²-d²) 的隆起
        ratio2 = np.clip((dx[None, :] ** 2 + dy[:, None] ** 2)
                         / np.float32(rx * rx), 0.0, 1.0)
        z_pix = np.float32(ztest) + np.sqrt(1.0 - ratio2) * np.float32(rad_w)
        invw = _invw(z_pix, dist)
    else:
        invw = float(_invw(ztest, dist))

    rmin = max(min(rx, ry), 0.6)
    if o.get("fill") is not None:
        cov = np.clip(0.5 + (1.0 - q) * rmin * 0.5, 0.0, 1.0)
        fill = o["fill"]
        if rad_w and o.get("_studio"):
            nx, ny = dx[None, :] / rx, dy[:, None] / ry
            nz = np.sqrt(1.0 - ratio2)
            key = np.clip(-.43*nx - .61*ny + .66*nz, 0, 1)
            spec = np.clip(-.23*nx - .34*ny + .912*nz, 0, 1)**42
            base = np.asarray(fill, dtype=np.float32)
            fill = base * (.42 + .59*key)[..., None]
            fill += (255 - fill) * (.73*spec + .25*(1 - nz)**3)[..., None]
        _put(region, dep_reg, cov, fill, invw, write_depth)
    if o.get("outline") is not None:
        lw = max(1.0, float(o.get("width") or 1) * ss)
        iax = max(rx - lw, 0.5)
        iay = max(ry - lw, 0.5)
        inner = (dx[None, :] / np.float32(iax)) ** 2 + (dy[:, None] / np.float32(iay)) ** 2
        cov = np.clip((q <= 1.0).astype(np.float32) - (inner <= 1.0).astype(np.float32),
                      0.0, 1.0)
        _put(region, dep_reg, cov, o["outline"], invw, write_depth)
    np.clip(region, 0, 255, out=region)
    canvas[iy0:iy1 + 1, ix0:ix1 + 1] = region.astype(np.uint8)


def _line_depth(canvas, dep, o, ss, dist):
    """深度缓冲版 _line：棍是圆柱，沿杆按端点深度线性插值。"""
    h, w, _ = canvas.shape
    x0, y0, x1, y1 = [v * ss for v in o["p"]]
    half = max(0.6, max(1.0, o.get("width", 1.0)) * ss / 2.0)
    ix0 = max(0, int(np.floor(min(x0, x1) - half - 1)))
    ix1 = min(w - 1, int(np.ceil(max(x0, x1) + half + 1)))
    iy0 = max(0, int(np.floor(min(y0, y1) - half - 1)))
    iy1 = min(h - 1, int(np.ceil(max(y0, y1) + half + 1)))
    if ix1 < ix0 or iy1 < iy0:
        return
    gx = (np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5)[None, :]
    gy = (np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5)[:, None]
    dx, dy = np.float32(x1 - x0), np.float32(y1 - y0)
    ln2 = dx * dx + dy * dy
    if ln2 < 1e-6:
        t = np.zeros((iy1 - iy0 + 1, ix1 - ix0 + 1), dtype=np.float32)
    else:
        t = np.clip(((gx - np.float32(x0)) * dx + (gy - np.float32(y0)) * dy) / ln2,
                    0.0, 1.0)
    d = np.sqrt((gx - (np.float32(x0) + t * dx)) ** 2
                + (gy - (np.float32(y0) + t * dy)) ** 2)
    cov = np.clip(half - d + 0.5, 0.0, 1.0)
    za = o.get("_za")
    zb = o.get("_zb")
    if za is None or zb is None:
        invw = float(_invw(o.get("z", 0.0), dist))
    else:
        invw = _invw(np.float32(za) + t * np.float32(zb - za), dist)
    region = canvas[iy0:iy1 + 1, ix0:ix1 + 1].astype(np.float32)
    _put(region, dep[iy0:iy1 + 1, ix0:ix1 + 1], cov, o["fill"], invw,
         not o.get("_nodepth", False))
    np.clip(region, 0, 255, out=region)
    canvas[iy0:iy1 + 1, ix0:ix1 + 1] = region.astype(np.uint8)


def _mesh_depth(canvas, dep, o, ss, dist):
    """把一批三角网格光栅化进统一深度缓冲。

    向量化做法：每个三角先算屏幕包围盒，再用 np.repeat 把"三角 × 候选像素"
    一次性展开成扁平数组，重心坐标/边缘覆盖率/深度全部整批复算，
    最后一次性 scatter 写入。三角按"远→近"排好序，所以同像素多次写入时
    后写的更近，天然等于最近者胜（不用逐像素比较历史值）。
    """
    tris = np.asarray(o["tris"], dtype=np.int64)
    if len(tris) == 0:
        return
    H, W, _ = canvas.shape
    vx = np.asarray(o["sx"], dtype=np.float32) * np.float32(ss)
    vy = np.asarray(o["sy"], dtype=np.float32) * np.float32(ss)
    vz = np.asarray(o["vz"], dtype=np.float32)
    iwv = _invw(vz, float(o.get("_dist") or dist))
    opacity = float(o.get("opacity", 1.0))
    color = np.asarray(o.get("color", (150, 160, 175)), dtype=np.float32)
    flat = bool(o.get("flat"))
    shade_v = o.get("shade")
    shade_t = o.get("tri_shade")

    # 远→近排序保证"后写者更近"
    order = np.argsort(vz[tris].mean(axis=1), kind="stable")
    if not np.all(order == np.arange(len(order))):
        tris = tris[order]
        if shade_t is not None:
            shade_t = np.asarray(shade_t, dtype=np.float32)[order]
    if shade_v is not None:
        shade_v = np.asarray(shade_v, dtype=np.float32)

    x0, x1, x2 = vx[tris[:, 0]], vx[tris[:, 1]], vx[tris[:, 2]]
    y0, y1, y2 = vy[tris[:, 0]], vy[tris[:, 1]], vy[tris[:, 2]]
    area = (x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2)
    keep = np.abs(area) > 1e-8
    if not keep.all():
        tris, x0, x1, x2, y0, y1, y2, area = (a[keep] for a in
                                              (tris, x0, x1, x2, y0, y1, y2, area))
        if shade_t is not None:
            shade_t = shade_t[keep]
        if len(tris) == 0:
            return

    # 包围盒（外扩 1 像素留给边缘羽化），裁到画布内
    bx0 = np.floor(np.minimum(np.minimum(x0, x1), x2) - 1.0)
    bx1 = np.ceil(np.maximum(np.maximum(x0, x1), x2) + 1.0)
    by0 = np.floor(np.minimum(np.minimum(y0, y1), y2) - 1.0)
    by1 = np.ceil(np.maximum(np.maximum(y0, y1), y2) + 1.0)
    bx0 = np.clip(bx0, 0, W - 1).astype(np.int64)
    bx1 = np.clip(bx1, 0, W - 1).astype(np.int64)
    by0 = np.clip(by0, 0, H - 1).astype(np.int64)
    by1 = np.clip(by1, 0, H - 1).astype(np.int64)
    bw = np.maximum(bx1 - bx0 + 1, 0)
    bh = np.maximum(by1 - by0 + 1, 0)
    counts = bw * bh
    if not np.any(counts):
        return

    # 三条边在像素空间的长度：把重心坐标换算成"到边的像素距离"
    l01 = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) + np.float32(1e-6)
    l12 = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) + np.float32(1e-6)
    l20 = np.sqrt((x0 - x2) ** 2 + (y0 - y2) ** 2) + np.float32(1e-6)
    aabs = np.abs(area) + np.float32(1e-12)
    iw0, iw1, iw2 = iwv[tris[:, 0]], iwv[tris[:, 1]], iwv[tris[:, 2]]
    # 三角内的深度必须落在三个顶点的深度之间：细长三角的重心插值会被
    # 除以极小的面积放大，算出离谱的深度，抢走像素后又把身后真正的表面
    # 挡在深度测试外，留下一条 1 像素的暗线。后面统一夹到这个区间。
    iwlo = np.minimum(np.minimum(iw0, iw1), iw2)
    iwhi = np.maximum(np.maximum(iw0, iw1), iw2)

    canvas_flat = canvas.reshape(-1, 3)
    dep_flat = dep.reshape(-1)
    # 半透明网格另记一份"本网格已经盖住"的深度，和统一深度缓冲分开：
    #   * 不写统一缓冲：透明面不该把网格里侧的分子挡掉；
    #   * 每个像素只合成最近的一层：前后两层表面叠在一起，共边的相邻三角
    #     还会各混一次，画面就会变成一张格子网。
    dep_t = None
    if opacity < 0.999:
        dep_t = np.full(H * W, -np.inf, dtype=np.float32)
    cum = np.cumsum(counts)

    start_tri = 0
    n_tri = len(counts)
    while start_tri < n_tri:
        base = cum[start_tri - 1] if start_tri else 0
        end_tri = int(np.searchsorted(cum, base + _MESH_BUDGET, side="right"))
        end_tri = max(end_tri, start_tri + 1)
        end_tri = min(end_tri, n_tri)
        cnt = counts[start_tri:end_tri]
        tot = int(cnt.sum())
        if tot:
            off = np.cumsum(cnt) - cnt
            idx_l = np.repeat(np.arange(end_tri - start_tri), cnt)
            tri_i = idx_l + start_tri
            loc = np.arange(tot, dtype=np.int64) - off[idx_l]
            bw_c = bw[tri_i]
            px = bx0[tri_i] + loc % bw_c
            py = by0[tri_i] + loc // bw_c

            X = px.astype(np.float32) + np.float32(0.5)
            Y = py.astype(np.float32) + np.float32(0.5)
            aa = area[tri_i]
            xa, xb, xc = x0[tri_i], x1[tri_i], x2[tri_i]
            ya, yb, yc = y0[tri_i], y1[tri_i], y2[tri_i]
            l0 = ((yb - yc) * (X - xc) + (xc - xb) * (Y - yc)) / aa
            l1 = ((yc - ya) * (X - xc) + (xa - xc) * (Y - yc)) / aa
            l2 = np.float32(1.0) - l0 - l1

            # 覆盖率：以"像素中心到最近边的有符号距离 + 0.5 px"为准。
            # 注意必须用有符号距离：共边处相邻三角各有 ~0.5 的覆盖率，
            # 若都按半透明混合，边界上就会渗出一圈背景色（黑缝）。
            s0 = l0 * aabs[tri_i] / l12[tri_i]
            s1 = l1 * aabs[tri_i] / l20[tri_i]
            s2 = l2 * aabs[tri_i] / l01[tri_i]
            smin = np.minimum(np.minimum(s0, s1), s2)
            cov = np.clip(np.float32(0.5) + smin, 0.0, 1.0)

            if not np.any(cov > 0.002):
                start_tri = end_tri
                continue
            iw = l0 * iw0[tri_i] + l1 * iw1[tri_i] + l2 * iw2[tri_i]
            iw = np.clip(iw, iwlo[tri_i], iwhi[tri_i])
            pix = py * W + px
            test = dep_flat[pix]
            if dep_t is not None:
                test = np.maximum(test, dep_t[pix])
            ok = (cov > 0.002) & (iw > test)
            if ok.any():
                p = pix[ok]
                cv = cov[ok]
                if flat:
                    sh = shade_t[tri_i][ok]
                elif shade_v is not None:
                    # 注意 tri_i 是"整批候选"的三角号，shade_v 要按 ok 过滤后的
                    # 三角号取，否则长度对不上（一行候选 vs 通过测试的那部分）。
                    ti_ok = tri_i[ok]
                    sh = (l0[ok] * shade_v[tris[ti_ok, 0]]
                          + l1[ok] * shade_v[tris[ti_ok, 1]]
                          + l2[ok] * shade_v[tris[ti_ok, 2]])
                else:
                    sh = np.float32(1.0)
                rgb = color[None, :] * np.asarray(sh, dtype=np.float32)[:, None]
                gloss = o.get("gloss")
                if gloss is not None and not flat and shade_v is not None:
                    reflection = (l0[ok] * gloss[tris[ti_ok, 0]]
                                  + l1[ok] * gloss[tris[ti_ok, 1]]
                                  + l2[ok] * gloss[tris[ti_ok, 2]])
                    rgb += (255.0 - rgb) * reflection[:, None]
                col = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
                if opacity >= 0.999:
                    # 不透明：覆盖率 ≥0.5 说明像素中心落在面内，直接盖色不做混合，
                    # 这样相邻三角不会互相"透出"背景；<0.5 的只在外缘做羽化。
                    solid = cv >= 0.5
                    if solid.any():
                        canvas_flat[p[solid]] = col[solid]
                    soft = ~solid
                    if soft.any():
                        a = cv[soft][:, None]
                        sub = canvas_flat[p[soft]].astype(np.float32)
                        canvas_flat[p[soft]] = (sub * (1.0 - a) + col[soft] * a).astype(np.uint8)
                    # 只有"像素中心确实落在面内"的写入才占深度：半覆盖的羽化像素
                    # 若也写深度，细碎三角会把身后完整的表面挡掉（还是那条暗线）。
                    if solid.any():
                        dep_flat[p[solid]] = iw[ok][solid]
                else:
                    # 半透明：覆盖率 ≥0.5 的像素按整片 opacity 合成一次并占住
                    # dep_t（共边的相邻三角因此只有一个能上色，不会叠成格子网）；
                    # 外缘羽化像素按 覆盖率×opacity 叠，不占 dep_t。
                    hard = cv >= 0.5
                    if hard.any():
                        a = np.float32(opacity)
                        sub = canvas_flat[p[hard]].astype(np.float32)
                        canvas_flat[p[hard]] = (sub * (1.0 - a)
                                               + col[hard] * a).astype(np.uint8)
                        dep_t[p[hard]] = iw[ok][hard]
                    soft = ~hard
                    if soft.any():
                        a = (cv[soft] * opacity)[:, None]
                        sub = canvas_flat[p[soft]].astype(np.float32)
                        canvas_flat[p[soft]] = (sub * (1.0 - a)
                                                + col[soft] * a).astype(np.uint8)
        start_tri = end_tri


def _render_depth(ops, width, height, bg=(16, 18, 23), ss=3):
    """统一深度缓冲渲染：球用球面深度、棍用沿杆插值、网格用三角插值。

    ops 仍然是"从远到近"排过序的（画家算法），这里再叠一层深度测试：
    只有比已写入的像素更近才覆盖。文字旧版就不光栅化，这里同样跳过。
    """
    H, W = height * ss, width * ss
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:, :] = np.array(bg, dtype=np.uint8)
    dep = np.full((H, W), -np.inf, dtype=np.float32)

    # 场景的相机距离（和投影里的 d 一致）；球/棍/网格共用它才能比深度
    dist = None
    for o in ops:
        d = o.get("_dist")
        if d:
            dist = float(d)
            break
    if dist is None:
        zs = [abs(float(o.get("z", 0.0))) for o in ops] or [0.0]
        dist = max(zs) * 2.0 + 1.0

    for o in ops:
        k = o.get("kind")
        if k == "oval":
            # 球边上的羽化圈在深度缓冲里是多余的（这里自带覆盖率羽化），
            # 而且它只有平面深度，写进去会把球面的隆起盖掉。
            if o.get("deco"):
                continue
            _oval_depth(canvas, dep, o, ss, dist)
        elif k == "line":
            _line_depth(canvas, dep, o, ss, dist)
        elif k == "mesh":
            _mesh_depth(canvas, dep, o, ss, dist)
    return _downsample(canvas, ss)


def render_png(path, ops, width, height, bg=(16, 18, 23), ss=3):
    img = render_ops(ops, width, height, bg=bg, ss=ss)
    write_png(path, img)
    return path
