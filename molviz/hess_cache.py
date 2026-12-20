# -*- coding: utf-8 -*-
"""Hessian 磁盘缓存（独立模块，不依赖 MolViz 其它模块）。

为什么要有它
------------
频率计算里 Hessian 是最贵的一步（45 原子五乙醇约 547 s），但下面这些场景
输入完全一样，结果也应该完全一样：

- 几何优化刚结束，马上算频率；
- 同一个结构重复交作业（崩了重跑、只改了不影响的设置）；
- 同一结构换任务（频率、热化学、IR 强度），只要 Hessian 那一段参数相同。

所以把 Hessian 按「输入指纹」存盘，下次直接读回来。

指纹（key）包含什么
-------------------
元素序列、几何（每个坐标量化到 1e-6 Å）、方法、基组、溶剂（model/solvent/eps）、
DFT 网格等级、电荷、自旋、缓存格式版本。任何一项不同 -> key 不同 -> 不命中。
v3 的 worker 通过 settings 记录中心 SCF 网格、导数网格、device、
PySCF 和 gpu4pyscf 版本。顶层 grid 表示导数网格。机器名和 CPU 核数不参与 key。

文件布局
--------
::

    <root>/<key>.npy    float64，形状 (natm,natm,3,3) 或 (3N,3N)
    <root>/<key>.json   元数据（版本、形状、natm、方法/基组/溶剂/网格/电荷/自旋、时间戳）

写入是「先写 .tmp 再 os.replace」，读的一方永远看不到半个文件；
两个进程同时写同一个 key 也只会互相覆盖成同样的内容。

用法
----
::

    from molviz import hess_cache
    key = hess_cache.key_for(symbols=sym, coords=xyz, method="B3LYP",
                             basis="6-31G(d)", solvent=solv, grid=3)
    hit = hess_cache.load(root, key)
    if hit is None:
        hess = compute_hessian(...)          # 未命中：真算
        hess_cache.save(root, key, hess, meta={"method": "B3LYP", ...})
    else:
        hess, meta = hit                     # 命中：读盘

约定：load() 永不抛异常，任何异常都当成「未命中」返回 None。
save() 会做参数检查（key 非 hex、Hessian 形状不对、含 NaN/Inf 时抛 ValueError）。
"""

import datetime
import hashlib
import json
import math
import os
import re
import time

import numpy as np

#: 缓存格式版本。改了 key 的语义或文件布局时必须 +1。
#: v2：key 加入 settings（DF/auxbasis/cart/ECP/Hessian 设置等），并校验 npy 摘要。
#: v3：区分中心 SCF/导数网格、设备和 GPU 后端版本。
#: v4：区分溶剂 DFT 的诊断梯度和 Hessian 网格响应，失效旧数值结果。
CACHE_VERSION = 4

#: 默认 DFT 网格等级（与 pyscf_worker 的 options.grid 默认值一致）。
DEFAULT_GRID = 3

#: 坐标量化精度：1e-6 Å。
COORD_SCALE = 1e6

#: key 只允许 64 位小写十六进制，直接拼进文件名，杜绝 ../ 和盘符。
_KEY_RE = re.compile(r"^[0-9a-f]{64}$")
#: clear()/stats() 认得的缓存文件名（也顺手清理 .tmp 残留）。
_FILE_RE = re.compile(r"^[0-9a-f]{64}\.(npy|json)(\.[0-9]+)?\.tmp$|^[0-9a-f]{64}\.(npy|json)$")

__all__ = ["CACHE_VERSION", "key_for", "key_payload", "save", "load",
           "stats", "clear", "check_key"]


# ------------------------------------------------------------------ 规范化
def _norm_text(value):
    """方法/基组/溶剂名的规范化：去首尾空白、压缩内部空白、转小写。

    量化化学里 B3LYP 和 b3lyp 是同一个泛函，6-31G(d) 和 6-31g(d) 是同一个基组，
    大小写不同不该导致漏命中。None 归一成空串。
    """
    if value is None:
        return ""
    return " ".join(str(value).split()).lower()


def _norm_symbol(value):
    """元素符号规范化：Cl / CL / cl 都归一成 Cl，X 之类的标签原样保留。"""
    text = str(value).strip()
    if not text:
        raise ValueError("symbols 里有空元素符号")
    if len(text) <= 2:
        return text[:1].upper() + text[1:].lower()
    return text


def _quant_coord(value):
    """坐标量化到 1e-6 Å，返回 int（微埃）。

    量化把「同一几何用不同路径重建」时的浮点噪声吃掉：差值 < 0.5e-6 Å 视为同一点。
    -0.0 会被 round 成 0，不会产生两个 key。
    """
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("coords 里有 NaN/Inf，无法生成缓存 key")
    if abs(x) > 1e7:
        raise ValueError("坐标 %r 超出合理范围（>1e7 Å）" % (x,))
    return int(round(x * COORD_SCALE))


def _canon_solvent(solvent):
    """把溶剂 dict 归一成 {model, solvent, eps} 三个键。

    - 只认 model/solvent/eps 三个字段；spec 里派生的 known/solvent_key 之类
      一律忽略（它们不该影响缓存命中）。
    - model 转大写（PCM / IEF-PCM / SMD / CPCM），solvent 名转小写，
      eps 保留 6 位小数（消掉浮点噪声）。
    """
    if solvent is None:
        return None
    if not isinstance(solvent, dict):
        raise TypeError("solvent 必须是 dict(model/solvent/eps) 或 None，收到 %r"
                        % (type(solvent).__name__,))
    out = {}
    model = solvent.get("model")
    if model not in (None, ""):
        out["model"] = _norm_text(model).upper()
    name = solvent.get("solvent")
    if name not in (None, ""):
        out["solvent"] = _norm_text(name)
    eps = solvent.get("eps")
    if eps is not None:
        value = float(eps)
        if not math.isfinite(value) or value < 0:
            raise ValueError("solvent['eps'] 不合法：%r" % (eps,))
        out["eps"] = round(value, 6)
    return out or None


def _meta_solvent(value):
    """meta 里的 solvent 字段：能归一就归一，不能就原样转成 JSON 安全的值。"""
    if isinstance(value, dict):
        try:
            return _canon_solvent(value)
        except (TypeError, ValueError):
            return _jsonable(value)
    return _jsonable(value)


def _jsonable(value, _depth=0):
    """把 numpy 标量/数组等转成 json.dumps 能处理的值（meta 用，不参与 key）。"""
    if _depth > 8:
        return str(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, np.generic):
        return _jsonable(value.item(), _depth + 1)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist(), _depth + 1)
    if isinstance(value, dict):
        return {str(k): _jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, _depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    return str(value)


# ------------------------------------------------------------------ key
def _canon_settings(settings):
    """参与 key 的计算设置归一成 JSON 安全对象；None -> {}。

    调用方通常传 df/auxbasis/cart/ecp/freq_method/delta_bohr/hess_grid/
    conv_tol/max_cycle/backend_version 等会影响 Hessian 数值的字段。
    """
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise TypeError("settings 必须是 dict 或 None，收到 %r"
                        % (type(settings).__name__,))
    return _jsonable(settings)


def key_payload(*, symbols, coords, method, basis, solvent=None,
                grid=DEFAULT_GRID, charge=0, spin=0, settings=None):
    """返回参与哈希的规范化 dict（调试用：对比两个 key 为什么不同）。"""
    syms = [_norm_symbol(s) for s in symbols]
    natm = len(syms)
    if natm == 0:
        raise ValueError("symbols 为空，无法生成缓存 key")
    rows = list(coords)
    if len(rows) != natm:
        raise ValueError("symbols 有 %d 个原子，coords 有 %d 行" % (natm, len(rows)))
    flat = []
    for row in rows:
        values = list(row)
        if len(values) != 3:
            raise ValueError("coords 每行必须是 3 个分量，收到 %r" % (values,))
        flat.append([_quant_coord(v) for v in values])
    try:
        grid_value = DEFAULT_GRID if grid is None else int(grid)
        charge_value = int(charge)
        spin_value = int(spin)
    except (TypeError, ValueError):
        raise ValueError("grid/charge/spin 必须是整数：grid=%r charge=%r spin=%r"
                         % (grid, charge, spin))
    if grid_value < 0:
        raise ValueError("grid 不能是负数：%r" % (grid,))
    return {
        "v": CACHE_VERSION,
        "symbols": syms,
        "coords": flat,
        "method": _norm_text(method),
        "basis": _norm_text(basis),
        "solvent": _canon_solvent(solvent),
        "grid": grid_value,
        "charge": charge_value,
        "spin": spin_value,
        "settings": _canon_settings(settings),
    }


def key_for(*, symbols, coords, method, basis, solvent=None,
            grid=DEFAULT_GRID, charge=0, spin=0, settings=None):
    """算缓存 key：64 位小写十六进制 sha256。

    coords 单位埃；内部按 1e-6 Å 量化后跟其它字段一起 json.dumps(sort_keys=True)。
    """
    payload = key_payload(symbols=symbols, coords=coords, method=method,
                          basis=basis, solvent=solvent, grid=grid,
                          charge=charge, spin=spin, settings=settings)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def check_key(key):
    """校验 key 是安全的 64 位小写 hex，返回它；不合法抛 ValueError。"""
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise ValueError("非法缓存 key（只接受 64 位小写十六进制）：%r" % (key,))
    return key


def _paths(root, key):
    """key -> (npy 路径, json 路径)。root 只做字符串拼接，不做任何展开。"""
    return (os.path.join(root, key + ".npy"),
            os.path.join(root, key + ".json"))


# ------------------------------------------------------------------ 读写
def _as_hess(hess):
    """检查并转成 float64 连续数组，返回 (arr, natm)。

    接受 (natm,natm,3,3) 和扁平 (3N,3N)；其它形状、非有限值一律 ValueError。
    """
    arr = np.asarray(hess, dtype=np.float64)
    if arr.ndim == 4:
        if arr.shape[2:] != (3, 3) or arr.shape[0] != arr.shape[1]:
            raise ValueError("Hessian 形状不对：%r（期望 (natm,natm,3,3)）"
                             % (arr.shape,))
        natm = int(arr.shape[0])
    elif arr.ndim == 2:
        if arr.shape[0] != arr.shape[1] or arr.shape[0] % 3 != 0:
            raise ValueError("扁平 Hessian 必须是 (3N,3N)：%r" % (arr.shape,))
        natm = int(arr.shape[0] // 3)
    else:
        raise ValueError("Hessian 必须是 4 维 (natm,natm,3,3) 或 2 维 (3N,3N)，"
                         "收到 %d 维 %r" % (arr.ndim, arr.shape))
    if natm <= 0:
        raise ValueError("Hessian 是空的：%r" % (arr.shape,))
    if not np.all(np.isfinite(arr)):
        raise ValueError("Hessian 含 NaN/Inf，拒绝写缓存")
    return np.ascontiguousarray(arr), natm


def _sha256_file(path):
    """文件内容的 sha256（缓存校验用；不读进内存）。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace(src, dst, tries=6):
    """os.replace 的 Windows 友好版：目标文件被杀毒/读者短暂占用时重试几次。"""
    delay = 0.02
    last = None
    for index in range(tries):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:       # PermissionError 在 Windows 上偶发
            last = exc
            if index + 1 < tries:
                time.sleep(delay * (index + 1))
    raise last


def save(root, key, hess, meta=None):
    """把 Hessian 写进缓存，返回 .npy 的绝对路径。

    meta 里认识的字段会写进元数据顶层：method/basis/solvent/grid/charge/spin/natm；
    其余字段进 meta["extra"]，不参与 key。写盘顺序：.npy 先落地，再写 .json，
    所以「有 json 没 npy」这种半成品状态不会被 load 接受。
    """
    key = check_key(key)
    arr, natm = _as_hess(hess)
    info = dict(meta or {})
    claimed = info.pop("natm", None)
    if claimed is not None and int(claimed) != natm:
        raise ValueError("meta['natm']=%r 与 Hessian 形状推出来的 natm=%d 不一致"
                         % (claimed, natm))
    record = {
        "version": CACHE_VERSION,
        "key": key,
        "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "created_ts": round(time.time(), 3),
        "natm": natm,
        "shape": list(arr.shape),
        "dtype": "float64",
        "npy_bytes": 0,          # 写完 .npy 后回填「文件」字节数（含 npy 头）
        "data_bytes": int(arr.nbytes),
        "method": _jsonable(info.pop("method", None)),
        "basis": _jsonable(info.pop("basis", None)),
        "solvent": _meta_solvent(info.pop("solvent", None)),
        "grid": _jsonable(info.pop("grid", None)),
        "charge": _jsonable(info.pop("charge", None)),
        "spin": _jsonable(info.pop("spin", None)),
    }
    record["extra"] = _jsonable(info)

    os.makedirs(root, exist_ok=True)
    npy_path, json_path = _paths(root, key)
    # tmp 名带 pid：两个进程同时存同一个 key 时不会互相截断对方的临时文件。
    stamp = str(os.getpid())
    tmp_npy = "%s.%s.tmp" % (npy_path, stamp)
    tmp_json = "%s.%s.tmp" % (json_path, stamp)
    try:
        with open(tmp_npy, "wb") as handle:
            np.save(handle, arr, allow_pickle=False)
        record["npy_bytes"] = int(os.path.getsize(tmp_npy))
        record["npy_sha256"] = _sha256_file(tmp_npy)
        _replace(tmp_npy, npy_path)
        with open(tmp_json, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, sort_keys=True,
                      indent=1, allow_nan=False)
            handle.write("\n")
        _replace(tmp_json, json_path)
    finally:
        for path in (tmp_npy, tmp_json):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
    return os.path.abspath(npy_path)


def load(root, key):
    """读缓存，返回 (hess, meta)；任何问题都返回 None，不抛异常。

    判定顺序：key 合法 -> 两个文件都在 -> JSON 能解析 -> version/key/natm/shape
    自洽 -> npy 字节数与记录一致 -> 数组形状一致 -> 全为有限值。
    """
    try:
        if not isinstance(key, str) or not _KEY_RE.match(key):
            return None
        npy_path, json_path = _paths(root, key)
        if not (os.path.isfile(npy_path) and os.path.isfile(json_path)):
            return None
        with open(json_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if not isinstance(meta, dict):
            return None
        if meta.get("version") != CACHE_VERSION:
            return None
        if meta.get("key") != key:
            return None
        try:
            natm = int(meta.get("natm") or 0)
        except (TypeError, ValueError):
            return None
        if natm <= 0:
            return None
        shape = meta.get("shape")
        if not isinstance(shape, list) or not shape:
            return None
        if not all(isinstance(s, int) and s > 0 for s in shape):
            return None
        if len(shape) == 4:
            if shape[0] != natm or shape[1] != natm or shape[2:] != [3, 3]:
                return None
        elif len(shape) == 2:
            if shape[0] != 3 * natm or shape[1] != 3 * natm:
                return None
        else:
            return None
        expected_bytes = meta.get("npy_bytes")
        if not isinstance(expected_bytes, int) or expected_bytes <= 0:
            return None
        if os.path.getsize(npy_path) != expected_bytes:
            return None
        expected_sha = meta.get("npy_sha256")
        if not isinstance(expected_sha, str) or not re.match(r"^[0-9a-f]{64}$", expected_sha):
            return None
        if _sha256_file(npy_path) != expected_sha:
            return None
        with open(npy_path, "rb") as handle:
            arr = np.load(handle, allow_pickle=False)
        if not isinstance(arr, np.ndarray):
            return None
        arr = np.asarray(arr, dtype=np.float64)
        if list(arr.shape) != list(shape):
            return None
        if not np.all(np.isfinite(arr)):
            return None
        return np.ascontiguousarray(arr), meta
    except Exception:
        return None


# ------------------------------------------------------------------ 统计
def stats(root):
    """缓存概况：条目数、总字节，以及孤立文件/损坏条目数。永不抛异常。"""
    empty = {"root": os.path.abspath(root) if root else "", "entries": 0,
             "bytes": 0, "npy_bytes": 0, "json_bytes": 0,
             "orphans": 0, "corrupt": 0}
    try:
        if not root or not os.path.isdir(root):
            return empty
        names = os.listdir(root)
    except OSError:
        return empty
    keys = set()
    for name in names:
        if name.endswith(".npy"):
            keys.add(name[:-4])
        elif name.endswith(".json"):
            keys.add(name[:-5])
    entries = 0
    total = npy_total = json_total = 0
    orphans = corrupt = 0
    for key in keys:
        if not _KEY_RE.match(key):
            continue
        npy_path, json_path = _paths(root, key)
        has_npy = os.path.isfile(npy_path)
        has_json = os.path.isfile(json_path)
        if not (has_npy and has_json):
            orphans += 1
            continue
        try:
            size_npy = os.path.getsize(npy_path)
            size_json = os.path.getsize(json_path)
        except OSError:
            orphans += 1
            continue
        bad = False
        try:
            with open(json_path, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            if not isinstance(meta, dict) or meta.get("version") != CACHE_VERSION:
                bad = True
        except (OSError, ValueError):
            bad = True
        if bad:
            corrupt += 1
            continue
        entries += 1
        npy_total += size_npy
        json_total += size_json
        total += size_npy + size_json
    return {"root": os.path.abspath(root), "entries": entries, "bytes": total,
            "npy_bytes": npy_total, "json_bytes": json_total,
            "orphans": orphans, "corrupt": corrupt}


def clear(root):
    """删掉 root 下所有缓存文件（含 .tmp 残留），返回删除的文件数。

    只认 <64 位 hex>.npy/.json/.tmp，root 里别的重要文件不会被动。
    """
    removed = 0
    if not root or not os.path.isdir(root):
        return 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    for name in names:
        if not _FILE_RE.match(name):
            continue
        try:
            os.remove(os.path.join(root, name))
            removed += 1
        except OSError:
            pass
    return removed
