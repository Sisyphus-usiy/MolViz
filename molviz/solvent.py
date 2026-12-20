# -*- coding: utf-8 -*-
"""隐式溶剂模型（PCM / SMD）支持。

设计目标：
- 认 Gaussian 的 route 写法（SCRF=(Solvent=Ethanol)、SCRF=(SMD,Solvent=Water)、SCRF=(PCM,Solvent=...)），
  把溶剂名换成介电常数，供后端（PySCF PCM）使用；
- 溶剂表以 Gaussian 的默认介电常数为准（eps 值取自 Gaussian 16 的 SCRF 溶剂表），
  中文名与 MolViz 生成输入面板里的名字对齐；
- 不依赖 Gaussian 本身：表在本地，PySCF 负责求解。

注意（要在报告里写清楚）：
- 这里做的是 IEF-PCM（PySCF 的 pyscf.solvent.PCM），与 Gaussian 的 SCRF=(Solvent=X) 同类，
  但两边的原子半径默认值、空腔构造、格点不同，绝对能量会有 ~1e-3 Ha 量级差异；
  溶剂化能（气相-溶液差值）通常能对到 0.1 kcal/mol 量级。
- SMD：PySCF 2.x 自带的 SMD 是完整实现——MNSOL 溶剂描述符表（n/n25/alpha/beta/gamma/eps/
  phi/psi）、SMD 专用原子半径表、libsolvent 算的 CDS 项（空穴+色散+溶剂结构），并且有解析
  梯度和 Hessian。但它必须「mol + 溶剂名」一起给：只设 eps 得到的是「SMD 的介电响应 + PCM 的
  Bondi 半径」，既没有描述符也没有 CDS 项，不是 SMD。apply_pcm 按正规 API 构造，后端不完整
  （缺 libsolvent / 没开 ENABLE_SMD）或溶剂不在 MNSOL 表里时直接抛 ValueError，上层转成
  E_USAGE——**不会**退回 IEF-PCM，也不会"先警告再按气相算"。
- 非平衡溶剂化：TD 的垂直激发默认用光学介电常数 eps_optical（PySCF 的
  equilibrium_solvation=False）。PySCF 在 eps_optical=None 时会偷偷用水值 1.78，所以这里
  显式解析 eps_optical（任务显式值优先，其次 PySCF MNSOL 表的折射率平方），两者都没有就报错，
  绝不把水值套到别的溶剂上。
"""

from __future__ import unicode_literals

import math
import re
import warnings

# key 用小写英文（Gaussian 的 Solvent= 取值），值：eps 介电常数、zh 中文名
SOLVENTS = {
    "water": {"eps": 78.3553, "zh": "水"},
    "methanol": {"eps": 32.613, "zh": "甲醇"},
    "ethanol": {"eps": 24.852, "zh": "乙醇"},
    "acetonitrile": {"eps": 35.688, "zh": "乙腈"},
    "dmso": {"eps": 46.826, "zh": "二甲基亚砜"},
    "acetone": {"eps": 20.493, "zh": "丙酮"},
    "dichloromethane": {"eps": 8.93, "zh": "二氯甲烷"},
    "chloroform": {"eps": 4.7113, "zh": "氯仿"},
    "toluene": {"eps": 2.3741, "zh": "甲苯"},
    "thf": {"eps": 7.4257, "zh": "四氢呋喃"},
    "diethylether": {"eps": 4.24, "zh": "乙醚"},
    "benzene": {"eps": 2.2706, "zh": "苯"},
    "dmf": {"eps": 37.219, "zh": "N,N-二甲基甲酰胺"},
    "carbontetrachloride": {"eps": 2.228, "zh": "四氯化碳"},
    "cyclohexane": {"eps": 2.0165, "zh": "环己烷"},
    "n-hexane": {"eps": 1.8819, "zh": "正己烷"},
    "heptane": {"eps": 1.911, "zh": "庚烷"},
    "dioxane": {"eps": 2.2099, "zh": "1,4-二氧六环"},
    "pyridine": {"eps": 12.978, "zh": "吡啶"},
    "aniline": {"eps": 6.8882, "zh": "苯胺"},
    "nitromethane": {"eps": 35.87, "zh": "硝基甲烷"},
    "aceticacid": {"eps": 6.2528, "zh": "乙酸"},
    "chlorobenzene": {"eps": 5.6968, "zh": "氯苯"},
    "1-propanol": {"eps": 20.524, "zh": "正丙醇"},
    "2-propanol": {"eps": 19.264, "zh": "异丙醇"},
    "1-butanol": {"eps": 17.332, "zh": "正丁醇"},
    "2-butanol": {"eps": 15.944, "zh": "仲丁醇"},
    "tert-butanol": {"eps": 12.47, "zh": "叔丁醇"},
    "1-pentanol": {"eps": 15.13, "zh": "正戊醇"},
    "ethylene glycol": {"eps": 40.245, "zh": "乙二醇"},
    "glycerol": {"eps": 42.702, "zh": "甘油"},
    "ethyl acetate": {"eps": 5.9867, "zh": "乙酸乙酯"},
    "methyl acetate": {"eps": 6.8615, "zh": "乙酸甲酯"},
    "n-pentane": {"eps": 1.8371, "zh": "正戊烷"},
    "n-octane": {"eps": 1.9406, "zh": "正辛烷"},
    "carbon disulfide": {"eps": 2.6105, "zh": "二硫化碳"},
    "1,2-dichloroethane": {"eps": 10.125, "zh": "1,2-二氯乙烷"},
    "nitrobenzene": {"eps": 34.809, "zh": "硝基苯"},
    "benzonitrile": {"eps": 25.592, "zh": "苯甲腈"},
    "anisole": {"eps": 4.2247, "zh": "苯甲醚"},
    "formamide": {"eps": 108.94, "zh": "甲酰胺"},
    "n,n-dimethylacetamide": {"eps": 37.781, "zh": "N,N-二甲基乙酰胺"},
    "1,1,1-trichloroethane": {"eps": 7.0826, "zh": "1,1,1-三氯乙烷"},
    "tetrachloroethene": {"eps": 2.268, "zh": "四氯乙烯"},
    "triethylamine": {"eps": 2.3832, "zh": "三乙胺"},
    "benzyl alcohol": {"eps": 12.457, "zh": "苯甲醇"},
    "cyclopentane": {"eps": 1.9608, "zh": "环戊烷"},
    "sulfolane": {"eps": 43.962, "zh": "环丁砜"},
    "propylene carbonate": {"eps": 64.9, "zh": "碳酸丙烯酯"},
    "2-methoxyethanol": {"eps": 17.2, "zh": "2-甲氧基乙醇"},
}

# 界面里出现的顺序：最常用的放前面，其余按类别往后排。
SOLVENT_ORDER = [
    "water", "methanol", "ethanol", "acetonitrile", "dmso", "dmf",
    "acetone", "chloroform", "dichloromethane", "toluene", "thf",
    "dioxane", "diethylether", "benzene", "pyridine", "aniline",
    "nitromethane", "nitrobenzene", "benzonitrile", "anisole",
    "1-propanol", "2-propanol", "1-butanol", "2-butanol", "tert-butanol",
    "1-pentanol", "ethylene glycol", "glycerol", "benzyl alcohol",
    "ethyl acetate", "methyl acetate", "aceticacid", "formamide",
    "n,n-dimethylacetamide", "n-hexane", "heptane", "n-pentane", "n-octane",
    "cyclohexane", "cyclopentane", "carbon disulfide", "carbontetrachloride",
    "1,2-dichloroethane", "1,1,1-trichloroethane", "tetrachloroethene",
    "chlorobenzene", "triethylamine", "sulfolane", "propylene carbonate",
    "2-methoxyethanol",
]

# 写进 Gaussian route 的 Solvent= 名字（大小写与 Gaussian 的常用写法一致）。
ROUTE_NAMES = {
    "water": "Water",
    "methanol": "Methanol",
    "ethanol": "Ethanol",
    "acetonitrile": "Acetonitrile",
    "dmso": "DimethylSulfoxide",
    "dmf": "N,N-Dimethylformamide",
    "acetone": "Acetone",
    "chloroform": "Chloroform",
    "dichloromethane": "Dichloromethane",
    "toluene": "Toluene",
    "thf": "Tetrahydrofuran",
    "dioxane": "1,4-Dioxane",
    "diethylether": "DiethylEther",
    "benzene": "Benzene",
    "pyridine": "Pyridine",
    "aniline": "Aniline",
    "nitromethane": "Nitromethane",
    "nitrobenzene": "Nitrobenzene",
    "benzonitrile": "Benzonitrile",
    "anisole": "Anisole",
    "1-propanol": "1-Propanol",
    "2-propanol": "2-Propanol",
    "1-butanol": "1-Butanol",
    "2-butanol": "2-Butanol",
    "tert-butanol": "tert-Butanol",
    "1-pentanol": "1-Pentanol",
    "ethylene glycol": "EthyleneGlycol",
    "glycerol": "Glycerol",
    "benzyl alcohol": "BenzylAlcohol",
    "ethyl acetate": "EthylAcetate",
    "methyl acetate": "MethylAcetate",
    "aceticacid": "AceticAcid",
    "formamide": "Formamide",
    "n,n-dimethylacetamide": "N,N-Dimethylacetamide",
    "n-hexane": "n-Hexane",
    "heptane": "Heptane",
    "n-pentane": "n-Pentane",
    "n-octane": "n-Octane",
    "cyclohexane": "Cyclohexane",
    "cyclopentane": "Cyclopentane",
    "carbon disulfide": "CarbonDisulfide",
    "carbontetrachloride": "CarbonTetrachloride",
    "1,2-dichloroethane": "1,2-Dichloroethane",
    "1,1,1-trichloroethane": "1,1,1-Trichloroethane",
    "tetrachloroethene": "Tetrachloroethene",
    "chlorobenzene": "Chlorobenzene",
    "triethylamine": "Triethylamine",
    "sulfolane": "Sulfolane",
    "propylene carbonate": "PropyleneCarbonate",
    "2-methoxyethanol": "2-Methoxyethanol",
}


def route_name(key):
    """溶剂 key -> 写进 route 的 Gaussian 名；认不出就原样返回。"""
    return ROUTE_NAMES.get(key, key)


def display():
    """给 GUI 用的有序表：[(Gaussian 名, 中文名), ...]。"""
    out = []
    for key in SOLVENT_ORDER:
        item = SOLVENTS.get(key)
        if item is not None:
            out.append((route_name(key), item.get("zh", key)))
    return out

# 常见别名（含中文名、缩写）
ALIASES = {
    "meoh": "methanol",
    "etoh": "ethanol",
    "acoet": None,
    "mecn": "acetonitrile",
    "n,n-dimethylformamide": "dmf",
    "dimethylformamide": "dmf",
    "tetrahydrofuran": "thf",
    "1,4-dioxane": "dioxane",
    "dimethylsulfoxide": "dmso",
    "ch2cl2": "dichloromethane",
    "dcm": "dichloromethane",
    "chcl3": "chloroform",
    "phme": "toluene",
    "n-hexane": "n-hexane",
}

_SCRF_RE = re.compile(r"SCRF\s*=\s*\(([^)]*)\)", re.IGNORECASE)
_MODEL_WORDS = {
    "pcm": "IEF-PCM",
    "iefpcm": "IEF-PCM",
    "cpcm": "C-PCM",
    "smd": "SMD",
    "ipcm": "IPCM",
    "scipcm": "SCIPCM",
    "cosmo": "COSMO",
    "ddcosmo": "ddCOSMO",
}


def available():
    """后端是否装好了 PySCF 的溶剂模块。"""
    try:
        import pyscf.solvent  # noqa: F401
    except Exception:
        return False
    return True


_SMD_CACHE = {}


def _probe_smd():
    """真正去查一次 SMD 后端；返回 (ok, reason)。"""
    try:
        from pyscf.solvent import smd as _smd
    except Exception as exc:  # 没装 pyscf，或版本老到没有 smd 模块
        return False, "PySCF 的 smd 模块不可用（%s）" % (exc,)
    if getattr(_smd, "libsolvent", None) is None:
        return False, ("PySCF 编译时没开 ENABLE_SMD，libsolvent 缺失，"
                       "CDS（空穴+色散+溶剂结构）项算不了")
    if not getattr(_smd, "solvent_db", None):
        return False, "PySCF 的 SMD 没有 MNSOL 溶剂描述符表"
    return True, "OK"


def smd_status():
    """SMD 是否可用，返回 (ok, reason)。结果缓存，describe() 可以随便调。"""
    if "status" not in _SMD_CACHE:
        _SMD_CACHE["status"] = _probe_smd()
    return _SMD_CACHE["status"]


def smd_available():
    """SMD 后端是否完整可用（布尔）。"""
    return smd_status()[0]


# 我们的溶剂 key -> PySCF MNSOL 表里的名字（resolve_solvent_name 认不出的那几个）
_SMD_NAME_EXTRA = {
    "dioxane": ("1,4-dioxane", "1,4 dioxane"),
    "carbontetrachloride": ("carbon tetrachloride",),
}


def _smd_solvent_name(info):
    """把 MolViz 的溶剂名解析成 PySCF SMD 数据库的键；解析不出返回 None。"""
    try:
        from pyscf.solvent import _solvent_data
    except Exception:
        return None
    cands = []
    for cand in (info.get("solvent"), info.get("solvent_key")):
        if cand:
            cands.append(cand)
    for extra in _SMD_NAME_EXTRA.get(info.get("solvent_key") or "", ()):
        cands.append(extra)
    for cand in cands:
        try:
            return _solvent_data.resolve_solvent_name(cand)
        except Exception:
            continue
    return None


def _smd_db_eps(name):
    """SMD 数据库里该溶剂的静态介电常数；查不到返回 None。"""
    try:
        from pyscf.solvent import smd as _smd
        return float(_smd.solvent_db[name][5])
    except Exception:
        return None


def _smd_db_n(name):
    """SMD 数据库里该溶剂的折射率 n；查不到返回 None。"""
    try:
        from pyscf.solvent import smd as _smd
        return float(_smd.solvent_db[name][0])
    except Exception:
        return None


def optical_eps(info):
    """解析非平衡溶剂化用的光学介电常数，返回 (eps_optical, source)。

    source: "explicit"（任务里给了 eps_optical）/ "mnsol"（PySCF MNSOL 表的
    折射率平方）/ None（查不到）。

    不能留空：PySCF 的 PCM.get_eps_optical() 在 eps_optical 为 None 时会把水的
    1.78 套到任何溶剂上，只发一条 logger.warning。那等于悄悄算错物理，所以这里
    把"查不到"当成显式错误交给上层（TD 非平衡响应时 E_USAGE）。
    """
    if not info:
        return None, None
    raw = info.get("eps_optical")
    if raw is not None and str(raw).strip() != "":
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError("eps_optical 必须是实数：%r" % (raw,))
        if not math.isfinite(value) or value < 1.0:
            raise ValueError("eps_optical 必须是 >=1 的有限数：%r" % (raw,))
        static = info.get("eps")
        if static is not None:
            try:
                static = float(static)
            except (TypeError, ValueError):
                static = None
            if static is not None and value - static > 1e-9:
                warnings.warn("eps_optical=%.4f 大于静态 eps=%.4f；光学介电常数"
                              "通常不应超过静态值" % (value, static),
                              RuntimeWarning, stacklevel=2)
        return value, "explicit"
    name = _smd_solvent_name(info)
    if name is not None:
        n = _smd_db_n(name)
        if n is not None and n > 0:
            return n * n, "mnsol"
    return None, None


def normalize(name):
    """溶剂名规范化成表里的 key；认不出返回 None。"""
    if not name:
        return None
    raw = name.strip().strip(",").replace(" ", "").lower()
    if raw in SOLVENTS:
        return raw
    if raw in ALIASES and ALIASES[raw]:
        return ALIASES[raw]
    # key 里可能带空格（ethyl acetate、carbon disulfide），按去空格形式再比一次
    for key in SOLVENTS:
        if key.replace(" ", "") == raw:
            return key
    # 中文名
    for key, item in SOLVENTS.items():
        if item.get("zh") == name.strip():
            return key
    return None


def lookup(name):
    """返回 dict(key, eps, zh)；认不出返回 None。"""
    key = normalize(name)
    if key is None:
        return None
    item = SOLVENTS[key]
    return {"key": key, "eps": item["eps"], "zh": item.get("zh", key)}


def parse_scrf(route):
    """从 route 里解出 SCRF 设置。

    返回 dict(model, solvent, eps, known, raw) 或 None（气相）。
    """
    if not route:
        return None
    m = _SCRF_RE.search(route)
    if not m:
        return None
    body = m.group(1).strip()
    raw = m.group(0)
    tokens = [t.strip() for t in body.split(",") if t.strip()]
    model = None
    solvent = None
    eps = None
    eps_explicit = False
    surfaced = False  # 是否是显式表面模型（SCRF 里的关键字都算）
    # 溶剂名本身可能带逗号（N,N-Dimethylformamide、1,2-Dichloroethane）。
    # 按逗号切开后，把不含 "=" 且不是模型关键字的后续片段拼回溶剂名。
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.replace(" ", "").lower()
        if low.startswith("solvent="):
            parts = [tok.split("=", 1)[1].strip()]
            j = i + 1
            while j < len(tokens):
                nxt = tokens[j]
                nlow = nxt.replace(" ", "").lower()
                if "=" in nxt or nlow in _MODEL_WORDS or nlow in ("read", "read)"):
                    break
                parts.append(nxt)
                j += 1
            solvent = ",".join(parts).strip()
            i = j
            continue
        if low.startswith("read"):
            i += 1
            continue
        if low.startswith("eps="):
            try:
                eps = float(tok.split("=", 1)[1])
                eps_explicit = True
            except ValueError:
                pass
            i += 1
            continue
        if low.startswith("surface="):
            surfaced = True
            i += 1
            continue
        if low in _MODEL_WORDS:
            model = _MODEL_WORDS[low]
            surfaced = True
        i += 1
    info = lookup(solvent) if solvent else None
    # SMD 的默认 eps 来自 PySCF 的 MNSOL 描述符表，不能先用 Gaussian 的
    # 溶剂表填进来；只有 route 里显式写了 Eps= 才算覆盖。
    model_name = (model or "IEF-PCM").upper()
    if eps is None and info is not None and model_name != "SMD":
        eps = info["eps"]
    return {
        "model": model or ("IEF-PCM" if surfaced else "IEF-PCM"),
        "solvent": solvent,
        "solvent_key": info["key"] if info else None,
        "eps": eps,
        "eps_source": "explicit" if eps_explicit else ("table" if eps is not None else "none"),
        "known": info is not None or eps is not None,
        "raw": raw,
    }


def describe(info):
    """给状态栏 / 报告用的一句话。"""
    if not info:
        return "气相（无溶剂）"
    zh = info.get("solvent_key") and SOLVENTS[info["solvent_key"]].get("zh")
    name = zh or info.get("solvent") or "未命名"
    eps = info.get("eps")
    model = info.get("model", "IEF-PCM")
    if model.upper() == "SMD":
        ok, why = smd_status()
        if not ok:
            # 不能写"将按 IEF-PCM 处理"：任务会被拒绝，根本没有降级这回事。
            return ("SMD / %s（SMD 不受支持：%s；不会退回 IEF-PCM，"
                    "提交会被拒绝）" % (name, why))
        if eps is None:
            return "SMD / %s（描述符取自 PySCF MNSOL 表）" % (name,)
        return "SMD / %s（eps=%.4f，含 CDS 项）" % (name, eps)
    equilibrium = info.get("equilibrium")
    eps_optical = info.get("eps_optical")
    if equilibrium is True:
        suffix = "；TD 平衡溶剂化"
    elif equilibrium is False and eps_optical is not None:
        suffix = "；TD 非平衡溶剂化 eps_optical=%.4f" % float(eps_optical)
    else:
        suffix = ""
    if eps is None:
        return "%s / %s（介电常数未知）%s" % (model, name, suffix)
    return "%s / %s（eps=%.4f）%s" % (model, name, eps, suffix)


def resolve_model(value):
    """把模型名归一化成 PySCF 的 PCM 方法名；不支持的模型直接报错。

    只放行真正有介电屏蔽响应的模型：IEF-PCM / C-PCM / COSMO。IPCM、SCIPCM、
    ddCOSMO 这些名字虽然在 Gaussian 里存在，PySCF 的 PCM 类不支持，静默当成
    IEF-PCM 会给出方法名不符的结果，所以这里拒绝。
    """
    key = str(value or "PCM").strip().lower().replace("-", "").replace(" ", "")
    word = _MODEL_WORDS.get(key, value)
    upper = str(word).strip().upper()
    if upper == "SMD":
        return "SMD"
    if upper == "CPCM":
        return "C-PCM"
    if upper in ("IEF-PCM", "C-PCM", "COSMO"):
        return upper
    raise ValueError("不支持的溶剂模型：%r。目前只支持 IEF-PCM / C-PCM / COSMO / SMD"
                     % (value,))


def apply_pcm(mf, solvent, model=None, eps=None, vdw_scale=None, eps_optical=None):
    """把一个 PySCF 的 SCF 对象包成 PCM 版本，返回新对象。

    solvent 可以是溶剂名（str）或 parse_scrf() 的返回值。
    vdw_scale：空腔半径缩放，仅对 IEF-PCM/C-PCM 有效；PySCF 默认 1.2（Q-Chem 的做法），
    Gaussian 的 SCRF 默认空腔更紧（约 1.0）。SMD 走自己固定的 SMD 原子半径表，
    vdw_scale 会被忽略并给出 RuntimeWarning。

    eps_optical：非平衡溶剂化用的光学介电常数（v2 起支持）。只写进
    ws.eps_optical，不会改变静态 eps；PySCF 的 TD 求解器读它。

    SMD：要同时把 mol 和溶剂名交给 PySCF（它才查 MNSOL 描述符表、加 CDS 项）。
    后端缺 libsolvent、或溶剂不在 MNSOL 表里时抛 ValueError，不会静默退回 PCM。
    """
    from pyscf import solvent as _solvent

    if isinstance(solvent, dict):
        info = solvent
    else:
        found = lookup(solvent)
        if found is None:
            raise ValueError("不认识的溶剂：%r" % (solvent,))
        info = {"solvent": found["key"], "solvent_key": found["key"],
                "eps": found["eps"], "model": model or "IEF-PCM"}
    use_model = model or info.get("model") or "IEF-PCM"
    # 上层（任务 JSON / 适配器）常用 "PCM" 这种泛称；PySCF 的 ws.method 只认
    # "IEF-PCM"/"C-PCM"/"COSMO" 等具体名字，这里统一归一化，避免
    # RuntimeError: Unknown implicit solvent model: PCM。不认识的模型直接拒绝，
    # 不能把 IPCM/SCIPCM 之类静默当成 IEF-PCM。
    use_model = resolve_model(use_model)

    if use_model.upper() == "SMD":
        # SMD 的 eps 来自 MNSOL 描述符表，不能要求调用方先填 eps；
        # 显式 Eps= 只在算完之后覆盖，不参与“有没有溶剂”的判断。
        ok, why = smd_status()
        if not ok:
            raise ValueError("SMD 不可用：%s。请改用 model='IEF-PCM'，"
                             "或换一个编译时开了 ENABLE_SMD 的 PySCF。" % (why,))
        name = _smd_solvent_name(info)
        if name is None:
            raise ValueError(
                "SMD 需要 MNSOL 溶剂描述符，PySCF 的溶剂数据库里没有 %r；"
                "请改用 model='IEF-PCM'。"
                % (info.get("solvent") or info.get("solvent_key"),))
        # 关键：mol + 溶剂名一起给。只传 mf 再设 eps 得到的是
        # 「SMD 的介电响应 + PCM 的 Bondi 半径」，既没有描述符也没有 CDS 项。
        mfp = _solvent.SMD(mf, name)
        ws = getattr(mfp, "with_solvent", mfp)  # 传 Mole 进去时返回的就是溶剂对象
        db_eps = _smd_db_eps(name)
        if eps is not None:
            try:
                explicit = float(eps)
            except (TypeError, ValueError):
                raise ValueError("SMD 的 eps 必须是实数：%r" % (eps,))
            if not math.isfinite(explicit) or explicit < 1.0:
                raise ValueError("SMD 的 eps 必须是 >=1 的有限数：%r" % (eps,))
            if db_eps is None or abs(explicit - db_eps) > 1e-6:
                ws.eps = explicit  # 显式 Eps= 覆盖，Gaussian 也允许
        if vdw_scale is not None:
            warnings.warn("SMD 用固定的 SMD 原子半径表，vdw_scale 对它无效（已忽略）",
                          RuntimeWarning, stacklevel=2)
        return mfp

    use_eps = eps if eps is not None else info.get("eps")
    if use_eps is None:
        raise ValueError("缺少介电常数：%r" % (info,))
    try:
        use_eps = float(use_eps)
    except (TypeError, ValueError):
        raise ValueError("介电常数必须是实数：%r" % (use_eps,))
    if not math.isfinite(use_eps) or use_eps < 1.0:
        raise ValueError("介电常数必须是 >=1 的有限数：%r" % (use_eps,))

    mfp = _solvent.PCM(mf)
    ws = mfp.with_solvent
    ws.eps = float(use_eps)
    optical = eps_optical if eps_optical is not None else info.get("eps_optical")
    if optical is not None and str(optical).strip() != "":
        try:
            optical = float(optical)
        except (TypeError, ValueError):
            raise ValueError("eps_optical 必须是实数：%r" % (optical,))
        if not math.isfinite(optical) or optical < 1.0:
            raise ValueError("eps_optical 必须是 >=1 的有限数：%r" % (optical,))
        ws.eps_optical = optical
    if hasattr(ws, "method"):
        ws.method = use_model
    if vdw_scale is not None and hasattr(ws, "vdw_scale"):
        ws.vdw_scale = float(vdw_scale)
    return mfp


def summary_line(scrf):
    """命令行/报告里的一行摘要。"""
    if not scrf:
        return "solvent: gas phase"
    return "solvent: %s %s eps=%.4f" % (
        scrf.get("model"), scrf.get("solvent") or "?", scrf.get("eps") or 0.0)
