# -*- coding: utf-8 -*-
"""勾选式生成 Gaussian 输入。

设计原则（和用户约定过的）：

1. route 行永远可以直接手写：这里只是"帮你把常用关键字拼对"，不改坐标、不动标题；
2. 下拉表第一项就是"自由编写"，选它以后生成器不干扰你手改的 route；
3. 拼出来的 route 先在窗口里预览，你确认了才落盘，落盘默认"另存为"，不覆盖原文件。

Gaussian 路由用实际关键字拼写（例如 EmpiricalDispersion=GD3BJ）。
RI-MP2 是 MolViz/PySCF 的方法名，可用于生成和显示该方法的路由片段。
"""

import re

from . import solvent as _solvent
from .basis import BASES as _BASIS_LIBRARY

# ---------------------------------------------------------------- 选项表
# (键, route 片段, 中文说明)
TASKS = [
    ("opt", "Opt", "几何优化：找到能量最低的结构"),
    ("freq", "Freq", "频率：算振动频率/热力学量（结构要先优化过）"),
    ("optfreq", "Opt Freq", "优化 + 频率：一步到位，最常用"),
    ("sp", "", "单点能：不优化，只算当前结构的能量"),
    ("td", "TD", "激发态（TD-DFT）：算吸收光谱，常用 TD=(NStates=10)"),
]

METHODS = [
    ("B3LYP", "B3LYP：最常用的杂化泛函，便宜、够用"),
    ("B3LYP-D3BJ", "B3LYP + D3(BJ) 色散校正：氢键/弱相互作用必加"),
    ("M06-2X", "M06-2X：主族热化学准，算非共价也不错"),
    ("wB97XD", "wB97X-D：自带色散的长程校正泛函，弱相互作用很稳"),
    ("PBE0", "PBE0：杂化泛函，固体/大体系常用"),
    ("CAM-B3LYP", "CAM-B3LYP：长程校正，电荷转移激发态用"),
    ("HF", "HF：Hartree-Fock，最基础，没电子相关"),
    ("MP2", "MP2：闭壳层二阶 Møller–Plesset 微扰"),
    ("CCSD", "CCSD：闭壳层耦合簇单、双激发"),
    ("CCSD(T)", "CCSD(T)：CCSD 加微扰三重激发校正"),
    ("RI-MP2", "RI-MP2：密度拟合近似（MolViz/PySCF）"),
]

BASES = [(entry.gaussian, "%s：%s" % (entry.name, entry.notes or entry.family))
         for entry in _BASIS_LIBRARY]

# 第一项是气相；其余从 solvent 模块的唯一数据源生成，避免两处溶剂表漂移。
SOLVENTS = [("", "无溶剂（气相）")] + _solvent.display()

# 连续介质模型：气相 / IEF-PCM / SMD。SMD 在 route 里要写成 SCRF=(SMD,Solvent=X)。
SOLVENT_MODELS = [
    ("", "气相（无溶剂）", "Gas phase"),
    ("IEF-PCM", "IEF-PCM", "IEF-PCM"),
    ("SMD", "SMD", "SMD"),
]

SWITCHES = [
    ("ultrafine", "Int=UltraFine", "积分网格加密：优化/频率更准，稍慢一点"),
    ("d3", "EmpiricalDispersion=GD3BJ", "D3(BJ) 色散校正：分子间作用力必加"),
    ("calcfc", "Opt=CalcFC", "优化时每步现算 Hessian：更稳，明显更慢"),
    ("scftight", "SCF=(Tight,MaxCycle=512)", "SCF 收敛更严、多给迭代：能量差一点就报错时用"),
    ("nosymm", "Nosymm", "不按对称性约化：避免对称性引起的怪报错"),
    ("stable", "Stable=Opt", "先检验波函数稳定性再优化：难收敛时用"),
    ("guessmix", "Guess=Mix", "混合初始猜测：开壳层/离子体系常用"),
]

_SWITCH_FRAG = dict((k, f) for k, f, _ in SWITCHES)

# 预设：(键, 显示名, 设置)
PRESETS = [
    ("", "自由编写（不改动 route）", None),
    # 预设里不写 solvent 的项目 = 保持你当前选的溶剂不变
    ("optfreq_b3lyp_631gd", "优化+频率 · B3LYP/6-31G(d)",
     dict(task="optfreq", method="B3LYP", basis="6-31G(d)",
          switches=["ultrafine"])),
    ("opt_b3lyp_d3_solv", "优化 · B3LYP-D3(BJ)/6-31G(d) + 甲醇溶剂",
     dict(task="opt", method="B3LYP-D3BJ", basis="6-31G(d)", solvent="Methanol",
          switches=["ultrafine"])),
    ("optfreq_b3lyp_6311", "优化+频率 · B3LYP/6-311++G(d,p)",
     dict(task="optfreq", method="B3LYP", basis="6-311++G(d,p)",
          switches=["ultrafine"])),
    ("sp_wb97xd_def2tzvp", "单点 · wB97XD/def2-TZVP",
     dict(task="sp", method="wB97XD", basis="def2TZVP", switches=[])),
    ("td_b3lyp_631gd", "TD 单点 · B3LYP/6-31G(d)",
     dict(task="td", method="B3LYP", basis="6-31G(d)", switches=[])),
]


def _method_fragment(method):
    """B3LYP-D3BJ 这种写法要拆成 B3LYP + EmpiricalDispersion=GD3BJ。"""
    if method == "B3LYP-D3BJ":
        return "B3LYP", "EmpiricalDispersion=GD3BJ"
    return method, ""


def build_route(task="optfreq", method="B3LYP", basis="6-31G(d)", solvent="",
                switches=(), extra="", prefix="#p", solvent_model="IEF-PCM"):
    """把选项拼成一条 route 行。

    solvent_model: "" 表示气相；"IEF-PCM" 写 SCRF=(Solvent=X)；
    "SMD" 写 SCRF=(SMD,Solvent=X)。
    """
    parts = [prefix]
    m, m_extra = _method_fragment(method)
    parts.append("%s/%s" % (m, basis))
    frag = dict((k, f) for k, f, _ in TASKS).get(task, "")
    if frag:
        parts.append(frag)
    if solvent and solvent_model:
        if str(solvent_model).upper() == "SMD":
            parts.append("SCRF=(SMD,Solvent=%s)" % solvent)
        else:
            parts.append("SCRF=(Solvent=%s)" % solvent)
    if m_extra and m_extra not in parts:
        parts.append(m_extra)
    for key in switches:
        f = _SWITCH_FRAG.get(key)
        if f and f not in parts:
            parts.append(f)
    extra = (extra or "").strip()
    if extra:
        parts.append(extra)
    return " ".join(parts)


def parse_route(route):
    """从一条已有 route 里反推选项，让面板显示"文件里现在是什么"。"""
    out = dict(task="sp", method="B3LYP", basis="6-31G(d)", solvent="",
               solvent_model="", switches=[], extra="")
    if not route:
        return out
    text = route.strip()
    m = re.search(r"([A-Za-z0-9\-]+(?:\([Tt]\))?)/([A-Za-z0-9\+\-\(\)\*,]+)", text)
    if m:
        out["method"] = m.group(1)
        out["basis"] = m.group(2)
    if re.search(r"\bOpt\b", text) and re.search(r"\bFreq\b", text):
        out["task"] = "optfreq"
    elif re.search(r"\bOpt\b", text):
        out["task"] = "opt"
    elif re.search(r"\bFreq\b", text):
        out["task"] = "freq"
    elif re.search(r"\bTD\b", text):
        out["task"] = "td"
    scr = _solvent.parse_scrf(text)
    rest = text
    if scr:
        model = scr.get("model") or "IEF-PCM"
        # 界面只提供气相 / IEF-PCM / SMD 三种；其它显式模型先按 IEF-PCM 显示，
        # 但原文会留在 extra 里，不静默改写用户手写的 route。
        out["solvent_model"] = model if model in ("IEF-PCM", "SMD") else "IEF-PCM"
        if scr.get("solvent_key"):
            out["solvent"] = _solvent.route_name(scr["solvent_key"])
        elif scr.get("solvent"):
            out["solvent"] = scr["solvent"]
        raw = scr.get("raw")
        if raw:
            rest = rest.replace(raw, " ")
        if model not in ("IEF-PCM", "SMD") and raw:
            out["extra"] = raw
    if "EmpiricalDispersion=GD3BJ" in text and out["method"] == "B3LYP":
        out["method"] = "B3LYP-D3BJ"
    for key, frag, _ in SWITCHES:
        if frag in text:
            out["switches"].append(key)
    # route 里认不出来的部分原样保留，免得手写的东西丢了
    known = [f for _, f, _ in SWITCHES] + ["Opt", "Freq", "TD", "#p", "#"]
    if m:
        known.append(m.group(0))
    for k in sorted(known, key=len, reverse=True):
        rest = rest.replace(k, " ")
    rest = re.sub(r"\s+", " ", rest).strip()
    # extra 里可能已有不认识的 SCRF（例如 C-PCM），保留它；否则用清理后的剩余部分。
    if not out.get("extra"):
        out["extra"] = rest
    else:
        out["extra"] = (out["extra"] + " " + rest).strip()
    return out


def compose_gjf(mol, route, mem="2GB", nproc=8, chk=None):
    """生成完整输入文件文本：%头 + route + 标题 + 电荷自旋 + 坐标。"""
    hdr = []
    if chk:
        hdr.append("%chk=" + chk)
    if mem:
        hdr.append("%Mem=" + mem)
    if nproc:
        hdr.append("%%NProcShared=%d" % int(nproc))
    return mol.to_gjf(route=route, header=hdr)


def describe(route):
    """给状态栏用的一句人话解释。"""
    info = parse_route(route)
    task = dict((k, f) for k, f, _ in TASKS).get(info["task"]) or "单点能"
    parts = [task, "%s/%s" % (info["method"].replace("-D3BJ", ""), info["basis"])]
    if info["solvent"]:
        model = info.get("solvent_model") or "IEF-PCM"
        parts.append("溶剂：" + model + " / " + info["solvent"])
    return " · ".join(parts)
