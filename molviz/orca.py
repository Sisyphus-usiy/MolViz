"""Extract ORCA geometry and terminal results from plain text output."""
from pathlib import Path
import re

from . import elements
from .structure import Molecule

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?"
_ORCA = re.compile(r"(?:\bO\s+R\s+C\s+A\b|\bORCA\s+(?:TERMINATED|VERSION)\b|"
                   r"\bORCA\s+PROGRAM\s+SYSTEM\b)", re.I)
# 一次独立程序启动的标志：ORCA 的 ASCII banner，或者程序头里的版本行。
_PROGRAM_START = re.compile(r"(?:\bO\s+R\s+C\s+A\b|\bORCA\s+VERSION\b|"
                            r"\bProgram Version\b)", re.I)


def looks_like(text):
    return bool(_ORCA.search(text))


def _substantive(line):
    """这一行是不是"真正的内容"（不是空行、也不是程序启动标志）。"""
    return bool(line.strip()) and not _PROGRAM_START.search(line)


def _split_segments(lines):
    """把输出切成若干段，每段对应一次独立的 ORCA 程序启动。

    同一份输出里可能有多个作业（例如续算、拼接的日志）。旧实现把整份文本的
    "ORCA TERMINATED NORMALLY"/能量累加起来，于是前一段正常结束、后一段被
    截断时仍报"正常结束"并给出后一段的 -2 能量。切段后只认最后一段的终态。

    banner 和紧随其后的 "Program Version" 属于同一个程序头：当前段还没有
    实质内容时，新版标志不切段。
    """
    segments = []
    current = None
    for number, line in enumerate(lines, 1):
        if _PROGRAM_START.search(line) and current is not None:
            if any(_substantive(item) for item in current["lines"]):
                segments.append(current)
                current = None
        if current is None:
            current = dict(index=len(segments) + 1, start_line=number, lines=[])
        current["lines"].append(line)
    if current is not None:
        segments.append(current)
    # 结尾只剩一个光秃秃的程序头（banner/版本行，没有别的实质内容）时不算新的一段：
    # 有些输出的页脚会重复打 banner，不能因此把正常结束的文件判成截断。
    while len(segments) > 1 and not any(_substantive(item)
                                        for item in segments[-1]["lines"]):
        segments[-2]["lines"].extend(segments[-1]["lines"])
        segments.pop()
    for index, part in enumerate(segments, 1):
        part["index"] = index
    return segments


def _scan(lines):
    """扫描一段输出：能量、终态、几何、频率、电荷多重度。"""
    data = dict(version=None, normal_termination=False, energy=None, opt_steps=0,
                optimization_completed=False, frequencies=[], imaginary=[], error=None,
                charge=None, mult=None, atoms=[])
    in_freq = False
    frame = None
    for line in lines:
        upper = line.upper()
        if "ORCA TERMINATED NORMALLY" in upper:
            data["normal_termination"] = True
        if "THE OPTIMIZATION HAS CONVERGED" in upper or "OPTIMIZATION RUN DONE" in upper:
            data["optimization_completed"] = True
        if "ORCA FINISHED BY ERROR TERMINATION" in upper or "OPTIMIZATION DID NOT CONVERGE" in upper:
            data["error"] = line.strip()
        if "VIBRATIONAL FREQUENCIES" in upper:
            in_freq = True
            data["frequencies"] = []
        if "NORMAL MODES" in upper or "IR SPECTRUM" in upper:
            in_freq = False
        if in_freq:
            freq = re.match(rf"\s*\d+\s*:\s*({_NUM})\s*cm", line, re.I)
            if freq:
                data["frequencies"].append(_float(freq[1]))
        for key, pattern, convert in (
            ("version", r"Program Version\s+([\w.]+)", str),
            ("energy", rf"FINAL SINGLE POINT ENERGY\s+({_NUM})", _float),
            ("opt_steps", r"GEOMETRY OPTIMIZATION CYCLE\s+(\d+)", int),
            ("charge", r"Total Charge\s+.*?([-+]?\d+)\s*$", int),
            ("mult", r"Multiplicity\s+.*?(\d+)\s*$", int),
        ):
            match = re.search(pattern, line, re.I)
            if match:
                data[key] = convert(match[1])
        if "CARTESIAN COORDINATES (ANGSTROEM)" in upper or "CARTESIAN COORDINATES (ANGSTROM)" in upper:
            frame = []
        elif frame is not None:
            atom = re.fullmatch(rf"\s*([A-Za-z]{{1,2}})\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*", line)
            if atom and elements.is_element(atom[1]):
                frame.append([atom[1], *map(_float, atom.groups()[1:])])
                data["atoms"] = frame
            elif frame:
                frame = None
    data["imaginary"] = [freq for freq in data["frequencies"] if freq < 0]
    return data


def parse_text(text):
    lines = text.splitlines()
    result = dict(version=None, normal_termination=False, energy=None, opt_steps=0,
                  optimization_completed=False, frequencies=[], imaginary=[], error=None,
                  charge=None, mult=None, problems=[], atoms=[], segments=[])
    if not looks_like(text):
        result["problems"].append("ORCA program header or termination marker missing")
    parts = _split_segments(lines) or [dict(index=1, start_line=0, lines=[])]
    scanned = []
    for part in parts:
        data = _scan(part["lines"])
        data["index"] = part["index"]
        data["start_line"] = part["start_line"]
        scanned.append(data)
    last = scanned[-1]
    # 终态、能量、几何、频率只认最后一段：前面正常结束不能替后面截断的那段开脱。
    for key in ("normal_termination", "optimization_completed", "error", "energy",
                "frequencies", "atoms"):
        result[key] = last[key]
    result["imaginary"] = [freq for freq in last["frequencies"] if freq < 0]
    # 版本/电荷/多重度是整份计算的输入信息，最后一段没写就沿用前一段。
    for key in ("version", "charge", "mult"):
        for data in reversed(scanned):
            if data[key] is not None:
                result[key] = data[key]
                break
    steps = [data["opt_steps"] for data in scanned if data["opt_steps"]]
    result["opt_steps"] = last["opt_steps"] or (steps[-1] if steps else 0)
    result["segments"] = [dict(index=data["index"], start_line=data["start_line"],
                               version=data["version"], energy=data["energy"],
                               normal_termination=data["normal_termination"],
                               optimization_completed=data["optimization_completed"],
                               error=data["error"], opt_steps=data["opt_steps"],
                               charge=data["charge"], mult=data["mult"],
                               n_atoms=len(data["atoms"]),
                               n_frequencies=len(data["frequencies"]),
                               imaginary=data["imaginary"])
                          for data in scanned]
    if len(scanned) > 1 and not last["normal_termination"]:
        result["problems"].append(
            "ORCA 输出含 %d 个程序段，最后一段（第 %d 段，从第 %d 行开始）没有正常结束；"
            "前面 %d 段的能量和终态不能当作最终结果"
            % (len(scanned), last["index"], last["start_line"],
               sum(1 for data in scanned[:-1] if data["normal_termination"])))
    if not result["normal_termination"]:
        result["problems"].append("ORCA normal termination missing")
    if result["energy"] is None:
        result["problems"].append("ORCA final energy missing")
    return result


def _float(value):
    return float(value.replace("D", "E").replace("d", "e"))


def parse(path):
    try:
        return parse_text(Path(path).read_text(encoding="utf-8-sig", errors="replace"))
    except OSError as exc:
        result = parse_text("")
        result["problems"].insert(0, str(exc))
        return result


def molecule(data):
    if not data["atoms"]:
        raise ValueError("ORCA Cartesian geometry missing")
    mol = Molecule()
    mol.title = "ORCA output"
    for symbol, *coords in data["atoms"]:
        mol.add_atom(symbol, coords)
    if data["charge"] is not None:
        mol.charge = data["charge"]
    if data["mult"] is not None:
        mol.mult = data["mult"]
    mol.calculation_data = data
    return mol
