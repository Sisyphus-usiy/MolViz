"""Bounded, offline diagnostics for one engine-owned PySCF console."""
import math
import re


_PREFIX = (rb"WARN:\s+Krylov solver reached subspace convergence but true residual "
           rb"\|aop\(x\)\+x-b\| = (\S+) exceeds ")
_INACCURATE = re.compile(_PREFIX + rb"requested tolerance (\S+)\. The solution may be inaccurate\.")
_FALLBACK = re.compile(_PREFIX + rb"tolerance (\S+)\. Falling back to per-root solve\.")
_NUMBER = re.compile(rb"[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")
_LIMIT = 65536


def _positive(token):
    if not _NUMBER.fullmatch(token):
        return None
    value = float(token)
    return value if math.isfinite(value) and value > 0 else None


def _lines(stream):
    # An unrelated long line can span many chunks. Never parse a suffix as WARN.
    while chunk := stream.readline(_LIMIT):
        if len(chunk) == _LIMIT and not chunk.endswith(b"\n"):
            while chunk and not chunk.endswith(b"\n"):
                chunk = stream.readline(_LIMIT)
            continue
        yield chunk.strip()


def krylov_diagnostics(path):
    """Pass only the completed attempt's console path constructed by the engine.

    Count emitted warnings, not unique roots. Compare only valid printed pairs:
    residuals and tolerances are printed with different rounding precision.
    """
    inaccurate = fallback = invalid = 0
    peak = tolerance = None
    try:
        with open(path, "rb") as stream:
            for line in _lines(stream):
                if not line.startswith(b"WARN:"):
                    continue
                match = _INACCURATE.fullmatch(line) or _FALLBACK.fullmatch(line)
                if not match:
                    continue
                residual, limit = map(_positive, match.groups())
                if residual is None or limit is None:
                    invalid += 1
                    continue
                if match.re is _INACCURATE:
                    inaccurate += 1
                else:
                    fallback += 1
                if peak is None or residual > peak:
                    peak, tolerance = residual, limit
    except (OSError, ValueError):
        return {}, ["Krylov 控制台日志读取失败，告警次数和残差无法核实。"]

    count = inaccurate + fallback
    if not count and not invalid:
        return {}, []
    summary = dict(count=count, inaccurate_count=inaccurate, fallback_count=fallback,
                   max_residual=peak, tolerance_at_max=tolerance)
    message = "Krylov 求解器警告。"
    if count:
        message += (f"共 {count} 条有效记录，解可能不准确 {inaccurate} 次，"
                    f"回退到逐根求解 {fallback} 次。"
                    f"最大真实残差 {peak:.3e}，对应容差 {tolerance:.1e}。")
    if invalid:
        summary["invalid_count"] = invalid
        message += f"另有 {invalid} 次残差或容差数值无效，无法核实这些记录的精度。"
    return summary, [message]
