"""Built-in Gaussian basis metadata for the offline PySCF backend.

Orbital availability and core sizes checked against PySCF 2.15.1's local
Pople/NWChem tables. Coverage has real gaps (e.g. diffuse Pople variants and
def2 lanthanides). The SDD iodine contraction was checked against the local
ECCE SDD Gaussian94 extract; Stuttgart DZ has the same exponents and
proportional coefficients in each contraction, with the 46-electron ECP.
"""

import re
from dataclasses import dataclass

if not __package__:
    import elements as periodic
else:
    from . import elements as periodic


@dataclass(frozen=True)
class Basis:
    name: str
    aliases: tuple
    family: str
    elements: frozenset
    spherical: bool
    backend_name: str
    ecp: dict | None
    core: dict
    auxbasis: str | None
    notes: str
    gaussian: str


def _entry(name, family, numbers, *, backend=None, aliases=(), cores=(),
           auxbasis=None, notes="", gaussian=None):
    backend = backend or name.lower()
    elements = frozenset(s for s in periodic.symbols() if periodic.znum(s) in numbers)
    core = {s: size for start, end, size in cores for s in elements
            if start <= periodic.znum(s) <= end}
    return Basis(name, aliases, family, elements, family != "pople", backend,
                 {s: backend for s in core} or None, core, auxbasis, notes,
                 gaussian or name)


_DEFTWO = set(range(1, 87)) - set(range(58, 72))
_DEFTWO_CORE = ((37, 54, 28), (55, 57, 46), (72, 86, 60))
_TRIPLE_POPLE = (*range(1, 21), *range(31, 37), 53)
_LANL_CORE = ((11, 29, 10), (30, 30, 18), (31, 47, 28), (48, 48, 36),
              (49, 57, 46), (72, 79, 60), (80, 81, 68), (82, 94, 78))

BASES = (
    _entry("6-31G(d)", "pople", range(1, 37), backend="6-31g*", aliases=("6-31G*",)),
    _entry("6-31+G(d,p)", "pople", range(1, 21), backend="6-31+g**", aliases=("6-31+G**",)),
    _entry("6-311++G(d,p)", "pople", _TRIPLE_POPLE, backend="6-311++g**", aliases=("6-311++G**",)),
    *(_entry(f"def2-{label}", "def2", _DEFTWO, cores=_DEFTWO_CORE,
             aliases=(f"def2{label}",), gaussian=f"def2{label}",
             auxbasis=f"def2-{label.lower()}-ri", notes="覆盖到 Rn；当前表缺 Ce–Lu")
      for label in ("SVP", "TZVP", "TZVPP", "QZVPP", "SVPD")),
    _entry("STO-3G", "other", range(1, 54), notes="最小基组"),
    _entry("3-21G", "pople", range(1, 56)),
    _entry("6-31G", "pople", range(1, 31)),
    _entry("6-31G(d,p)", "pople", range(1, 31), backend="6-31g**", aliases=("6-31G**",)),
    _entry("6-31+G(d)", "pople", range(1, 21), backend="6-31+g*", aliases=("6-31+G*",)),
    _entry("6-31++G(d,p)", "pople", range(1, 31), backend="6-31++g**", aliases=("6-31++G**",)),
    _entry("6-311G(d)", "pople", _TRIPLE_POPLE, backend="6-311g*", aliases=("6-311G*",)),
    _entry("6-311G(d,p)", "pople", _TRIPLE_POPLE, backend="6-311g**", aliases=("6-311G**",)),
    _entry("6-311+G(d,p)", "pople", range(1, 21), backend="6-311+g**", aliases=("6-311+G**",)),
    *(_entry(f"cc-pV{label}Z", "dunning", set(range(1, 37)) - {19},
             auxbasis=f"cc-pv{label.lower()}z-ri") for label in "DTQ"),
    _entry("LANL2DZ", "other", (1, *range(3, 58), *range(72, 84), 92, 93, 94),
           cores=_LANL_CORE),
    _entry("SDD", "other", (53,), backend="stuttgartdz", cores=((53, 53, 46),),
           notes="已核对的本地实现仅限 I"),
)


def key(name):
    return "".join(str(name or "6-31G(d)").lower().split())


_NAMES = {key(alias): entry for entry in BASES for alias in (entry.name, *entry.aliases)}
_RELATIVITY = re.compile(
    r"\b(?:DKH\d*|Douglas[- ]Kroll[- ]Hess|X2C|ZORA)\b", re.I)
_ANGULAR = re.compile(r"(?<![\w-])(5D|6D|7F|10F)(?![\w-])", re.I)
_EXTERNAL_ECP = re.compile(r"(?<![\w-])(?:pseudo(?:potential)?|ecp)\s*[=(]", re.I)
# The PySCF task contract and its durable geometry records use Angstrom.
_ROUTE_UNITS = re.compile(r"(?<![\w-])units(?![\w-])", re.I)
_ROUTE_ANGSTROM_VALUE = re.compile(
    r"\s*(?:=\s*(?:\(\s*(?:angs?|angstroms?)\s*\)|(?:angs?|angstroms?))"
    r"|\(\s*(?:angs?|angstroms?)\s*\))(?=\s|$)", re.I)


def lookup(name):
    return _NAMES.get(key(name))


def applicable(symbols):
    required = {periodic.norm(s) for s in symbols}
    return [entry.name for entry in BASES if required <= entry.elements]


def require(name, symbols):
    entry = lookup(name)
    required = {periodic.norm(s) for s in symbols}
    missing = required - entry.elements if entry else required
    if entry is None or missing:
        choices = "、".join(applicable(symbols)) or "内置库无可用项，可提供 Gen/GenECP"
        raise ValueError("基组 %s 不覆盖元素 %s 或不在内置库中；可用基组：%s"
                         % (name, "、".join(sorted(missing)), choices))
    return entry


def route_spherical(route, default):
    conventions = {token.upper() in {"5D", "7F"} for token in _ANGULAR.findall(route)}
    if len(conventions) > 1:
        raise ValueError("PySCF 未支持混用 5D/10F 或 6D/7F")
    return next(iter(conventions), default)


def validate_route(route, method, basis_name):
    for units in _ROUTE_UNITS.finditer(route or ""):
        if not _ROUTE_ANGSTROM_VALUE.match(route, units.end()):
            raise ValueError("PySCF 的 GJF Cartesian 坐标只接受 Å（Angstrom）；"
                             "请先把全体坐标换算为 Å，再删除 Units 或使用 Units=Angstrom。"
                             "如原坐标为 Bohr，乘以 0.52917721092")
    match = _RELATIVITY.search(" ".join((route or "", str(method or ""), str(basis_name or ""))))
    if match:
        raise ValueError("相对论方法 %s 未支持" % match.group())
    if _EXTERNAL_ECP.search(route or ""):
        raise ValueError("独立 ECP/Pseudo route 选项未支持；请使用 GenECP 或内置配套 ECP")


def resolve(name, symbols, route, data, job_type):
    """Validate the requested basis model without importing PySCF."""
    validate_route(route, "", name)
    unique = set(symbols)
    if key(name) in {"gen", "genecp"}:
        spherical = route_spherical(route, True)
        if job_type == "scan":
            raise ValueError("扫描未支持 Gen/GenECP")
        shells = data.get("gen_basis")
        if not isinstance(shells, dict) or unique != shells.keys():
            raise ValueError("Gen/GenECP 需要提供覆盖所有元素的结构化 Gen 段")
        ecps = data.get("gen_ecp") or {}
        if key(name) == "gen" and ecps:
            raise ValueError("Gen 搭配 ECP 时必须使用 GenECP")
        if key(name) == "genecp" and not ecps:
            raise ValueError("GenECP 缺少 ECP 数据")
        if not isinstance(ecps, dict) or ecps.keys() - unique:
            raise ValueError("GenECP 元素必须属于分子")
        core = {}
        for symbol, data in ecps.items():
            if isinstance(data, str):
                count = require(data, [symbol]).core.get(symbol)
            else:
                count = data[0] if isinstance(data, (list, tuple)) and data else None
            if type(count) is not int or not 0 < count < periodic.znum(symbol):
                raise ValueError("元素 %s 的 ECP 芯电子数无效：%r" % (symbol, count))
            core[symbol] = count
        for symbol, orbital in shells.items():
            if isinstance(orbital, str):
                named = require(orbital, [symbol])
                if named.spherical != spherical:
                    raise ValueError("Gen 中 %s 的 %s 与 route 的 5D/6D、7F/10F 约定不一致"
                                     % (symbol, orbital))
                expected = named.core.get(symbol)
                if expected and core.get(symbol) != expected:
                    raise ValueError("%s 的 %s 轨道基组需要 %d 芯电子的 ECP"
                                     % (symbol, orbital, expected))
        return None, spherical, core

    if data.get("gen_basis") or data.get("gen_ecp"):
        raise ValueError("Gen/GenECP 数据需要匹配的基组声明")
    entry = require(name, symbols)
    spherical = route_spherical(route, entry.spherical)
    if spherical != entry.spherical:
        raise ValueError("route 的 5D/6D、7F/10F 约定与 %s 不一致" % entry.name)
    return entry, spherical, {s: entry.core.get(s, 0) for s in unique}
