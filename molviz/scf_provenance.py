"""Read-only provenance for the SCF integral model, not an input option."""
import re


def _basis_name(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value.casefold() in {"auto", "default", "unknown", "none", "not recorded"}:
        return None
    return value if (0 < len(value) <= 128 and value.isprintable()
                     and re.search(r"[A-Za-z]", value)) else None


def clean_integral_model(value):
    """Normalize a serialized actual integral model; unknown never means conventional."""
    if not isinstance(value, dict):
        return None
    kind = value.get("kind")
    auxiliary = value.get("auxiliary_basis")
    if kind == "conventional":
        return {"kind": kind} if auxiliary is None else None
    if kind != "density_fitting":
        return None
    result = {"kind": kind}
    if isinstance(auxiliary, dict) and auxiliary:
        names = {}
        for element, label in auxiliary.items():
            name = _basis_name(label)
            if (not isinstance(element, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,15}", element)
                    or name is None):
                return result
            names[element] = name
        result["auxiliary_basis"] = names
    else:
        name = _basis_name(auxiliary)
        if name is not None:
            result["auxiliary_basis"] = name
    return result


def describe_integral_model(value):
    """Use the same display terms in CLI and detached reports."""
    model = clean_integral_model(value)
    if model is None:
        return "未记录"
    if model["kind"] == "conventional":
        return "常规积分（未用密度拟合）"
    aux = model.get("auxiliary_basis")
    if isinstance(aux, dict):
        aux = "、".join("%s: %s" % (element, aux[element]) for element in sorted(aux))
    return "密度拟合；辅助基组：" + (aux or "未记录")
