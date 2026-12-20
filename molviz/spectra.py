"""NumPy-only IR, UV-Vis and CD line lists, broadened spectra and export."""

import csv
from html import escape
from io import StringIO
from math import floor, isfinite, log, pi, sqrt
from operator import index
from pathlib import Path

import numpy as np


# Report y as the intensity in a 1 cm^-1 reference bandwidth.
_REFERENCE_BANDWIDTH_CM = 1.0
_MAX_PROFILE_ELEMENTS = 1_000_000


def _paired_arrays(first, second, first_name, second_name):
    arrays = []
    for values, name in ((first, first_name), (second, second_name)):
        array = np.asarray(values)
        if array.ndim != 1 or np.iscomplexobj(array):
            raise ValueError(f"{name} must be a real one-dimensional array")
        try:
            array = array.astype(np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")
        arrays.append(array)
    a, b = arrays
    if a.shape != b.shape:
        raise ValueError(f"{first_name} and {second_name} must have the same length")
    if np.any(b < 0):
        raise ValueError(f"{second_name} must be nonnegative")
    return a, b


def _ir_lines(freqs, intensities):
    freq, strength = _paired_arrays(freqs, intensities, "freqs", "intensities")
    # Nonpositive frequencies are rigid or imaginary modes, not IR sticks.
    active = (freq > 0) & (strength > 0)
    return freq[active], strength[active]


def stick_spectrum(freqs, intensities, *, xmin=400.0, xmax=4000.0,
                   step=1.0, width=20.0, kind="lorentzian") -> tuple[np.ndarray, np.ndarray]:
    """Return an ascending grid and the area-normalized sum of IR profiles.

    Width is the Lorentzian half width at half maximum or the Gaussian
    standard deviation. Profiles integrate to their stick strengths on
    the full real line. A finite window clips tails without renormalization.
    """
    if not all(isfinite(value) for value in (xmin, xmax, step, width)):
        raise ValueError("Spectrum bounds, step and width must be finite")
    if xmax <= xmin or step <= 0 or width <= 0:
        raise ValueError("Require xmin < xmax and positive step and width")
    if kind not in ("lorentzian", "gaussian"):
        raise ValueError("kind must be 'lorentzian' or 'gaussian'")

    freq, strength = _ir_lines(freqs, intensities)
    intervals = (xmax - xmin) / step
    if not isfinite(intervals) or intervals >= np.iinfo(np.intp).max - 1:
        raise ValueError("Spectrum grid is too large")
    n = floor(np.nextafter(intervals, np.inf)) + 1
    x = xmin + step * np.arange(n, dtype=np.float64)
    x[-1] = min(x[-1], xmax)
    if not np.isfinite(x).all() or (n > 1 and np.any(x[1:] <= x[:-1])):
        raise ValueError("Grid is not representable at this step and range")
    y = np.zeros_like(x)
    # Batch lines to bound temporary allocations for large line lists.
    batch = max(1, _MAX_PROFILE_ELEMENTS // n)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for start in range(0, len(freq), batch):
            stop = min(start + batch, len(freq))
            profile = (x[None, :] - freq[start:stop, None]) / width
            np.square(profile, out=profile)
            if kind == "lorentzian":
                profile += 1.0
                np.reciprocal(profile, out=profile)
                normalization = _REFERENCE_BANDWIDTH_CM / pi
            else:
                profile *= -0.5
                np.exp(profile, out=profile)
                normalization = _REFERENCE_BANDWIDTH_CM / sqrt(2 * pi)
            profile *= ((strength[start:stop] * normalization) / width)[:, None]
            y += profile.sum(axis=0)
    if not np.isfinite(y).all():
        raise ValueError("Spectrum intensity is not representable for this width")
    return x, y


def peaks(freqs, intensities, *, min_intensity=0.0, merge_cm=5.0) -> list[dict]:
    """Group sticks by span, then sort by summed strength and wavenumber.

    Width is the group's wavenumber span in cm^-1. The representative
    wavenumber is the intensity-weighted centroid. The threshold applies
    after merging.
    """
    if not isfinite(merge_cm) or merge_cm < 0:
        raise ValueError("merge_cm must be finite and nonnegative")
    if not isfinite(min_intensity) or min_intensity < 0:
        raise ValueError("min_intensity must be finite and nonnegative")

    freq, strength = _ir_lines(freqs, intensities)
    order = np.argsort(freq, kind="stable")
    freq, strength = freq[order], strength[order]
    result = []
    start = 0
    while start < len(freq):
        stop = start + 1
        while stop < len(freq) and freq[stop] - freq[start] <= merge_cm:
            stop += 1
        group = strength[start:stop]
        with np.errstate(over="ignore"):
            total = float(group.sum())
        if not isfinite(total):
            raise ValueError("Merged intensity is not representable")
        if total >= min_intensity:
            offset = (group / total) @ (freq[start:stop] - freq[start])
            result.append({
                "wavenumber": float(freq[start] + offset),
                "intensity": total,
                "width": float(freq[stop - 1] - freq[start]),
            })
        start = stop
    return sorted(result, key=lambda peak: (-peak["intensity"], peak["wavenumber"]))


def to_csv(path, x, y, *, header=("wavenumber_cm-1", "intensity_km_mol")) -> str:
    """Write a UTF-8 CSV, including the two-column header for empty data."""
    x, y = _paired_arrays(x, y, "x", "y")
    if isinstance(header, str):
        raise ValueError("header must contain two column names")
    columns = tuple(header)
    if len(columns) != 2:
        raise ValueError("header must contain two column names")
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(x, y))
    return str(destination)


def svg_text(x, y, *, width=900, height=320, title="IR spectrum",
             stroke="#4C97F5", bg="#0B0D11", axis="#8B95A7", fg="#EDF1F8") -> str:
    """Return a standalone SVG string with the conventional high-to-low IR x-axis."""
    x, y = _paired_arrays(x, y, "x", "y")
    width, height = index(width), index(height)
    if width <= 0 or height <= 0:
        raise ValueError("SVG width and height must be positive integers")

    view_w, view_h = max(width, 320), max(height, 225)
    left, top, right, bottom = 70, 47, view_w - 28, view_h - 58
    xmin, xmax = (float(x.min()), float(x.max())) if x.size else (400.0, 4000.0)
    if xmin == xmax:
        half = max(0.5, abs(xmin) * 1e-10)
        xmin, xmax = xmin - half, xmax + half
    ymax = float(y.max()) if y.size and np.any(y) else 1.0
    if not isfinite(xmax - xmin) or xmax <= xmin:
        raise ValueError("SVG x-coordinate range is not representable")
    title, stroke, bg, axis, fg = (escape(str(value), quote=True)
                                  for value in (title, stroke, bg, axis, fg))
    mid = (left + right) / 2

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {view_w} {view_h}" role="img" aria-labelledby="spectrum-title">',
        f'<title id="spectrum-title">{title}</title>',
        f'<rect width="{view_w}" height="{view_h}" fill="{bg}"/>',
        '<g font-family="sans-serif">',
        f'<text x="{left}" y="26" fill="{fg}" font-size="17">{title}</text>',
        f'<g stroke="{axis}" stroke-width="1">',
        f'<line id="x-axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>',
        f'<line id="y-axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/>',
    ]
    x_ticks = list(zip(np.linspace(left, right, 5), np.linspace(xmax, xmin, 5)))
    y_ticks = list(zip(np.linspace(bottom, top, 5), np.linspace(0, ymax, 5)))
    for px, _ in x_ticks:
        svg.append(f'<line x1="{px:.2f}" y1="{bottom}" x2="{px:.2f}" y2="{bottom + 5}"/>')
    for py, _ in y_ticks:
        svg.append(f'<line x1="{left - 5}" y1="{py:.2f}" x2="{left}" y2="{py:.2f}"/>')
    svg.extend(['</g>', f'<g fill="{axis}" font-size="11">'])
    for px, value in x_ticks:
        svg.append(f'<text x="{px:.2f}" y="{bottom + 20}" text-anchor="middle">{value:.5g}</text>')
    for py, value in y_ticks:
        svg.append(f'<text x="{left - 9}" y="{py + 4:.2f}" text-anchor="end">{value:.5g}</text>')
    svg.extend([
        f'<text x="{mid}" y="{view_h - 14}" text-anchor="middle">Wavenumber (cm⁻¹)</text>',
        f'<text x="15" y="{(top + bottom) / 2}" '
        f'transform="rotate(-90 15 {(top + bottom) / 2})" text-anchor="middle">Intensity (km/mol)</text>',
        '</g>',
    ])
    if x.size:
        px = left + (xmax - x) / (xmax - xmin) * (right - left)
        py = bottom - y / ymax * (bottom - top)
        points = " ".join(f"{a:.3f},{b:.3f}" for a, b in zip(px, py))
        svg.append(f'<polyline fill="none" stroke="{stroke}" stroke-width="1.6" points="{points}"/>')
        if x.size == 1:
            svg.append(f'<circle cx="{px[0]:.3f}" cy="{py[0]:.3f}" r="2" fill="{stroke}"/>')
    else:
        svg.append(f'<text x="{mid}" y="{(top + bottom) / 2}" fill="{axis}" '
                   'font-size="13" text-anchor="middle">No data</text>')
    svg.extend(['</g>', '</svg>'])
    return "\n".join(svg) + "\n"


def to_svg(path, x, y, *, width=900, height=320, title="IR spectrum",
           stroke="#4C97F5", bg="#0B0D11", axis="#8B95A7", fg="#EDF1F8") -> str:
    """Write a standalone SVG file (see svg_text for parameters)."""
    text = svg_text(x, y, width=width, height=height, title=title, stroke=stroke,
                    bg=bg, axis=axis, fg=fg)
    destination = Path(path)
    destination.write_text(text, encoding="utf-8")
    return str(destination)


# --------------------------------------------------------------- UV-Vis / CD
#: hc in eV*nm (CODATA 2018).
_WAVELENGTH_NM_EV = 1239.841984
_BROADENING_KINDS = ("gaussian", "lorentzian")


def _finite_float(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("%s 必须是数字" % label) from exc
    if not isfinite(number):
        raise ValueError("%s 必须是有限值" % label)
    return number


def excitation_table(excitations, *, require_oscillator=False, require_rotatory=False):
    """Normalize TD excitation dicts (energy_ev/ev, nm, f, rotatory_strength)."""
    if isinstance(excitations, dict) or not isinstance(excitations, (list, tuple)):
        raise ValueError("excitations 必须是激发态列表")
    if not excitations:
        raise ValueError("excitations 不能为空（没有 TD 激发态）")
    rows = []
    for position, item in enumerate(excitations, 1):
        if not isinstance(item, dict):
            raise ValueError("第 %d 个激发态不是字典" % position)
        energy = None
        for key in ("energy_ev", "ev"):
            if item.get(key) is not None:
                energy = _finite_float(item[key], "第 %d 个激发态的激发能" % position)
                break
        if energy is None:
            raise ValueError("第 %d 个激发态缺少激发能（energy_ev / ev）" % position)
        if energy <= 0:
            raise ValueError("第 %d 个激发态的激发能必须大于 0" % position)
        wavelength = None
        for key in ("wavelength_nm", "nm"):
            if item.get(key) is not None:
                wavelength = _finite_float(item[key], "第 %d 个激发态的波长" % position)
                break
        if wavelength is None or wavelength <= 0:
            wavelength = _WAVELENGTH_NM_EV / energy
        strength = None
        for key in ("oscillator_strength", "f"):
            if item.get(key) is not None:
                strength = _finite_float(item[key], "第 %d 个激发态的振子强度" % position)
                break
        if strength is None:
            if require_oscillator:
                raise ValueError("第 %d 个激发态缺少振子强度（oscillator_strength / f）"
                                 % position)
        elif strength < 0:
            raise ValueError("第 %d 个激发态的振子强度不能为负" % position)
        rotatory = None
        for key in ("rotatory_strength", "rotatory", "R"):
            if item.get(key) is not None:
                rotatory = _finite_float(item[key], "第 %d 个激发态的旋转强度" % position)
                break
        if rotatory is None and require_rotatory:
            raise ValueError("CD 需要旋转强度：第 %d 个激发态缺少有限 rotatory_strength"
                             % position)
        try:
            state = int(item.get("index"))
        except (TypeError, ValueError):
            state = position
        rows.append({
            "index": state,
            "energy_ev": energy,
            "wavelength_nm": float(wavelength),
            "oscillator_strength": strength,
            "rotatory_strength": rotatory,
        })
    return rows


def _spectrum_grid(range_ev, points):
    try:
        low, high = float(range_ev[0]), float(range_ev[1])
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise ValueError("range_ev 必须是 (lo, hi) 两个数") from exc
    if not (isfinite(low) and isfinite(high)) or low >= high:
        raise ValueError("range_ev 需要有限且 lo < hi")
    try:
        count = index(points)
    except TypeError as exc:
        raise ValueError("points 必须是整数") from exc
    if count < 2:
        raise ValueError("points 至少为 2")
    return low, high, count, np.linspace(low, high, count)


def _broadening_parameters(broadening, sigma_ev):
    if broadening not in _BROADENING_KINDS:
        raise ValueError("broadening 只支持 'gaussian' 或 'lorentzian'")
    sigma = _finite_float(sigma_ev, "sigma_ev")
    if sigma < 0:
        raise ValueError("sigma_ev 不能为负")
    return sigma


def _nearest_grid(x, energies):
    positions = np.searchsorted(x, energies)
    positions = np.clip(positions, 0, len(x) - 1)
    left = np.clip(positions - 1, 0, len(x) - 1)
    use_left = np.abs(x[left] - energies) <= np.abs(x[positions] - energies)
    nearest = np.where(use_left, left, positions)
    inside = (energies >= x[0]) & (energies <= x[-1])
    return nearest, inside


def _profile_curve(x, energies, strengths, sigma, kind):
    """Area-normalized broadening; each profile integrates to its strength."""
    y = np.zeros_like(x)
    if sigma == 0:
        nearest, inside = _nearest_grid(x, energies)
        np.add.at(y, nearest[inside], strengths[inside])
        return y
    batch = max(1, _MAX_PROFILE_ELEMENTS // max(1, len(x)))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for start in range(0, len(energies), batch):
            stop = min(start + batch, len(energies))
            z = (x[None, :] - energies[start:stop, None]) / sigma
            if kind == "gaussian":
                z *= z
                z *= -0.5
                np.exp(z, out=z)
                np.multiply(z, (strengths[start:stop] / (sigma * sqrt(2.0 * pi)))[:, None],
                            out=z)
            else:
                np.square(z, out=z)
                z += 1.0
                np.reciprocal(z, out=z)
                np.multiply(z, (strengths[start:stop] / (pi * sigma))[:, None], out=z)
            y += z.sum(axis=0)
    return y


def _peak_candidates(y, signed):
    if len(y) < 2:
        return [0]
    candidates = list(np.flatnonzero((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:])) + 1)
    if signed:
        candidates.extend(np.flatnonzero((y[1:-1] <= y[:-2]) & (y[1:-1] < y[2:])) + 1)
    return sorted(set(int(value) for value in candidates))


def _half_width(x, curve, peak, half):
    """FWHM from the nearest half-height crossings on both sides."""
    left_cross = np.flatnonzero(curve[:peak] <= half)
    right_cross = np.flatnonzero(curve[peak + 1:] <= half)
    if left_cross.size == 0 or right_cross.size == 0:
        return None
    k = int(left_cross[-1])
    m = int(peak + 1 + right_cross[0])
    left = float(np.interp(half, [curve[k], curve[k + 1]], [x[k], x[k + 1]]))
    right = float(np.interp(half, [curve[m], curve[m - 1]], [x[m], x[m - 1]]))
    if not (isfinite(left) and isfinite(right)):
        return None
    return right - left


def _curve_peaks(x, y, rows, strength_key, sigma, kind, min_intensity, signed):
    energies = np.array([row["energy_ev"] for row in rows], dtype=float)
    strengths = np.array([row[strength_key] for row in rows], dtype=float)
    step = float(x[1] - x[0]) if len(x) > 1 else 0.0
    scale = float(np.abs(y).max()) if len(y) else 0.0
    if scale == 0.0:
        return []
    peaks = []
    for position in _peak_candidates(y, signed):
        left = float(y[position - 1]) if position > 0 else float(y[position])
        center = float(y[position])
        right = float(y[position + 1]) if position + 1 < len(y) else float(y[position])
        delta = 0.0
        denominator = left - 2.0 * center + right
        if denominator != 0.0 and 0 < position < len(y) - 1:
            delta = 0.5 * (left - right) / denominator
            delta = min(0.5, max(-0.5, delta))
        energy = float(x[position] + delta * step)
        intensity = center - (left - right) * delta / 4.0
        if not (isfinite(energy) and isfinite(intensity)):
            continue
        if abs(intensity) <= max(1e-12, scale * 1e-9):
            continue
        if intensity < 0.0 and not signed:
            continue
        sign = 1.0 if intensity > 0.0 else -1.0
        curve = y * sign
        half = abs(intensity) / 2.0
        width = _half_width(x, curve, position, half)
        if sigma == 0.0:
            weight = (np.abs(energies - energy) < max(1e-12, step * 1e-6)).astype(float)
        else:
            z = (energy - energies) / sigma
            if kind == "gaussian":
                weight = np.exp(-0.5 * z * z)
            else:
                weight = 1.0 / (1.0 + z * z)
        weight = weight * np.abs(strengths)
        total = float(weight.sum())
        if total > 0.0:
            assignment = int(weight.argmax())
            purity = float(weight[assignment] / total)
        else:
            assignment = None
            purity = None
        if abs(intensity) < min_intensity:
            continue
        peaks.append({
            "energy_ev": energy,
            "wavelength_nm": _WAVELENGTH_NM_EV / energy,
            "intensity": intensity,
            "fwhm_ev": width,
            "assignment": rows[assignment]["index"] if assignment is not None else None,
            "oscillator_strength":
                rows[assignment]["oscillator_strength"] if assignment is not None else None,
            "rotatory_strength":
                rows[assignment]["rotatory_strength"] if assignment is not None else None,
            "purity": purity,
        })
    return sorted(peaks, key=lambda peak: peak["energy_ev"])


def _stick_peaks(rows, strength_key, low, high, min_intensity):
    peaks = []
    for row in rows:
        strength = row[strength_key]
        if strength is None or strength == 0.0:
            continue
        if not (low - 1e-12 <= row["energy_ev"] <= high + 1e-12):
            continue
        if abs(strength) < min_intensity:
            continue
        peaks.append({
            "energy_ev": float(row["energy_ev"]),
            "wavelength_nm": float(row["wavelength_nm"]),
            "intensity": float(strength),
            "fwhm_ev": 0.0,
            "assignment": row["index"],
            "oscillator_strength": row["oscillator_strength"],
            "rotatory_strength": row["rotatory_strength"],
            "purity": 1.0,
        })
    return sorted(peaks, key=lambda peak: peak["energy_ev"])


def _spectrum_from_rows(rows, kind, strength_key, broadening, sigma_ev,
                        range_ev, points, min_intensity):
    sigma = _broadening_parameters(broadening, sigma_ev)
    if not isfinite(min_intensity) or min_intensity < 0:
        raise ValueError("min_intensity 必须有限且非负")
    low, high, count, x = _spectrum_grid(range_ev, points)
    energies = np.array([row["energy_ev"] for row in rows], dtype=float)
    strengths = np.array([row[strength_key] for row in rows], dtype=float)
    y = _profile_curve(x, energies, strengths, sigma, broadening)
    if not np.isfinite(y).all():
        raise ValueError("展宽强度无法表示（检查 sigma_ev 或能量范围）")
    signed = kind == "cd"
    if sigma == 0.0:
        peaks = _stick_peaks(rows, strength_key, low, high, min_intensity)
    else:
        peaks = _curve_peaks(x, y, rows, strength_key, sigma, broadening,
                             min_intensity, signed)
    if sigma == 0.0:
        kernel_fwhm = None
    elif signed:
        kernel_fwhm = 2.0 * sigma
    elif broadening == "gaussian":
        kernel_fwhm = 2.0 * sqrt(2.0 * log(2.0)) * sigma
    else:
        kernel_fwhm = 2.0 * sigma
    integral = float(np.sum((y[1:] + y[:-1]) * 0.5 * np.diff(x)))
    return {
        "kind": kind,
        "x": x,
        "y": y,
        "peaks": peaks,
        "sticks": [dict(row) for row in rows],
        "broadening": broadening,
        "sigma_ev": float(sigma),
        "kernel_fwhm_ev": kernel_fwhm,
        "range_ev": (float(low), float(high)),
        "points": int(count),
        "nstates": len(rows),
        "total_strength": float(strengths.sum()),
        "total_absolute_strength": float(np.abs(strengths).sum()),
        "integral": integral,
    }


def uv_vis(excitations, broadening="gaussian", sigma_ev=0.15,
           range_ev=(1.0, 8.0), points=800, min_intensity=0.0) -> dict:
    """Broadened UV-Vis absorption from TD excitations.

    Each state contributes its oscillator strength as an area-normalized
    Gaussian (sigma_ev = standard deviation, eV) or Lorentzian (sigma_ev =
    HWHM). sigma_ev=0 returns sticks instead of a curve. Missing or
    non-finite oscillator strengths raise ValueError.
    """
    rows = excitation_table(excitations, require_oscillator=True)
    return _spectrum_from_rows(rows, "uv-vis", "oscillator_strength", broadening,
                               sigma_ev, range_ev, points, min_intensity)


def cd(excitations, broadening="gaussian", sigma_ev=0.15,
       range_ev=(1.0, 8.0), points=800, min_intensity=0.0) -> dict:
    """Broadened circular-dichroism spectrum from TD excitations.

    Every state must carry a finite rotatory_strength; otherwise ValueError
    ("CD 需要旋转强度..."). There is deliberately no zero-curve fallback.
    """
    rows = excitation_table(excitations, require_rotatory=True)
    return _spectrum_from_rows(rows, "cd", "rotatory_strength", broadening,
                               sigma_ev, range_ev, points, min_intensity)


def auto_range(excitations, *, padding_ev=1.0, floor_ev=(1.0, 8.0)) -> tuple:
    """Cover the standard 1-8 eV window, expanding a side only for outside states."""
    rows = excitation_table(excitations)
    padding = _finite_float(padding_ev, "padding_ev")
    if padding < 0:
        raise ValueError("padding_ev 不能为负")
    try:
        floor_low, floor_high = float(floor_ev[0]), float(floor_ev[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("floor_ev 必须是 (lo, hi) 两个数") from exc
    if not (isfinite(floor_low) and isfinite(floor_high)) or floor_low >= floor_high:
        raise ValueError("floor_ev 需要有限且 lo < hi")
    energies = [row["energy_ev"] for row in rows]
    low = max(0.05, min(floor_low, min(energies) - padding))
    high = max(floor_high, max(energies) + padding)
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def _nice_ticks(low, high, target=6):
    span = float(high) - float(low)
    if not isfinite(span) or span <= 0.0:
        return [float(low)]
    raw = span / max(2, target)
    magnitude = 10.0 ** floor(np.log10(raw))
    step = magnitude
    for factor in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= factor * magnitude:
            step = factor * magnitude
            break
    start = float(np.ceil(low / step) * step)
    ticks = []
    value = start
    while value <= high + step * 1e-9 and len(ticks) < 60:
        ticks.append(round(value, 10))
        value += step
    return ticks


def _format_number(value):
    if value is None:
        return ""
    return "%.10g" % float(value)


def spectrum_csv_text(spectrum) -> str:
    """One row per excited state: energy, wavelength, f, R, broadened intensity."""
    try:
        x = np.asarray(spectrum["x"], dtype=float)
        y = np.asarray(spectrum["y"], dtype=float)
        sticks = spectrum["sticks"]
    except (KeyError, TypeError) as exc:
        raise ValueError("spectrum 必须是 uv_vis()/cd() 的返回值") from exc
    columns = ("index", "energy_ev", "wavelength_nm", "oscillator_strength",
               "rotatory_strength", "broadened_intensity")
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    for row in sticks:
        energy = float(row["energy_ev"])
        broadened = float(np.interp(energy, x, y)) if x.size else 0.0
        writer.writerow((
            row["index"],
            _format_number(row["energy_ev"]),
            _format_number(row["wavelength_nm"]),
            _format_number(row.get("oscillator_strength")),
            _format_number(row.get("rotatory_strength")),
            _format_number(broadened),
        ))
    return stream.getvalue()


def spectrum_to_csv(path, spectrum) -> str:
    """Write the per-state CSV and return the destination path."""
    destination = Path(path)
    destination.write_text(spectrum_csv_text(spectrum), encoding="utf-8", newline="")
    return str(destination)


_THEMES = {
    "dark": {"bg": "#0B0D11", "fg": "#EDF1F8", "axis": "#8B95A7",
             "grid": "#2A3040", "uv": "#4C97F5", "cd": "#F5A623",
             "muted": "#8B95A7"},
    "paper": {"bg": "#FFFFFF", "fg": "#1B2430", "axis": "#5A6675",
              "grid": "#DDE3EA", "uv": "#1F6FD0", "cd": "#C2570A",
              "muted": "#5A6675"},
}


def spectrum_svg_text(spectrum, *, width=900, height=360, title=None,
                      theme="dark") -> str:
    """Return a standalone SVG with axes, a legend and peak markers."""
    try:
        x = np.asarray(spectrum["x"], dtype=float)
        y = np.asarray(spectrum["y"], dtype=float)
        kind = str(spectrum["kind"])
    except (KeyError, TypeError) as exc:
        raise ValueError("spectrum 必须是 uv_vis()/cd() 的返回值") from exc
    if kind not in ("uv-vis", "cd"):
        raise ValueError("未知光谱类型：%r" % kind)
    if theme not in _THEMES:
        raise ValueError("theme 只支持 'dark' 或 'paper'")
    palette = _THEMES[theme]
    width, height = index(width), index(height)
    if width <= 0 or height <= 0:
        raise ValueError("SVG width and height must be positive integers")
    if x.size == 0 or x.size != y.size or not np.isfinite(y).all():
        raise ValueError("spectrum 的 x/y 必须等长且有限")
    low, high = float(x.min()), float(x.max())
    if not (isfinite(low) and isfinite(high)) or high <= low:
        raise ValueError("spectrum 的能量范围不可表示")
    stroke = palette["uv"] if kind == "uv-vis" else palette["cd"]
    if title is None:
        title = "UV-Vis spectrum" if kind == "uv-vis" else "CD spectrum"
    title = escape(str(title), quote=True)
    sigma = float(spectrum.get("sigma_ev") or 0.0)
    broadening = str(spectrum.get("broadening") or "gaussian")
    label = "UV-Vis" if kind == "uv-vis" else "CD"
    peaks = list(spectrum.get("peaks") or ())
    sticks = list(spectrum.get("sticks") or ())

    view_w, view_h = max(width, 480), max(height, 260)
    left, right = 78, view_w - 30
    top, bottom = 62, view_h - 82
    if right - left < 120 or bottom - top < 80:
        raise ValueError("SVG 尺寸太小，无法绘制光谱")

    y_low, y_high = float(min(0.0, y.min())), float(max(0.0, y.max()))
    if y_high == y_low:
        y_low, y_high = -1.0, 1.0
    pad = (y_high - y_low) * 0.08
    y_low, y_high = y_low - (pad if y_low < 0 else 0.0), y_high + pad
    if y_high == y_low:
        y_high = y_low + 1.0

    def sx(energy):
        return left + (energy - low) / (high - low) * (right - left)

    def sy(value):
        return bottom - (value - y_low) / (y_high - y_low) * (bottom - top)

    x_ticks = _nice_ticks(low, high, 7)
    y_ticks = _nice_ticks(y_low, y_high, 6)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {view_w} {view_h}" role="img" aria-labelledby="spectrum-title">',
        f'<title id="spectrum-title">{title}</title>',
        f'<rect width="{view_w}" height="{view_h}" fill="{palette["bg"]}"/>',
        '<g font-family="sans-serif">',
        f'<text x="{left}" y="26" fill="{palette["fg"]}" font-size="17">{title}</text>',
        f'<g stroke="{palette["grid"]}" stroke-width="1" opacity="0.55">',
    ]
    for tick in y_ticks:
        pos = sy(tick)
        if top <= pos <= bottom:
            svg.append(f'<line x1="{left}" y1="{pos:.2f}" x2="{right}" y2="{pos:.2f}"/>')
    for tick in x_ticks:
        pos = sx(tick)
        if left <= pos <= right:
            svg.append(f'<line x1="{pos:.2f}" y1="{top}" x2="{pos:.2f}" y2="{bottom}"/>')
    svg.extend(['</g>', f'<g stroke="{palette["axis"]}" stroke-width="1">',
                f'<line id="x-axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>',
                f'<line id="y-axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/>',
                '</g>'])
    svg.append(f'<g fill="{palette["muted"]}" font-size="11">')
    for tick in y_ticks:
        pos = sy(tick)
        if top - 1 <= pos <= bottom + 1:
            svg.append(f'<text x="{left - 8}" y="{pos + 4:.2f}" '
                       f'text-anchor="end">{_format_number(tick)}</text>')
    for tick in x_ticks:
        pos = sx(tick)
        if left - 1 <= pos <= right + 1:
            svg.append(f'<text x="{pos:.2f}" y="{bottom + 18}" '
                       f'text-anchor="middle">{_format_number(tick)}</text>')
            nm = _WAVELENGTH_NM_EV / tick if tick > 0 else 0.0
            svg.append(f'<text x="{pos:.2f}" y="{bottom + 33}" '
                       f'text-anchor="middle" opacity="0.8">{nm:.0f} nm</text>')
    svg.append('</g>')
    svg.append(f'<text x="{(left + right) / 2}" y="{view_h - 30}" fill="{palette["fg"]}" '
               'font-size="12" text-anchor="middle">Excitation energy (eV)</text>')
    y_label = "Intensity (a.u.)" if kind == "uv-vis" else "Delta epsilon (a.u.)"
    mid_y = (top + bottom) / 2
    svg.append(f'<text x="18" y="{mid_y}" fill="{palette["fg"]}" font-size="12" '
               f'text-anchor="middle" transform="rotate(-90 18 {mid_y})">{y_label}</text>')
    if kind == "cd":
        zero = sy(0.0)
        svg.append(f'<line id="zero-line" x1="{left}" y1="{zero:.2f}" x2="{right}" '
                   f'y2="{zero:.2f}" stroke="{palette["axis"]}" stroke-width="1" '
                   'stroke-dasharray="5 4" opacity="0.8"/>')
    for row in sticks:
        energy = float(row["energy_ev"])
        if not (low <= energy <= high):
            continue
        value = float(row["rotatory_strength"] if kind == "cd"
                      else row["oscillator_strength"])
        svg.append(f'<line class="stick" x1="{sx(energy):.2f}" y1="{sy(0.0):.2f}" '
                   f'x2="{sx(energy):.2f}" y2="{sy(value):.2f}" stroke="{stroke}" '
                   'stroke-width="1" opacity="0.35"/>')
    points = " ".join(f"{sx(a):.2f},{sy(b):.2f}" for a, b in zip(x, y))
    svg.append(f'<polyline id="spectrum-line" fill="none" stroke="{stroke}" '
               f'stroke-width="1.8" points="{points}"/>')
    for peak in peaks:
        energy = float(peak["energy_ev"])
        value = float(peak["intensity"])
        if not (low <= energy <= high) or not (y_low <= value <= y_high):
            continue
        px, py = sx(energy), sy(value)
        anchor = "middle"
        if px - left < 52:
            anchor = "start"
        elif right - px < 52:
            anchor = "end"
        offset = -9 if value >= 0 else 15
        state = peak.get("assignment")
        tag = f"S{state} " if state is not None else ""
        svg.append(f'<g class="peak-marker" data-energy="{energy:.4f}">'
                   f'<line x1="{px:.2f}" y1="{sy(0.0):.2f}" x2="{px:.2f}" '
                   f'y2="{py:.2f}" stroke="{stroke}" stroke-width="1" '
                   'stroke-dasharray="3 3" opacity="0.65"/>'
                   f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{stroke}"/>'
                   f'<text x="{px:.2f}" y="{py + offset:.2f}" fill="{palette["fg"]}" '
                   f'font-size="10" text-anchor="{anchor}">{tag}{energy:.2f} eV</text></g>')
    legend_w, legend_h = 250, 46
    legend_x, legend_y = right - legend_w, top + 8
    svg.append(f'<g id="legend"><rect x="{legend_x}" y="{legend_y}" width="{legend_w}" '
               f'height="{legend_h}" rx="5" fill="{palette["bg"]}" opacity="0.86" '
               f'stroke="{palette["grid"]}"/>'
               f'<line x1="{legend_x + 12}" y1="{legend_y + 16}" x2="{legend_x + 42}" '
               f'y2="{legend_y + 16}" stroke="{stroke}" stroke-width="2"/>'
               f'<text x="{legend_x + 50}" y="{legend_y + 20}" fill="{palette["fg"]}" '
               f'font-size="11">{label} · {broadening} sigma={sigma:g} eV</text>'
               f'<line x1="{legend_x + 12}" y1="{legend_y + 34}" x2="{legend_x + 42}" '
               f'y2="{legend_y + 34}" stroke="{stroke}" stroke-width="1" opacity="0.5"/>'
               f'<text x="{legend_x + 50}" y="{legend_y + 38}" fill="{palette["muted"]}" '
               f'font-size="10">sticks: {len(sticks)} states, peaks: {len(peaks)}</text></g>')
    svg.extend(['</g>', '</svg>'])
    return "\n".join(svg) + "\n"


def spectrum_to_svg(path, spectrum, *, width=900, height=360, title=None,
                    theme="dark") -> str:
    """Write a standalone SVG file (see spectrum_svg_text)."""
    text = spectrum_svg_text(spectrum, width=width, height=height, title=title,
                             theme=theme)
    destination = Path(path)
    destination.write_text(text, encoding="utf-8")
    return str(destination)







