"""Deterministic reaction paths. Flat Cartesian Å, Eh, amu, signed cm^-1."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
from scipy import constants
from scipy.optimize import brentq

from .qst import images


def _array(x):
    a = np.asarray(x, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("empty or nonfinite array")
    return a


def qst_images(reactant, product, intermediate=None, n_images=11, method='idpp'):
    """Return images with the input shape. Atom order must already match."""
    if type(n_images) is not int or not 3 <= n_images <= 101 or method not in ('idpp', 'linear'):
        raise ValueError("expected 3..101 images and linear or idpp")
    points = [_array(reactant), _array(product)]
    if intermediate is not None:
        points.insert(1, _array(intermediate))
    shape = points[0].shape
    if any(p.shape != shape for p in points) or len(shape) not in (1, 2) or (
            len(shape) == 2 and shape[1] != 3):
        raise ValueError("inconsistent Cartesian shapes")
    xyz = [p.reshape(-1, 3) for p in points]
    return np.asarray(images(xyz, n_images, method, np.ones(len(xyz[0])))).reshape(
        (n_images,) + shape)


def _eval(model, x):
    e, g = model.energy_grad(x.copy())
    e, g = float(e), _array(g)
    if not np.isfinite(e) or g.shape != x.shape:
        raise ValueError("invalid model energy or gradient")
    return e, g.copy()


def _hessian(model, x):
    if callable(getattr(model, 'hessian', None)):
        h = _array(model.hessian(x.copy()))
    else:
        delta = 1e-5
        h = _array([(_eval(model, x+d)[1] - _eval(model, x-d)[1]) / (2*delta)
                    for d in delta*np.eye(x.size)])
    if h.shape != (x.size, x.size) or not np.allclose(h, h.T, atol=1e-7, rtol=1e-5):
        raise ValueError("invalid or asymmetric Hessian")
    return (h+h.T)*0.5


def _row(k, x, e, g):
    return dict(step=k, energy=e, coords=x.tolist(), max_grad=float(np.max(abs(g))),
                rms_grad=float(np.sqrt(np.mean(g*g))))


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


# Checkpoint identity is not just the starting point: it names the potential
# (class, public scalar parameters and energies/gradients at fixed nearby
# probes), the kernel format, and the starting setup. Bump the version when
# the stored state or fingerprint semantics change.
_CHECKPOINT_VERSION = 2
_PROBE_STEP = 1e-3
_PROBE_COORDINATES = 16
_PROBE_DIGITS = 10
_IDENTITY_LABELS = dict(
    kernel='kernel version',
    model='model class/parameters/model_id',
    potential='potential surface probes',
    geometry='starting geometry/masses/step settings',
    start='starting energy/gradient')

_MISSING = object()


def _number(value):
    return (not isinstance(value, bool)
            and isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value))


def _stable_value(value):
    """Return a JSON-safe snapshot of an immutable scalar parameter."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else repr(value)
    # Keep the v2 fingerprint for tuples that include boolean settings.
    if isinstance(value, tuple) and all(
            isinstance(item, bool) or _number(item) for item in value):
        return [_stable_value(item) for item in value]
    return _MISSING


def _parameters(model):
    """Treat public immutable scalar attributes as potential parameters.

    Mutable containers, callables and named private state are skipped; the
    probe fingerprint can detect some, but not all, changes elsewhere.
    """
    try:
        items = list(vars(model).items())
    except TypeError:
        return {}
    parameters = {}
    for name, value in items:
        if name.startswith('_') or callable(value):
            continue
        snapshot = _stable_value(value)
        if snapshot is not _MISSING:
            parameters[name] = snapshot
    return parameters


def _quantized(value):
    value = float(value)
    if not np.isfinite(value):
        return repr(value)
    if value == 0.:
        return 0.
    return float(f'{value:.{_PROBE_DIGITS}g}')


def _probes(model, x, root):
    """Energies and gradients at fixed nearby points identify the potential."""
    count = min(x.size, _PROBE_COORDINATES)
    indices = (range(x.size) if count == x.size else
               np.unique(np.round(np.linspace(0, x.size - 1, count)).astype(int)))
    displacements = []
    for index in indices:
        step = np.zeros(x.size)
        step[index] = _PROBE_STEP / root[index]
        displacements.append(step)
    for pattern in (np.ones(x.size), (-1.)**np.arange(x.size),
                    np.arange(1, x.size + 1) % 5 - 2.):
        norm = np.linalg.norm(pattern)
        if norm:
            displacements.append(_PROBE_STEP * pattern / (norm*root))
    values = []
    for step in displacements:
        try:
            e, g = _eval(model, x + step)
        except ValueError as exc:
            raise ValueError(f'model fingerprint probe failed: {exc}') from exc
        values.append([_quantized(e)] + [_quantized(v) for v in g])
    return values


def _identity(model, x, mass, trust_radius, step_size, e, g, model_id):
    parameters = _parameters(model)
    return dict(
        kernel=_digest([_CHECKPOINT_VERSION, 'molviz.reaction_kernel']),
        model=_digest([type(model).__module__, type(model).__qualname__,
                       model_id, parameters]),
        potential=_digest(_probes(model, x, np.sqrt(mass))),
        geometry=_digest([x.tolist(), mass.tolist(), float(trust_radius),
                          float(step_size)]),
        start=_digest([e, g.tolist()]))


def _load_checkpoint(checkpoint, identity, signature):
    if not isinstance(checkpoint, dict):
        raise ValueError('checkpoint must be a mapping')
    data = deepcopy(checkpoint)
    checksum = data.pop('sha256', None)
    if not isinstance(checksum, str):
        raise ValueError('checkpoint integrity check failed: missing sha256')
    try:
        expected = _digest(data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'checkpoint integrity check failed: {exc}') from exc
    if checksum != expected:
        raise ValueError('checkpoint integrity check failed: sha256 mismatch')
    version = data.get('version')
    if version != _CHECKPOINT_VERSION:
        raise ValueError(f'unsupported checkpoint version {version!r}')
    stored = data.get('identity')
    if not isinstance(stored, dict):
        raise ValueError('checkpoint integrity check failed: missing identity')
    changed = [_IDENTITY_LABELS.get(name, name) for name, value in identity.items()
               if stored.get(name) != value]
    changed += [_IDENTITY_LABELS.get(name, name) for name in stored
                if name not in identity]
    if changed:
        raise ValueError('checkpoint mismatch: ' + ', '.join(changed))
    if data.get('signature') != signature:
        raise ValueError('checkpoint mismatch: signature')
    state = data.get('state')
    if not isinstance(state, dict):
        raise ValueError('checkpoint integrity check failed: missing state')
    return state


def _unstable_mode(h, root):
    lam, v = np.linalg.eigh(h / np.outer(root, root))
    mode = v[:, 0]
    if mode[np.argmax(abs(mode))] < 0:
        mode = -mode
    factor = constants.physical_constants['Hartree energy'][0] / (1e-20*constants.atomic_mass)
    frequency = -float(np.sqrt(-lam[0]*factor)/(200*np.pi*constants.c))
    return mode, frequency


def _verify_resume(model, state, x, root, length):
    """Re-check a saved TS and finished minima against the current model."""
    def coords_of(value, label):
        try:
            points = _array(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'checkpoint {label} coordinates are invalid: {exc}') from exc
        if points.shape != x.shape:
            raise ValueError(f'checkpoint {label} coordinates have the wrong shape')
        return points

    endpoints = state.get('endpoints')
    if not isinstance(endpoints, dict) or set(endpoints) != {'product', 'reactant'}:
        raise ValueError('checkpoint endpoints are invalid')
    for name in ('steps', 'irc_forward', 'irc_reverse'):
        if not isinstance(state.get(name), list):
            raise ValueError(f'checkpoint state has no valid {name}')
    if 'ts_coords' not in state:
        raise ValueError('checkpoint missing TS state')
    ts = state['ts_coords']
    if ts is None:
        if any(endpoints[label] is not None for label in endpoints):
            raise ValueError('checkpoint has a minimum without a TS')
        if state['irc_forward'] or state['irc_reverse']:
            raise ValueError('checkpoint has an IRC path without a TS')
        # A failed initial Hessian may leave no accepted step. Retry the
        # supplied seed from scratch; no approximate Hessian will be reused.
        if not state['steps']:
            return
        h = _array(state.get('approx'))
        if h.shape != (x.size, x.size) or not np.allclose(h, h.T):
            raise ValueError('checkpoint has an invalid Hessian approximation')
        _verify_history(model, state, x, root, length)
        return

    if not state['steps']:
        raise ValueError('checkpoint missing search history')
    ts_x = coords_of(ts, 'TS')
    try:
        e, g = _eval(model, ts_x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'checkpoint TS cannot be evaluated: {exc}') from exc
    if np.max(abs(g)) > 1e-7 or np.sqrt(np.mean(g*g)) > 5e-8:
        raise ValueError('checkpoint TS is not stationary on this potential')
    stored_e = state.get('ts_energy')
    if not _number(stored_e) or abs(e - stored_e) > 1e-8*max(1., abs(stored_e)):
        raise ValueError('checkpoint TS energy disagrees with this potential')
    stored_w = state.get('ts_eigenvalues')
    if (not isinstance(stored_w, (list, tuple)) or len(stored_w) != x.size
            or not all(_number(value) for value in stored_w)):
        raise ValueError('checkpoint TS eigenvalues are invalid')
    try:
        h = _hessian(model, ts_x)
        w = np.linalg.eigvalsh(h)
    except ValueError as exc:
        raise ValueError(f'checkpoint TS Hessian is invalid: {exc}') from exc
    if int(sum(w < 0)) != 1 or w[0] >= -1e-9:
        raise ValueError('checkpoint TS is not a first-order saddle on this potential')
    if not np.allclose(w, np.asarray(stored_w, dtype=float), rtol=1e-6, atol=1e-6):
        raise ValueError('checkpoint TS spectrum disagrees with this potential')
    try:
        mode = np.asarray(state.get('mode'), dtype=float)
    except (TypeError, ValueError):
        mode = None
    if mode is None or mode.shape != x.shape or not np.isfinite(mode).all():
        raise ValueError('checkpoint TS mode is invalid')
    live_mode, frequency = _unstable_mode(h, root)
    if not np.allclose(mode, live_mode, rtol=1e-6, atol=1e-8):
        raise ValueError('checkpoint TS mode disagrees with this potential')
    stored_freq = state.get('imaginary_frequency')
    if (not _number(stored_freq) or stored_freq >= 0 or
            not np.isclose(stored_freq, frequency, rtol=1e-6, atol=1e-6)):
        raise ValueError('checkpoint TS imaginary frequency disagrees with this potential')

    for label in ('product', 'reactant'):
        end = endpoints[label]
        if end is None:
            continue
        if not isinstance(end, dict):
            raise ValueError(f'checkpoint {label} minimum is invalid')
        end_x = coords_of(end.get('coords'), label + ' minimum')
        try:
            end_e, end_g = _eval(model, end_x)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f'checkpoint {label} minimum cannot be evaluated: {exc}') from exc
        if (end.get('minimum_converged') is not True
                or end.get('saddle_order') != 0):
            raise ValueError(f'checkpoint {label} minimum was not saved as converged')
        if np.max(abs(end_g)) > 1e-7:
            raise ValueError(
                f'checkpoint {label} minimum is not stationary on this potential')
        stored_min = end.get('energy')
        if (not _number(stored_min)
                or abs(end_e - stored_min) > 1e-8*max(1., abs(stored_min))):
            raise ValueError(
                f'checkpoint {label} minimum energy disagrees with this potential')
        if end_e >= e:
            raise ValueError(
                f'checkpoint {label} minimum is not below the TS on this potential')
        try:
            curvature = np.linalg.eigvalsh(
                _hessian(model, end_x)/np.outer(root, root))[0]
        except ValueError as exc:
            raise ValueError(
                f'checkpoint {label} minimum curvature is invalid: {exc}') from exc
        if curvature <= 1e-9:
            raise ValueError(
                f'checkpoint {label} minimum is not a minimum on this potential')
        stored_curvature = end.get('min_curvature')
        if (not _number(stored_curvature)
                or not np.isclose(curvature, stored_curvature, rtol=1e-6, atol=1e-6)):
            raise ValueError(
                f'checkpoint {label} minimum curvature disagrees with this potential')
    _verify_history(model, state, x, root, length)


def _verify_history(model, state, x, root, length):
    """Validate v2 saved observables, not just extrema. No Hessian replay."""
    def check(row, field, expected, label):
        value = row.get(field)
        if not _number(value) or not np.isclose(value, expected, atol=1e-10, rtol=1e-10):
            raise ValueError(f'checkpoint {label} {field} mismatch')

    def point(row, index, label):
        if (not isinstance(row, dict) or type(row.get('step')) is not int
                or row['step'] != index):
            raise ValueError(f'checkpoint {label} invalid step')
        y = _array(row.get('coords'))
        if y.shape != x.shape:
            raise ValueError(f'checkpoint {label} invalid coordinates')
        e, g = _eval(model, y)
        live = _row(index, y, e, g)
        for field in ('energy', 'max_grad', 'rms_grad'):
            check(row, field, live[field], label)
        return y, e

    last_x, last_e = x, None
    for i, row in enumerate(state['steps']):
        label = f'search step {i}'
        y, e = point(row, i, label)
        if i == 0 and not np.array_equal(x, y):
            raise ValueError('checkpoint search seed mismatch')
        check(row, 'max_disp', np.max(abs(y-last_x)), label)
        check(row, 'delta_energy', e-last_e if i else 0., label)
        last_x, last_e = y, e
    if state['ts_coords'] is None:
        return
    if not np.array_equal(last_x, state['ts_coords']):
        raise ValueError('checkpoint TS not at end of search')

    for branch, side, sign in (('forward', 'product', 1), ('reverse', 'reactant', -1)):
        path, end = state['irc_'+branch], state['endpoints'][side]
        previous, energy, arc = last_x, last_e, 0.
        saved_energy = state['ts_energy']
        for i, row in enumerate(path, 1):
            label = f'IRC {branch} step {i}'
            y, e = point(row, i, label)
            dq = (y - previous)*root
            step = float(np.linalg.norm(dq))
            if (not 0 < step <= length + 1e-10 or e >= energy
                    or row['energy'] >= saved_energy):
                raise ValueError(f'checkpoint {label} invalid downhill step')
            if i == 1 and (row.get('kind') != 'launch' or not np.allclose(
                    dq/step, sign*_array(state['mode']), rtol=1e-6, atol=1e-8)):
                raise ValueError(f'checkpoint {label} invalid launch')
            if i > 1 and row.get('kind') not in ('lqa', 'minimum'):
                raise ValueError(f'checkpoint {label} invalid step type')
            arc += step
            check(row, 'arc_length', arc, label)
            if row.get('minimum_converged') is not (i == len(path) and end is not None):
                raise ValueError(f'checkpoint {label} inconsistent convergence flag')
            previous, energy, saved_energy = y, e, row['energy']
        if end is not None and (not path or any(
                end.get(key) != value for key, value in path[-1].items())):
            raise ValueError(f'checkpoint {side} minimum not at end of path')


def _search(model, x, state, limit, radius, root):
    rows = state['steps']
    if rows:
        x = _array(rows[-1]['coords'])
    e, g = _eval(model, x)
    if not rows:
        h = _hessian(model, x)
        rows.append(dict(_row(0, x, e, g), max_disp=0., delta_energy=0.))
        state['approx'] = h.tolist()
    else:
        h = _array(state['approx'])
    while True:
        r = rows[-1]
        # Never decide stationarity from checkpoint residuals.
        small = np.max(abs(g)) <= 1e-7 and np.sqrt(np.mean(g*g)) <= 5e-8
        if small and r['max_disp'] <= 1e-5 and abs(r['delta_energy']) <= 1e-10:
            h = _hessian(model, x)
            w = np.linalg.eigvalsh(h)
            state['ts_eigenvalues'] = w.tolist()
            order = int(sum(w < 0))
            if order != 1 or w[0] >= -1e-9:
                raise ValueError(f"expected one resolved negative eigenvalue, got {order}")
            mode, frequency = _unstable_mode(h, root)
            state.update(ts_coords=x.tolist(), ts_energy=e, mode=mode.tolist(),
                         imaginary_frequency=frequency)
            return
        if r['step'] >= limit:
            raise ValueError("TS step limit")
        if r['step'] and (r['step'] % 6 == 0 or small):
            h = _hessian(model, x)
        # Follow the lowest mode uphill and all orthogonal modes downhill.
        w, v = np.linalg.eigh(h)
        coeff = -(v.T @ g) / np.maximum(abs(w), 1e-7)
        coeff[0] *= -1
        s = v @ coeff
        s *= radius / max(radius, np.linalg.norm(s))
        y = x+s
        en, gn = _eval(model, y)
        # Symmetric rank-one update permits indefinite curvature.
        u = gn-g-h@s
        if abs(u@s) > 1e-8*np.linalg.norm(u)*np.linalg.norm(s):
            h = _array(h + np.outer(u, u)/(u@s))
        rows.append(dict(_row(len(rows), y, en, gn), max_disp=float(max(abs(s))),
                         delta_energy=en-e))
        state['approx'] = h.tolist()
        x, e, g = y, en, gn


def _lqa(w, v, grad, length):
    """Solve dq/dt = -grad - Hq locally, truncating by chord length."""
    b = v.T @ grad

    def displacement(t):
        z = -w*t
        scale = np.divide(np.expm1(np.minimum(z, 600)), z,
                          out=np.ones_like(z), where=z != 0)
        return -t*scale*b

    upper = length / np.linalg.norm(b)
    for _ in range(60):
        if np.linalg.norm(displacement(upper)) >= length:
            t = brentq(lambda t: np.linalg.norm(displacement(t))-length, 0, upper,
                       xtol=1e-16)
            return v @ displacement(t)
        upper *= 2
    raise ValueError("local quadratic step unreachable")


def _branch(model, state, root, direction, label, limit, length):
    if state['endpoints'][label] is not None:
        return
    path = state['irc_'+direction]
    x = _array(path[-1]['coords'] if path else state['ts_coords'])
    e, g = _eval(model, x)
    arc = path[-1]['arc_length'] if path else 0.
    while True:
        if not path:
            sign = 1 if direction == 'forward' else -1
            dq = sign*length*_array(state['mode'])
            kind = 'launch'
        else:
            w, v = np.linalg.eigh(_hessian(model, x)/np.outer(root, root))
            if w[0] > 1e-9 and max(abs(g)) <= 1e-7 and e < state['ts_energy']:
                path[-1]['minimum_converged'] = True
                state['endpoints'][label] = dict(path[-1], saddle_order=0,
                                                 min_curvature=float(w[0]))
                return
            if not np.linalg.norm(g):
                raise ValueError('stationary nonminimum')
            # In a convex basin switch to backtracked Newton minimization
            # only when the predicted minimum lies inside the step radius.
            b = g/root
            newton = -v @ ((v.T @ b)/w) if w[0] > 1e-9 else None
            if newton is not None and np.linalg.norm(newton) <= length:
                dq, kind = newton, 'minimum'
            else:
                dq, kind = _lqa(w, v, b, length), 'lqa'
        if len(path) >= limit:
            raise ValueError('IRC step limit')
        for _ in range(24):
            y = x + dq/root
            en, gn = _eval(model, y)
            if en < e:
                break
            dq *= .5
        else:
            raise ValueError('no downhill step')
        arc += float(np.linalg.norm(dq))
        path.append(dict(_row(len(path)+1, y, en, gn), arc_length=arc,
                         kind=kind, minimum_converged=False))
        x, e, g = y, en, gn


@np.errstate(over="raise", invalid="raise", divide="raise")
def run_reaction(model, x0, *, masses=None, trust_radius=.15, step_size=.08,
                 max_ts_steps=80, max_irc_steps=100, checkpoint=None,
                 ts_only=False, model_id=''):
    """Run TS then IRC. Limits are cumulative per stage/branch.

    Supply one mass per atom or per coordinate. Resuming requires the same
    potential: the checkpoint records the model class, public scalar
    parameters, model_id, probe energies/gradients, starting point, masses and
    step settings. On resume, v2 histories are checked against the current
    energies and gradient norms at all saved points, including partial paths.
    TS mode, frequency and finished extrema are also checked. This is NOT a
    proof of potential equality: no full Hessian/optimizer replay, no check
    between samples, and v2 rows do not contain full gradient vectors.
    Set model_id to an immutable input/model revision (including hidden
    settings, atom order and units) when those can change. Resume only from
    trusted checkpoints with identical inputs and higher limits.
    steps includes TS seed 0. IRC starts at 1, excluding the common TS.
    """
    state = dict(ts_energy=None, ts_coords=None, imaginary_frequency=None,
                 ts_eigenvalues=[], steps=[], irc_forward=[], irc_reverse=[],
                 endpoints=dict(product=None, reactant=None))
    key = None
    try:
        x = _array(x0).ravel()
        mass = np.ones_like(x) if masses is None else _array(masses).ravel()
        if mass.size*3 == x.size:
            mass = np.repeat(mass, 3)
        if mass.shape != x.shape or min(mass) <= 0:
            raise ValueError("invalid masses")
        if any(type(n) is not int or n < 0 for n in (max_ts_steps, max_irc_steps)):
            raise ValueError("invalid step limits")
        if min(_array([trust_radius, step_size])) <= 0:
            raise ValueError("invalid step size or trust radius")
        root = np.sqrt(mass)
        e, g = _eval(model, x)
        identity = _identity(model, x, mass, trust_radius, step_size, e, g, model_id)
        signature = _digest([_CHECKPOINT_VERSION, identity])
        if checkpoint is not None:
            loaded = _load_checkpoint(checkpoint, identity, signature)
            _verify_resume(model, loaded, x, root, step_size)
            state = loaded
        key = signature
        if state['ts_coords'] is None:
            _search(model, x, state, max_ts_steps, trust_radius, root)
        if not ts_only:
            failures = []
            for direction, label in [('forward', 'product'), ('reverse', 'reactant')]:
                try:
                    _branch(model, state, root, direction, label, max_irc_steps, step_size)
                except Exception as exc:
                    failures.append(f'{direction}: {exc}')
            if failures:
                raise ValueError(', '.join(failures))
        ok, reason = True, 'TS converged' if ts_only else 'TS and both minima converged'
    except Exception as exc:
        ok, reason = False, f'{type(exc).__name__}: {exc}'
    saved = None
    if key is not None:
        data = dict(version=_CHECKPOINT_VERSION, signature=key,
                    identity=deepcopy(identity), state=deepcopy(state))
        try:
            saved = dict(data, sha256=_digest(data))
        except (ValueError, TypeError) as exc:
            ok, reason = False, f'invalid checkpoint values: {exc}'
    return dict(state, ok=ok, reason=reason, checkpoint=saved)
