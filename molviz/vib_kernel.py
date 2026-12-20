"""NumPy harmonic analysis. Geometry in Å, Hessian in Eh/Bohr², mass in u."""
import math
import numpy as np
from .elements import symbols as _symbols

H, K, C, NA = 6.62607015e-34, 1.380649e-23, 299792458., 6.02214076e23
U, EH, A0 = 1.66053906660e-27, 4.3597447222071e-18, 5.29177210903e-11
R = K*NA
CM = np.sqrt(EH/U)/A0/(2*np.pi*C*100)
# Conventional average masses. Require explicit masses for unlisted elements.
_MASS = dict(zip(_symbols(), [
    1.008,4.002602,6.94,9.0121831,10.81,12.011,14.007,15.999,18.998403163,20.1797,
    22.98976928,24.305,26.9815385,28.085,30.973761998,32.06,35.45,39.948,
    39.0983,40.078,44.955908,47.867,50.9415,51.9961,54.938044,55.845,58.933194,
    58.6934,63.546,65.38,69.723,72.630,74.921595,78.971,79.904,83.798]))
_MASS.update(I=126.90447, Xe=131.293, Ag=107.8682, Au=196.96657, Pt=195.084)


def _real(value, shape=None):
    a = np.asarray(value)
    if a.dtype.kind not in 'iuf' or (shape is not None and a.shape != shape):
        raise ValueError('expected real numeric data of shape %s' % (shape,))
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite input')
    return a


def _positive(value):
    x = float(_real(value, ()))
    if x <= 0:
        raise ValueError('expected positive value')
    return x


def _geometry(symbols, coords, masses, isotopes):
    if not isinstance(symbols, (tuple, list, np.ndarray)) or not len(symbols) or any(
            not isinstance(s, str) or s not in _symbols() for s in symbols):
        raise ValueError('expected known element symbols')
    n = len(symbols)
    xyz = _real(coords, (n, 3))
    if len(np.unique(xyz, axis=0)) != n:
        raise ValueError('coincident atoms')
    if masses is None:
        if any(s not in _MASS for s in symbols):
            raise ValueError('provide explicit masses for this element')
        masses = [_MASS[s] for s in symbols]
    m = _real(masses, (n,))
    if min(m) <= 0:
        raise ValueError('nonpositive mass')
    if isotopes is not None:
        if not isinstance(isotopes, dict):
            raise ValueError('isotopes maps zero-based indices to masses in amu')
        for i, mass in isotopes.items():
            if type(i) is not int or not 0 <= i < n:
                raise ValueError('invalid isotope index')
            m[i] = _positive(mass)
    r = xyz - np.average(xyz, axis=0, weights=m)
    sq = np.sqrt(m)[:, None, None]
    trans = sq*np.eye(3)/np.sqrt(m.sum())
    rot = sq*np.cross(np.eye(3)[None], r[:, None]).transpose(0, 2, 1)
    norm = np.linalg.norm(rot)
    if norm:
        rot /= norm
    u, s, _ = np.linalg.svd(np.c_[trans.reshape(-1, 3), rot.reshape(-1, 3)])
    rank = int(sum(s > 1e-8*s[0]))
    return m, r, u[:, :rank], u[:, rank:]


def _partition(logq):
    return math.exp(logq) if logq < 709.78 else None


def thermo(symbols, coords, frequencies, *, masses=None, isotopes=None,
           temperature=298.15, pressure=101325., symmetry_number=1, multiplicity=1,
           quasi=False, cutoff=100., soft_cm=50.):
    """Ideal gas corrections relative to electronic energy, including ZPE.

    Frequencies must correspond to the supplied masses. Quasi mode floors
    frequencies for entropy only. Partition functions remain RRHO.
    """
    m, r, rigid, vib = _geometry(symbols, coords, masses, isotopes)
    f = _real(frequencies, (vib.shape[1],))
    t, p, cutoff, soft_cm = map(_positive, (temperature, pressure, cutoff, soft_cm))
    if type(quasi) is not bool or any(type(i) is not int or i < 1
                                      for i in (symmetry_number, multiplicity)):
        raise ValueError('invalid quasi flag, symmetry number or multiplicity')
    soft = bool(np.any((f >= 0) & (f < soft_cm)))
    bad = bool(np.any(f <= 0))
    out = dict(valid=not (bad or soft), soft_mode=soft, imaginary=f[f < 0].tolist(),
               lowest_frequency=float(min(f)) if f.size else None,
               reason='nonpositive frequency' if bad else 'soft mode: diagnostic only' if soft else 'ok',
               units=dict(H='J/mol', G='J/mol', S='J/(mol K)', frequency='cm^-1', q='1'),
               temperature=t, pressure=p, quasi=quasi, cutoff=cutoff, soft_cm=soft_cm,
               H=None, G=None, S=None, parts={}, q={}, log_q={})
    if bad:
        return out

    def add(name, logq, h, s):
        out['log_q'][name] = float(logq)
        out['q'][name] = _partition(logq)
        out['parts'][name] = dict(H=float(h), S=float(s), G=float(h-t*s))

    lt = 1.5*np.log(2*np.pi*m.sum()*U*K*t/H**2)+np.log(K*t/p)
    add('translation', lt, 2.5*R*t, R*(lt+2.5))
    a = r.T @ (m[:, None]*r)
    inertia = np.linalg.eigvalsh(np.eye(3)*np.trace(a)-a)*U*1e-20
    dof = rigid.shape[1]-3
    lr = 0.
    if dof:
        moments = inertia[-dof:]
        if min(moments) <= 0:
            raise ValueError('degenerate inertia tensor')
        lr = .5*sum(np.log(8*np.pi**2*K*t*moments/H**2))-np.log(symmetry_number)
        if dof == 3:
            lr += .5*np.log(np.pi)
    add('rotation', lr, dof*.5*R*t, R*(lr+dof*.5))
    x = H*C*100*f/(K*t)
    y = H*C*100*np.maximum(f, cutoff)/(K*t) if quasi else x

    def occupation(z):
        return z*np.exp(-z)/(-np.expm1(-z))

    lv = -np.sum(.5*x+np.log(-np.expm1(-x)))
    add('vibration', lv, R*t*np.sum(.5*x+occupation(x)),
        R*np.sum(occupation(y)-np.log(-np.expm1(-y))))
    add('electronic', math.log(multiplicity), 0., R*math.log(multiplicity))
    for key in ('H', 'S', 'G'):
        out[key] = sum(part[key] for part in out['parts'].values())
    return out


def analyze(symbols, coords, hessian, dipole_derivatives=None, *, masses=None,
            isotopes=None, temperature=298.15, pressure=101325., **options):
    """Return mass-weighted orthonormal modes (vibrations first), and thermo."""
    m, _, rigid, v = _geometry(symbols, coords, masses, isotopes)
    d = 3*m.size
    h = _real(hessian, (d, d))
    if not np.allclose(h, h.T, rtol=1e-9, atol=1e-12):
        raise ValueError('asymmetric Hessian')
    w = np.repeat(m**-.5, 3)
    b = w[:, None]*v
    lam, e = np.linalg.eigh(b.T @ ((h+h.T)/2) @ b)
    f = np.sign(lam)*np.sqrt(abs(lam))*CM
    modes = v @ e
    modes *= np.sign(modes[np.argmax(abs(modes), axis=0), np.arange(f.size)])
    cart = w[:, None]*modes
    ir = None
    if dipole_derivatives is not None:
        deriv = _real(dipole_derivatives, (3, d))
        ir = (42.2561*np.sum((deriv @ cart)**2, axis=0)).tolist()
    th = thermo(symbols, coords, f, masses=m, temperature=temperature, pressure=pressure,
                **options)
    return dict(frequencies=f.tolist(), modes=np.column_stack((modes, rigid)),
                vibrational_modes=modes, rigid=rigid, cart_modes=cart, masses=m.tolist(),
                reduced_mass=(1/np.sum(cart**2, axis=0)).tolist(),
                zpe_hartree=float(.5*H*C*100/EH*sum(f[f > 0])), ir_intensity=ir,
                imaginary=th['imaginary'], soft_mode=th['soft_mode'],
                soft_modes=f[(f >= 0) & (f < th['soft_cm'])].tolist(),
                thermo=th, valid=th['valid'], reason=th['reason'])


def numerical_hessian(energy_fn, coords, step=.005, *, lower_only=True, retries=3):
    """E(N×3 Å) -> Eh. Return Hessian and asymmetry in Eh/Bohr²."""
    x = _real(coords)
    if x.ndim != 2 or x.shape[1] != 3 or not x.size or not callable(energy_fn):
        raise ValueError('expected energy callback and N×3 coordinates')
    h = _positive(step)
    if type(lower_only) is not bool or type(retries) is not int or retries < 0:
        raise ValueError('invalid triangle or retry option')
    count = 0

    def energy(offset):
        nonlocal count
        count += 1
        return float(_real(energy_fn(x+offset), ()))

    for attempt in range(retries+1):
        try:
            e0 = energy(0.)
            axes = (h*np.eye(x.size)).reshape(x.size, *x.shape)
            raw = np.empty((x.size, x.size))
            for i, a in enumerate(axes):
                raw[i, i] = (energy(a)-2*e0+energy(-a))/h**2
                for j in range(i if lower_only else x.size):
                    if i == j:
                        continue
                    b = axes[j]
                    raw[i, j] = (energy(a+b)-energy(a-b)-energy(b-a)+energy(-a-b))/(4*h*h)
                    if lower_only:
                        raw[j, i] = raw[i, j]
            raw = _real(raw)*(A0*1e10)**2
            return dict(hessian=.5*(raw+raw.T), max_asymmetry=float(np.max(abs(raw-raw.T))),
                        independent_triangles=not lower_only, step=h, attempts=attempt+1,
                        evaluations=count, units='Eh/Bohr^2')
        except Exception as exc:
            if attempt == retries:
                raise ValueError(f'energy stencil failed: {exc}') from exc
            h *= .5
