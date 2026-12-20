"""Ordered QST input and path interpolation shared by adapter and worker."""
import math

METHODS = ("guess", "qst2", "qst3")
RMSD_LIMIT = 0.12  # Angstrom, rigid alignment without reflection or atom permutation
ENERGY_LIMIT = 0.001  # hartree
FIELDS = ("ts_method", "ts_guess_source", "interpolation", "n_images",
          "reactant_energy", "product_energy", "intermediate_energy", "ts_energy")


def options(raw):
    method = raw.get("ts_method", "guess")
    if method not in METHODS:
        raise ValueError("options.ts_method must be guess, qst2 or qst3")
    if method == "guess":
        return {}
    if "ts_guesses" in raw or "product_geometry" in raw:
        raise ValueError("QST cannot be combined with legacy TS guesses")
    interpolation = raw.get("interpolation", "idpp")
    count = raw.get("n_images", 11)
    endpoint_opt = raw.get("endpoint_opt", False)
    if interpolation not in ("idpp", "linear"):
        raise ValueError("interpolation must be idpp or linear")
    if type(count) is not int or not 3 <= count <= 101:
        raise ValueError("n_images must be an integer in 3..101")
    if type(endpoint_opt) is not bool:
        raise ValueError("endpoint_opt must be boolean")
    result = dict(ts_method=method, interpolation=interpolation, n_images=count,
                  endpoint_opt=endpoint_opt)
    for name in ("reactant", "product", "intermediate"):
        if name == "intermediate" and method == "qst2":
            if name in raw:
                raise ValueError("intermediate requires qst3")
            continue
        rows = raw.get(name)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"QST requires options.{name}")
        for row in rows:
            if (not isinstance(row, list) or len(row) != 4 or not isinstance(row[0], str)
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in row[1:])):
                raise ValueError(f"Invalid QST coordinates in {name}")
        result[name] = rows
    return result


def verify_order(config, symbols):
    for name in ("reactant", "intermediate", "product"):
        if name in config and [row[0] for row in config[name]] != symbols:
            raise ValueError(f"QST {name} must match the molecule atom count and element order")


def images(waypoints, count, method, masses):
    import numpy as np
    from scipy.optimize import minimize

    def segment(left, right, intervals):
        i, j = np.triu_indices(len(left), 1)
        distances = [np.linalg.norm(x[i] - x[j], axis=1) for x in (left, right)]
        for step in range(intervals):
            fraction = step / intervals
            seed = (1 - fraction) * left + fraction * right
            if step == 0 or method == "linear" or not len(i):
                yield seed
                continue
            target = (1 - fraction) * distances[0] + fraction * distances[1]
            weights = np.maximum(target, .4)**-4
            anchor = np.asarray(masses)[:, None] * 1e-6

            def objective(flat):
                xyz = flat.reshape(seed.shape)
                bond = xyz[i] - xyz[j]
                length = np.sqrt(np.einsum("ij,ij->i", bond, bond) + 1e-14)
                offset = xyz - seed
                error = length - target
                derivative = (2 * weights * error / length)[:, None] * bond
                grad = 2 * anchor * offset
                np.add.at(grad, i, derivative)
                np.add.at(grad, j, -derivative)
                return np.dot(weights, error**2) + np.sum(anchor * offset**2), grad.ravel()

            # Perturb exact collisions to escape the zero-distance stationary seed.
            start = seed.copy()
            if np.any(np.linalg.norm(seed[i] - seed[j], axis=1) < 1e-7):
                start += np.random.default_rng(0).normal(0, .01, seed.shape)
            solved = minimize(objective, start.ravel(), jac=True, method="L-BFGS-B",
                              options={"maxiter": 500, "gtol": 1e-7})
            if not solved.success or not np.isfinite(solved.x).all():
                raise ValueError(f"IDPP did not converge for image {step}: {solved.message}")
            yield solved.x.reshape(seed.shape)

    intervals = count - 1
    if len(waypoints) == 2:
        return [*segment(*waypoints, intervals), waypoints[-1].copy()]
    first = intervals // 2
    return [*segment(*waypoints[:2], first), *segment(*waypoints[1:], intervals-first),
            waypoints[-1].copy()]


def ordered_rmsd(first, second):
    import numpy as np

    x = np.asarray(first) - np.mean(first, axis=0)
    y = np.asarray(second) - np.mean(second, axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ vt)
    return float(np.sqrt(np.mean(np.sum((x @ u @ vt - y)**2, axis=1))))
