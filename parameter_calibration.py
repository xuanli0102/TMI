"""September 2015 speed, duration and kinematic calibration (Tables 2–3)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from TMI import CAL_START, CAL_END, LIMITS, read_events

SEED = 20260907


def logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(maximum, axis=axis) + np.log(np.sum(np.exp(values - maximum), axis=axis))


def weighted_quantile(x: np.ndarray, weights: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    x_ordered = x[order]
    w_ordered = weights[order]
    cumulative = np.cumsum(w_ordered)
    targets = probabilities * cumulative[-1]
    return x_ordered[np.searchsorted(cumulative, targets, side="left")]


def fit_gmm(
    x: np.ndarray,
    weights: np.ndarray,
    n_components: int,
    seed: int,
    n_init: int = 20,
    max_iter: int = 1500,
    tolerance: float = 1e-8,
    variance_floor: float = 0.01,
    initial_fit: dict[str, object] | None = None,
) -> dict[str, object]:
    """Fit a univariate weighted Gaussian mixture by EM."""
    rng = np.random.default_rng(seed)
    total_weight = float(weights.sum())
    overall_mean = float(np.sum(weights * x) / total_weight)
    overall_variance = float(np.sum(weights * np.square(x - overall_mean)) / total_weight)
    best: dict[str, object] | None = None

    for initialization in range(n_init):
        if initialization == 0 and initial_fit is not None:
            means = np.asarray(initial_fit["means"], dtype=float).copy()
            variances = np.maximum(
                np.asarray(initial_fit["variances"], dtype=float).copy(), variance_floor
            )
            mixture_weights = np.asarray(initial_fit["weights"], dtype=float).copy()
        elif n_components == 1:
            means = np.array([overall_mean], dtype=float)
            variances = np.full(
                n_components,
                max(overall_variance / max(n_components, 1), variance_floor),
                dtype=float,
            )
            mixture_weights = np.full(n_components, 1.0 / n_components, dtype=float)
        elif initialization == (1 if initial_fit is not None else 0):
            probabilities = np.linspace(0.08, 0.92, n_components)
            means = weighted_quantile(x, weights, probabilities)
            variances = np.full(
                n_components,
                max(overall_variance / max(n_components, 1), variance_floor),
                dtype=float,
            )
            mixture_weights = np.full(n_components, 1.0 / n_components, dtype=float)
        else:
            probabilities = np.sort(rng.uniform(0.02, 0.98, size=n_components))
            means = weighted_quantile(x, weights, probabilities)
            variances = np.full(
                n_components,
                max(overall_variance / max(n_components, 1), variance_floor),
                dtype=float,
            )
            mixture_weights = np.full(n_components, 1.0 / n_components, dtype=float)
        previous_log_likelihood = -np.inf
        converged = False

        for iteration in range(max_iter):
            log_component = (
                np.log(np.maximum(mixture_weights, 1e-300))[None, :]
                - 0.5 * np.log(2.0 * np.pi * variances)[None, :]
                - 0.5 * np.square(x[:, None] - means[None, :]) / variances[None, :]
            )
            log_density = logsumexp(log_component, axis=1)
            log_likelihood = float(np.sum(weights * log_density))
            responsibilities = np.exp(log_component - log_density[:, None])
            effective = np.sum(weights[:, None] * responsibilities, axis=0)
            if np.any(effective <= 1e-10):
                break
            mixture_weights = effective / total_weight
            means = np.sum(weights[:, None] * responsibilities * x[:, None], axis=0) / effective
            variances = (
                np.sum(
                    weights[:, None] * responsibilities * np.square(x[:, None] - means[None, :]),
                    axis=0,
                )
                / effective
            )
            variances = np.maximum(variances, variance_floor)
            if abs(log_likelihood - previous_log_likelihood) <= tolerance * (
                1.0 + abs(log_likelihood)
            ):
                converged = True
                break
            previous_log_likelihood = log_likelihood

        log_component = (
            np.log(np.maximum(mixture_weights, 1e-300))[None, :]
            - 0.5 * np.log(2.0 * np.pi * variances)[None, :]
            - 0.5 * np.square(x[:, None] - means[None, :]) / variances[None, :]
        )
        log_likelihood = float(np.sum(weights * logsumexp(log_component, axis=1)))
        order = np.argsort(means)
        fit = {
            "n_components": n_components,
            "log_likelihood": log_likelihood,
            "iterations": iteration + 1,
            "converged": converged,
            "weights": mixture_weights[order],
            "means": means[order],
            "variances": variances[order],
        }
        if (
            best is None
            or (converged and not bool(best["converged"]))
            or (
                converged == bool(best["converged"])
                and log_likelihood > float(best["log_likelihood"])
            )
        ):
            best = fit

    assert best is not None
    return best


def density_matrix(grid: np.ndarray, fit: dict[str, object]) -> np.ndarray:
    weights = np.asarray(fit["weights"], dtype=float)
    means = np.asarray(fit["means"], dtype=float)
    variances = np.asarray(fit["variances"], dtype=float)
    return (
        weights[None, :]
        * np.exp(-0.5 * np.square(grid[:, None] - means[None, :]) / variances[None, :])
        / np.sqrt(2.0 * np.pi * variances)[None, :]
    )


def log_density(x: np.ndarray, fit: dict[str, object]) -> np.ndarray:
    mixture_weights = np.asarray(fit["weights"], dtype=float)
    means = np.asarray(fit["means"], dtype=float)
    variances = np.asarray(fit["variances"], dtype=float)
    component = (
        np.log(np.maximum(mixture_weights, 1e-300))[None, :]
        - 0.5 * np.log(2.0 * np.pi * variances)[None, :]
        - 0.5 * np.square(x[:, None] - means[None, :]) / variances[None, :]
    )
    return logsumexp(component, axis=1)


def boundary(model):
    """Intersection of components 1–2 and 3–4 in order of increasing mean."""

    def difference(x):
        d = density_matrix(np.atleast_1d(x), model)
        return d[:, :2].sum(axis=1) - d[:, 2:].sum(axis=1)

    low, high = model["means"][1:3]
    x = np.linspace(low, high, 1001)
    y = difference(x)
    roots = [
        brentq(lambda z: difference(z)[0], x[i], x[i + 1])
        for i in np.flatnonzero((y[:-1] >= 0) & (y[1:] < 0))
    ]
    return min(roots, key=lambda z: abs(z - (low + high) / 2), default=np.nan)


def speed_models(obs, replicates=1000, starts=30):
    # Exact frequencies of identical reported values preserve the observation likelihood.
    counts = obs.groupby(["vessel_id", "speed"]).size().unstack(fill_value=0)
    x = counts.columns.to_numpy(float)
    a = counts.to_numpy(float)
    if len(a) < 5 or len(x) < 6:
        raise ValueError("Calibration needs at least five vessels and six distinct speeds")
    w = a.sum(axis=0)
    folds = np.random.default_rng(SEED + 50000).permutation(len(a)) % 5
    models, components = [], []
    for k in range(1, 7):
        fit = fit_gmm(x, w, k, SEED + 1000 + k, n_init=starts)
        if k == 4:
            reference = fit
        likelihood = fit["log_likelihood"]
        ll = []
        for i in range(5):
            test = a[folds == i].sum(axis=0)
            use = w > test
            train = fit_gmm(
                x[use],
                (w - test)[use],
                k,
                SEED + 50000 + 100 * i + k,
                n_init=min(starts, 8),
                max_iter=1000,
            )
            ll.append(np.sum(test * log_density(x, train)) / test.sum())
        npar = 3 * k - 1
        models.append(
            dict(
                k=k,
                converged=fit["converged"],
                observations=int(w.sum()),
                AIC=2 * npar - 2 * likelihood,
                BIC=np.log(w.sum()) * npar - 2 * likelihood,
                cv_mean_log_density=np.mean(ll),
                cv_sd=np.std(ll, ddof=1),
            )
        )
        for j in range(k):
            components.append(
                dict(
                    k=k,
                    component=j + 1,
                    mean=fit["means"][j],
                    sd=np.sqrt(fit["variances"][j]),
                    weight=fit["weights"][j],
                )
            )
    rng = np.random.default_rng(SEED + 100000)
    results = []
    for i in range(1, replicates + 1):
        multiplicity = np.bincount(rng.integers(0, len(a), len(a)), minlength=len(a))
        freq = (multiplicity[:, None] * a).sum(axis=0)
        use = freq > 0
        fit = fit_gmm(
            x[use],
            freq[use] * w.sum() / freq.sum(),
            4,
            SEED + 100000 + 10000 * i + 4,
            n_init=min(starts, 3),
            max_iter=1200,
            initial_fit=reference,
        )
        results.append(
            dict(
                replicate=i,
                converged=fit["converged"],
                boundary_kn=boundary(fit) if fit["converged"] else np.nan,
            )
        )
    boot = pd.DataFrame(results)
    b = boundary(reference)
    stats = dict(
        boundary_kn=b,
        operational_kn=np.floor(10 * b) / 10,
        converged=boot.converged.sum(),
        usable=boot.boundary_kn.count(),
        median=boot.boundary_kn.median(),
        low=boot.boundary_kn.quantile(0.025),
        high=boot.boundary_kn.quantile(0.975),
    )
    return {
        "models": pd.DataFrame(models),
        "components": pd.DataFrame(components),
        "bootstrap": boot,
        "speed_threshold": pd.DataFrame([stats]),
    }


def elbows(x, y):
    if np.ptp(y) == 0:
        return np.nan, np.nan
    z = (y.max() - y) / np.ptp(y)
    chord = np.abs(z - (x - x.min()) / np.ptp(x)) / np.sqrt(2)

    def sse(a, b):
        dx, dy = a - a.mean(), b - b.mean()
        slope = (dx * dy).sum() / np.square(dx).sum()
        return np.square(dy - slope * dx).sum()

    errors = [
        (sse(x[: i + 1], z[: i + 1]) + sse(x[i:], z[i:]), x[i])
        for i in range(2, len(x) - 2)
        if x[i] <= 45
    ]
    return min(errors)[1], x[chord.argmax()]


def event_calibration(events):
    events = events[(events.start >= CAL_START) & (events.end < CAL_END)]
    candidates = events[events.duration_min >= 15]
    out = {"kinematics": candidates[list(LIMITS)].describe(percentiles=[0.5, 0.8, 0.9, 0.95])}
    bends = []
    for step in (5, 1):
        x = np.arange(5, 61, step)
        durations = events.duration_min.to_numpy()
        curve = pd.DataFrame(
            {
                "minutes": x,
                "events": [(durations >= m).sum() for m in x],
                "hours": [durations[durations >= m].sum() / 60 for m in x],
            }
        )
        out[f"duration_step_{step}"] = curve
        for response in ("events", "hours"):
            a, b = elbows(x, curve[response].to_numpy())
            bends.append(dict(step=step, response=response, minimum_sse=a, chord=b))
    out["elbows"] = pd.DataFrame(bends)
    out["span_cdf"] = candidates[["lon_span", "lat_span"]].apply(
        lambda s: s.sort_values().reset_index(drop=True)
    )
    out["span_cdf"]["cdf"] = np.arange(1, len(candidates) + 1) / max(1, len(candidates))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    obs = pd.read_parquet(
        args.root / "tracks" / "role=carrier",
        columns=["vessel_id", "speed"],
        filters=[
            ("t", ">=", CAL_START),
            ("t", "<", CAL_END),
            ("speed", ">", 0),
            ("repaired", "=", False),
        ],
    )
    out = args.root / "calibration"
    out.mkdir(exist_ok=False)
    tables = event_calibration(read_events(args.root, 5, heldout=False))
    tables.update(speed_models(obs, args.bootstrap))
    for name, table in tables.items():
        table.to_csv(out / (name + ".csv"), index=name == "kinematics")


if __name__ == "__main__":
    main()
