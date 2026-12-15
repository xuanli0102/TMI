"""Stratified visual assessment and confidence intervals (Tables 4 and S2)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from TMI import LIMITS, read_events


def strata(events):
    """Retained: season and screening route. Rejected: number and type of failures."""
    p = events.copy()
    d = p.duration_min
    band = np.select([d < 30, d <= 60], ["15-30min", "30-60min"], default=">60min")
    failed = p[list(LIMITS)].gt(pd.Series(LIMITS))
    patterns = pd.DataFrame(
        {
            label: failed.filter(like=term).any(axis=1)
            for label, term in [("distance", "dist"), ("speed", "vrel"), ("heading", "dtheta")]
        }
    )
    types = patterns.apply(lambda row: "+".join(row.index[row]), axis=1)
    count = failed.sum(axis=1)
    route = np.where(count == 0, "strict_pass", "single_boundary_recovered")
    season = p.season.astype(str) + "-" + (p.season + 1).astype(str)
    reason = np.where(count == 1, "single_exceedance_gt_10pct", "multi_rule_failure")
    p["stratum"] = np.where(
        p.passes,
        "retained|" + pd.Series(route, index=p.index) + "|" + season + "|" + band,
        "rejected|" + pd.Series(reason, index=p.index) + "|" + types + "|" + band,
    )
    return p


def draw_sample(events, allocation, seed=20260909):
    """Optional new sample using stratum and n columns from an allocation table."""
    p = strata(events)
    sizes = allocation.set_index("stratum", verify_integrity=True).n
    if set(sizes.index) != set(p.stratum):
        raise ValueError("Allocation must cover exactly the candidate strata")
    rng = np.random.default_rng(seed)
    samples = []
    for key, g in p.groupby("stratum"):
        n = int(sizes[key])
        if not 1 <= n <= len(g) or n != sizes[key]:
            raise ValueError("Invalid stratum sample size")
        samples.append(g.sample(n=n, random_state=rng))
    return pd.concat(samples).sample(frac=1, random_state=rng)[["event_id"]]


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=np.asarray(y) != 0)


def metrics(cells):
    tp, fp, fn, tn = cells.T
    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, tp + fp + fn + tn),
        "regional_precision": ratio(tp + fn, tp + fp + fn + tn),
    }


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(0.975)
    center = (k + z * z / 2) / (n + z * z)
    radius = z * np.sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return max(0.0, center - radius), min(1.0, center + radius)


def kappa(cells):
    pp, pn, np_, nn = cells.T
    n = pp + pn + np_ + nn
    expected = ((pp + pn) * (pp + np_) + (np_ + nn) * (pn + nn)) / n**2
    return ratio((pp + nn) / n - expected, 1 - expected)


def cells(prediction, reference):
    # PP, PN, NP, NN
    return np.bincount(2 * (1 - prediction.astype(int)) + (1 - reference.astype(int)), minlength=4)


def interval(sample):
    valid = sample[np.isfinite(sample)]
    return np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)


def evaluate(events, labels, replicates=50000, seed=20260909):
    p = strata(events)
    needed = ["event_id", "reviewer_a", "reviewer_b", "adjudicated"]
    sample = p.merge(labels[needed], on="event_id", validate="one_to_one")
    if sample.empty or len(sample) != len(labels):
        raise ValueError("Check event IDs against the held-out regional candidate set")
    a, b = sample.reviewer_a, sample.reviewer_b
    if not pd.concat([a, b]).isin([0, 1]).all():
        raise ValueError("Primary reviews must be binary")
    sample["label"] = a.where(a == b, sample.adjudicated)
    if not sample.label.isin([0, 1]).all():
        raise ValueError("Every disagreement requires a binary adjudication")
    design = p.groupby("stratum").size().rename("N").to_frame()
    design["n"] = sample.groupby("stratum").size()
    if design.n.isna().any():
        raise ValueError("At least one candidate stratum was not sampled")
    design["weight"] = design.N / design.n

    rng = np.random.default_rng(seed)
    point = np.zeros(4)
    bootstrap = np.zeros((replicates, 4))
    for key, g in sample.groupby("stratum", sort=True):
        counts = cells(g.passes, g.label)
        weight = design.at[key, "weight"]
        point += weight * counts
        bootstrap += weight * rng.multinomial(len(g), counts / len(g), size=replicates)
    sample_counts = cells(sample.passes, sample.label)
    tp, fp, _, tn = sample_counts
    agreement = cells(a, b)
    agreed = agreement[0] + agreement[3]
    n = len(sample)
    k_draws = np.random.default_rng(seed + 1).multinomial(n, agreement / n, size=replicates)
    values = metrics(point)
    values.update(agreement=agreed / n, kappa=kappa(agreement))
    ci = {k: interval(v) for k, v in metrics(bootstrap).items()}
    ci.update(
        precision=wilson(tp, tp + fp),
        false_positive_rate=wilson(fp, fp + tn),
        agreement=wilson(agreed, n),
        kappa=interval(kappa(k_draws)),
    )
    rows = []
    for name, value in values.items():
        method = "within-stratum bootstrap"
        if name in ("precision", "false_positive_rate", "agreement"):
            method = "sample Wilson"
        if name == "kappa":
            method = "event bootstrap"
        rows.append(
            dict(
                metric=name,
                estimate=float(value),
                low=ci[name][0],
                high=ci[name][1],
                interval=method,
            )
        )
    confusion = pd.DataFrame(
        {"cell": ["TP", "FP", "FN", "TN"], "reviewed": sample_counts, "weighted": point}
    )
    return pd.DataFrame(rows), confusion, design.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("labels", type=Path, help="Independent review and adjudication CSV")
    parser.add_argument("--bootstrap", type=int, default=50000)
    args = parser.parse_args()
    labels = pd.read_csv(args.labels, dtype={"event_id": str})
    tables = evaluate(read_events(args.root), labels, args.bootstrap)
    out = args.root / "evaluation"
    out.mkdir()
    for name, table in zip(["metrics", "confusion", "weights"], tables):
        table.to_csv(out / (name + ".csv"), index=False)
