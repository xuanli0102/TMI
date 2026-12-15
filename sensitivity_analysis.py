"""One-parameter sensitivity tests and fixed-candidate interpolation (Tables 6–10)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from TMI import CAL_END, decision, detect, distance, heading, read_events, session, summarize

PCHIP_SCHEMA = (
    "event_id string, dist double, vrel double, dtheta double, "
    "position_m double, speed_kn double, course_deg double, bracket_s double"
)


def pct(n, d):
    return 100 * n / d if d else np.nan


def totals(events, tolerance=0.1):
    final = events[decision(events, tolerance)]
    return dict(
        candidates=len(events),
        events=len(final),
        hours=final.duration_min.sum() / 60,
        retention_pct=pct(len(final), len(events)),
        hours_retained_pct=pct(final.duration_min.sum(), events.duration_min.sum()),
    )


def scenarios(events, rebuild):
    primary = events[events.duration_min >= 15]
    ref = totals(primary)
    settings = {
        "radius_m": [40, 45, 50, 55, 60],
        "duration_min": range(5, 61, 5),
        "speed_kn": [3.8, 4.0, 4.2, 4.4, 4.6],
        "tolerance_pct": [0, 5, 10, 15, 20],
    }
    rows = []
    for parameter, values in settings.items():
        for value in values:
            candidates, tolerance = primary, 0.1
            if parameter == "radius_m" and value != 50:
                candidates = rebuild(radius=value)
            elif parameter == "speed_kn" and value != 4.2:
                candidates = rebuild(speed=value)
            elif parameter == "duration_min":
                candidates = rebuild(minimum=value)
            elif parameter == "tolerance_pct":
                tolerance = value / 100
            stats = totals(candidates, tolerance)
            for key in ["events", "hours"]:
                stats[key + "_change_pct"] = pct(stats[key] - ref[key], ref[key])
            rows.append(dict(parameter=parameter, value=value, **stats))
    return pd.DataFrame(rows)


def reconstruct(source, points):
    """Use the original carrier voyage as support, preserving every candidate timestamp."""
    cols = [c.split()[0] for c in PCHIP_SCHEMA.split(",")]
    if points.empty or len(source) < 2:
        return pd.DataFrame(columns=cols)
    c = source.sort_values("t")
    t = c.t.to_numpy()
    q = points.t.to_numpy()
    i = np.searchsorted(t, q).clip(1, len(t) - 1)
    gaps = np.where((q == t[i]) | (q == t[i - 1]), 0, t[i] - t[i - 1])
    radians = np.deg2rad(c.course)
    signals = np.column_stack([c.lon, c.lat, c.speed, np.sin(radians), np.cos(radians)])
    lon, lat, speed, sn, cs = PchipInterpolator(t, signals, extrapolate=False)(q).T
    course = np.degrees(np.arctan2(sn, cs)) % 360
    course[np.hypot(sn, cs) < 1e-12] = np.nan
    out = pd.DataFrame(
        dict(
            event_id=points.event_id,
            dist=distance(lon, lat, points.f_lon, points.f_lat),
            vrel=abs(speed - points.f_speed),
            dtheta=heading(course, points.f_course),
            position_m=distance(lon, lat, points.lon, points.lat),
            speed_kn=abs(speed - points.speed),
            course_deg=heading(course, points.course),
            bracket_s=gaps.astype(float),
        )
    )
    return out.dropna().reset_index(drop=True)


def interpolation(events, points):
    expected = events.set_index("event_id")
    groups = points.groupby("event_id")
    sizes = groups.size().reindex(expected.index, fill_value=0)
    complete = expected[sizes == expected.n_points]
    if complete.empty:
        raise ValueError("No fully bracketed events for interpolation")
    p = points[points.event_id.isin(complete.index)]
    g = p.groupby("event_id")
    metrics = g.agg(
        mean_dist_m=("dist", "mean"),
        max_dist_m=("dist", "max"),
        median_vrel_kn=("vrel", "median"),
        mean_dtheta_deg=("dtheta", "mean"),
    )
    metrics[["q90_dist_m", "q90_vrel_kn", "q90_dtheta_deg"]] = g[
        ["dist", "vrel", "dtheta"]
    ].quantile(0.9)
    a = complete.passes
    b = decision(metrics).reindex(a.index)
    agree = a == b
    result = dict(
        fixed=len(events),
        evaluable=len(a),
        linear=a.sum(),
        pchip=b.sum(),
        both=(a & b).sum(),
        linear_only=(a & ~b).sum(),
        pchip_only=(b & ~a).sum(),
        agreement_pct=100 * agree.mean(),
        jaccard_pct=pct((a & b).sum(), (a | b).sum()),
        recovery_pct=pct((a & b).sum(), a.sum()),
        aligned_points=len(p),
    )
    gaps = g.bracket_s.max().reindex(a.index)
    for m in (3, 6, 9, 15):
        subset = agree[gaps <= m * 60]
        result[f"n_{m}min"] = len(subset)
        result[f"agreement_{m}min_pct"] = 100 * subset.mean()
    for col in ["position_m", "speed_kn", "course_deg"]:
        result[col + "_median"], result[col + "_q95"] = p[col].quantile([0.5, 0.95])
    return pd.DataFrame([result])


def run(spark, root):
    tracks = spark.read.parquet((root / "tracks").as_uri())
    events = read_events(root)
    out = root / "sensitivity"
    out.mkdir()

    def rebuild(**settings):
        p = detect(tracks, **settings).where(f"start >= {CAL_END}")
        return summarize(p).toPandas()

    scenarios(events, rebuild).to_csv(out / "thresholds.csv", index=False)
    points = spark.read.parquet((root / "points").as_uri()).where(f"start >= {CAL_END}")
    alt = alternative_points(tracks, points)
    interpolation(events[events.duration_min >= 15], alt).to_csv(
        out / "interpolation.csv", index=False
    )


def alternative_points(tracks, points):
    carriers = tracks.where("role = 'carrier'").selectExpr(
        "season AS cseason",
        "vessel_id AS cid",
        "voyage AS cvoyage",
        "t",
        "lon",
        "lat",
        "speed",
        "course",
    )
    grouped = carriers.groupBy("cseason", "cid", "cvoyage")
    return (
        grouped.cogroup(points.groupBy("season", "carrier", "voyage"))
        .applyInPandas(reconstruct, PCHIP_SCHEMA)
        .toPandas()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    spark = session("Sensitivity analysis")
    if not spark.sparkContext.master.startswith("local["):
        spark.sparkContext.addPyFile(Path(__file__).resolve().as_uri())
    try:
        run(spark, args.root.resolve())
    finally:
        spark.stop()
