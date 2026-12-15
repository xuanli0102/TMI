"""Grid hours, monthly participation and carrier voyages (Figures 9–14)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from TMI import CAL_END, GAP, GRID, TRACK, read_events, session

VOYAGE = ["season", "carrier", "voyage"]


def grid_hours(p, keys, low_speed=False):
    """Credit each valid interval to its temporal and spatial midpoint."""
    from pyspark.sql import Window, functions as F

    w = Window.partitionBy(*keys).orderBy("t")
    p = p.select("*", *[F.lead(k).over(w).alias(k + "1") for k in ("t", "lon", "lat", "speed")])
    p = p.where(f"t1 > t AND t1 - t <= {GAP}")
    if low_speed:
        p = p.where("speed <= 4.2 AND speed1 <= 4.2")
    p = p.select(
        F.from_unixtime(((F.col("t") + F.col("t1")) / 2).cast("long"), "yyyyMM").alias("month"),
        ((F.col("t1") - F.col("t")) / 3600).alias("hours"),
        ((F.col("lon") + F.col("lon1")) / 2).alias("x"),
        ((F.col("lat") + F.col("lat1")) / 2).alias("y"),
    )
    p = p.where("x >= 120 AND x < 130 AND y >= 25 AND y < 35")
    p = p.withColumn("lon", F.floor(F.col("x") / GRID) * GRID)
    p = p.withColumn("lat", F.floor(F.col("y") / GRID) * GRID)
    return p.groupBy("month", "lon", "lat").agg(F.sum("hours").alias("hours")).toPandas()


def hotspots(baseline, retained):
    keys = ["lon", "lat"]

    def rank(p):
        totals = p.groupby(keys, as_index=False).hours.sum()
        return totals.sort_values(["hours"] + keys, ascending=[False, True, True])

    b, t = rank(baseline), rank(retained)
    n = int(np.ceil(0.10 * len(b)))
    top_b = b.head(n).set_index(keys).hours
    top_t = t.head(n).set_index(keys).hours
    shared = len(top_b.index.intersection(top_t.index))
    hours = t.set_index(keys).hours.reindex(top_b.index, fill_value=0).sum()
    return dict(
        baseline_cells=len(b),
        top_n=n,
        shared=shared,
        overlap_pct=100 * shared / n if n else np.nan,
        baseline_hours=top_b.sum(),
        retained_hours=hours,
        retention_pct=100 * hours / top_b.sum() if top_b.sum() else np.nan,
    )


def monthly(events):
    p = events[events.passes].copy()
    p["month"] = pd.to_datetime(p.start, unit="s").dt.strftime("%Y%m")
    months = [
        f"{year+(m<9)}{m:02d}" for year in range(2015, 2018) for m in (9, 10, 11, 12, 1, 2, 3, 4, 5)
    ]
    p["hours"] = p.duration_min / 60
    summary = p.groupby("month").agg(
        carriers=("carrier", "nunique"), events=("event_id", "size"), hours=("hours", "sum")
    )
    return summary.reindex(months, fill_value=0).rename_axis("month").reset_index()


def voyage_bounds(carriers):
    from pyspark.sql import functions as F

    return (
        carriers.groupBy(*TRACK)
        .agg(F.min("t").alias("departure"), F.max("t").alias("return_t"))
        .withColumnRenamed("vessel_id", "carrier")
        .toPandas()
    )


def voyages(events, bounds):
    """Compute the interval union independently for each carrier voyage."""
    e = events[events.start >= CAL_END].sort_values(VOYAGE + ["start", "end"]).copy()
    e["latest"] = e.groupby(VOYAGE).end.cummax()
    previous = e.groupby(VOYAGE).latest.shift().fillna(e.start)
    e["covered"] = (e.end - np.maximum(e.start, previous)).clip(lower=0)
    sums = e.groupby(VOYAGE, as_index=False).covered.sum()
    p = sums.merge(bounds, how="left", on=VOYAGE, validate="one_to_one")
    p["voyage_h"] = (p.return_t - p.departure) / 3600
    p["interaction_h"] = p.covered / 3600
    if p.voyage_h.isna().any() or (p.voyage_h < p.interaction_h).any():
        raise ValueError("Missing or inconsistent carrier voyage boundaries")
    p["fraction"] = p.interaction_h / p.voyage_h
    return p.groupby("season", as_index=False).agg(
        voyages=("voyage", "size"),
        mean_voyage_h=("voyage_h", "mean"),
        mean_interaction_h=("interaction_h", "mean"),
        mean_fraction=("fraction", "mean"),
    )


def run(spark, root):
    out = root / "spatiotemporal"
    out.mkdir()
    c = spark.read.parquet((root / "tracks").as_uri()).where("role = 'carrier'")
    p = spark.read.parquet((root / "points").as_uri())
    kept = spark.read.parquet((root / "retained").as_uri()).select("event_id")
    low = grid_hours(c, TRACK, low_speed=True)
    b = grid_hours(p, ["event_id"])
    t = grid_hours(p.join(kept, "event_id", "left_semi"), ["event_id"])
    for name, grid in [("low_speed", low), ("regional", b), ("tmi", t)]:
        grid.sort_values(["month", "lon", "lat"]).to_csv(out / (name + "_grid.csv"), index=False)
    pd.DataFrame([hotspots(b, t)]).to_csv(out / "hotspots.csv", index=False)
    events = read_events(root, heldout=False)
    monthly(events).to_csv(out / "monthly.csv", index=False)
    bounds = voyage_bounds(c)
    tables = [
        voyages(frame, bounds).assign(method=label)
        for label, frame in [("Regional", events), ("TMI", events[events.passes])]
    ]
    pd.concat(tables).to_csv(out / "voyages.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    spark = session("Spatial and seasonal summaries")
    try:
        run(spark, args.root.resolve())
    finally:
        spark.stop()
