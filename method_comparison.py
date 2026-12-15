"""Two-vessel comparisons in the 26 evaluation months (Table 5)."""

import argparse
from pathlib import Path

import pandas as pd

from TMI import CAL_END, detect, read_events, session


def encounters(tracks):
    # Construct the broader baseline independently of the regional candidates.
    return (
        detect(tracks, miller=True)
        .where(f"start >= {CAL_END}")
        .select("event_id", "carrier", "fishing", "start", "end")
        .distinct()
        .toPandas()
        .assign(duration_min=lambda p: (p.end - p.start) / 60)
    )


def compare(regional, miller):
    tmi = regional[regional.passes]
    rows = []
    for name, e in [("Regional", regional), ("TMI", tmi), ("Miller/Boerder", miller)]:
        d = e.duration_min
        rows.append(
            dict(
                method=name,
                events=len(e),
                hours=d.sum() / 60,
                median_min=d.median(),
                q25_min=d.quantile(0.25),
                q75_min=d.quantile(0.75),
                short_events=((d >= 15) & (d < 30)).sum(),
            )
        )
    pairs = miller.merge(tmi, on=["carrier", "fishing"], suffixes=("_baseline", "_tmi"))
    overlap = pairs[
        (pairs.start_baseline <= pairs.end_tmi) & (pairs.start_tmi <= pairs.end_baseline)
    ].copy()
    overlap["overlap_s"] = overlap[["end_baseline", "end_tmi"]].min(axis=1) - overlap[
        ["start_baseline", "start_tmi"]
    ].max(axis=1)
    n = overlap.event_id_baseline.nunique()
    cold = tmi[tmi.fish_type.str.lower().isin(["refrigerated", "refrigerated vessel"])]
    details = dict(
        overlapping_encounters=n,
        overlap_pct=100 * n / len(miller) if len(miller) else None,
        refrigerated_events=len(cold),
        refrigerated_hours=cold.duration_min.sum() / 60,
    )
    return (
        pd.DataFrame(rows),
        pd.DataFrame([details]),
        overlap[["event_id_baseline", "event_id_tmi", "overlap_s"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    spark = session("Encounter comparison")
    try:
        miller = encounters(spark.read.parquet((root / "tracks").as_uri()))
    finally:
        spark.stop()
    stats, details, pairs = compare(read_events(root), miller)
    out = root / "comparison"
    out.mkdir()
    stats.to_csv(out / "methods.csv", index=False)
    details.to_csv(out / "details.csv", index=False)
    pairs.to_csv(out / "overlap.csv", index=False)


if __name__ == "__main__":
    main()
