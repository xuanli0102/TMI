"""Grid-based carrier–fishing vessel matching in PySpark (Algorithm S1)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

GRID = 0.25
GAP = 900  # maximum within-track gap, seconds
MERGE_GAP = 180  # between neighboring cells
MERGE_DISTANCE = 0.21 * 1852
CAL_START = 1441065600  # 2015-09-01, study clock encoded as UTC
CAL_END = 1443657600  # 2015-10-01
LIMITS = {
    "mean_dist_m": 18.0,
    "q90_dist_m": 30.0,
    "max_dist_m": 42.0,
    "median_vrel_kn": 1.2,
    "q90_vrel_kn": 1.8,
    "mean_dtheta_deg": 40.0,
    "q90_dtheta_deg": 90.0,
}
TRACK = ["season", "vessel_id", "voyage"]
PAIR = ["season", "carrier", "fishing", "voyage", "fish_voyage"]
SCHEMA = (
    "role string, vessel_id string, vessel_type string, season int, "
    "voyage long, seq long, t long, lon double, lat double, "
    "speed double, course double, repaired boolean"
)


def distance(lon1, lat1, lon2, lat2):
    a, b, c, d = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    h = np.sin((d - b) / 2) ** 2 + np.cos(b) * np.cos(d) * np.sin((c - a) / 2) ** 2
    return 12742000 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def heading(x, y):
    return np.abs((x - y + 180) % 360 - 180)


def decision(metrics, tolerance=0.10):
    """Apply the same seven limits to primary and alternative reconstructions."""
    ratio = metrics[list(LIMITS)].div(pd.Series(LIMITS))
    failures = (ratio > 1).sum(axis=1)
    return (
        ratio.notna().all(axis=1) & (failures <= 1) & (ratio.max(axis=1) <= 1 + tolerance + 1e-12)
    )


def repair(track):
    """Compare with the last accepted fix. Only interior jumps can be repaired."""
    p = track.reset_index(drop=True).copy()
    t, x, y = (p[k].to_numpy() for k in ("t", "lon", "lat"))
    good = np.ones(len(p), dtype=bool)
    limit = 15 * 1852 / 3600
    # Usually very few intervals fail. Recheck only runs following a jump.
    bad = np.flatnonzero(distance(x[:-1], y[:-1], x[1:], y[1:]) > np.diff(t) * limit) + 1
    last = 0
    for i in bad:
        if i <= last:
            continue
        j = i
        while j < len(p) and distance(x[i - 1], y[i - 1], x[j], y[j]) > (t[j] - t[i - 1]) * limit:
            good[j] = False
            j += 1
        last = j
    p["repaired"] = ~good
    if not good.all():
        interior = (~good) & (t < t[good][-1])
        if interior.any():
            xy = p.loc[good, ["lon", "lat"]].to_numpy()
            p.loc[interior, ["lon", "lat"]] = PchipInterpolator(
                t[good], xy, axis=0, extrapolate=False
            )(t[interior])
        p = p[good | interior]
    return p


def preprocess(group):
    """One vessel and fishing season per group, including coastal observations."""
    p = group.sort_values("t").reset_index(drop=True)
    if p.t.duplicated().any():
        raise ValueError("Each vessel must have a unique observation per second")
    offshore = p.coast_nmi > 20
    p["voyage"] = (offshore & ~offshore.shift(fill_value=False)).cumsum()
    tracks = [repair(g) for _, g in p[offshore].groupby("voyage", sort=False)]
    if not tracks:
        return pd.DataFrame(columns=[field.split()[0] for field in SCHEMA.split(",")])
    p = pd.concat(tracks, ignore_index=True)
    p["seq"] = np.arange(len(p))
    return p[[field.split()[0] for field in SCHEMA.split(",")]]


def prepare(raw):
    from pyspark.sql import functions as F

    ts = F.to_timestamp("timestamp")
    p = raw.select(
        "role",
        F.col("vessel_id").cast("string").alias("vessel_id"),
        F.col("vessel_type").cast("string").alias("vessel_type"),
        ts.cast("long").alias("t"),
        F.month(ts).alias("month"),
        (F.year(ts) - (F.month(ts) < 9).cast("int")).alias("season"),
        *[F.col(k).cast("double").alias(k) for k in ["lon", "lat", "speed", "course", "coast_nmi"]]
    )
    p = p.where(
        """role IN ('carrier','fishing') AND vessel_id IS NOT NULL
        AND (month >= 9 OR month <= 5) AND season BETWEEN 2015 AND 2017
        AND lon BETWEEN -180 AND 180 AND lat BETWEEN -90 AND 90
        AND speed BETWEEN 0 AND 15 AND course BETWEEN 0 AND 360
        AND coast_nmi >= 0 AND NOT isnan(coast_nmi)"""
    ).distinct()
    tracks = p.groupBy("role", "vessel_id", "season").applyInPandas(preprocess, SCHEMA)
    return grid_tracks(tracks)


def grid_tracks(tracks):
    """Assign one home cell to each offshore observation before speed screening."""
    from pyspark.sql import functions as F

    return tracks.withColumn("ix", F.floor(F.col("lon") / GRID)).withColumn(
        "iy", F.floor(F.col("lat") / GRID)
    )


def carrier_intervals(carriers, speed_limit):
    """Build TMI intervals from consecutive observations in the same grid cell."""
    from pyspark.sql import Window, functions as F

    # TMI uses cell-local low-speed segments. The separate encounter baseline uses voyages.
    keys = [*TRACK, "ix", "iy"] if speed_limit is not None else TRACK
    w = Window.partitionBy(*keys).orderBy("t")
    fields = ("seq", "t", "lon", "lat", "speed", "course")
    p = carriers.select("*", *[F.lead(k).over(w).alias(k + "1") for k in fields])
    valid = (F.col("t1") - F.col("t") <= GAP) & (F.col("seq1") == F.col("seq") + 1)
    if speed_limit is not None:
        valid = valid & (F.col("speed1") <= speed_limit) & (F.col("speed") <= speed_limit)
    p = p.withColumn("linked", F.coalesce(valid, F.lit(False)))
    p = p.withColumn(
        "segment",
        F.sum((~F.col("linked")).cast("int")).over(w.rowsBetween(Window.unboundedPreceding, -1)),
    )
    p = p.fillna(0, ["segment"])
    if speed_limit is not None:
        p = p.where(F.col("speed") <= speed_limit)
    return p.withColumn("stop", F.when(F.col("linked"), F.col("t1") - 1).otherwise(F.col("t")))


def cells(p, axis, key, margin):
    """Only duplicate intervals that reach more than one candidate grid cell."""
    from pyspark.sql import functions as F

    a = F.col(axis)
    b = F.when(F.col("linked"), F.col(axis + "1")).otherwise(a)
    lo = F.floor((F.least(a, b) - margin) / GRID)
    hi = F.floor((F.greatest(a, b) + margin) / GRID)
    return p.withColumn(key, F.explode(F.sequence(lo, hi)))


def align(carriers, fishing, radius=50.0, speed=4.2, miller=False):
    """Index by grid cell and three-minute time bucket, then test exact fixes."""
    from pyspark.sql import functions as F

    c = carrier_intervals(carriers, None if miller else speed)
    # The wider encounter baseline also searches across cell edges in the study area.
    if miller:
        margin = radius / 89000
        c = cells(cells(c, "lon", "ix", margin), "lat", "iy", margin)
    c = c.withColumn(
        "slot", F.explode(F.sequence(F.floor(F.col("t") / 180), F.floor(F.col("stop") / 180)))
    ).alias("c")
    f = fishing.withColumn("slot", F.floor(F.col("t") / 180)).alias("f")
    join = c.join(f, ["season", "ix", "iy", "slot"]).where(
        "f.t BETWEEN c.t AND c.stop AND c.vessel_id <> f.vessel_id"
    )
    frac = F.when(
        F.col("linked"), (F.col("f.t") - F.col("c.t")) / (F.col("c.t1") - F.col("c.t"))
    ).otherwise(0.0)

    def blend(k, transform=lambda x: x):
        left = transform(F.col("c." + k))
        right = transform(F.col("c." + k + "1"))
        return F.when(frac == 0, left).otherwise(left + frac * (right - left))

    p = join.select(
        "season",
        "ix",
        "iy",
        "segment",
        "f.t",
        "f.seq",
        F.col("c.vessel_id").alias("carrier"),
        F.col("f.vessel_id").alias("fishing"),
        F.col("f.vessel_type").alias("fish_type"),
        "c.voyage",
        F.col("f.voyage").alias("fish_voyage"),
        *[F.col("f." + k).alias("f_" + k) for k in ("lon", "lat", "speed", "course")],
        *[blend(k).alias(k) for k in ("lon", "lat", "speed")],
        blend("course", lambda x: F.sin(F.radians(x))).alias("sn"),
        blend("course", lambda x: F.cos(F.radians(x))).alias("cs")
    )
    if miller:
        p = p.where("speed < 2 AND f_speed < 2")
    else:
        p = p.where(
            (F.floor(F.col("lon") / GRID) == F.col("ix"))
            & (F.floor(F.col("lat") / GRID) == F.col("iy"))
            & (F.col("speed") <= speed)
        )
    p = p.withColumn("course", F.pmod(F.degrees(F.atan2("sn", "cs")), F.lit(360.0)))
    h = (
        F.sin(F.radians(F.col("lat") - F.col("f_lat")) / 2) ** 2
        + F.cos(F.radians("lat"))
        * F.cos(F.radians("f_lat"))
        * F.sin(F.radians(F.col("lon") - F.col("f_lon")) / 2) ** 2
    )
    return (
        p.withColumn("dist", 12742000 * F.asin(F.sqrt(h)))
        .where(F.col("dist") <= radius)
        .drop("sn", "cs")
    )


def assign_events(p, minimum=15, miller=False):
    """Preserve individual pairs across month boundaries and split at failed fixes."""
    from pyspark.sql import Window, functions as F

    w = Window.partitionBy(*PAIR).orderBy("t")
    p = p.select(
        "*",
        *[
            F.lag(k).over(w).alias("prev_" + k)
            for k in ("t", "seq", "segment", "ix", "iy", "f_lon", "f_lat")
        ]
    )
    dt = F.col("t") - F.col("prev_t")
    linked = (dt <= GAP) & (F.col("seq") == F.col("prev_seq") + 1)
    same_segment = F.col("segment") == F.col("prev_segment")
    if miller:
        linked = linked & same_segment
    else:
        step = F.greatest(
            F.abs(F.col("ix") - F.col("prev_ix")), F.abs(F.col("iy") - F.col("prev_iy"))
        )
        h = (
            F.sin(F.radians(F.col("f_lat") - F.col("prev_f_lat")) / 2) ** 2
            + F.cos(F.radians("f_lat"))
            * F.cos(F.radians("prev_f_lat"))
            * F.sin(F.radians(F.col("f_lon") - F.col("prev_f_lon")) / 2) ** 2
        )
        # Segment numbers are local to each cell. Join adjacent cells by time and distance.
        linked = linked & (
            ((step == 0) & same_segment)
            | ((step == 1) & (dt <= MERGE_GAP) & (12742000 * F.asin(F.sqrt(h)) <= MERGE_DISTANCE))
        )
    p = p.withColumn(
        "start", F.last(F.when(linked, None).otherwise(F.col("t")), ignorenulls=True).over(w)
    )
    p = p.withColumn("end", F.max("t").over(Window.partitionBy(*PAIR, "start")))
    p = p.where(F.col("end") - F.col("start") >= 60 * minimum)
    p = p.withColumn("event_id", F.sha2(F.to_json(F.struct(*PAIR, "start", "end")), 256))
    return p.drop(*[k for k in p.columns if k.startswith("prev_")])


def summarize(points):
    from pyspark.sql import functions as F

    q = points.withColumn("vrel", F.abs(F.col("speed") - F.col("f_speed")))
    q = q.withColumn(
        "dtheta", F.abs(F.pmod(F.col("course") - F.col("f_course") + 180, F.lit(360)) - 180)
    )
    q = q.groupBy(*PAIR, "fish_type", "event_id", "start", "end").agg(
        F.count("*").alias("n_points"),
        F.avg("dist").alias("mean_dist_m"),
        F.expr("percentile(dist, 0.9)").alias("q90_dist_m"),
        F.max("dist").alias("max_dist_m"),
        F.expr("percentile(vrel, 0.5)").alias("median_vrel_kn"),
        F.expr("percentile(vrel, 0.9)").alias("q90_vrel_kn"),
        F.avg("dtheta").alias("mean_dtheta_deg"),
        F.expr("percentile(dtheta, 0.9)").alias("q90_dtheta_deg"),
        (F.max("f_lon") - F.min("f_lon")).alias("lon_span"),
        (F.max("f_lat") - F.min("f_lat")).alias("lat_span"),
    )
    q = q.withColumn("duration_min", (F.col("end") - F.col("start")) / 60.0)
    ratios = [F.col(k) / v for k, v in LIMITS.items()]
    q = q.withColumn("failures", sum((r > 1).cast("int") for r in ratios))
    return q.withColumn("passes", (F.col("failures") <= 1) & (F.greatest(*ratios) <= 1.1 + 1e-12))


def detect(tracks, radius=50.0, speed=4.2, minimum=15, miller=False):
    if not {"ix", "iy"}.issubset(tracks.columns):
        tracks = grid_tracks(tracks)
    c = tracks.where("role = 'carrier'")
    f = tracks.where("role = 'fishing'")
    points = align(c, f, 500.0 if miller else radius, speed, miller)
    return assign_events(points, 120 if miller else minimum, miller)


def read_events(root, minimum=15, heldout=True):
    e = pd.read_parquet(Path(root) / "events")
    if heldout:
        e = e[e.start >= CAL_END]
    return e[e.duration_min >= minimum].copy()


def session(name):
    import os
    from pyspark.sql import SparkSession

    # Local Python workers also need to find the sibling modules when invoked elsewhere.
    folder = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [folder, os.getenv("PYTHONPATH")]))
    spark = SparkSession.builder.appName(name).getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    if not spark.sparkContext.master.startswith("local["):
        spark.sparkContext.addPyFile(Path(__file__).resolve().as_uri())
    return spark


def run(spark, source, output):
    root = output.rstrip("/")
    tracks = prepare(spark.read.parquet(source))
    tracks.repartition("ix", "iy").write.partitionBy("role", "ix", "iy").parquet(root + "/tracks")
    tracks = spark.read.parquet(root + "/tracks")
    # Preserve short candidates for duration calibration (Table 2).
    points = detect(tracks, minimum=5).persist()
    try:
        events = summarize(points)
        events.write.parquet(root + "/events")
        points.where("end - start >= 900").write.parquet(root + "/points")
        saved = spark.read.parquet(root + "/events")
        saved.where("duration_min >= 15 AND passes").write.parquet(root + "/retained")
    finally:
        points.unpersist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input VMS Parquet dataset")
    parser.add_argument("output", help="New output directory")
    args = parser.parse_args()
    spark = session("TMI")
    try:
        run(spark, args.source, args.output)
    finally:
        spark.stop()
