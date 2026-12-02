"""E6 helpers: HSL HFP 1 Hz records -> observations; package placement; truth and estimators."""
import glob, gzip, io, os, subprocess
import numpy as np, polars as pl
import microsegments as ms

ROOT = os.environ.get("ESC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RAW = f"{ROOT}/data/hsl_hfp/raw"; WORK = f"{ROOT}/data/hsl_hfp/work"; GTFS = f"{ROOT}/data/hsl_hfp/gtfs/sub"
ROUTES = ["1003", "1004", "1006", "1007", "1009", "1023", "1055"]
MODE = {"1003": "tram", "1004": "tram", "1006": "tram", "1007": "tram", "1009": "tram", "1023": "bus", "1055": "bus"}
TZ = "Europe/Helsinki"
os.makedirs(WORK, exist_ok=True)


def load_raw() -> pl.DataFrame:
    """All recorded hours (the file being written is read up to its last complete gzip block), one row per
    vehicle and second (the broker delivers each message several times)."""
    parts = []
    for f in sorted(glob.glob(f"{RAW}/vp_*.csv.gz")):
        txt = subprocess.run(["zcat", f], capture_output=True).stdout
        txt = txt[: txt.rfind(b"\n") + 1]
        if not txt:
            continue
        d = pl.read_csv(io.BytesIO(txt), infer_schema_length=0, truncate_ragged_lines=True, ignore_errors=True)
        parts.append(d.filter(pl.col("route").is_in(ROUTES)).unique(["oper", "veh", "tsi"]))
    d = pl.concat(parts).unique(["oper", "veh", "tsi"])
    d = d.filter(pl.col("lat").is_not_null() & (pl.col("lat") != "") & pl.col("dir").is_in(["1", "2"]))
    return d.select(
        pl.col("tsi").cast(pl.Int64).alias("t"), pl.col("route").alias("route_id"),
        (pl.col("oper") + "_" + pl.col("veh")).alias("vehicle_id"), (pl.col("dir").cast(pl.Int8) - 1).alias("direction_id"),
        pl.col("lat").cast(pl.Float64), pl.col("long").cast(pl.Float64).alias("lon"), pl.col("hdg").cast(pl.Float32, strict=False).alias("bearing"),
        pl.col("spd").cast(pl.Float32, strict=False), pl.col("odo").cast(pl.Float64, strict=False), pl.col("drst").cast(pl.Int8, strict=False),
        pl.col("loc"), pl.col("oday"), pl.col("start"), pl.col("stop"),
    ).with_columns((pl.col("vehicle_id") + "|" + pl.col("oday") + "|" + pl.col("start") + "|" + pl.col("direction_id").cast(pl.Utf8)).alias("jkey")).sort("vehicle_id", "t")


def cfg(route, paths, tick, dates, ids=True, seg=30.0, **params):
    cols = {"ts": "t", "route_id": "route_id", "lat": "lat", "lon": "lon", "direction_id": "direction_id", "bearing": "bearing"}
    if ids:
        cols["vehicle_id"] = "vehicle_id"
    p = {"segment_m": seg, "tick_s": tick, "gap_cap_s": 2 * tick, "stop_zone": [20, 20], "bootstrap": 200, **params}
    return ms.Config.from_dict({
        "input": {"paths": paths, "kind": "latlon", "timezone": TZ, "service_day_start": "04:00", "ts_unit": "s", "columns": cols},
        "gtfs": {"path": GTFS, "route_key": "route_id"},
        "select": {"route": route, "dates": dates, "weekdays": [0, 1, 2, 3, 4, 5, 6], "hours": [4, 28]},
        "params": p, "quality": {"min_days": 1, "min_day_coverage": 0.0, "min_hour_coverage": 0.0}})
