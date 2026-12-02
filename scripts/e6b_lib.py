"""E6b helpers: same as e6_lib, on the hours recorded on the VM (raw_vm) and a separate work directory."""
import glob, io, os, subprocess, sys
import numpy as np, polars as pl
sys.path.insert(0, "scripts")
import e6_lib
from e6_lib import ROOT, ROUTES, MODE, TZ, GTFS, cfg, ms
RAWB = os.environ.get("E6B_RAW", f"{ROOT}/data/hsl_hfp/raw_vm")
WORKB = os.environ.get("E6B_WORK", f"{ROOT}/data/hsl_hfp/work_b")
WORKA = e6_lib.WORK   # pilot work dir: OSM signals only are reused from it
os.makedirs(WORKB, exist_ok=True)
# periods: (service date, package hours = Helsinki local hours)
PERIODS = {"peak_thu": ("2026-11-19", [15, 16, 17, 18]), "evening": ("2026-11-19", [20, 21, 22, 23]), "peak_fri": ("2026-11-20", [7, 8, 9])}


def load_raw_hours(raw_dir=RAWB, log=print):
    """Hour by hour: de-duplicate, keep the studied routes; returns the 1 Hz observations and a continuity table."""
    parts, cont = [], []
    for f in sorted(glob.glob(f"{raw_dir}/vp_*.csv.gz")):
        txt = subprocess.run(["zcat", f], capture_output=True).stdout
        txt = txt[: txt.rfind(b"\n") + 1]
        d = pl.read_csv(io.BytesIO(txt), infer_schema_length=0, truncate_ragged_lines=True, ignore_errors=True)
        recv = d["recv"].cast(pl.Float64, strict=False).drop_nulls()
        rs = np.sort(recv.to_numpy()); gaps = np.diff(rs)
        u = d.unique(["oper", "veh", "tsi"])
        sec = np.unique(np.floor(rs).astype(np.int64))
        cont.append({"file": os.path.basename(f)[3:14], "rows": d.height, "unique": u.height, "dup_factor": d.height / max(u.height, 1),
                     "recv_first": float(rs[0]) if len(rs) else None, "recv_last": float(rs[-1]) if len(rs) else None,
                     "seconds_with_msg": int(len(sec)), "max_gap_s": float(gaps.max()) if len(gaps) else None, "gaps_gt5s": int((gaps > 5).sum()),
                     "rows_2550": int((d["route"] == "2550").sum()), "veh_all": u.select((pl.col("oper") + "_" + pl.col("veh")).n_unique()).item(),
                     "rows_routes": int(u.filter(pl.col("route").is_in(ROUTES)).height)})
        log(cont[-1])
        parts.append(u.filter(pl.col("route").is_in(ROUTES)))
    d = pl.concat(parts).unique(["oper", "veh", "tsi"])
    d = d.filter(pl.col("lat").is_not_null() & (pl.col("lat") != "") & pl.col("dir").is_in(["1", "2"]))
    obs = d.select(
        pl.col("tsi").cast(pl.Int64).alias("t"), pl.col("route").alias("route_id"),
        (pl.col("oper") + "_" + pl.col("veh")).alias("vehicle_id"), (pl.col("dir").cast(pl.Int8) - 1).alias("direction_id"),
        pl.col("lat").cast(pl.Float64), pl.col("long").cast(pl.Float64).alias("lon"), pl.col("hdg").cast(pl.Float32, strict=False).alias("bearing"),
        pl.col("spd").cast(pl.Float32, strict=False), pl.col("odo").cast(pl.Float64, strict=False), pl.col("drst").cast(pl.Int8, strict=False),
        pl.col("loc"), pl.col("oday"), pl.col("start"), pl.col("stop"),
    ).with_columns((pl.col("vehicle_id") + "|" + pl.col("oday") + "|" + pl.col("start") + "|" + pl.col("direction_id").cast(pl.Utf8)).alias("jkey")).sort("vehicle_id", "t")
    return obs, pl.DataFrame(cont)
