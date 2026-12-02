"""E22 step 1: all recorded VM hours -> 1 Hz observations of the seven studied routes, a continuity table per hour
and mode, package placement. As e6b_prep.py, but each hour is reduced to typed columns before it is kept (the
all-string frames of e6b_lib.load_raw_hours run out of memory on five days).
Outputs in data/hsl_hfp/work_d (E6B_WORK), and out/e22/continuity.parquet."""
import sys, os, glob, io, json, subprocess, numpy as np, polars as pl
os.environ.setdefault("E6B_WORK", "data/hsl_hfp/work_d")
sys.path.insert(0, "scripts")
from e6b_lib import ROUTES, RAWB, WORKB, TZ, ms, cfg
os.makedirs("out/e22", exist_ok=True)
c = pl.col
parts, cont = [], []
for f in sorted(glob.glob(f"{RAWB}/vp_*.csv.gz")):
    txt = subprocess.run(["zcat", f], capture_output=True).stdout
    txt = txt[: txt.rfind(b"\n") + 1]
    d = pl.read_csv(io.BytesIO(txt), infer_schema_length=0, truncate_ragged_lines=True, ignore_errors=True)
    del txt
    rs = np.sort(d["recv"].cast(pl.Float64, strict=False).drop_nulls().to_numpy()); gaps = np.diff(rs)
    u = d.unique(["oper", "veh", "tsi"])
    grp = (pl.when(c("route").is_in(["1055", "1023", "2550"])).then(pl.lit("bus_") + c("route"))
           .when(c("mode") == "tram").then(pl.lit("tram")).when(c("mode") == "train").then(pl.lit("train")).otherwise(pl.lit("other")))
    by = u.with_columns(grp.alias("g")).group_by("g").agg(pl.len().alias("rows"), (c("oper") + "_" + c("veh")).n_unique().alias("veh"),
                                                         (c("lat").is_not_null() & (c("lat") != "")).sum().alias("with_pos"))
    row = {"file": os.path.basename(f)[3:14], "rows": d.height, "unique": u.height, "dup_factor": d.height / max(u.height, 1),
           "recv_first": float(rs[0]) if len(rs) else None, "recv_last": float(rs[-1]) if len(rs) else None,
           "seconds_with_msg": int(len(np.unique(np.floor(rs).astype(np.int64)))), "max_gap_s": float(gaps.max()) if len(gaps) else None,
           "gaps_gt5s": int((gaps > 5).sum())}
    for r in by.iter_rows(named=True):
        row[f"rows_{r['g']}"] = r["rows"]; row[f"veh_{r['g']}"] = r["veh"]; row[f"pos_{r['g']}"] = r["with_pos"]
    cont.append(row); print(row, flush=True)
    k = u.filter(c("route").is_in(ROUTES) & c("lat").is_not_null() & (c("lat") != "") & c("dir").is_in(["1", "2"]))
    parts.append(k.select(
        c("tsi").cast(pl.Int64).alias("t"), c("route").alias("route_id"), (c("oper") + "_" + c("veh")).alias("vehicle_id"),
        (c("dir").cast(pl.Int8) - 1).alias("direction_id"), c("lat").cast(pl.Float64), c("long").cast(pl.Float64).alias("lon"),
        c("hdg").cast(pl.Float32, strict=False).alias("bearing"), c("spd").cast(pl.Float32, strict=False), c("odo").cast(pl.Float64, strict=False),
        c("drst").cast(pl.Int8, strict=False), c("loc").cast(pl.Categorical), c("oday"), c("start"), c("stop")))
    del d, u, k
cont = pl.DataFrame(cont, infer_schema_length=None); cont.write_parquet("out/e22/continuity.parquet")
obs = (pl.concat(parts).unique(["vehicle_id", "t"])
       .with_columns((c("vehicle_id") + "|" + c("oday") + "|" + c("start") + "|" + c("direction_id").cast(pl.Utf8)).alias("jkey")).sort("vehicle_id", "t"))
del parts
obs = obs.with_columns(c("loc").cast(pl.Utf8))
obs.write_parquet(f"{WORKB}/obs_1hz.parquet")
t0, t1 = obs["t"].min(), obs["t"].max()
print("rows", obs.height, "span h", (t1 - t0) / 3600, "vehicles", obs["vehicle_id"].n_unique(), "journeys", obs["jkey"].n_unique())
dates = obs.select(pl.from_epoch("t", "s").dt.convert_time_zone(TZ).dt.date().alias("d"))["d"]
dr = f"{dates.min()}..{dates.max()}"
json.dump({"dates": dr, "t0": int(t0), "t1": int(t1), "rows": obs.height}, open(f"{WORKB}/meta.json", "w"), default=str)
del obs
for r in ROUTES:
    pre = ms.prepare(cfg(r, [f"{WORKB}/obs_1hz.parquet"], 1.0, dr), log=print)
    print(r, pre.place_report, flush=True)
    pre.placed.write_parquet(f"{WORKB}/placed_1hz_{r}.parquet")
    segs = ms.segments.segment(pre.network, 30.0, 0.0, "equal", (20.0, 20.0))
    segs.drop("geometry").write_parquet(f"{WORKB}/segs_{r}.parquet")
    pre.network.links.drop("geometry").write_parquet(f"{WORKB}/links_{r}.parquet")
    pre.network.patterns.write_parquet(f"{WORKB}/patterns_{r}.parquet")
    pre.network.pattern_days.write_parquet(f"{WORKB}/pdays_{r}.parquet")
    del pre
