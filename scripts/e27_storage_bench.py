"""E27 (ICDE revision): storage and query time of one vehicle-position feed, Helsinki, 20 s, 4 weekdays (19, 20, 23, 24 Nov
2026), 7 routes. The 1 Hz record is thinned to the 20 s clock (as a 20 s feed would be fetched). Stores:
  raw   : one GTFS-Realtime FeedMessage per 20 s fetch (protobuf, uncompressed), as fetched
  agg   : gtfs-rt-aggregator 0.13.0 (PyPI) compacted daily Parquet: its vehicle_position schema, compact_files
          (sorted by entityId, fetchTime; its default brotli compression)
  pg    : PostgreSQL 16 (docker, defaults), flat table, primary key (entity_id, fetch_time) + index (route_id, fetch_time)
  duck  : DuckDB 2.0 native file, same flat table
Query (the paper's counting query): reports per base segment, service day and hour, for one route (1004, both
directions), on the placed reports (pattern, segment index added by the placement of the package). Placed reports are
stored the same four ways minus raw. Then re-segmenting the route from the pre-aggregated counts (readable.merge).
Timings: median of 7 warm runs after one discarded run; hardware printed. Run with the bench venv; writes out/e27/."""
import os, sys, time, json, glob, platform, statistics, tempfile, shutil
import numpy as np, polars as pl, pyarrow as pa, pyarrow.parquet as pq
import duckdb, psycopg
from google.transit import gtfs_realtime_pb2 as rt
from gtfs_rt_aggregator.schema.vehicle_position import vehicle_position_schema
from gtfs_rt_aggregator.schema.conform import conform
from gtfs_rt_aggregator.aggregator.compaction import write_sorted, compact_files

ROOT = os.environ.get("ESC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))); W = f"{ROOT}/data/hsl_hfp/work_d"
OUT = f"{ROOT}/out/e27"; TMP = tempfile.mkdtemp(dir=OUT); TAU = 20
DAYS = ["2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"]; ROUTE = "1004"
PG = os.environ.get("PG_DSN", "host=127.0.0.1 port=55499 user=postgres password=bench")
res = {"hardware": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads, {platform.system()} {platform.release()}"}

def timeit(f, n=7):
    f(); t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return statistics.median(t)

def du(path):
    return sum(os.path.getsize(p) for p in glob.glob(f"{path}/**/*", recursive=True) if os.path.isfile(p))

# ---- 1. the feed at 20 s
o = pl.read_parquet(f"{W}/obs_1hz.parquet")
print(o.columns, flush=True)
o = o.filter((pl.col("t") % TAU) == 0).with_columns(pl.from_epoch("t").dt.replace_time_zone("UTC").alias("ft"))
o = o.filter(pl.col("ft").dt.convert_time_zone("Europe/Helsinki").dt.date().cast(pl.Utf8).is_in(DAYS))
res["reports"] = o.height; print("reports", o.height, flush=True)
col = lambda name, default=None: o[name] if name in o.columns else pl.Series([default] * o.height)
lat, lon = col("lat"), col("lon")
flat = pl.DataFrame({"entity_id": o["vehicle_id"], "fetch_time": o["ft"], "route_id": o["route_id"], "direction_id": o["direction_id"].cast(pl.Int32),
                     "trip_start_date": o["oday"], "trip_start_time": o["start"], "vehicle_id": o["vehicle_id"],
                     "latitude": lat.cast(pl.Float32), "longitude": lon.cast(pl.Float32),
                     "speed": col("spd", None).cast(pl.Float32) if "spd" in o.columns else pl.Series([None] * o.height, dtype=pl.Float32),
                     "bearing": o["bearing"].cast(pl.Float32),
                     "stop_id": col("stop").cast(pl.Utf8), "timestamp": o["t"]})

# raw protobuf: one FeedMessage per fetch
raw = 0
for (t,), g in flat.group_by(["timestamp"]):
    fm = rt.FeedMessage(); fm.header.gtfs_realtime_version = "2.0"; fm.header.timestamp = int(t)
    for r in g.iter_rows(named=True):
        e = fm.entity.add(); e.id = r["entity_id"]; v = e.vehicle
        v.trip.route_id = r["route_id"]; v.trip.direction_id = int(r["direction_id"]); v.trip.start_date = r["trip_start_date"].replace("-", "")
        if r["trip_start_time"]: v.trip.start_time = r["trip_start_time"] + ":00"
        v.vehicle.id = r["vehicle_id"]; v.position.latitude = r["latitude"] or 0.0; v.position.longitude = r["longitude"] or 0.0
        if r["speed"] is not None: v.position.speed = r["speed"]
        if r["bearing"] is not None: v.position.bearing = r["bearing"]
        if r["stop_id"]: v.stop_id = r["stop_id"]
        v.timestamp = int(r["timestamp"])
    raw += fm.ByteSize()
res["raw_bytes"] = raw

# aggregator: its schema, conform, write_sorted per fetch hour, compact_files per day
keys = ["entityId", "fetchTime"]
agg_dir = f"{TMP}/agg"; os.makedirs(agg_dir)
fd = flat.with_columns(pl.col("fetch_time").dt.convert_time_zone("Europe/Helsinki").dt.date().alias("date"))
for (d,), g in fd.group_by(["date"]):
    parts = []
    for (h,), gh in g.group_by(pl.col("fetch_time").dt.hour().alias("h")):
        tb = pa.table({"entityId": gh["entity_id"].to_arrow(), "provider": pa.array(["hsl"] * gh.height), "date": gh["date"].to_arrow(),
            "fetchTime": gh["fetch_time"].cast(pl.Datetime("us", "UTC")).to_arrow(), "feedTimestamp": gh["fetch_time"].cast(pl.Datetime("us", "UTC")).to_arrow(),
            "trip": pa.StructArray.from_arrays([gh["route_id"].to_arrow().cast(pa.string()), gh["direction_id"].to_arrow().cast(pa.int64()),
                     gh["trip_start_date"].str.replace_all("-", "").to_arrow().cast(pa.string()), gh["trip_start_time"].to_arrow().cast(pa.string())],
                     names=["routeId", "directionId", "startDate", "startTime"]),
            "vehicle": pa.StructArray.from_arrays([gh["vehicle_id"].to_arrow().cast(pa.string())], names=["id"]),
            "position": pa.StructArray.from_arrays([gh["latitude"].fill_null(0).to_arrow(), gh["longitude"].fill_null(0).to_arrow(), gh["bearing"].to_arrow(), gh["speed"].to_arrow()],
                     names=["latitude", "longitude", "bearing", "speed"]),
            "stopId": gh["stop_id"].to_arrow().cast(pa.string()), "timestamp": gh["timestamp"].to_arrow()})
        tb = conform(tb, vehicle_position_schema)
        p = f"{TMP}/part_{d}_{h}.parquet"; write_sorted(tb, keys, p); parts.append(p)
    compact_files(sorted(parts), keys, f"{agg_dir}/{d}.parquet")
    for p in parts: os.remove(p)
res["agg_bytes"] = du(agg_dir)

# ---- 2. placed reports at 20 s (pattern, segment index)
pl_ = []
for f in sorted(glob.glob(f"{W}/placed_1hz_*.parquet")):
    r = f.split("_")[-1].split(".")[0]
    d = pl.read_parquet(f).filter(pl.col("count") & (pl.col("ts").dt.epoch("s") % TAU == 0) & pl.col("service_date").cast(pl.Utf8).is_in(DAYS))
    sg = pl.read_parquet(f"{W}/segs_{r}.parquet")
    parts = []
    for (uid,), g in d.group_by(["pattern_uid"]):
        s = sg.filter(pl.col("pattern_uid") == uid).sort("seg_idx")
        if s.height == 0: continue
        e = s["x0_m"].to_numpy(); k = np.clip(np.searchsorted(e, g["s_m"].to_numpy(), side="right") - 1, 0, len(e) - 1)
        parts.append(g.select(pl.lit(r).alias("route_id"), "pattern_uid", pl.col("ts").alias("fetch_time"), "service_date", "hour", pl.col("jkey").alias("trip_key"),
                              pl.col("s_m").cast(pl.Float32), pl.Series("seg_idx", k.astype(np.int32))))
    pl_ += parts
placed = pl.concat(pl_); res["placed_reports"] = placed.height; print("placed", placed.height, flush=True)
pdir = f"{TMP}/placed"; os.makedirs(pdir)
placed.sort("route_id", "pattern_uid", "fetch_time").write_parquet(f"{pdir}/placed.parquet", compression="zstd", row_group_size=100_000)
res["placed_parquet_bytes"] = du(pdir)

# ---- 3. PostgreSQL
with psycopg.connect(PG, autocommit=True) as c:
    c.execute("drop table if exists vp; drop table if exists placed_hel")
    c.execute("""create table vp (entity_id text, fetch_time timestamptz, route_id text, direction_id int, trip_start_date text, trip_start_time text,
                 vehicle_id text, latitude real, longitude real, speed real, bearing real, stop_id text, timestamp bigint, primary key (entity_id, fetch_time))""")
    with c.cursor().copy("copy vp from stdin") as cp:
        for r in flat.iter_rows(): cp.write_row(r)
    c.execute("create index on vp (route_id, fetch_time)")
    c.execute("""create table placed_hel (route_id text, pattern_uid text, fetch_time timestamptz, service_date date, hour smallint, trip_key text, s_m real, seg_idx int)""")
    with c.cursor().copy("copy placed_hel from stdin") as cp:
        for r in placed.iter_rows(): cp.write_row(r)
    c.execute("create index on placed_hel (route_id, service_date)"); c.execute("vacuum analyze")
    res["pg_vp_bytes"] = c.execute("select pg_total_relation_size('vp')").fetchone()[0]
    res["pg_placed_bytes"] = c.execute("select pg_total_relation_size('placed_hel')").fetchone()[0]
    Q = "select pattern_uid, seg_idx, service_date, hour, count(*) from placed_hel where route_id = %s group by 1, 2, 3, 4"
    res["q_pg_s"] = timeit(lambda: c.execute(Q, (ROUTE,)).fetchall())

# ---- 4. DuckDB
dbf = f"{TMP}/bench.duckdb"; con = duckdb.connect(dbf)
con.register("f", flat.to_arrow()); con.execute("create table vp as select * from f"); con.unregister("f")
con.register("p", placed.to_arrow()); con.execute("create table placed as select * from p order by route_id, pattern_uid, fetch_time"); con.unregister("p")
con.execute("checkpoint"); con.close()
res["duck_bytes_both"] = os.path.getsize(dbf)
con = duckdb.connect(dbf, read_only=True)
QD = "select pattern_uid, seg_idx, service_date, hour, count(*) from placed where route_id = ? group by all"
res["q_duck_s"] = timeit(lambda: con.execute(QD, [ROUTE]).fetchall())
qp = f"select pattern_uid, seg_idx, service_date, hour, count(*) from read_parquet('{pdir}/placed.parquet') where route_id = ? group by all"
mem = duckdb.connect()
res["q_parquet_duckdb_s"] = timeit(lambda: mem.execute(qp, [ROUTE]).fetchall())
res["q_parquet_polars_s"] = timeit(lambda: pl.scan_parquet(f"{pdir}/placed.parquet").filter(pl.col("route_id") == ROUTE)
                                   .group_by("pattern_uid", "seg_idx", "service_date", "hour").len().collect())
res["result_rows"] = len(con.execute(QD, [ROUTE]).fetchall())
json.dump(res, open(f"{OUT}/bench.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
shutil.rmtree(TMP, ignore_errors=True)
