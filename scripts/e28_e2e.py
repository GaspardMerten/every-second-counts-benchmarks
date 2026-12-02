"""E28 (ICDE): end to end on GTFS-Realtime. HSL's public GTFS-Realtime VehiclePositions feed, fetched every 20 s and
archived with gtfs-rt-aggregator 0.13.0 (PyPI, data/e28/archive, no deduplication), goes through microsegments (run,
tick 20 s) unchanged. Ground truth: the HSL high-frequency (1 Hz) stream recorded over the same hours (data/e28/hfp),
through the same package with tick 1 s, so that both share the network, segments and passage definition.
Same seven routes as E22-E26. Hours 6-21 local of 2 Dec 2026. Scored per base segment between stop areas, interior
links: fixed 30 m vs error-bounded (readable.merge, 10 %, gamma 0.7, sampling error), as E26.
Writes data/e28/work (1 Hz prep), out/e28/rows.parquet and out/e28/report.md."""
import sys, os, glob, json, numpy as np, polars as pl
os.environ["E6B_RAW"] = "data/e28/hfp"; os.environ["E6B_WORK"] = "data/e28/work"
sys.path.insert(0, "scripts")
from e6b_lib import ROUTES, MODE, TZ, ms, cfg
from microsegments import readable as R
os.makedirs("out/e28", exist_ok=True); DAY = "2026-12-02"; HOURS = (6, 22)

def gtfsrt_obs():
    fs = sorted(glob.glob("data/e28/archive/provider=fi-hsl/service=VehiclePosition/date=*/*.parquet")) + \
         sorted(glob.glob("data/e28/archive/fi-hsl/VehiclePosition/individual/*.parquet"))
    d = pl.concat([pl.read_parquet(f, columns=["fetchTime", "timestamp", "trip_routeId", "trip_directionId", "vehicle_id",
                                               "position_latitude", "position_longitude", "position_bearing"]) for f in fs], how="vertical_relaxed")
    d = d.filter(pl.col("trip_routeId").is_in(ROUTES) & pl.col("position_latitude").is_not_null())
    # one report per vehicle and fetch, as a snapshot feed: the fetch time is the clock (the vehicle timestamp is kept aside)
    return d.select(pl.col("fetchTime").dt.epoch("s").alias("t"), pl.col("trip_routeId").alias("route_id"), "vehicle_id",
                    pl.col("trip_directionId").cast(pl.Int8).alias("direction_id"), pl.col("position_latitude").cast(pl.Float64).alias("lat"),
                    pl.col("position_longitude").cast(pl.Float64).alias("lon"), pl.col("position_bearing").alias("bearing"),
                    pl.col("timestamp").alias("vehicle_ts")).unique(["vehicle_id", "t"]).sort("vehicle_id", "t"), len(fs)

def hfp_obs():
    import subprocess, io
    parts = []
    for f in sorted(glob.glob("data/e28/hfp/vp_*.csv.gz")):
        txt = subprocess.run(["zcat", f], capture_output=True).stdout; txt = txt[: txt.rfind(b"\n") + 1]
        u = pl.read_csv(io.BytesIO(txt), infer_schema_length=0, truncate_ragged_lines=True, ignore_errors=True).unique(["oper", "veh", "tsi"])
        u = u.filter(pl.col("route").is_in(ROUTES) & pl.col("lat").is_not_null() & (pl.col("lat") != "") & pl.col("dir").is_in(["1", "2"]))
        parts.append(u.select(pl.col("tsi").cast(pl.Int64).alias("t"), pl.col("route").alias("route_id"), (pl.col("oper") + "_" + pl.col("veh")).alias("vehicle_id"),
                              (pl.col("dir").cast(pl.Int8) - 1).alias("direction_id"), pl.col("lat").cast(pl.Float64), pl.col("long").cast(pl.Float64).alias("lon"),
                              pl.col("hdg").cast(pl.Float32, strict=False).alias("bearing")))
    return pl.concat(parts).unique(["vehicle_id", "t"]).sort("vehicle_id", "t")

def per_seg(path, tick, route):
    c = cfg(route, [path], tick, f"{DAY}..{DAY}")
    rr = ms.run(c, hotspots=False)
    out = {}
    for d, dd in rr.analysis.dirs.items():
        ks, N, P = R.direction_days(rr.analysis, d, peak=HOURS)
        out[d] = {"key": dd.seg_keys[ks], "N": N[0].sum(0), "P": P[0].sum(0), "len": dd.seg_len[ks], "zone": dd.seg_zone[ks], "link": dd.seg_link[ks]}
    return out, rr

if __name__ == "__main__":
    g, nfiles = gtfsrt_obs(); g.write_parquet("out/e28/gtfsrt_obs.parquet")
    h = hfp_obs(); h.write_parquet("out/e28/hfp_obs.parquet")
    meta = {"aggregator_files": nfiles, "gtfsrt_reports": g.height, "hfp_rows": h.height,
            "gtfsrt_span_h": (g["t"].max() - g["t"].min()) / 3600, "median_fetch_interval_s": float(g.group_by("vehicle_id").agg(pl.col("t").diff().median()).drop_nulls()["t"].median())}
    print(meta, flush=True)
    rows = []
    for r in ROUTES:
        try:
            T, _ = per_seg("out/e28/hfp_obs.parquet", 1.0, r); E, rr = per_seg("out/e28/gtfsrt_obs.parquet", 20.0, r)
        except Exception as e:  # noqa: BLE001
            print(r, "FAILED", repr(e)[:200], flush=True); continue
        for d in E:
            if d not in T: continue
            e, t = E[d], T[d]; pos = {k: i for i, k in enumerate(t["key"])}
            j = np.array([pos.get(k, -1) for k in e["key"]]); okj = j >= 0
            truth = np.full(len(j), np.nan)
            with np.errstate(all="ignore"):
                truth[okj] = np.where(t["P"][j[okj]] > 0, 1.0 * t["N"][j[okj]] / t["P"][j[okj]], np.nan)
                est = np.where(e["P"] > 0, 20.0 * e["N"] / e["P"], np.nan)
            li = e["link"]; interior = (li > li.min()) & (li < li.max()); run = (e["zone"] != "stop") & interior
            group = R.groups(li, e["zone"]); group[~interior] = -1
            se = R.se_time(e["N"], e["P"], 20.0)
            ok = run & np.isfinite(truth) & (truth > 0) & np.isfinite(est)
            rows.append(pl.DataFrame({"route": r, "mode": MODE[r], "dir": d, "method": "fixed30", "len": e["len"][ok], "truth": truth[ok], "est": est[ok],
                                      "se": se[ok], "resolved": np.ones(ok.sum(), bool), "P": e["P"][ok], "Ptrue": t["P"][j[ok]]}))
            m = R.merge(e["N"], e["P"], e["len"], group, 20.0, mode="time", target=0.10)
            tr = np.array([np.nansum(truth[a:b]) if np.all(np.isfinite(truth[a:b])) else np.nan for a, b in zip(m.start, m.stop)])
            keep = np.array([run[a:b].all() for a, b in zip(m.start, m.stop)]) & np.isfinite(tr) & (tr > 0)
            rows.append(pl.DataFrame({"route": r, "mode": MODE[r], "dir": d, "method": "bounded", "len": m.length[keep], "truth": tr[keep],
                                      "est": m.time[0][keep], "se": m.se[0][keep], "resolved": m.trust[keep] < 2, "P": m.P[0][keep], "Ptrue": np.nan}))
        print(r, "ok", flush=True)
    h = pl.concat(rows, how="diagonal_relaxed"); h.write_parquet("out/e28/rows.parquet")
    c = pl.col; h = h.with_columns(((c("est") - c("truth")) / c("truth")).alias("rel"), ((c("est") - c("truth")) / c("se")).alias("z"))
    rr_ = h.filter(c("resolved")).group_by("method").agg((c("rel").abs() > .1).mean().mul(100).alias("% err>10%"), c("rel").abs().median().mul(100).alias("median |err| %"),
          (c("z") ** 2).mean().sqrt().alias("rms z"), c("len").median().alias("median len"), pl.len().alias("n"), c("rel").mean().mul(100).alias("mean bias %"))
    cov = h.group_by("method").agg((c("len") * c("resolved")).sum().truediv(c("len").sum()).mul(100).alias("% length resolved"))
    pas = h.filter(c("method") == "fixed30").select((c("P").sum() / c("Ptrue").sum()).alias("passages gtfsrt / 1 Hz"))
    pl.Config.set_float_precision(3); pl.Config.set_tbl_width_chars(200)
    s = json.dumps(meta) + "\n" + str(rr_.join(cov, on="method")) + "\n" + str(pas) + "\n"
    open("out/e28/report.md", "w").write(s); print(s)
