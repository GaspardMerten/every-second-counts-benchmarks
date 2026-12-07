"""E26r: as E26c but each trip (journey) gets its own random clock phase, i.e. vehicles not on one shared clock (OVapi, Rome).
E26c (library margin 1.0): error bound at a confidence level: segments satisfy z*sigma <= eps (z = 1.28, 2, 2.58 for 80/95/99 %).
E26b: E26 plus linear interpolation between reports (same polls, same passages, same segments).
E26 (ICDE revision): fixed 30 m against error-bounded segments, both with counting, against the 1 Hz truth (Helsinki).
Data: E22 placement of the 1 Hz tracks (data/hsl_hfp/work_d), 7 routes (5 tram, 2 bus), weekdays 19, 20, 23 and 24 Nov,
6-21 h pooled (to approach the passages of a demo period). Thinned to one report every tau = 20, 40, 60 s at 5 clock
positions. Per base segment: truth = 1 Hz seconds / passages; estimate = tau x reports / passages (same passages).
Error-bounded: microsegments.readable.merge, mode 'time', target 10 %, sampling error (fewer than ten days), safety factor
gamma = 0.7 or 1.0. Scored on interior links between stop areas. Output out/e26r/rows.parquet; report: e26 report."""
import sys, os, numpy as np, polars as pl
from multiprocessing import Pool
os.environ.setdefault("E6B_WORK", "data/hsl_hfp/work_d")
sys.path.insert(0, os.path.expanduser("~/Documents/Dev/CoDE/every-second-counts-benchmarks/scripts"))
from e6b_lib import ROUTES, MODE, WORKB
from e6_core import Pattern
from microsegments import readable as R
import e6_core
def _polls_random(self, tau, phase):
    # per-journey random integer offset in [0, tau); seed from the phase index so 5 'phases' = 5 independent draws
    if self.T.size == 0: return np.zeros(0, bool)
    rng = np.random.default_rng(int(round(phase * 1000)) + 7 * int(tau)); off = rng.integers(0, int(tau), self.nj + 1)
    return ((self.T - off[self.J]) % int(tau)) == 0
e6_core.Pattern.polls = _polls_random
DAYS = ["2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"]; HOURS = list(range(6, 22))
TAUS = [20, 30, 40, 60]; NPH = 5; EPS = 0.10; GAMMAS = [1.0]; CONF = {80: 1.28, 95: 1.96, 99: 2.58}
os.makedirs("out/e26r", exist_ok=True)


def run_route(route):
    placed = pl.read_parquet(f"{WORKB}/placed_1hz_{route}.parquet"); segs = pl.read_parquet(f"{WORKB}/segs_{route}.parquet")
    rows = []
    for uid in placed["pattern_uid"].drop_nulls().unique().to_list():
        sg = segs.filter(pl.col("pattern_uid") == uid).sort("seg_idx")
        if sg.height < 5: continue
        edges = np.r_[sg["x0_m"].to_numpy(), sg["x0_m"][-1] + sg["len_m"][-1]]; K = sg.height; L = sg["len_m"].to_numpy()
        li = sg["link_idx"].to_numpy().astype(int); zone = sg["zone"].to_numpy()
        interior = (li > li.min()) & (li < li.max()); run = (zone != "stop") & interior
        group = R.groups(li, zone); group[~interior] = -1
        pp = placed.filter(pl.col("pattern_uid") == uid)
        sec = np.zeros(K); P = np.zeros(K); N = {(t, i): np.zeros(K) for t in TAUS for i in range(NPH)}; I = {(t, i): np.zeros(K) for t in TAUS for i in range(NPH)}
        for d in DAYS:
            sel = pp.filter((pl.col("service_date") == pl.lit(d).str.to_date()) & pl.col("hour").is_in(HOURS))
            if sel.filter(pl.col("count")).height < 100: continue
            Pt = Pattern(sel, edges)
            if Pt.nj < 4: continue
            sec += Pt.A; P += Pt.P
            for t in TAUS:
                for i in range(NPH):
                    pm = Pt.polls(t, i * t / NPH)
                    N[(t, i)] += Pt.count(pm, t) / t; I[(t, i)] += Pt.interp(pm)
        if P.sum() == 0: continue
        with np.errstate(all="ignore"):
            truth = np.where(P > 0, sec / P, np.nan)
        for t in TAUS:
            for i in range(NPH):
                n = N[(t, i)]
                with np.errstate(all="ignore"):
                    est = np.where(P > 0, t * n / P, np.nan)
                ok = run & (P > 0) & np.isfinite(truth) & (truth > 0)
                se = R.se_time(n, P, t)
                rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "uid": uid, "tau": t, "phase": i, "method": "fixed30",
                    "len": L[ok], "truth": truth[ok], "est": est[ok], "se": se[ok], "resolved": np.ones(ok.sum(), bool), "P": P[ok]}))
                with np.errstate(all="ignore"):
                    ei = np.where(P > 0, I[(t, i)] / P, np.nan)
                rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "uid": uid, "tau": t, "phase": i, "method": "interp30",
                    "len": L[ok], "truth": truth[ok], "est": ei[ok], "se": se[ok], "resolved": np.ones(ok.sum(), bool), "P": P[ok]}))
                for g, z in [(1.0, v) for v in CONF.values()]:
                    m = R.merge(n, P, L, group, t, mode="time", target=EPS / z, alone_factor=g)
                    tr = np.array([np.nansum(truth[a:b]) if np.all(P[a:b] > 0) else np.nan for a, b in zip(m.start, m.stop)])
                    keep = run[m.start] & np.array([run[a:b].all() for a, b in zip(m.start, m.stop)]) & np.isfinite(tr) & (tr > 0)
                    rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "uid": uid, "tau": t, "phase": i, "method": f"bounded_z{z}",
                        "len": m.length[keep], "truth": tr[keep], "est": m.time[0][keep], "se": m.se[0][keep], "resolved": m.trust[keep] < 2,
                        "P": m.P[0][keep]}))
                    eib = np.array([np.nansum(ei[a:b]) for a, b in zip(m.start, m.stop)])
                    rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "uid": uid, "tau": t, "phase": i, "method": f"interp_z{z}",
                        "len": m.length[keep], "truth": tr[keep], "est": eib[keep], "se": m.se[0][keep], "resolved": m.trust[keep] < 2,
                        "P": m.P[0][keep]}))
    print(route, "ok", flush=True)
    return pl.concat(rows) if rows else None


def report():
    c = pl.col; h = pl.read_parquet("out/e26r/rows.parquet").with_columns(((c("est") - c("truth")) / c("truth")).alias("rel"), ((c("est") - c("truth")) / c("se")).alias("z"))
    r = h.filter(c("resolved"))
    t = r.group_by("method", "tau").agg(
        ((c("rel").abs() > 0.10) * c("len")).sum().truediv(c("len").sum()).mul(100).alias("% length err>10%"),
        (c("rel").abs() > 0.10).mean().mul(100).alias("% segs err>10%"),
        c("rel").abs().median().mul(100).alias("median |err| %"),
        (c("rel") ** 2).mean().sqrt().mul(100).alias("rms err %"),
        ((c("se") / c("est")) ** 2).mean().sqrt().mul(100).alias("rms stated %"),
        (c("z") ** 2).mean().sqrt().alias("rms z (measured/stated)"),
        c("len").median().alias("median len m"), pl.len().alias("n")).sort("method", "tau")
    cov = h.group_by("method", "tau").agg((c("len") * c("resolved")).sum().truediv(c("len").sum()).mul(100).alias("% length resolved")).sort("method", "tau")
    pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(250); pl.Config.set_float_precision(2)
    s = "## all resolved segments between stop areas, 7 routes, 4 weekdays 6-21 h, 5 clock positions\n" + str(t.join(cov, on=["method", "tau"])) + "\n"
    for mo in ("tram", "bus"):
        s += f"\n## {mo}\n" + str(r.filter(c("mode") == mo).group_by("method", "tau").agg((c("rel").abs() > 0.10).mean().mul(100).alias("% segs err>10%"),
              (c("z") ** 2).mean().sqrt().alias("rms z"), c("len").median().alias("median len")).sort("method", "tau")) + "\n"
    open("out/e26r/report.md", "w").write(s); print(s)


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report(); sys.exit()
    with Pool(int(os.environ.get("PROCS", "4"))) as p:
        o = [x for x in p.map(run_route, ROUTES) if x is not None]
    pl.concat(o, how="diagonal_relaxed").write_parquet("out/e26r/rows.parquet"); report()
