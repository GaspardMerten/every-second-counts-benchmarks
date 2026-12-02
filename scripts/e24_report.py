"""E24 report: controlled feed faults, Helsinki semi-synthetic (out/e24/hel_*.pkl) and simulated line (out/e24/sim.npz).
Writes out/e24/tables.md and out/e24/*.parquet.
Conventions. Estimates and truth per base segment are summed over the days pooled, divided by passages; a merged
segment of n base segments (fixed groups inside a stop zone or a running stretch of one link, as E16/E22) adds the times
of its base segments. Base segments kept: interior links, >= 3 passages in each period (Helsinki). 'effect' = estimate
with the fault minus estimate without it at the same polls (clock mean), so it is the fault's own bias, free of
sampling noise up to the fault's random draws. 'error' = estimate minus truth (all sources). Methods: count, line
(straight-line interpolation), stopaware."""
import sys, os, glob, pickle, numpy as np, polars as pl
from scipy.stats import norm
sys.path.insert(0, "scripts")
import e8_trust as T
from e16_run import fixed_groups
TAU = 20.0; METH = ["count", "line", "stopaware"]; NS = list(range(1, 11)); MINP = 3
out = open("out/e24/tables.md", "w")
def w(s=""): print(s); out.write(s + "\n")
pl.Config.set_tbl_rows(400); pl.Config.set_tbl_cols(40); pl.Config.set_tbl_width_chars(400); pl.Config.set_float_precision(3); pl.Config.set_tbl_hide_dataframe_shape(True)
def tab(df): w(str(df))


# ------------------------------------------------------------------ load into common units
def hel_units():
    U = []
    for f in sorted(glob.glob("out/e24/hel_*.pkl")):
        R = pickle.load(open(f, "rb"))
        for uid, rec in R["patterns"].items():
            cells = rec["cells"]
            days = sorted({d for d, _ in cells if (d, "pm") in cells and (d, "eve") in cells})
            if len(days) < 3: continue
            scen = list(cells[(days[0], "pm")]["est"].keys())
            E = np.stack([np.stack([np.stack([cells[(d, p)]["est"][s] for s in scen]) for p in ("pm", "eve")]) for d in days]).astype(float)  # D,2,S,ph,4,K
            A = np.stack([np.stack([cells[(d, p)]["A"] for p in ("pm", "eve")]) for d in days])
            P = np.stack([np.stack([cells[(d, p)]["P"] for p in ("pm", "eve")]) for d in days])
            conv = {k: np.stack([np.stack([cells[(d, p)]["conv"][k] for p in ("pm", "eve")]) for d in days]) for k in cells[(days[0], "pm")]["conv"]}
            dg = {s: {k: sum(cells[(d, p)]["diag"][s][k] for d in days for p in ("pm", "eve")) for k in ("pairs", "back5", "back20", "ident")} for s in scen}
            # one segment (1055, a light) has passages but no 1 Hz second (placement leaves it out): dropped
            ok = rec["interior"] & (P[:, 0].sum(0) >= MINP) & (P[:, 1].sum(0) >= MINP) & (A[:, 0].sum(0) > 0) & (A[:, 1].sum(0) > 0)
            # a stop zone straddling the first or last interior link boundary would keep one half only, next to the
            # excluded half where vehicles stand: such a zone is dropped whole
            st = rec["cls"] == "stop"; i = 0
            while i < len(st):
                if st[i]:
                    j = i
                    while j + 1 < len(st) and st[j + 1]: j += 1
                    if not ok[i:j + 1].all(): ok[i:j + 1] = False
                    i = j + 1
                else:
                    i += 1
            U.append({"name": f"{R['route']}/{uid}", "mode": R["mode"], "E": E, "A": A, "P": P, "conv": conv, "cls": rec["cls"], "grp": rec["grp"], "ok": ok,
                      "scen": scen, "diag": dg, "L": rec["L"]})
    return U


def sim_unit():
    z = np.load("out/e24/sim.npz", allow_pickle=True)
    E = z["E"][:, :, :, None, :, :].astype(float)               # D,2,S,1,4,K
    D, _, _, _, _, K = E.shape
    P = np.repeat(z["P"][:, :, None], K, 2).astype(float)
    TM = z["TM"].astype(float)
    x = np.arange(-150, 151, 1.0)
    def kern(s): k = norm.cdf(x + 0.5, scale=s) - norm.cdf(x - 0.5, scale=s); return k / k.sum()
    ks = {("gauss", s): kern(s) for s in (3, 5, 10, 15, 25)}
    j = ((np.abs(x) >= 50) & (np.abs(x) <= 100)).astype(float); j /= j.sum(); ks[("tail", 0)] = 0.95 * kern(3) + 0.05 * np.convolve(j, kern(3), mode="same")
    conv = {}
    for k, v in ks.items():
        c = np.apply_along_axis(lambda r: np.convolve(np.r_[np.zeros(200), r, np.zeros(200)], v, mode="same"), 2, TM)
        cs = np.cumsum(c, 2); cs = np.concatenate([np.zeros(c.shape[:2] + (1,)), cs], 2)
        pos = np.r_[np.arange(0, 6001, 30) + 200]; pos[0] = 0; pos[-1] = c.shape[2]     # mass pushed off the ends goes to the end segments
        conv[k] = np.diff(cs[:, :, pos], axis=2)
    scen = [(s.split(":")[0], float(s.split(":")[1]) if "." in s.split(":")[1] else int(s.split(":")[1])) for s in z["scen"]]
    conv = {k: conv[k] for k in conv}
    cls = z["cls"].copy()
    import e1_sim as S_
    e = np.arange(0, 6001, 30.0)
    for p_ in S_.STOPS[1:-1]:
        cls[(e[1:] > p_ - 30) & (e[:-1] < p_ + 30)] = "stop"        # stop zone: the bins meeting 30 m either side of the stop
    grp = np.cumsum(np.r_[0, (cls[1:] == "stop") != (cls[:-1] == "stop")])
    ok = np.ones(K, bool); ok[[0, -1]] = False
    return {"name": "sim", "mode": "sim", "E": E, "A": z["TR"].astype(float), "P": P, "conv": conv, "cls": cls, "grp": grp, "ok": ok, "scen": scen, "diag": None, "L": np.full(K, 30.0)}


# ------------------------------------------------------------------ metrics
WHOLE = {"v": True}


def groups(u, n):
    """Fixed groups of n base segments inside a running stretch of one link; with WHOLE, a stop zone (Helsinki: the two
    30 m halves either side of the stop point, which is a link boundary) is always one group, as in the procedure."""
    ok = u["ok"]; g = np.where(ok, u["grp"], -1)
    lab = np.full(len(ok), -1); base = 0
    for gg in np.unique(g[g >= 0]):
        idx = np.where(g == gg)[0]
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for r in runs:
            nn = len(r) if (WHOLE["v"] and np.all(u["cls"][r] == "stop")) else n
            l = fixed_groups(np.zeros(len(r), int), nn) + base; lab[r] = l; base = l.max() + 1
    return lab


def per_vehicle(u, days, s, c):
    """(phases, 4, K) estimate per vehicle and (K) truth per vehicle, days pooled, period c."""
    P = u["P"][days, c].sum(0)
    with np.errstate(all="ignore"):
        est = u["E"][days, c, s].sum(0) / P
        tru = u["A"][days, c].sum(0) / P
    return est, tru, P


def gsum(x, lab, G):
    return np.stack([np.bincount(lab[lab >= 0], weights=xx[lab >= 0], minlength=G) for xx in x.reshape(-1, x.shape[-1])]).reshape(x.shape[:-1] + (G,))


def gclass(u, lab, G):
    out = np.full(G, "other", dtype=object)
    for cname in ("queue", "light", "stop"):
        m = (u["cls"] == cname) & (lab >= 0)
        out[np.unique(lab[m])] = cname
    return out


def evaluate(units, days_of, scen_list, tag):
    """Time per vehicle at the peak and lost time, pooled days, every n; returns rows."""
    rows = []
    for (kind, x) in scen_list:
        for n in NS:
            acc = {}
            for u in units:
                if (kind, x) not in u["scen"]: continue
                s = u["scen"].index((kind, x)); s0 = u["scen"].index(("none", 0)); days = days_of(u)
                lab = groups(u, n); G = lab.max() + 1
                if G <= 0: continue
                gc = gclass(u, lab, G)
                e1, t1, _ = per_vehicle(u, days, s, 0); e10, _, _ = per_vehicle(u, days, s0, 0)
                e2, t2, _ = per_vehicle(u, days, s, 1); e20, _, _ = per_vehicle(u, days, s0, 1)
                f = lambda a: gsum(np.nan_to_num(a), lab, G)
                E1, T1, E10 = f(e1[:, :3]), f(t1), f(e10[:, :3]); E2, T2, E20 = f(e2[:, :3]), f(t2), f(e20[:, :3])
                nb = np.bincount(lab[lab >= 0], minlength=G)
                for cl in ("all", "stop", "light", "queue", "other"):
                    m = np.ones(G, bool) if cl == "all" else gc == cl
                    if not m.any(): continue
                    a = acc.setdefault(cl, {"segs": 0, "tru": 0.0, "est": np.zeros(3), "eff2": np.zeros(3), "err2": np.zeros(3), "in20": np.zeros(3),
                                            "leff2": np.zeros(3), "lerr2": np.zeros(3), "lerr2_0": np.zeros(3), "nph": 0})
                    ph = E1.shape[0]
                    a["segs"] += m.sum(); a["tru"] += T1[m].sum(); a["est"] += E1[:, :, m].sum(2).mean(0)
                    a["eff2"] += (((E1 - E10).mean(0)[:, m] / T1[m]) ** 2).sum(1)
                    a["err2"] += (((E1 - T1) / T1)[:, :, m] ** 2).mean(0).sum(1)
                    a["in20"] += (np.abs((E1 - T1) / T1)[:, :, m] <= 0.2).mean(0).sum(1)
                    lost, ltru, lost0 = (E1 - E2), (T1 - T2), (E10 - E20)
                    a["leff2"] += ((((lost - lost0).mean(0) / nb)[:, m]) ** 2).sum(1)
                    a["lerr2"] += ((((lost - ltru) / nb)[:, :, m]) ** 2).mean(0).sum(1)
                    a["lerr2_0"] += ((((lost0 - ltru) / nb)[:, :, m]) ** 2).mean(0).sum(1)
            for cl, a in acc.items():
                for i, mt in enumerate(METH):
                    rows.append({"set": tag, "fault": f"{kind} {x}", "n": n, "len_m": 30 * n, "place": cl, "method": mt, "segments": int(a["segs"]),
                                 "bias_%": (a["est"][i] / a["tru"] - 1) * 100, "effect_rms_%": np.sqrt(a["eff2"][i] / a["segs"]) * 100,
                                 "error_rms_%": np.sqrt(a["err2"][i] / a["segs"]) * 100, "share_within_20%": a["in20"][i] / a["segs"],
                                 "lost_effect_rms_s30": np.sqrt(a["leff2"][i] / a["segs"]), "lost_error_rms_s30": np.sqrt(a["lerr2"][i] / a["segs"]),
                                 "lost_error_rms_nofault_s30": np.sqrt(a["lerr2_0"][i] / a["segs"])})
    return pl.DataFrame(rows)


def coverage(units, scen_list, day_sets, tag, ns=(1, 3)):
    """Announced sampling error (E8 se_time from reports and passages) against the true error, per day set and clock position."""
    rows = []
    for (kind, x) in scen_list:
        for n in ns:
            acc = np.zeros(5)
            for u in units:
                if (kind, x) not in u["scen"]: continue
                s = u["scen"].index((kind, x)); lab = groups(u, n); G = lab.max() + 1
                for days in day_sets(u):
                    for c_ in (0,):
                        P = u["P"][days, c_].sum(0); A = u["A"][days, c_].sum(0)
                        for ph in range(u["E"].shape[3]):
                            C = u["E"][days, c_, s, ph, 0].sum(0); N = u["E"][days, c_, s, ph, 3].sum(0)
                            with np.errstate(all="ignore"):
                                est = np.nan_to_num(C / P); tru = np.nan_to_num(A / P); se2 = np.nan_to_num(T.se_time(N, P, TAU) ** 2)
                            Pl = [u["P"][days, 1].sum(0), u["A"][days, 1].sum(0), u["E"][days, 1, s, ph, 0].sum(0), u["E"][days, 1, s, ph, 3].sum(0)]
                            with np.errstate(all="ignore"):
                                est2 = np.nan_to_num(Pl[2] / Pl[0]); tru2 = np.nan_to_num(Pl[1] / Pl[0]); se22 = np.nan_to_num(T.se_time(Pl[3], Pl[0], TAU) ** 2)
                            f = lambda a: np.bincount(lab[lab >= 0], weights=a[lab >= 0], minlength=G)
                            e, t, v = f(est), f(tru), f(se2); el, tl, vl = f(est - est2), f(tru - tru2), f(se2 + se22)
                            z = (e - t) / np.sqrt(v); zl = (el - tl) / np.sqrt(vl)
                            acc += [len(z), (np.abs(z) <= 1).sum(), (np.abs(z) <= 2).sum(), (np.abs(zl) <= 1).sum(), (np.abs(zl) <= 2).sum()]
            if acc[0]:
                rows.append({"set": tag, "fault": f"{kind} {x}", "n": n, "len_m": 30 * n, "cases": int(acc[0]), "time_within_1se": acc[1] / acc[0], "time_within_2se": acc[2] / acc[0],
                             "lost_within_1se": acc[3] / acc[0], "lost_within_2se": acc[4] / acc[0]})
    return pl.DataFrame(rows)


def conv_check(units, keys, days_of, tag):
    """Convolution rule: predicted count effect = (truth seconds spread by the noise kernel - truth seconds) / passages,
    against the observed effect (clock mean, fault minus none), per base segment at the peak, days pooled."""
    rows = []
    for k in keys:
        po, pr = [], []
        for u in units:
            if k not in u["scen"]: continue
            days = days_of(u); s = u["scen"].index(k); s0 = u["scen"].index(("none", 0)); m = u["ok"]
            P = u["P"][days, 0].sum(0)
            with np.errstate(all="ignore"):
                obs = (u["E"][days, 0, s, :, 0].sum(0) - u["E"][days, 0, s0, :, 0].sum(0)).mean(0) / P
                pred = (u["conv"][k][days, 0].sum(0) - u["A"][days, 0].sum(0)) / P
            po.append(obs[m]); pr.append(pred[m])
        o, p = np.concatenate(po), np.concatenate(pr); g = np.isfinite(o) & np.isfinite(p); o, p = o[g], p[g]
        slope = (o * p).sum() / (p * p).sum(); res = o - p
        rows.append({"set": tag, "fault": f"{k[0]} {k[1]}", "segments": len(o), "observed_rms_s": np.sqrt((o ** 2).mean()), "predicted_rms_s": np.sqrt((p ** 2).mean()),
                     "slope_obs_on_pred": slope, "corr": np.corrcoef(o, p)[0, 1], "residual_rms_s": np.sqrt((res ** 2).mean())})
    return pl.DataFrame(rows)


HU = hel_units(); SU = [sim_unit()]
SCEN = HU[0]["scen"]
w("# E24 controlled feed faults\n")
w(f"Helsinki: {len(HU)} patterns (one direction of a route) with three weekdays in both periods: {', '.join(u['name'] for u in HU)}. 20 s feed, 5 clock positions.")
w(f"Simulated line: 120 days, {int(SU[0]['P'][:, 0, 0].sum())} peak and {int(SU[0]['P'][:, 1, 0].sum())} late-evening trips, one clock per day.\n")

WHOLE["v"] = False
H30 = evaluate(HU, lambda u: [0, 1, 2], SCEN, "hel 3 days, stop halves")
S30 = evaluate(SU, lambda u: list(range(120)), SCEN, "sim 120 days, stop bins")
WHOLE["v"] = True
H = evaluate(HU, lambda u: [0, 1, 2], SCEN, "hel 3 days")
S120 = evaluate(SU, lambda u: list(range(120)), SCEN, "sim 120 days")
S10 = evaluate(SU, lambda u: list(range(10)), SCEN, "sim 10 days")
ALL = pl.concat([H, S120, S10, H30, S30]); ALL.write_parquet("out/e24/metrics.parquet")
w("Stop zones are one group (Helsinki: the two 30 m halves either side of the stop point; simulation: the 30 m bins meeting 30 m either side of the stop).")
w("Sets 'stop halves' / 'stop bins' (in metrics.parquet, section 1b) keep every 30 m bin of a stop zone apart.\n")

w("## 1. 30 m segments: bias (ratio of totals - 1, %), fault effect and total error (rms over segments, % of truth), time per vehicle at the peak\n")
for tag in ("hel 3 days", "sim 120 days"):
    w(f"### {tag}")
    tab(ALL.filter((pl.col("set") == tag) & (pl.col("n") == 1) & pl.col("place").is_in(["all", "stop", "light", "other", "queue"]))
        .select("fault", "place", "method", "segments", "bias_%", "effect_rms_%", "error_rms_%", "share_within_20%")
        .sort("place", "method", maintain_order=True))

w("\n## 1b. Stop zones cut into 30 m bins (stop point on a bin edge in Helsinki), count and straight line, n = 1\n")
tab(ALL.filter(pl.col("set").str.contains("halves|bins") & (pl.col("n") == 1) & pl.col("place").is_in(["all", "stop"]) & (pl.col("method") != "stopaware"))
    .select("set", "fault", "place", "method", "segments", "bias_%", "effect_rms_%", "error_rms_%").sort("set", "place", "method", maintain_order=True))

w("\n## 2. Lost time (peak - late evening), 30 m: fault effect and total error, s per vehicle per 30 m (rms over segments)\n")
for tag in ("hel 3 days", "sim 120 days"):
    w(f"### {tag}")
    tab(ALL.filter((pl.col("set") == tag) & (pl.col("n") == 1) & pl.col("place").is_in(["all", "stop", "light", "other"]))
        .select("fault", "place", "method", "lost_effect_rms_s30", "lost_error_rms_s30", "lost_error_rms_nofault_s30").sort("place", "method", maintain_order=True))

w("\n## 3. Segment length: fault effect (rms %, time per vehicle, peak, all places) and share of segments within 20 % of the truth, count\n")
for tag in ("hel 3 days", "sim 10 days", "sim 120 days"):
    w(f"### {tag}")
    d = ALL.filter((pl.col("set") == tag) & (pl.col("place") == "all") & (pl.col("method") == "count"))
    tab(d.pivot(on="len_m", index="fault", values="effect_rms_%", aggregate_function="first").rename(lambda c: c if c == "fault" else f"eff {c}m"))
    tab(d.pivot(on="len_m", index="fault", values="share_within_20%", aggregate_function="first").rename(lambda c: c if c == "fault" else f"in20 {c}m"))


def shortest(df, thr):
    r = []
    for (tag, fault, place, mt), g in df.group_by(["set", "fault", "place", "method"], maintain_order=True):
        g = g.sort("n"); okk = g.filter(pl.col("share_within_20%") >= thr)
        r.append({"set": tag, "fault": fault, "place": place, "method": mt, f"shortest_len_m_{int(thr*100)}": (okk["len_m"].min() if okk.height else None)})
    return pl.DataFrame(r)


w("\n## 4. Shortest fixed length at which >= 90 % of segments (all places) are within 20 % of the truth (None: not within 300 m)\n")
sh = shortest(ALL.filter(pl.col("place") == "all"), 0.9).join(shortest(ALL.filter(pl.col("place") == "all"), 0.8), on=["set", "fault", "place", "method"])
sh.write_parquet("out/e24/shortest.parquet")
tab(sh.pivot(on=["set"], index=["fault", "method"], values="shortest_len_m_90", aggregate_function="first").sort("method", maintain_order=True))
w("\nSame at >= 80 %:")
tab(sh.pivot(on=["set"], index=["fault", "method"], values="shortest_len_m_80", aggregate_function="first").sort("method", maintain_order=True))

w("\n## 5. Does the announced error still cover the true error? Count, share of (segment, clock position, day set) within 1 and 2 announced sampling errors (68 / 95 % expected)\n")
w("Helsinki: one day at a time (3 day sets). Simulation: one day at a time (120) and blocks of 10 days (12).")
CV = pl.concat([coverage(HU, SCEN, lambda u: [[0], [1], [2]], "hel 1 day"), coverage(SU, SCEN, lambda u: [[d] for d in range(120)], "sim 1 day"),
                coverage(SU, SCEN, lambda u: [list(range(b, b + 10)) for b in range(0, 120, 10)], "sim 10 days")])
CV.write_parquet("out/e24/coverage.parquet"); tab(CV)

w("\n## 6. Convolution rule for along-track noise: observed effect on the count vs (1 Hz / per-metre truth spread by the noise kernel - truth), per 30 m segment, peak, days pooled\n")
keys = [k for k in SCEN if k[0] in ("gauss", "tail")]
CC = pl.concat([conv_check(HU, keys, lambda u: [0, 1, 2], "hel 3 days"), conv_check(SU, keys, lambda u: list(range(120)), "sim 120 days")])
CC.write_parquet("out/e24/conv.parquet"); tab(CC)

w("\n## 7. Scaling of the noise effect with sigma and length (count, all places, rms %): log-log slopes\n")
rows = []
for tag in ("hel 3 days", "sim 120 days"):
    g = ALL.filter((pl.col("set") == tag) & (pl.col("place") == "all") & (pl.col("method") == "count") & pl.col("fault").str.starts_with("gauss"))
    sig = np.array([float(f.split()[1]) for f in g["fault"]])
    for n in (1, 3, 10):
        h = g.filter(pl.col("n") == n); sg = np.array([float(f.split()[1]) for f in h["fault"]]); e = h["effect_rms_%"].to_numpy()
        rows.append({"set": tag, "len_m": 30 * n, "slope_vs_sigma (5-25 m)": np.polyfit(np.log(sg[sg >= 5]), np.log(e[sg >= 5]), 1)[0]})
    for s_ in (5, 10, 25):
        h = g.filter(pl.col("fault") == f"gauss {s_}").sort("n")
        rows.append({"set": tag, "sigma_m": s_, "slope_vs_length (30-300 m)": np.polyfit(np.log(h["len_m"].to_numpy()), np.log(h["effect_rms_%"].to_numpy()), 1)[0]})
tab(pl.DataFrame(rows))

w("\n## 8. Does a check see the fault? Helsinki, all reports of the 5 clock positions, both periods, three days\n")
w("back5 / back20: share of successive reports of a piece going back by more than 5 / 20 m; ident: identical position; step 4: count minus straight line over the interior segments, % of the line, peak, days pooled (limit 5 points).")
rows = []
for sc in SCEN:
    dg = {k: sum(u["diag"][sc][k] for u in HU) for k in ("pairs", "back5", "back20", "ident")}
    c = l = 0.0
    for u in HU:
        s = u["scen"].index(sc); P = u["P"][[0, 1, 2], 0].sum(0); m = u["ok"]
        with np.errstate(all="ignore"):
            est = u["E"][[0, 1, 2], 0, s].sum(0)[:, :, m] / P[m]
        c += np.nansum(est[:, 0]) ; l += np.nansum(est[:, 1])
    rows.append({"fault": f"{sc[0]} {sc[1]}", "pairs": dg["pairs"], "back5": dg["back5"] / dg["pairs"], "back20": dg["back20"] / dg["pairs"], "ident": dg["ident"] / dg["pairs"],
                 "step4_pts": (c / l - 1) * 100})
DG = pl.DataFrame(rows); DG.write_parquet("out/e24/checks.parquet"); tab(DG)
out.close()
