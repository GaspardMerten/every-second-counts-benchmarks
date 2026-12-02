"""E6b step 2 (package 30 m grid, tau = 20 s): truth and estimators per period, lost time, tracker passages and
bunching, stop-aware interpolation. One process per route. Outputs in out/e6b_*.parquet."""
import sys, json, os, numpy as np, polars as pl
from multiprocessing import Pool
sys.path.insert(0, "scripts")
from e6b_lib import *
from e6_core import Pattern, alloc, spearman
MINP = 3
TAU = 20
TRK_PHASES = [0, 7, 13]
meta = json.load(open(f"{WORKB}/meta.json"))
PER = {"all": None, **PERIODS}


def pfilter(df, per):
    if PER[per] is None:
        return df
    d, hrs = PER[per]
    return df.filter((pl.col("service_date") == pl.lit(d).str.to_date()) & pl.col("hour").is_in(hrs))


def interp_sa(P, m, edges, lo, hi, zlo, zhi, link_edges, q):
    """Stop-aware interpolation (our simplified variant, see report): between two successive reports, the time a
    free run would take (distance / free speed) is spread uniformly over the distance, the excess is split equally
    between the delay items the pair overlaps (lo, hi) and spread uniformly inside each. Free speed: quantile q of
    the speeds of report pairs that overlap no stop zone (zlo, zhi), per link when it has at least 5 such pairs,
    else per pattern. Uses the sparse reports only."""
    idx = np.where(m)[0]
    o = np.lexsort((P.T[idx], P.J[idx])); idx = idx[o]
    t, s, j = P.T[idx], P.S[idx], P.J[idx]
    ok = (j[1:] == j[:-1]) & (t[1:] - t[:-1] <= 300)
    dt = (t[1:] - t[:-1])[ok].astype(float); a0 = s[:-1][ok]; b0 = s[1:][ok]
    a = np.minimum(a0, b0); b = np.maximum(a0, b0)
    if len(a) == 0:
        return np.zeros(len(edges) - 1)
    still = (b - a) < 0.5
    zl, zh = np.sort(zlo), np.sort(zhi)
    nz = np.searchsorted(zl, b, "left") - np.searchsorted(zh, a, "right")
    los, his = np.sort(lo), np.sort(hi)
    n = np.searchsorted(los, b, "left") - np.searchsorted(his, a, "right")
    v = (b - a) / dt
    free = (nz == 0) & ~still
    vg = np.quantile(v[free], q) if free.sum() >= 5 else np.quantile(v[~still], q)
    lk = np.clip(np.searchsorted(link_edges, (a + b) / 2, "right") - 1, 0, len(link_edges) - 2)
    vf = np.full(len(link_edges) - 1, vg)
    if free.any():
        oo = np.argsort(lk[free]); lf = lk[free][oo]; vv = v[free][oo]
        cuts = np.r_[0, np.where(np.diff(lf) != 0)[0] + 1, len(lf)]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if c1 - c0 >= 5:
                vf[lf[c0]] = np.quantile(vv[c0:c1], q)
    tfree = (b - a) / np.maximum(vf[lk], 0.5)
    exc = np.where((n > 0) & ~still, np.maximum(dt - tfree, 0.0), 0.0)
    out = alloc(a, b, dt - exc, edges)
    w = exc / np.maximum(n, 1)
    oa, ob = np.argsort(a), np.argsort(b)
    ca = np.r_[0, np.cumsum(w[oa])]; cb = np.r_[0, np.cumsum(w[ob])]
    tot = w.sum()
    W = tot - (tot - ca[np.searchsorted(a[oa], hi, "left")]) - cb[np.searchsorted(b[ob], lo, "right")]
    return out + alloc(lo, hi, np.maximum(W, 0.0), edges)


def crossing_rows(P, mids):
    """(link index, dense row index) of every crossing of the link mid-points by a journey piece."""
    li, ri = [], []
    if P.T.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    b = np.r_[0, np.where(np.diff(P.J) != 0)[0] + 1, len(P.J)]
    for a, e in zip(b[:-1], b[1:]):
        rm = np.maximum.accumulate(P.S[a:e])
        i = np.searchsorted(rm, mids, side="left")
        okk = (i > 0) & (i < e - a)
        li.append(np.where(okk)[0]); ri.append(a + i[okk])
    return np.concatenate(li), np.concatenate(ri)


def nn_gap(P):
    """Distance (m) from each dense row to the nearest other piece of the pattern at the same second."""
    o = np.lexsort((P.S, P.T)); T, S = P.T[o], P.S[o]
    g = np.full(len(T), np.inf)
    same = T[1:] == T[:-1]; d = np.where(same, S[1:] - S[:-1], np.inf)
    g[1:] = np.minimum(g[1:], d); g[:-1] = np.minimum(g[:-1], d)
    out = np.empty(len(T)); out[o] = g
    return out


def run_route(route):
    rng = np.random.default_rng(int(route))
    rows, lostrows, ranks, ptrue, prow = [], [], [], [], []
    placed = pl.read_parquet(f"{WORKB}/placed_1hz_{route}.parquet")
    segs = pl.read_parquet(f"{WORKB}/segs_{route}.parquet"); links = pl.read_parquet(f"{WORKB}/links_{route}.parquet")
    sig = pl.read_parquet(f"{WORKB}/signals.parquet").filter(pl.col("kind") == "signal")
    hmap = placed.select((pl.col("ts").dt.epoch("s") // 3600).alias("eh"), "service_date", "hour").unique("eh")
    geo = {}

    def add(per, uid, variant, cls, seglen, P, truth, est, ok, var_pred=None, kidx=None):
        m = np.nanmean(est, 0); r = np.sqrt(np.nanmean((est - truth) ** 2, 0)); v = np.nanvar(est, 0)
        K = len(P)
        rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "period": per, "pattern": uid, "variant": variant, "k": np.arange(K), "cls": cls, "len_m": seglen,
                                  "P": P, "truth": truth, "est": m, "rmse": r, "var": v, "ndraw": est.shape[0],
                                  "var_pred": np.full(K, np.nan) if var_pred is None else var_pred}).filter(pl.Series(ok)))

    for uid in placed["pattern_uid"].drop_nulls().unique().to_list():
        sg = segs.filter(pl.col("pattern_uid") == uid).sort("seg_idx"); lk = links.filter(pl.col("pattern_uid") == uid).sort("link_idx")
        if sg.height == 0:
            continue
        edges = np.r_[sg["x0_m"].to_numpy(), sg["x0_m"][-1] + sg["len_m"][-1]]; K = sg.height
        li = sg["link_idx"].to_numpy(); interior = (li > li.min()) & (li < li.max())
        ss = np.sort(sig.filter(pl.col("pattern_uid") == uid)["s_m"].to_numpy())
        j = np.searchsorted(ss, edges[:-1]); nxt = np.where(j < len(ss), ss[np.minimum(j, len(ss) - 1)], np.inf) if len(ss) else np.full(K, np.inf)
        cls = np.where(sg["zone"].to_numpy() == "stop", "stop", np.where(nxt <= edges[1:] + 20, "signal", "other"))
        seglen = sg["len_m"].to_numpy()
        stops_s = np.r_[lk["s0_m"].to_numpy(), lk["s0_m"][-1] + lk["len_m"][-1]]
        zlo, zhi = stops_s - 20.0, stops_s + 20.0
        ilo, ihi = np.r_[zlo, ss - 20.0], np.r_[zhi, ss]
        geo[uid] = (sg, edges, K, interior, cls, seglen)
        pp = placed.filter(pl.col("pattern_uid") == uid)
        B = {}
        for per in PER:
            sel = pfilter(pp, per)
            if sel.filter(pl.col("count")).height < 100:
                continue
            Pt = Pattern(sel, edges)
            if Pt.nj == 0:
                continue
            P, truth = Pt.P, Pt.truth
            ok = interior & (P >= MINP)
            Pd = np.where(P > 0, P, np.nan)
            f = (Pt.sec / TAU) % 1.0
            vpred = TAU ** 2 * (f * (1 - f)).sum(0) / Pd ** 2
            E = {"count_true": [], "interp_true": [], "interp_sa": [], "interp_sa_stops": [], "interp_sa_p50": []}
            for ph in range(TAU):
                m = Pt.polls(TAU, ph)
                E["count_true"].append(Pt.count(m, TAU) / Pd); E["interp_true"].append(Pt.interp(m) / Pd)
                E["interp_sa"].append(interp_sa(Pt, m, edges, ilo, ihi, zlo, zhi, stops_s, 0.85) / Pd)
                E["interp_sa_stops"].append(interp_sa(Pt, m, edges, zlo, zhi, zlo, zhi, stops_s, 0.85) / Pd)
                E["interp_sa_p50"].append(interp_sa(Pt, m, edges, ilo, ihi, zlo, zhi, stops_s, 0.50) / Pd)
            E = {k: np.array(v) for k, v in E.items()}
            B[per] = (Pt, E, ok)
            for nm, A in E.items():
                add(per, uid, nm, cls, seglen, P, truth, A, ok, vpred if nm == "count_true" else None)
                if ok.sum() >= 20:
                    top = truth >= np.nanquantile(truth[ok], 0.9)
                    for ph in range(A.shape[0]):
                        e = np.where(ok, A[ph], np.nan)
                        te = e >= np.nanquantile(e[ok], 0.9)
                        ranks.append((route, per, uid, nm, ph, spearman(e, np.where(ok, truth, np.nan)), float((te & top & ok).sum() / max((top & ok).sum(), 1)), int(ok.sum())))
            C = E["count_true"]; a_, b_ = C[:, :-1], C[:, 1:]
            with np.errstate(invalid="ignore", divide="ignore"):
                cc = ((a_ - a_.mean(0)) * (b_ - b_.mean(0))).mean(0) / (a_.std(0) * b_.std(0))
            rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "period": per, "pattern": uid, "variant": "neighbour_corr", "k": np.arange(K - 1), "cls": cls[:-1], "len_m": seglen[:-1],
                                      "P": P[:-1], "truth": truth[:-1], "est": cc, "rmse": np.nan, "var": np.nan, "ndraw": TAU, "var_pred": np.nan}).filter(pl.Series(ok[:-1] & ok[1:])))
            if per == "all":   # true link crossings with bunching flags
                mids = (lk["s0_m"] + lk["len_m"] / 2).to_numpy()
                l_i, r_i = crossing_rows(Pt, mids)
                g = nn_gap(Pt)
                t = Pt.T[r_i]
                o = np.lexsort((t, l_i)); l_s, t_s = l_i[o], t[o]
                hp = np.full(len(o), np.inf); hn = np.full(len(o), np.inf)
                same = l_s[1:] == l_s[:-1]; dd = np.where(same, t_s[1:] - t_s[:-1], np.inf)
                hp[1:] = dd; hn[:-1] = dd
                hw = np.empty(len(o)); hw[o] = np.minimum(hp, hn)
                ptrue.append(pl.DataFrame({"route": route, "pattern_uid": uid, "link_key": lk["link_key"].to_numpy()[l_i], "link_idx": l_i, "n_links": lk.height, "t": t,
                                           "headway_min_s": hw, "nn_gap_m": g[r_i]}))
        # lost time: peak minus evening, same phase of the same clock in both periods
        for pk in ("peak_thu", "peak_fri"):
            if pk in B and "evening" in B:
                (Bp, Ep, okp), (Be, Ee, oke) = B[pk], B["evening"]
                okb = okp & oke
                dtruth = Bp.truth - Be.truth
                n_eff = 1 / (1 / np.where(Bp.P > 0, Bp.P, np.nan) + 1 / np.where(Be.P > 0, Be.P, np.nan))
                for nm in Ep:
                    D = Ep[nm] - Ee[nm]
                    for ph in range(D.shape[0]):
                        lostrows.append(pl.DataFrame({"route": route, "mode": MODE[route], "pair": pk, "pattern": uid, "variant": nm, "phase": ph, "k": np.arange(K), "cls": cls,
                                                      "P_peak": Bp.P, "P_eve": Be.P, "n_eff": n_eff, "truth": dtruth, "truth_peak": Bp.truth, "truth_eve": Be.truth, "est": D[ph]}).filter(pl.Series(okb)))
    # ---- package on the anonymous 20 s subsample, with its tracker
    obs = pl.read_parquet(f"{WORKB}/obs_1hz.parquet").filter(pl.col("route_id") == route)
    acc = {}
    for ph in TRK_PHASES:
        sub = obs.filter((pl.col("t") - ph) % TAU == 0).drop("vehicle_id")
        fsub = f"{WORKB}/tmp_sub_{route}.parquet"; sub.write_parquet(fsub)
        try:
            pre = ms.prepare(cfg(route, [fsub], float(TAU), meta["dates"], ids=False))
        except Exception as e:
            print("prepare failed", route, ph, e, flush=True); continue
        pt = ms.tracks.track_anonymous(pre.placed)
        prow.append(pre.passages.with_columns(pl.lit(ph).alias("phase"), pl.lit(route).alias("route")).select("route", "phase", "service_date", "hour", "pattern_uid", "link_key", pl.col("n_feed").cast(pl.Float64).alias("n_trk"), pl.col("n").cast(pl.Float64).alias("n_used")))
        for uid, (sg, edges, K, interior, cls, seglen) in geo.items():
            gall = pt.filter((pl.col("pattern_uid") == uid) & pl.col("count")).with_columns(pl.col("ts").dt.epoch("s").alias("t")).sort("track_id", "t")
            for per in PER:
                g = pfilter(gall, per)
                if g.height == 0:
                    continue
                pas = pfilter(pre.passages.filter(pl.col("pattern_uid") == uid), per).group_by("link_key").agg(pl.col("n").sum())
                s = g["s_m"].to_numpy().astype(float); k = np.searchsorted(edges, s, side="right") - 1
                inn = (k >= 0) & (k < K) & (s < edges[-1])
                N = np.bincount(k[inn], minlength=K).astype(float)
                pn = sg.select("link_key").join(pas, on="link_key", how="left")["n"].to_numpy().astype(float)
                pn = np.where(pn > 0, pn, np.nan)
                t = g["t"].to_numpy(); tid = g["track_id"].to_numpy()
                same = (tid[1:] == tid[:-1]) & (t[1:] - t[:-1] <= 300)
                a0, b0 = s[:-1][same], s[1:][same]
                It = alloc(np.minimum(a0, b0), np.maximum(a0, b0), (t[1:] - t[:-1])[same].astype(float), edges)
                acc.setdefault((uid, per), []).append((TAU * N, It, pn))
    base = {(r["period"][0], r["pattern"][0]): r for r in rows if r.height and r["variant"][0] == "count_true"}
    trk = {}
    for (uid, per), lst in acc.items():
        b = base.get((per, uid))
        if b is None:
            continue
        kk = b["k"].to_numpy(); tr = b["truth"].to_numpy(); Pt_ = b["P"].to_numpy()
        C = np.array([c / pn for c, _, pn in lst])[:, kk]; I = np.array([i / pn for _, i, pn in lst])[:, kk]; Ct = np.array([c for c, _, _ in lst])[:, kk] / Pt_
        trk[(uid, per)] = (kk, C, I)
        for nm, A in (("count_pkg_tracker", C), ("interp_tracker", I), ("count_pkg_truepass", Ct)):
            rows.append(b.with_columns(pl.lit(nm).alias("variant"), pl.Series("est", np.nanmean(A, 0)), pl.Series("rmse", np.sqrt(np.nanmean((A - tr) ** 2, 0))), pl.Series("var", np.nanvar(A, 0)),
                                       pl.lit(len(lst)).alias("ndraw"), pl.lit(np.nan).alias("var_pred")))
    # lost time with the tracker (phases TRK_PHASES)
    lt = [x for x in lostrows if x.height and x["variant"][0] == "count_true" and x["phase"][0] == 0]
    for x in lt:
        uid, pk = x["pattern"][0], x["pair"][0]
        if (uid, pk) in trk and (uid, "evening") in trk:
            kp, Cp, Ip = trk[(uid, pk)]; ke, Ce, Ie = trk[(uid, "evening")]
            kx = x["k"].to_numpy(); ip = np.searchsorted(kp, kx); ie = np.searchsorted(ke, kx)
            n = min(Cp.shape[0], Ce.shape[0])
            for nm, A, Bq in (("count_pkg_tracker", Cp, Ce), ("interp_tracker", Ip, Ie)):
                for q in range(n):
                    lostrows.append(x.with_columns(pl.lit(nm).alias("variant"), pl.lit(q).alias("phase"), pl.Series("est", A[q, ip] - Bq[q, ie])))
    print(route, "done", flush=True)
    cols = ["route", "mode", "period", "pattern", "variant", "k", "cls", "len_m", "P", "truth", "est", "rmse", "var", "ndraw", "var_pred"]
    fl = lambda r: r.select([pl.col(c).cast(pl.Float64) if c in ("len_m", "P", "truth", "est", "rmse", "var", "var_pred") else pl.col(c).cast(pl.Int64) if c in ("k", "ndraw") else pl.col(c).cast(pl.Utf8) for c in cols])
    hm = hmap
    pt_ = pl.concat(ptrue).with_columns((pl.col("t") // 3600).alias("eh")).join(hm, on="eh", how="left").drop("eh") if ptrue else None
    return (pl.concat([fl(r) for r in rows if r.height]), pl.concat(lostrows) if lostrows else None, ranks, pt_, pl.concat(prow) if prow else None)


if __name__ == "__main__":
    with Pool(7) as p:
        res = p.map(run_route, ROUTES)
    pl.concat([r[0] for r in res]).write_parquet("out/e6b_seg.parquet")
    pl.concat([r[1] for r in res if r[1] is not None]).write_parquet("out/e6b_lost.parquet")
    pl.DataFrame([x for r in res for x in r[2]], schema=["route", "period", "pattern", "variant", "phase", "spearman", "top10_overlap", "n"], orient="row").write_parquet("out/e6b_ranks.parquet")
    pl.concat([r[3] for r in res if r[3] is not None]).write_parquet("out/e6b_passages_true.parquet")
    pl.concat([r[4] for r in res if r[4] is not None]).write_parquet("out/e6b_passages_trk.parquet")
    d = pl.read_parquet("out/e6b_seg.parquet")
    print(d.group_by("period", "variant").agg(pl.len(), pl.col("P").median()).sort("period", "variant"))
