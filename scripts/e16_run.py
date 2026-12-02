"""E16: the part of interpolation's lost-time error that more passages do not remove, on the Helsinki 1 Hz truth.
Per journey piece and 30 m base segment, the seconds interpolation allocates are computed for EVERY clock position
(all integer offsets of the interval), so their mean is the exact expectation over the clock for these passages.
residual b = mean over the clock of (estimate) - truth of the same passages; sampling variance v = variance over the clock.
Lost time = afternoon peak (15-19 h) minus late evening (20-24 h), Thursday and Friday; also Friday peak minus first hours.
Outputs out/e16/seg.parquet (base segments), chunk.parquet (fixed chunks of 3 and 5), sub.parquet (random subsets of passages)."""
import sys, os, numpy as np, polars as pl
from multiprocessing import Pool
sys.path.insert(0, "scripts")
os.environ.setdefault("E6B_WORK", "data/hsl_hfp/work_c")
from e6b_lib import ROUTES, MODE, WORKB
from e6_core import Pattern
os.makedirs("out/e16", exist_ok=True)
MINP = 3
TH, FR = "2026-11-19", "2026-11-20"
PER = {"thu_pm": (TH, [15, 16, 17, 18]), "thu_eve": (TH, [20, 21, 22, 23]), "fri_pm": (FR, [15, 16, 17, 18]), "fri_eve": (FR, [20, 21, 22, 23]), "fri_first": (FR, [5, 6])}
PAIRS = {"thu": (["thu_pm"], ["thu_eve"]), "fri": (["fri_pm"], ["fri_eve"]), "both": (["thu_pm", "fri_pm"], ["thu_eve", "fri_eve"]), "fri_first": (["fri_pm"], ["fri_first"])}
TAUS = [10, 20, 30, 60]
FRACS = [0.5, 0.25, 0.125]; REPS = 40


def piece_alloc(Pt, m):
    """Seconds linear interpolation gives to each (journey piece, segment), as Pattern.interp but kept per piece."""
    K = Pt.K; e = Pt.edges; idx = np.where(m)[0]
    t, s, j = Pt.T[idx], Pt.S[idx], Pt.J[idx]
    ok = (j[1:] == j[:-1]) & (t[1:] - t[:-1] <= 300)
    dt = (t[1:] - t[:-1])[ok].astype(float); a0 = s[:-1][ok]; b0 = s[1:][ok]; jj = j[:-1][ok]
    a = np.minimum(a0, b0); b = np.maximum(a0, b0)
    out = np.zeros(Pt.nj * K)
    still = (b - a) < 0.5
    k = np.searchsorted(e, a[still], side="right") - 1; g = (k >= 0) & (k < K)
    out += np.bincount(jj[still][g] * K + k[g], weights=dt[still][g], minlength=Pt.nj * K)
    a, b, dt, jj = a[~still], b[~still], dt[~still], jj[~still]
    w = dt / (b - a); ac = np.maximum(a, e[0]); bc = np.minimum(b, e[-1]); g = bc > ac
    ac, bc, w, jj = ac[g], bc[g], w[g], jj[g]
    ka = np.clip(np.searchsorted(e, ac, side="right") - 1, 0, K - 1); kb = np.clip(np.searchsorted(e, bc, side="left") - 1, ka, K - 1)
    n = kb - ka + 1; rep = np.repeat(np.arange(len(n)), n); kk = np.repeat(ka, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    ov = np.clip(np.minimum(bc[rep], e[kk + 1]) - np.maximum(ac[rep], e[kk]), 0, None)
    out += np.bincount(jj[rep] * K + kk, weights=w[rep] * ov, minlength=Pt.nj * K)
    return out.reshape(Pt.nj, K)


def piece_count(Pt, m, tau):
    mm = m & Pt.inside
    return tau * np.bincount(Pt.J[mm] * Pt.K + Pt.k[mm], minlength=Pt.nj * Pt.K).astype(float).reshape(Pt.nj, Pt.K)


def fixed_groups(group, n):
    lab = np.zeros(len(group), int); c = -1; run = 0
    for k in range(len(group)):
        if k == 0 or group[k] != group[k - 1] or run == n:
            c += 1; run = 0
        lab[k] = c; run += 1
    return lab


def est(M, cr, sel=None):
    """Estimate per clock position and segment: sum over the pieces of the seconds allotted, over the passages."""
    if sel is not None:
        M = M[:, sel]; cr = cr[sel]
    P = cr.sum(0).astype(float)
    with np.errstate(all="ignore"):
        return M.sum(1) / P, P


def run_route(route):
    rng = np.random.default_rng(abs(hash(route)) % 2 ** 31 if False else int(route))
    placed = pl.read_parquet(f"{WORKB}/placed_1hz_{route}.parquet"); segs = pl.read_parquet(f"{WORKB}/segs_{route}.parquet")
    sig = pl.read_parquet("out/e12/hel_signals.parquet").filter(pl.col("kind") == "signal")
    seg_rows, chunk_rows, sub_rows, checks = [], [], [], []
    for uid in placed["pattern_uid"].drop_nulls().unique().to_list():
        sg = segs.filter(pl.col("pattern_uid") == uid).sort("seg_idx")
        if sg.height == 0: continue
        edges = np.r_[sg["x0_m"].to_numpy(), sg["x0_m"][-1] + sg["len_m"][-1]]; K = sg.height
        L = sg["len_m"].to_numpy(); li = sg["link_idx"].to_numpy().astype(int); stop = sg["zone"].to_numpy() == "stop"
        interior = (li > li.min()) & (li < li.max())
        ss = np.sort(sig.filter(pl.col("pattern_uid") == uid)["s_m"].to_numpy())
        j = np.searchsorted(ss, edges[:-1]); nxt = np.where(j < len(ss), ss[np.minimum(j, len(ss) - 1)], np.inf) if len(ss) else np.full(K, np.inf)
        cls = np.where(stop, "stop", np.where(nxt <= edges[1:] + 20, "light", "other"))
        grp = np.cumsum(np.r_[0, (stop[1:] != stop[:-1]) | ((li[1:] != li[:-1]) & ~stop[1:])])
        pp = placed.filter(pl.col("pattern_uid") == uid); B = {}
        for per, (d, hrs) in PER.items():
            sel = pp.filter((pl.col("service_date") == pl.lit(d).str.to_date()) & pl.col("hour").is_in(hrs))
            if sel.filter(pl.col("count")).height < 100: continue
            Pt = Pattern(sel, edges)
            if Pt.nj: B[per] = Pt
        for tau in TAUS:
            A, C = {}, {}
            for per, Pt in B.items():
                ms = [Pt.polls(tau, ph) for ph in range(tau)]
                A[per] = np.stack([piece_alloc(Pt, m) for m in ms]); C[per] = np.stack([piece_count(Pt, m, tau) for m in ms])
                if tau == 20:
                    checks.append({"route": route, "pattern": uid, "period": per, "alloc_vs_core": float(np.abs(A[per][3].sum(0) - Pt.interp(ms[3])).max()),
                                   "count_mean_vs_sec": float(np.abs(C[per].mean(0) - Pt.sec).max())})
            for pair, (pk, rf) in PAIRS.items():
                if any(p not in B for p in pk + rf): continue
                cat = lambda D, ps: np.concatenate([D[p] for p in ps], axis=1)
                Ap, Ar, Cp, Cr = cat(A, pk), cat(A, rf), cat(C, pk), cat(C, rf)
                sp = np.concatenate([B[p].sec for p in pk]); sr = np.concatenate([B[p].sec for p in rf])
                xp = np.concatenate([B[p].cross for p in pk]); xr = np.concatenate([B[p].cross for p in rf])
                ip, Pp = est(Ap, xp); ir, Pr = est(Ar, xr); cp, _ = est(Cp, xp); cr_, _ = est(Cr, xr)
                okb = interior & (Pp >= MINP) & (Pr >= MINP)
                with np.errstate(all="ignore"):
                    tru = sp.sum(0) / Pp - sr.sum(0) / Pr; tp = sp.sum(0) / Pp
                Ei = ip - ir; Ec = cp - cr_
                z = lambda x: np.where(okb, x, 0.0)
                seg_rows.append(pl.DataFrame({"route": route, "mode": MODE[route], "pattern": uid, "pair": pair, "tau": tau, "k": np.arange(K)[okb], "link": li[okb], "len_m": L[okb], "cls": cls[okb],
                                              "P_peak": Pp[okb], "P_ref": Pr[okb], "truth": tru[okb], "true_peak": tp[okb],
                                              "b_interp": (Ei.mean(0) - tru)[okb], "v_interp": Ei.var(0)[okb], "b_count": (Ec.mean(0) - tru)[okb], "v_count": Ec.var(0)[okb],
                                              "b_interp_peak": (ip.mean(0) - tp)[okb]}))
                # fixed chunks of n base segments inside a stretch (between stops, or a stop zone), complete and usable
                g = np.where(okb, grp, -1 - np.arange(K) - 10 ** 6); gcut = np.cumsum(np.r_[0, (g[1:] != g[:-1])])
                for n in (3, 5):
                    lab = fixed_groups(gcut, n); nl = lab.max() + 1
                    by = lambda x: np.bincount(lab, weights=x, minlength=nl)
                    keep = (by((~okb).astype(float)) == 0) & (by(np.ones(K)) == n); ln = by(L); sc = 30.0 / ln
                    Gi = np.stack([by(z(r)) for r in Ei]) * sc; Gc = np.stack([by(z(r)) for r in Ec]) * sc; gt = by(z(tru)) * sc
                    chunk_rows.append(pl.DataFrame({"route": route, "pattern": uid, "pair": pair, "tau": tau, "n": n, "c": np.arange(nl)[keep], "len_m": ln[keep], "stop": (by(stop.astype(float)) > 0)[keep],
                                                    "P_peak": (by(z(Pp) * L) / ln)[keep], "P_ref": (by(z(Pr) * L) / ln)[keep], "truth": gt[keep],
                                                    "b_interp": (Gi.mean(0) - gt)[keep], "v_interp": Gi.var(0)[keep], "b_count": (Gc.mean(0) - gt)[keep], "v_count": Gc.var(0)[keep]}))
                # random disjoint subsets of the passages: does the residual shrink with the passages, or stay?
                if pair in ("both", "fri", "fri_first"):
                    npk, nrf = Ap.shape[1], Ar.shape[1]
                    for f in FRACS:
                        mp, mr = int(round(f * npk)), int(round(f * nrf))
                        if mp < 3 or mr < 3: continue
                        acc = {q: np.zeros(K) for q in ("bb", "b2", "x", "vi", "vc", "n", "pp", "pr")}
                        for _ in range(REPS):
                            op, orr = rng.permutation(npk), rng.permutation(nrf); res = []
                            for h in range(2):
                                s1, s2 = op[h * mp:(h + 1) * mp], orr[h * mr:(h + 1) * mr]
                                a1, P1 = est(Ap, xp, s1); a2, P2 = est(Ar, xr, s2); c1, _ = est(Cp, xp, s1); c2, _ = est(Cr, xr, s2)
                                with np.errstate(all="ignore"):
                                    t = sp[s1].sum(0) / P1 - sr[s2].sum(0) / P2
                                    res.append(((a1 - a2).mean(0) - t, (a1 - a2).var(0), (c1 - c2).var(0), P1, P2))
                            (bA, vA, wA, P1, P2), (bB, _, _, Q1, Q2) = res
                            v = okb & (P1 >= 2) & (P2 >= 2) & (Q1 >= 2) & (Q2 >= 2)
                            with np.errstate(all="ignore"):
                                for q, val in (("bb", bA * bB), ("b2", bA ** 2), ("x", 1 / P1 + 1 / P2), ("vi", vA), ("vc", wA), ("n", 1.0), ("pp", P1), ("pr", P2)):
                                    acc[q][v] += (val if np.ndim(val) else np.full(K, val))[v]
                        u = acc["n"] > 0
                        sub_rows.append(pl.DataFrame({"route": route, "pattern": uid, "pair": pair, "tau": tau, "frac": f, "k": np.arange(K)[u], "link": li[u], "cls": cls[u],
                                                      **{q: (acc[q][u] / acc["n"][u]) for q in ("bb", "b2", "x", "vi", "vc", "pp", "pr")}, "reps": acc["n"][u]}))
        print(route, uid, "done", flush=True)
    c = lambda r: pl.concat(r, how="vertical_relaxed") if r else pl.DataFrame()
    return c(seg_rows), c(chunk_rows), c(sub_rows), pl.DataFrame(checks)


if __name__ == "__main__":
    with Pool(7) as p:
        res = p.map(run_route, ROUTES)
    for i, nm in enumerate(["seg", "chunk", "sub", "checks"]):
        pl.concat([r[i] for r in res if r[i].height], how="vertical_relaxed").write_parquet(f"out/e16/{nm}.parquet")
    ch = pl.read_parquet("out/e16/checks.parquet")
    print("per-piece allocation against e6_core.interp, max abs difference (s):", ch["alloc_vs_core"].max(), "; clock-mean of counts against true seconds:", ch["count_mean_vs_sec"].max())
