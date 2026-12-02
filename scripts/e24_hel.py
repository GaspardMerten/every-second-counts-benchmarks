"""E24 (semi-synthetic): controlled feed faults on the real Helsinki 1 Hz tracks (E22 placement, data/hsl_hfp/work_d).
Per route, pattern, weekday (19, 20, 23 Nov) and period (peak 15-19 h, late evening 20-24 h), the 1 Hz track is the truth.
A 20 s feed is taken at 5 clock positions (0, 4, 8, 12, 16 s). The SAME polls get each fault below, so the effect of a
fault is the estimate with the fault minus the estimate without it, at equal polls.
Faults (along-track metres; the 1 Hz positions are placed on the pattern, so cross-track noise only matters through
the along-track error it leaves after projection):
  gauss s      : each report + N(0, s), s = 3, 5, 10, 15, 25 m
  tail         : N(0, 3) plus 5 % of reports moved by +-U(50, 100) m (outliers, wrong snapping)
  bias b       : constant offset per 150 m block of the pattern, N(0, b), b = 5, 10, 20 m, the same for every vehicle and day
                 (urban canyon: an error tied to the place, which does not average out)
  delay d      : the report carries the position d s before its time stamp, d = 10, 30 s (dropped if before the piece)
  jitter j     : the position is taken at the poll + U{-j..j} s, time stamp unchanged, j = 5, 10 s
  repeat r     : with chance r the report repeats the vehicle's previous reported position, r = 10, 30 %
  combo        : gauss 5 + 5 % outliers + jitter 3 + repeat 10 % + 5 % random loss
Per scenario and clock position: counting (tau x reports), straight-line interpolation and stop-aware interpolation
(E22 functions), reports per segment, and feed diagnostics: share of successive reports of a piece going back by > 5 m
and by > 20 m, share with an identical position, step 4 (count minus straight line over the interior, in %).
Expected count under along-track noise (the convolution rule): every 1 Hz second spread by the noise kernel, summed per
segment (kept for gauss and tail).
Output out/e24/hel_{route}.pkl."""
import sys, os, pickle, numpy as np, polars as pl
from multiprocessing import Pool
from scipy.stats import norm
os.environ.setdefault("E6B_WORK", "data/hsl_hfp/work_d")
sys.path.insert(0, "scripts")
from e6b_lib import ROUTES, MODE, WORKB
from e6_core import Pattern
from e16_run import piece_alloc, piece_count
import e6b_run
DAYS = ["2026-11-19", "2026-11-20", "2026-11-23"]
PER = {"pm": [15, 16, 17, 18], "eve": [20, 21, 22, 23]}
TAU = 20; PHASES = [0, 4, 8, 12, 16]
SCEN = ([("none", 0)] + [("gauss", s) for s in (3, 5, 10, 15, 25)] + [("tail", 0)] + [("bias", b) for b in (5, 10, 20)]
        + [("delay", d) for d in (10, 30)] + [("jitter", j) for j in (5, 10)] + [("repeat", r) for r in (0.1, 0.3)] + [("combo", 0)])
os.makedirs("out/e24", exist_ok=True)


class View:
    """The pattern's dense track with the reported positions replaced, so that the E22 estimators run unchanged."""
    def __init__(self, Pt, S):
        self.T, self.J, self.nj, self.K, self.edges = Pt.T, Pt.J, Pt.nj, Pt.K, Pt.edges
        self.S = S
        self.k = np.clip(np.searchsorted(Pt.edges, S, side="right") - 1, 0, Pt.K - 1)
        self.inside = (S >= Pt.edges[0]) & (S < Pt.edges[-1])


def outliers(rng, n, share):
    o = rng.random(n) < share
    return np.where(o, rng.choice([-1.0, 1.0], n) * rng.uniform(50, 100, n), 0.0)


def shift_rows(Pt, idx, off):
    """Row index off seconds away from idx within the same piece (the dense track is one row per second)."""
    src = idx + off
    ok = (src >= 0) & (src < len(Pt.T))
    ok[ok] &= Pt.J[src[ok]] == Pt.J[idx[ok]]
    return src, ok


def repeat_src(Pt, idx, r, rng):
    """Source row of each report when a share r repeats the previous report of the same piece (chains allowed)."""
    rep = rng.random(len(idx)) < r
    first = np.r_[True, Pt.J[idx[1:]] != Pt.J[idx[:-1]]]
    rep &= ~first
    pos = np.where(~rep, np.arange(len(idx)), 0)
    return idx[np.maximum.accumulate(pos)]


def apply(Pt, m0, kind, x, rng, B):
    m = m0.copy(); S = Pt.S.copy(); idx = np.where(m)[0]; n = len(idx)
    if kind == "gauss":
        S[idx] += rng.normal(0, x, n)
    elif kind == "tail":
        S[idx] += rng.normal(0, 3, n) + outliers(rng, n, 0.05)
    elif kind == "bias":
        S[idx] += B(Pt.S[idx], x)
    elif kind == "delay":
        src, ok = shift_rows(Pt, idx, -int(x)); S[idx[ok]] = Pt.S[src[ok]]; m[idx[~ok]] = False
    elif kind == "jitter":
        src, ok = shift_rows(Pt, idx, rng.integers(-int(x), int(x) + 1, n)); S[idx[ok]] = Pt.S[src[ok]]
    elif kind == "repeat":
        S[idx] = Pt.S[repeat_src(Pt, idx, x, rng)]
    elif kind == "combo":
        src, ok = shift_rows(Pt, idx, rng.integers(-3, 4, n)); base = Pt.S.copy(); base[idx[ok]] = Pt.S[src[ok]]
        S[idx] = base[idx] + rng.normal(0, 5, n) + outliers(rng, n, 0.05)
        S2 = S.copy(); S[idx] = S2[repeat_src(Pt, idx, 0.1, rng)]
        m[idx[rng.random(n) < 0.05]] = False
    return m, S


def diag(Pt, m, S):
    idx = np.where(m)[0]
    same = Pt.J[idx[1:]] == Pt.J[idx[:-1]]
    ds = (S[idx[1:]] - S[idx[:-1]])[same]
    return {"pairs": int(same.sum()), "back5": int((ds < -5).sum()), "back20": int((ds < -20).sum()), "ident": int((ds == 0).sum())}


def conv_counts(Pt, edges, kern):
    """Expected seconds per segment when every 1 Hz second is moved by the kernel (array on a 1 m grid, centred)."""
    e0 = edges[0] - 200; nb = int(edges[-1] - e0 + 400)
    h = np.bincount(np.clip(np.floor(Pt.S - e0).astype(int), 0, nb - 1), minlength=nb).astype(float)
    c = np.convolve(h, kern, mode="same")
    cs = np.r_[0, np.cumsum(c)]
    pos = np.clip(np.round(edges - e0).astype(int), 0, nb)
    return np.diff(cs[pos])


def kernels():
    x = np.arange(-150, 151, 1.0)
    out = {}
    for s in (3, 5, 10, 15, 25):
        k = norm.cdf(x + 0.5, scale=s) - norm.cdf(x - 0.5, scale=s); out[("gauss", s)] = k / k.sum()
    g3 = norm.cdf(x + 0.5, scale=3) - norm.cdf(x - 0.5, scale=3); g3 /= g3.sum()
    jump = ((np.abs(x) >= 50) & (np.abs(x) <= 100)).astype(float); jump /= jump.sum()
    out[("tail", 0)] = 0.95 * g3 + 0.05 * np.convolve(jump, g3, mode="same")
    return out


def run_route(route):
    rng = np.random.default_rng(int(route) + 24)
    placed = pl.read_parquet(f"{WORKB}/placed_1hz_{route}.parquet"); segs = pl.read_parquet(f"{WORKB}/segs_{route}.parquet")
    sig = pl.read_parquet("data_static/hel_signals.parquet").filter(pl.col("kind") == "signal")
    K_ = kernels()
    out = {"route": route, "mode": MODE[route], "patterns": {}}
    for uid in placed["pattern_uid"].drop_nulls().unique().to_list():
        sg = segs.filter(pl.col("pattern_uid") == uid).sort("seg_idx")
        if sg.height == 0: continue
        edges = np.r_[sg["x0_m"].to_numpy(), sg["x0_m"][-1] + sg["len_m"][-1]]; K = sg.height
        L = sg["len_m"].to_numpy(); li = sg["link_idx"].to_numpy().astype(int); stop = sg["zone"].to_numpy() == "stop"
        interior = (li > li.min()) & (li < li.max())
        ss = np.sort(sig.filter(pl.col("pattern_uid") == uid)["s_m"].to_numpy())
        j = np.searchsorted(ss, edges[:-1]); nxt = np.where(j < len(ss), ss[np.minimum(j, len(ss) - 1)], np.inf) if len(ss) else np.full(K, np.inf)
        cls = np.where(stop, "stop", np.where(nxt <= edges[1:] + 20, "light", "other"))
        xs = (edges[:-1] + edges[1:])[stop] / 2
        zlo, zhi = edges[:-1][stop], edges[1:][stop]; stops_s = np.r_[edges[0], xs, edges[-1]] if len(xs) else np.r_[edges[0], edges[-1]]
        grp = np.cumsum(np.r_[0, (stop[1:] != stop[:-1]) | ((li[1:] != li[:-1]) & ~stop[1:])])
        brng = np.random.default_rng(__import__("zlib").crc32(uid.encode()))
        zb = brng.normal(0, 1, int((edges[-1] - edges[0]) / 150) + 3)
        B = lambda s, b: b * zb[np.clip(((s - edges[0]) // 150).astype(int) + 1, 0, len(zb) - 1)]
        pp = placed.filter(pl.col("pattern_uid") == uid)
        rec = {"L": L, "li": li, "stop": stop, "cls": cls, "interior": interior, "grp": grp, "cells": {}}
        for d in DAYS:
            for per, hrs in PER.items():
                sel = pp.filter((pl.col("service_date") == pl.lit(d).str.to_date()) & pl.col("hour").is_in(hrs))
                if sel.filter(pl.col("count")).height < 100: continue
                Pt = Pattern(sel, edges)
                if Pt.nj < 2: continue
                cell = {"nj": Pt.nj, "A": Pt.sec.sum(0), "P": Pt.cross.sum(0).astype(float),
                        "conv": {k: conv_counts(Pt, edges, v) for k, v in K_.items()}, "est": {}, "diag": {}}
                for kind, x in SCEN:
                    E = np.zeros((len(PHASES), 4, K), np.float32); D = []
                    for i, ph in enumerate(PHASES):
                        m0 = Pt.polls(TAU, ph)
                        m, S = apply(Pt, m0, kind, x, rng, B)
                        V = View(Pt, S)
                        E[i, 0] = piece_count(V, m, TAU).sum(0)
                        E[i, 1] = piece_alloc(V, m).sum(0)
                        E[i, 2] = e6b_run.interp_sa(V, m, edges, zlo, zhi, zlo, zhi, stops_s, 0.85)
                        E[i, 3] = E[i, 0] / TAU
                        D.append(diag(Pt, m, S))
                    cell["est"][(kind, x)] = E
                    cell["diag"][(kind, x)] = {k: sum(q[k] for q in D) for k in D[0]}
                rec["cells"][(d, per)] = cell
        out["patterns"][uid] = rec
        print(route, uid, sorted(rec["cells"]), flush=True)
    pickle.dump(out, open(f"out/e24/hel_{route}.pkl", "wb"))
    return route


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(run_route(sys.argv[1]))
    else:
        with Pool(int(os.environ.get("E24_PROCS", "4"))) as p:
            print(p.map(run_route, ROUTES))
