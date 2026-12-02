"""E24 (synthetic): the same controlled feed faults as e24_hel.py on the simulated line of the paper (E1 generator, same
trip model, seed scheme [SEED, day, 24]), 120 days, tau = 20 s (clock offset U(0, tau) per day, intervals tau U(0.9, 1.1),
as the paper's simulation). Positions are exact before the fault; the polls and trips are the same for every fault, so
the effect of a fault is the estimate with it minus the estimate without it.
Faults: gauss s (3, 5, 10, 15, 25 m), tail (N(0, 3) + 5 % at +-U(50, 100) m), bias b (N(0, b) per 150 m block, fixed for
all days; 5, 10, 20 m), delay d (position d s before the stamp, 10 and 30 s; reports before departure dropped), jitter j
(position at the poll + U(-j, j) s, 5 and 10 s), repeat r (previous reported position of the trip, 10 and 30 %), combo
(gauss 5, 5 % outliers, jitter 3, repeat 10 %, 5 % random loss).
Per day and class (peak hours 7, 8, 16, 17; late evening 20-23), per 30 m segment: counting (tau x reports), straight
line, stop-aware interpolation (stop zones = the 30 m segment holding each stop), reports; truth (seconds), passages,
and the truth per metre (for the convolution rule). Output out/e24/sim.npz."""
import sys, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import e1_sim as S
from e6_core import alloc
import e6b_run
TAU = 20.0; NDAYS = 120; K = S.LINE_M // 30
EDGES = np.arange(0, S.LINE_M + 1, 30.0)
SCEN = ([("none", 0)] + [("gauss", s) for s in (3, 5, 10, 15, 25)] + [("tail", 0)] + [("bias", b) for b in (5, 10, 20)]
        + [("delay", d) for d in (10, 30)] + [("jitter", j) for j in (5, 10)] + [("repeat", r) for r in (0.1, 0.3)] + [("combo", 0)])
STOPSEG = np.unique(np.clip(np.ceil(S.STOPS[1:-1] / 30.0).astype(int) - 1, 0, K - 1))
ZLO, ZHI = EDGES[STOPSEG], EDGES[STOPSEG + 1]
LINK = np.r_[0.0, (ZLO + ZHI) / 2, float(S.LINE_M)]
ZB = np.random.default_rng([S.SEED, 2424]).normal(0, 1, S.LINE_M // 150 + 2)


class Obj:
    def __init__(self, T, Sx, J):
        self.T, self.S, self.J = T, Sx, J


def seg_of(s):
    return np.ceil(s / 30.0).astype(int) - 1     # (lo, hi] convention of the simulator


def outl(rng, n, share):
    o = rng.random(n) < share
    return np.where(o, rng.choice([-1.0, 1.0], n) * rng.uniform(50, 100, n), 0.0)


def rep_idx(rng, n, r):
    rep = rng.random(n) < r; rep[0] = False
    return np.maximum.accumulate(np.where(~rep, np.arange(n), 0))


def fault(kind, x, A, W, t0, tt, rng):
    """Reported positions (NaN = no report) at stamps tt of one trip."""
    end = A[-1]; inside = lambda u: (u > t0) & (u < end)
    at = lambda u: np.where(inside(u), S.pos_at(A, W, np.clip(u, t0, end)), np.nan)
    s = at(tt); n = len(tt)
    if kind == "gauss": s = s + rng.normal(0, x, n)
    elif kind == "tail": s = s + rng.normal(0, 3, n) + outl(rng, n, 0.05)
    elif kind == "bias": s = s + x * ZB[np.clip((np.nan_to_num(s) // 150).astype(int), 0, len(ZB) - 1)]
    elif kind == "delay": s = at(tt - x)
    elif kind == "jitter": s = np.where(inside(tt), S.pos_at(A, W, np.clip(tt + rng.uniform(-x, x, n), t0, end)), np.nan)
    elif kind == "repeat":
        if n: s = s[rep_idx(rng, n, x)]
    elif kind == "combo":
        s = np.where(inside(tt), S.pos_at(A, W, np.clip(tt + rng.uniform(-3, 3, n), t0, end)), np.nan) + rng.normal(0, 5, n) + outl(rng, n, 0.05)
        if n: s = s[rep_idx(rng, n, 0.1)]
        s[rng.random(n) < 0.05] = np.nan
    return s


def day(d):
    rng = np.random.default_rng([S.SEED, d, 24])
    day_speed = float(rng.normal(1, 0.03)); day_queue = float(rng.lognormal(0, 0.3))
    deps = []; t = 5 * 3600.0
    while t < 23.5 * 3600:
        deps.append(t + rng.uniform(-60, 60)); t += S.HEADWAY_MIN[int(t // 3600)] * 60.0
    n = int(20 * 3600 / (TAU * 0.9)) + 10
    pt = 4.9 * 3600 + rng.uniform(0, TAU) + np.cumsum(TAU * rng.uniform(0.9, 1.1, n))
    ns = len(SCEN)
    E = np.zeros((2, ns, 4, K)); TR = np.zeros((2, K)); TM = np.zeros((2, S.LINE_M)); P = np.zeros(2)
    rows = {c: {i: ([], [], []) for i in range(ns)} for c in (0, 1)}
    for tid, t0 in enumerate(deps):
        h = int(t0 // 3600); c = 0 if h in S.PEAK_H else 1 if h in S.EVE_H else None
        A, W = S.trip(rng, t0, c == 0, day_speed, day_queue)
        if c is None: continue
        per_m = (A[1:] - A[:-1] - W[:-1]) + W[1:]; per_m[-1] -= W[-1]
        TM[c] += per_m; TR[c] += per_m.reshape(K, 30).sum(1); P[c] += 1
        a, b = np.searchsorted(pt, t0, side="right"), np.searchsorted(pt, A[-1] + 35.0, side="left")
        tt = pt[a:b]
        for i, (kind, x) in enumerate(SCEN):
            s = fault(kind, x, A, W, t0, tt, rng)
            ok = np.isfinite(s)
            rows[c][i][0].append(tt[ok]); rows[c][i][1].append(s[ok]); rows[c][i][2].append(np.full(ok.sum(), tid))
    for c in (0, 1):
        for i in range(ns):
            T_ = np.concatenate(rows[c][i][0]); S_ = np.concatenate(rows[c][i][1]); J_ = np.concatenate(rows[c][i][2])
            inb = (S_ > 0) & (S_ <= S.LINE_M)
            E[c, i, 3] = np.bincount(np.clip(seg_of(S_[inb]), 0, K - 1), minlength=K)
            E[c, i, 0] = TAU * E[c, i, 3]
            o = np.lexsort((T_, J_)); T_, S_, J_ = T_[o], S_[o], J_[o]
            same = J_[1:] == J_[:-1]
            dt = (T_[1:] - T_[:-1])[same]; a0 = S_[:-1][same]; b0 = S_[1:][same]
            E[c, i, 1] = alloc(np.minimum(a0, b0), np.maximum(a0, b0), dt, EDGES)
            E[c, i, 2] = e6b_run.interp_sa(Obj(T_, S_, J_), np.ones(len(T_), bool), EDGES, ZLO, ZHI, ZLO, ZHI, LINK, 0.85)
    return E.astype(np.float32), TR, TM.astype(np.float32), P


def main():
    with Pool(int(os.environ.get("E24_PROCS", "8"))) as pool:
        R = pool.map(day, range(NDAYS), chunksize=2)
    E = np.stack([r[0] for r in R]); TR = np.stack([r[1] for r in R]); TM = np.stack([r[2] for r in R]); P = np.stack([r[3] for r in R])
    cls = np.full(K, "other", dtype=object)
    q = (EDGES[1:] > S.QUEUE[0]) & (EDGES[:-1] < S.QUEUE[1]); cls[q] = "queue"
    for x, *_ in S.SIGNALS:
        k = seg_of(np.array([x - 0.5]))[0]; cls[max(k - 1, 0):k + 1] = "light"
    cls[STOPSEG] = "stop"
    np.savez_compressed("out/e24/sim.npz", E=E, TR=TR, TM=TM, P=P, cls=cls.astype(str), scen=np.array([f"{k}:{x}" for k, x in SCEN]), tau=TAU)
    print("saved", E.shape, P.sum(0))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        r = day(0); print(r[0].shape, r[3], r[0][0, 0, 0].sum() / r[3][0], r[1][0].sum() / r[3][0])
    else:
        main()
