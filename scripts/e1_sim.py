"""E1 simulator: one direction of a transit line in continuous time, with the exact time every trip
spends in every metre, and a snapshot position feed polled every tau seconds.

Self-contained (numpy only), seeded. Every modelling choice is a constant below.

Geometry. Line of LINE_M metres, positions are metres from the first stop. Stops, signals and standing
positions are whole metres. Segment convention: half-open (lo, hi], so a vehicle standing at p is in
metre bin p-1 (the end of the stretch that arrives there).

Motion of one trip. Between two rest points r < r2 the speed at position s is
    v(s) = min(cruise(s), sqrt(2*ACC*(s-r)), sqrt(2*DEC*(r2-s)))
and metre i (boundaries i, i+1) takes 2 / max(v(i) + v(i+1), 1) seconds (constant speed inside a metre, both
for the truth and for the reported positions). Rest points:
  * every stop: dwell ~ Gamma(shape 4, scale 5) s (mean 20 s, CV 0.5);
  * a signal, when it is red at the time the vehicle would reach its standing position without
    stopping: the vehicle stands q metres before the stop line, q = min(round(Exp(mean 6 m)), 40)
    (vehicles ahead), until the red ends (at least 1 s);
  * peak trips only, in the queue section: Poisson(1.5 x day factor) extra stops at uniform positions,
    each Exp(mean 15 s).
Cruise speed: a base speed per section (SECTIONS), times a trip factor N(1, 0.08) clipped to [0.75, 1.25],
times a day factor N(1, 0.03); peak trips x 0.9 everywhere and capped at U(2, 5) m/s x (1 / day queue
factor) in the queue section. Day queue factor ~ LogNormal(0, 0.3).
Signals: fixed cycle C, red share rho (one signal has a higher red share for peak trips), random offset.
A trip is "peak" when it departs in hours 7, 8, 16, 17; "evening" in hours 20-23; else "other".
Trips do not interact (no bunching, no shared queue).

Timetable. Departures from 05:00 to 23:30 with a headway per hour (HEADWAY_MIN) and +-60 s uniform noise.

Feed. Per day and per tau: poll instants with an offset U(0, tau) and i.i.d. intervals tau*U(0.9, 1.1).
Each poll reports the position of every trip under way (after departure, before arrival at the last stop).
For tau = 20 s three defective position columns are also produced: the position LAG seconds earlier
(5 and 10 s), and a stale position refreshed every 40 s on a per-trip clock.
An event feed is also written: one report each time a trip crosses a multiple of 100 m.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

SEED = int(os.environ.get("E1_SEED", 20261118))     # 20261118 is the run reported; another seed = robustness rerun
DAYS = 350
LINE_M = 6000
ACC, DEC = 1.0, 1.2
TAUS = (5, 10, 20, 30, 60)
PEAK_H, EVE_H = (7, 8, 16, 17), (20, 21, 22, 23)
HEADWAY_MIN = {5: 10, 6: 10, 7: 6, 8: 6, 9: 8, 10: 8, 11: 8, 12: 8, 13: 8, 14: 8, 15: 8, 16: 6, 17: 6,
               18: 8, 19: 8, 20: 10, 21: 10, 22: 10, 23: 10}
# base cruise speed (m/s) per section [start, end)
SECTIONS = [(0, 900, 9.0), (900, 2000, 11.5), (2000, 3100, 7.5), (3100, 4300, 10.0), (4300, 5200, 12.5),
            (5200, 6000, 8.5)]
# signals: stop line (m), cycle (s), red share off-peak, red share for peak trips
SIGNALS = [(743, 60.0, 0.50, 0.50), (1617, 90.0, 0.45, 0.45), (2551, 75.0, 0.30, 0.55),
           (3893, 100.0, 0.55, 0.55), (5127, 50.0, 0.30, 0.30)]
QUEUE = (3643, 3893)          # peak-hour queue section, the 250 m upstream of signal 4
TAG = "e1" if SEED == 20261118 else f"e1seed{SEED}"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", f"{TAG}_sim")


def layout():
    """Stop positions: gaps U{300..600} m from a fixed seed, last stop at LINE_M; no stop within 80 m of a
    signal stop line (the gap is redrawn)."""
    rng = np.random.default_rng(SEED)
    stops = [0]
    while True:
        g = int(rng.integers(300, 601))
        p = stops[-1] + g
        if p > LINE_M - 300:
            break
        if any(abs(p - x) < 80 for x, *_ in SIGNALS):
            continue
        stops.append(p)
    stops.append(LINE_M)
    sig_off = rng.uniform(0, 1, len(SIGNALS))        # offset as a share of the cycle
    return np.array(stops), sig_off


STOPS, SIG_OFF = layout()
BASE = np.zeros(LINE_M + 1)
for a, b, v in SECTIONS:
    BASE[a:b + 1] = v


def _leg(vc, r, r2, stop_end=True):
    """Seconds per metre for metres r..r2-1, from rest at r, cruise cap vc (indexed by absolute metre)."""
    s = np.arange(r, r2 + 1)
    v = np.minimum(vc[r:r2 + 1], np.sqrt(2 * ACC * (s - r)))
    if stop_end:
        v = np.minimum(v, np.sqrt(2 * DEC * (r2 - s)))
    return 2.0 / np.maximum(v[:-1] + v[1:], 1.0)   # a 1 m hop between two rest points takes 2 s


def trip(rng, t0, peak, day_speed, day_queue):
    """Arrival time A[i] at every metre boundary (absolute seconds) and wait W[i] there."""
    vc = BASE * day_speed * float(np.clip(rng.normal(1, 0.08), 0.75, 1.25))
    rests = {int(p): float(rng.gamma(4.0, 5.0)) for p in STOPS[1:-1]}
    rests[LINE_M] = 0.0
    if peak:
        vc = vc * 0.9
        vc[QUEUE[0]:QUEUE[1] + 1] = np.minimum(vc[QUEUE[0]:QUEUE[1] + 1], rng.uniform(2, 5) / day_queue)
        for _ in range(rng.poisson(1.5 * day_queue)):
            p = int(rng.integers(QUEUE[0] + 1, QUEUE[1]))
            rests[p] = rests.get(p, 0.0) + float(rng.exponential(15.0))
    mand = sorted(rests)
    sigs = []
    for (x, C, rho, rho_pk), off in zip(SIGNALS, SIG_OFF):
        q = min(int(round(rng.exponential(6.0))), 40)
        sigs.append((x - q, C, rho_pk if peak else rho, off * C))
    A = np.zeros(LINE_M + 1)
    W = np.zeros(LINE_M + 1)
    r, tr = 0, t0                     # last rest point and departure time from it
    A[0] = t0
    si = 0
    for m in mand:
        while True:
            dt = _leg(vc, r, m)
            cum = np.concatenate([[0.0], np.cumsum(dt)])
            red = None
            while si < len(sigs) and sigs[si][0] <= m:
                xs, C, rho, off = sigs[si]
                if xs <= r:
                    si += 1
                    continue
                ph = (tr + cum[xs - r] - off) % C
                si += 1
                if ph < rho * C and xs < m:
                    red = (xs, C, rho, off)
                    break
            if red is None:
                A[r + 1:m + 1] = tr + cum[1:]
                W[m] = rests[m]
                r, tr = m, A[m] + W[m]
                break
            xs, C, rho, off = red
            dt = _leg(vc, r, xs)
            A[r + 1:xs + 1] = tr + np.cumsum(dt)
            ph = (A[xs] - off) % C
            W[xs] += max(rho * C - ph, 1.0) if ph < rho * C else 1.0
            r, tr = xs, A[xs] + W[xs]
    return A, W


def pos_at(A, W, t):
    """Position at times t (within the trip)."""
    i = np.clip(np.searchsorted(A, t, side="right") - 1, 0, LINE_M - 1)
    dep = A[i] + W[i]
    frac = np.clip((t - dep) / np.maximum(A[i + 1] - dep, 1e-9), 0.0, 1.0)
    return np.where(t <= dep, i.astype(float), i + frac)


def sim_day(d):
    rng = np.random.default_rng([SEED, d])
    day_speed = float(rng.normal(1, 0.03))
    day_queue = float(rng.lognormal(0, 0.3))
    deps = []
    t = 5 * 3600.0
    while t < 23.5 * 3600:
        deps.append(t + rng.uniform(-60, 60))
        t += HEADWAY_MIN[int(t // 3600)] * 60.0
    polls = {}
    for tau in TAUS:
        n = int(20 * 3600 / (tau * 0.9)) + 10
        pt = 4.9 * 3600 + rng.uniform(0, tau) + np.cumsum(tau * rng.uniform(0.9, 1.1, n))
        polls[tau] = pt[pt < 24.8 * 3600]
    out = {"trips": [], "truth10": [], "entry10": [], "ev": []}
    rep = {tau: [] for tau in TAUS}
    for k, t0 in enumerate(deps):
        h = int(t0 // 3600)
        cls = 1 if h in PEAK_H else 2 if h in EVE_H else 0
        A, W = trip(rng, t0, cls == 1, day_speed, day_queue)
        per_m = (A[1:] - A[:-1] - W[:-1]) + W[1:]
        per_m[-1] -= W[-1]
        out["truth10"].append(per_m.reshape(-1, 10).sum(1).astype(np.float32))
        out["entry10"].append((A[:-1:10] // 3600).astype(np.int8))
        out["trips"].append((d, k, t0, A[-1], cls, h))
        ev_s = np.arange(100, LINE_M, 100)
        out["ev"].append(np.column_stack([np.full(len(ev_s), k), A[ev_s], ev_s]))
        phi = rng.uniform(0, 40)
        for tau in TAUS:
            pt = polls[tau]
            a, b = np.searchsorted(pt, t0, side="right"), np.searchsorted(pt, A[-1], side="left")
            if tau == 20:
                # polls up to 45 s after arrival are kept (position NaN) so that the delayed columns below
                # cover the whole trip: a delayed position is valid when its own instant is inside the trip
                b = np.searchsorted(pt, A[-1] + 45.0, side="left")
            tt = pt[a:b]
            inside = lambda x: (x > t0) & (x < A[-1])
            at = lambda x: np.where(inside(x), pos_at(A, W, np.clip(x, t0, A[-1])), np.nan)
            cols = [np.full(len(tt), k), np.arange(a, b), tt, at(tt)]
            if tau == 20:
                for lag in (5.0, 10.0):
                    cols.append(at(tt - lag))
                cols.append(at(tt - ((tt - phi) % 40.0)))
            rep[tau].append(np.column_stack(cols))
    res = {"trips": np.array(out["trips"]), "truth10": np.stack(out["truth10"]), "entry10": np.stack(out["entry10"]),
           "ev": np.concatenate(out["ev"]), "day": (d, day_speed, day_queue)}
    for tau in TAUS:
        res[f"rep{tau}"] = np.concatenate(rep[tau])
        res[f"polls{tau}"] = polls[tau]
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    with Pool(16) as p:
        days = p.map(sim_day, range(DAYS), chunksize=2)
    off = np.cumsum([0] + [len(x["trips"]) for x in days])
    trips = np.concatenate([x["trips"] for x in days])
    np.save(f"{OUT}/trips.npy", trips)                       # day, k, t0, t_end, class, dep hour
    np.save(f"{OUT}/truth10.npy", np.concatenate([x["truth10"] for x in days]))
    np.save(f"{OUT}/entry10.npy", np.concatenate([x["entry10"] for x in days]))
    np.save(f"{OUT}/days.npy", np.array([x["day"] for x in days]))
    ev = np.concatenate([np.column_stack([x["ev"][:, 0] + o, x["ev"][:, 1:]]) for x, o in zip(days, off)])
    np.save(f"{OUT}/events.npy", ev)
    for tau in TAUS:
        r = np.concatenate([np.column_stack([np.full(len(x[f"rep{tau}"]), i), x[f"rep{tau}"][:, 0] + o, x[f"rep{tau}"][:, 1:]])
                            for i, (x, o) in enumerate(zip(days, off))])
        np.save(f"{OUT}/rep{tau}.npy", r)                    # day, trip, poll idx, t, s [, s_lag5, s_lag10, s_stale]
        np.save(f"{OUT}/polls{tau}.npy", np.array([len(x[f"polls{tau}"]) for x in days]))
        iv = np.concatenate([np.diff(x[f"polls{tau}"]) for x in days])
        print(tau, "reports", len(r), "mean poll interval", iv.mean(), flush=True)
    meta = {"seed": SEED, "days": DAYS, "line_m": LINE_M, "acc": ACC, "dec": DEC, "taus": TAUS, "stops": STOPS.tolist(),
            "signals": SIGNALS, "signal_offsets_share": SIG_OFF.tolist(), "queue": QUEUE, "sections": SECTIONS,
            "headway_min": HEADWAY_MIN, "peak_h": PEAK_H, "eve_h": EVE_H, "n_trips": int(len(trips)),
            "trips_per_class": {str(c): int((trips[:, 4] == c).sum()) for c in (0, 1, 2)},
            "mean_trip_s": float((trips[:, 3] - trips[:, 2]).mean()), "sim_seconds": round(time.time() - t, 1)}
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    print(json.dumps(meta)[:1500])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        r = sim_day(0)
        tr = r["trips"]
        print(len(tr), "trips; mean duration", (tr[:, 3] - tr[:, 2]).mean(), "truth sum == duration:",
              np.abs(r["truth10"].sum(1) - (tr[:, 3] - tr[:, 2])).max())
        print("stops", STOPS.tolist())
    else:
        main()
