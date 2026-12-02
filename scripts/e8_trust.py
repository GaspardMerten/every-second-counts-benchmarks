"""E8: how fine can a sparse feed be read, and when to trust it. Standalone prototype (not in the package).

Inputs are what the count estimator already produces on a fine base grid of one direction of a line:
reports N_k and passages P_k per base segment (per period), the poll interval tau, the base lengths, and a
group label that says which neighbours may be merged (same link, same zone, not masked).

Rules (defaults in capitals):
  predicted variance of one passage's tau x count, without vehicle identifiers:
      v(f) = tau^2 f (1 - f)         for f = N / P <= F_SWITCH (count of a passage is 0 or 1: exact)
      v(f) = tau^2 PLATEAU           above (crossings straddle the interval; E[f(1-f)] of the fractional part)
      with f taken as (N + 1) / (P + 2) inside v, so that a segment without reports does not get a zero variance
  predicted standard error of the time per vehicle of a (merged) segment:  se = sqrt(phi v(f) / P)
      phi = dispersion of the feed against interval sampling (1 unless estimated from days, see dispersion()).
  time criterion:      se / (tau f) <= REL_TARGET (0.20)                         [1/sqrt(N) when f is small]
  lost-time criterion: sqrt(se_peak^2 + se_ref^2) x REF_LEN / length <= LOST_TARGET seconds per REF_LEN
  with at least MIN_DAYS days, the standard error can instead be taken from the days themselves (merge(days=...)):
      the day-clustered standard error of the ratio estimator, never below the formula with phi = 1. It then covers
      repeated positions, dependence inside a day and real change from day to day, also when these are correlated
      along the line, and the error is that of the typical day and not of the passages observed.
  floor: no segment shorter than floor_m (position accuracy of the feed; see length_floor()).
  merging: base segments that meet the criterion alone, at ALONE_FACTOR x target (a margin against keeping a
      segment because its count happened to be high), are kept; the runs between them are merged left to right
      until the criterion is met; the remainder of a run joins the group before it only if that group still meets
      the criterion, otherwise it stays apart and is marked; a run that cannot meet the criterion even as a whole is
      kept whole and marked.
  trust: 0 = base segment meets the target, 1 = merged to meet the target, 2 = cannot meet the target.
"""
from dataclasses import dataclass
import numpy as np

F_SWITCH = 0.5
PLATEAU = 0.25
REL_TARGET = 0.20
LOST_TARGET = 1.0      # seconds per vehicle per REF_LEN
REF_LEN = 30.0
ALONE_FACTOR = 0.7
MIN_DAYS = 10


def v_passage(f, tau, plateau=PLATEAU, f_switch=F_SWITCH):
    f = np.asarray(f, float)
    return tau ** 2 * np.where(f <= f_switch, f * (1 - f), np.maximum(plateau, 0.0) + 0 * f)


def se_time(N, P, tau, phi=1.0, plateau=PLATEAU):
    """Predicted standard error (s) of tau N / P."""
    N = np.asarray(N, float); P = np.asarray(P, float)
    with np.errstate(all="ignore"):
        f = np.where(P > 0, (N + 1.0) / (P + 2.0), np.nan)     # add-one: a segment with no report has no zero variance
        return np.sqrt(phi * v_passage(f, tau, plateau) / P)


def rel_time(N, P, tau, phi=1.0, plateau=PLATEAU):
    with np.errstate(all="ignore"):
        return se_time(N, P, tau, phi, plateau) / (tau * np.asarray(N, float) / np.asarray(P, float))


@dataclass
class Merged:
    start: np.ndarray      # first base index of each merged segment
    stop: np.ndarray       # one past the last
    trust: np.ndarray      # 0, 1, 2
    length: np.ndarray
    N: np.ndarray          # (n_periods, n_merged) reports
    P: np.ndarray          # (n_periods, n_merged) passages (length-weighted mean of the base passages)
    time: np.ndarray       # (n_periods, n_merged) seconds per vehicle = sum of the base estimates
    se: np.ndarray         # (n_periods, n_merged) predicted
    lab: np.ndarray        # base index -> merged index


def _agg(N, P, L, a, b, tau):
    """Reports, passages, time of base[a:b] for every period (rows)."""
    n = N[:, a:b].sum(1)
    w = L[a:b] / L[a:b].sum()
    p = (P[:, a:b] * w).sum(1)
    with np.errstate(all="ignore"):
        t = tau * np.where(P[:, a:b] > 0, N[:, a:b] / P[:, a:b], np.nan).sum(1)
    return n, p, t


def merge(N, P, L, group, tau, mode="time", target=None, phi=1.0, floor_m=0.0, plateau=PLATEAU, alone_factor=None, days=None):
    """N, P: (n_periods, K) or (K,). mode 'time': every period must meet the relative target.
    mode 'lost': periods 0 (peak) and 1 (reference), absolute target per REF_LEN.
    days: optional (Nd, Pd), each (n_periods, D, K) with N = Nd.sum(1), P = Pd.sum(1): day-clustered standard errors."""
    alone_factor = ALONE_FACTOR if alone_factor is None else alone_factor
    N = np.atleast_2d(np.asarray(N, float)); P = np.atleast_2d(np.asarray(P, float)); L = np.asarray(L, float)
    K = N.shape[1]
    target = (REL_TARGET if mode == "time" else LOST_TARGET) if target is None else target
    phi = np.asarray(phi, float)                     # scalar, one per period, or (n_periods, K) per base segment
    phi = np.broadcast_to(phi[:, None] if phi.ndim == 1 else phi, N.shape) if phi.ndim else np.full(N.shape, float(phi))

    C = None
    if days is not None and np.asarray(days[0]).shape[1] >= MIN_DAYS:
        Nd, Pd = (np.asarray(x, float) for x in days); D = Nd.shape[1]
        with np.errstate(all="ignore"):                  # residual of each day and base segment, in seconds per vehicle
            R = np.where(P[:, None, :] > 0, tau * (Nd - (N / P)[:, None, :] * Pd) / P[:, None, :], 0.0)
        C = np.concatenate([np.zeros(R.shape[:2] + (1,)), np.cumsum(R, 2)], 2); kD = D / (D - 1.0)

    def se_of(n, p, a, b):
        se = np.array([se_time(n[i], p[i], tau, phi[i, a:b].mean() if C is None else 1.0, plateau) for i in range(len(n))])
        if C is not None:
            se = np.maximum(se, np.sqrt(kD * ((C[:, :, b] - C[:, :, a]) ** 2).sum(1)))
        return se

    def crit(a, b, tg=None):
        n, p, _ = _agg(N, P, L, a, b, tau)
        ln = L[a:b].sum()
        if ln < floor_m or np.any(p <= 0) or np.any(n <= 0) and mode == "time":
            return False
        if tg is None and b - a == 1:                    # a base segment on its own must pass with a margin
            tg = target * alone_factor
        tg = target if tg is None else tg
        se = se_of(n, p, a, b)
        if mode == "time":
            return bool(np.all(se / (tau * n / p) <= tg))
        return bool(np.sqrt((se[:2] ** 2).sum()) * REF_LEN / ln <= tg)

    starts, stops, trust = [], [], []
    cuts = np.r_[0, np.where(group[1:] != group[:-1])[0] + 1, K]
    for g0, g1 in zip(cuts[:-1], cuts[1:]):
        if group[g0] < 0:                               # masked: kept as base segments, not trusted
            for k in range(g0, g1):
                starts.append(k); stops.append(k + 1); trust.append(2)
            continue
        alone = np.array([crit(k, k + 1) for k in range(g0, g1)])
        k = g0
        while k < g1:
            if alone[k - g0]:
                starts.append(k); stops.append(k + 1); trust.append(0); k += 1
                continue
            r1 = k
            while r1 < g1 and not alone[r1 - g0]:
                r1 += 1
            first = len(starts); a = k
            while a < r1:
                b = a + 1
                while b < r1 and not crit(a, b):
                    b += 1
                if crit(a, b):
                    starts.append(a); stops.append(b); trust.append(1)
                elif len(starts) > first and crit(starts[-1], b, target):  # remainder joins the group before it if that stays within the target
                    stops[-1] = b
                else:                                   # otherwise the remainder stays apart, not read
                    starts.append(a); stops.append(b); trust.append(2)
                a = b
            k = r1
    starts, stops, trust = np.array(starts), np.array(stops), np.array(trust)
    M = len(starts); n = np.zeros((N.shape[0], M)); p = np.zeros_like(n); t = np.zeros_like(n); ln = np.zeros(M)
    lab = np.zeros(K, int)
    for i, (a, b) in enumerate(zip(starts, stops)):
        n[:, i], p[:, i], t[:, i] = _agg(N, P, L, a, b, tau); ln[i] = L[a:b].sum(); lab[a:b] = i
    se = np.stack([se_of(n[:, i], p[:, i], a, b) for i, (a, b) in enumerate(zip(starts, stops))], 1) if M else np.zeros_like(n)
    return Merged(starts, stops, trust, ln, n, p, t, se, lab)


def dispersion(Nd, Pd, tau, plateau=PLATEAU, min_p=3):
    """phi: variance of the daily estimates around the all-days estimate, over the interval-sampling prediction.
    Nd, Pd: (days, K). Median over segments of the per-segment ratio (robust to a few segments that really change
    from day to day). It contains repeated positions (a slower effective clock), dependence between passages of a
    day and real day-to-day variation; it cannot separate them. Needs at least 4 days."""
    Nd = np.asarray(Nd, float); Pd = np.asarray(Pd, float)
    D = (Pd >= min_p).sum(0)
    with np.errstate(all="ignore"):
        Tall = tau * Nd.sum(0) / Pd.sum(0)
        f = Nd.sum(0) / Pd.sum(0)
        Td = tau * Nd / Pd
        z2 = (Td - Tall) ** 2 / (v_passage(f, tau, plateau) / Pd)
    z2 = np.where(Pd >= min_p, z2, np.nan)
    ok = (D >= 4) & np.isfinite(f) & (f > 0)
    if ok.sum() < 5:
        return np.nan
    r = np.nanmean(z2[:, ok], 0) * D[ok] / (D[ok] - 1)
    return float(np.nanmedian(r))


def length_floor(p95_position_error_m, base_m):
    """Shortest segment worth reading: twice the 95th percentile of the position error, not below the base length.
    The factor 2 is a judgement (a report must fall in the right segment far more often than not)."""
    return float(max(base_m, 2.0 * p95_position_error_m))


def line_verdict(m):
    """m: dict of per-line feed measures; missing keys are not tested. Thresholds: see out/e8_results.md.
    Returns (verdict, reasons)."""
    bad, mask = [], []
    if m.get("regular_polls", 1) < 0.9: bad.append("irregular polls")
    if m.get("presence", 1) < 0.9: bad.append("vehicles drop out of the feed between polls")
    if m.get("enroute_gap", 0) > 0.08: bad.append("more than 8 % of en-route time in gaps over 3 intervals")
    if "count_vs_interp" in m and abs(m["count_vs_interp"]) > 5.0: bad.append("pooled count and interpolation differ by more than 5 points")
    if m.get("blind", 0) > 0.5: bad.append("more than half of moving time in blind cells")
    elif m.get("blind", 0) > 0.05: mask.append("blind cells masked")
    if bad:
        return "not usable", bad
    return ("usable with masked zones", mask) if mask else ("usable", [])
