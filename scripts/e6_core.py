"""E6 core: dense reference (truth) and the estimators on a subsample of it. Everything works per pattern on the
package's placement of the 1 Hz fixes (s_m along the pattern), so truth and estimates share the map matching."""
import numpy as np, polars as pl

GAP = 5  # seconds: a longer hole in a vehicle's 1 Hz record splits the journey


class Pattern:
    """Dense per-second positions of every journey piece of one pattern, on a segment grid."""

    def __init__(self, placed: pl.DataFrame, edges: np.ndarray, t_lo=None, t_hi=None):
        d = placed.filter(pl.col("count")).with_columns(pl.col("ts").dt.epoch("s").alias("t")).sort("jkey", "t")
        if t_lo is not None:
            d = d.filter((pl.col("t") >= t_lo) & (pl.col("t") < t_hi))
        self.edges = edges; self.K = len(edges) - 1
        T, S, J = [], [], []
        self.n_raw = d.height; self.n_fill = 0; pid = 0
        for (_,), g in d.group_by(["jkey"], maintain_order=True):
            t = g["t"].to_numpy(); s = g["s_m"].to_numpy().astype(np.float64)
            cut = np.where(np.diff(t) > GAP)[0] + 1
            for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)]):
                if b - a < 30:
                    continue
                tt = np.arange(t[a], t[b - 1] + 1)
                ss = np.interp(tt, t[a:b], s[a:b])
                self.n_fill += len(tt) - (b - a)
                T.append(tt); S.append(ss); J.append(np.full(len(tt), pid)); pid += 1
        self.T = np.concatenate(T) if T else np.zeros(0, np.int64); self.S = np.concatenate(S) if S else np.zeros(0)
        self.J = np.concatenate(J) if J else np.zeros(0, np.int64); self.nj = pid
        self.k = np.clip(np.searchsorted(edges, self.S, side="right") - 1, 0, self.K - 1)
        self.inside = (self.S >= edges[0]) & (self.S < edges[-1])
        # per piece x segment seconds (truth per passage), and crossing matrix
        smin = np.full(pid, np.inf); smax = np.full(pid, -np.inf)
        np.minimum.at(smin, self.J, self.S); np.maximum.at(smax, self.J, self.S)
        self.cross = (smin[:, None] < edges[None, :-1]) & (smax[:, None] > edges[None, 1:])   # piece x seg
        self.P = self.cross.sum(0).astype(float)
        self.sec = np.zeros((pid, self.K)); np.add.at(self.sec, (self.J[self.inside], self.k[self.inside]), 1.0)
        self.A = self.sec.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.truth = np.where(self.P > 0, self.A / self.P, np.nan)

    def polls(self, tau: float, phase: float):
        """Boolean mask of the dense rows that fall on the poll clock (integer seconds floor(phase + j tau))."""
        if self.T.size == 0:
            return np.zeros(0, bool)
        t0 = self.T.min() - (self.T.min() % 3600)
        j = np.arange(0, int((self.T.max() - t0) / tau) + 2)
        q = np.unique(np.floor(t0 + phase + j * tau).astype(np.int64))
        return np.isin(self.T, q)

    def count(self, m, tau, S=None):
        """tau x reports per segment (not yet divided by passages)."""
        k = self.k if S is None else np.clip(np.searchsorted(self.edges, S, side="right") - 1, 0, self.K - 1)
        ins = self.inside if S is None else (S >= self.edges[0]) & (S < self.edges[-1])
        mm = m & ins
        return tau * np.bincount(k[mm], minlength=self.K).astype(float)

    def interp(self, m, S=None, track=None):
        """Linear interpolation between successive reports of a track: seconds allocated to each segment."""
        S = self.S if S is None else S
        tr = self.J if track is None else track
        idx = np.where(m)[0]
        o = np.lexsort((self.T[idx], tr[idx])); idx = idx[o]
        t, s, j = self.T[idx], S[idx], tr[idx]
        ok = (j[1:] == j[:-1]) & (t[1:] - t[:-1] <= 300)
        dt = (t[1:] - t[:-1])[ok].astype(float); a0 = s[:-1][ok]; b0 = s[1:][ok]
        a = np.minimum(a0, b0); b = np.maximum(a0, b0)
        return alloc(a, b, dt, self.edges)


def alloc(a, b, dt, edges):
    """Spread dt uniformly in distance over [a, b] for each pair; return seconds per segment."""
    K = len(edges) - 1
    out = np.zeros(K)
    still = (b - a) < 0.5
    if still.any():
        k = np.searchsorted(edges, a[still], side="right") - 1
        ok = (k >= 0) & (k < K)
        out += np.bincount(k[ok], weights=dt[still][ok], minlength=K)
    a, b, dt = a[~still], b[~still], dt[~still]
    if len(a):
        w = dt / (b - a)
        oa = np.argsort(a); ob = np.argsort(b)
        sa, sb = a[oa], b[ob]
        cw_a = np.r_[0, np.cumsum(w[oa])]; cw_b = np.r_[0, np.cumsum(w[ob])]
        caw_a = np.r_[0, np.cumsum((a * w)[oa])]; caw_b = np.r_[0, np.cumsum((a * w)[ob])]
        cdt_b = np.r_[0, np.cumsum(dt[ob])]
        ia = np.searchsorted(sa, edges, side="left"); ib = np.searchsorted(sb, edges, side="right")
        G = cdt_b[ib] + edges * (cw_a[ia] - cw_b[ib]) - (caw_a[ia] - caw_b[ib])
        out += np.diff(G)
    return out


def link_crossings(P: "Pattern", mids: np.ndarray):
    """(link index, time) of every crossing of the link mid-points by a journey piece (true passages)."""
    li, tt = [], []
    if P.T.size == 0:
        return np.zeros(0, int), np.zeros(0, np.int64)
    b = np.r_[0, np.where(np.diff(P.J) != 0)[0] + 1, len(P.J)]
    for a, e in zip(b[:-1], b[1:]):
        rm = np.maximum.accumulate(P.S[a:e])
        i = np.searchsorted(rm, mids, side="left")
        okk = (i > 0) & (i < e - a)
        li.append(np.where(okk)[0]); tt.append(P.T[a:e][i[okk]])
    return np.concatenate(li), np.concatenate(tt)


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return np.nan
    ra = np.argsort(np.argsort(a[m])); rb = np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])
