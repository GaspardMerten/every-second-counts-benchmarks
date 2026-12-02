"""E17.6: merging for LOST TIME on Brussels (ten lines): the paper's rule (one neighbour after the next, remainder joins the
group before it, which becomes 'not read' if that takes it over the target) against
  leave : the remainder is left as its own group, not read; the closed group stays read
  back  : the paper's rule run from the other end of the route
  best  : the division with the most read groups (dynamic programming over each run; ties: more read length)
Thirds of the days: division chosen on A (error from the days), values on B and C, which played no part.
Also all 69 days: share of the between-stop length read. Output out/e17/merge.parquet."""
import sys, zlib, numpy as np, polars as pl
sys.path.insert(0, "scripts")
from e2_lib import *
import e8_trust as T
from e8_stib import per_day, LINES10
PER = ("pm", "eve")


def make_crit(N, P, L, tau, days, target=T.LOST_TARGET):
    Nd, Pd = days; D = Nd.shape[1]
    with np.errstate(all="ignore"):
        R = np.where(P[:, None, :] > 0, tau * (Nd - (N / P)[:, None, :] * Pd) / P[:, None, :], 0.0)
    C = np.concatenate([np.zeros(R.shape[:2] + (1,)), np.cumsum(R, 2)], 2); kD = D / (D - 1.0)
    def err(a, b):
        n, p, _ = T._agg(N, P, L, a, b, tau)
        if np.any(p <= 0): return np.inf
        se = np.maximum(np.array([T.se_time(n[i], p[i], tau) for i in range(2)]), np.sqrt(kD * ((C[:, :, b] - C[:, :, a]) ** 2).sum(1)))
        return float(np.sqrt((se ** 2).sum()) * T.REF_LEN / L[a:b].sum())
    return err


def divide(err, group, K, rule, target=T.LOST_TARGET, af=T.ALONE_FACTOR):
    """Returns label per base segment and read flag per label; n_unread = groups closed as read then lost to the remainder."""
    lab = np.zeros(K, int); read = []; unread_by_rem = 0; lost_len = 0
    def add(a, b, r):
        lab[a:b] = len(read); read.append(r)
    cuts = np.r_[0, np.where(group[1:] != group[:-1])[0] + 1, K]
    for g0, g1 in zip(cuts[:-1], cuts[1:]):
        if group[g0] < 0:
            for k in range(g0, g1): add(k, k + 1, False)
            continue
        alone = np.array([err(k, k + 1) <= af * target for k in range(g0, g1)]); k = g0
        while k < g1:
            if alone[k - g0]:
                add(k, k + 1, True); k += 1; continue
            r1 = k
            while r1 < g1 and not alone[r1 - g0]: r1 += 1
            if rule == "best":
                n = r1 - k; best = [(0, 0.0, None)] * (n + 1)          # (read groups, read length, back pointer)
                for b in range(1, n + 1):
                    cand = (best[b - 1][0], best[b - 1][1], (b - 1, False))
                    for a in range(b - 2, -1, -1):
                        if err(k + a, k + b) <= target:
                            c2 = (best[a][0] + 1, best[a][1] + (b - a), (a, True))
                            if c2[:2] > cand[:2]: cand = c2
                    best[b] = cand
                b = n; parts = []
                while b > 0:
                    a, r = best[b][2]; parts.append((k + a, k + b, r)); b = a
                for a, b, r in reversed(parts): add(a, b, r)
            else:
                first = len(read); a = k
                while a < r1:
                    b = a + 2 if a + 2 <= r1 else r1
                    while b < r1 and err(a, b) > target: b += 1
                    if b - a >= 2 and err(a, b) <= target:
                        add(a, b, True)
                    elif len(read) > first and rule == "paper":
                        a0 = int(np.flatnonzero(lab[:a] == len(read) - 1)[0]); lab[a:b] = len(read) - 1
                        if err(a0, b) > target:
                            if read[-1]: unread_by_rem += 1
                            read[-1] = False
                    else:
                        add(a, b, False)
                    a = b
            k = r1
    return lab, np.array(read), unread_by_rem


def vals(pdz, idx, lab, M, lnm, tau):
    t = []
    for p in PER:
        N, P = pdz[p][0][idx].sum(0), pdz[p][1][idx].sum(0)
        with np.errstate(all="ignore"):
            t.append(np.bincount(lab, weights=np.where(P > 0, tau * N / P, np.nan), minlength=M))
    return (t[0] - t[1]) * 30 / lnm


def run(line):
    rng = np.random.default_rng([17, zlib.crc32(str(line).encode())]); L = Line(line); tau = L.tick; out = []
    for d, dd in L.an.dirs.items():
        if len(dd.days) < 30: continue
        ks, x0, ln, zone = display(dd); K = len(ks); stop = zone == "stop"; link = dd.seg_link[ks]
        grp = np.cumsum(np.r_[0, (stop[1:] != stop[:-1]) | ((link[1:] != link[:-1]) & ~stop[1:])]); grp[~keep_mask(zone)] = -1
        pdz = per_day(L.an, d, dd, ks); D = len(dd.days)
        designs = [("all", (np.arange(D),))] + [(f"third{r}", None) for r in range(4)]
        for des, parts in designs:
            if parts is None:
                perm = rng.permutation(D); parts = (perm[: D // 3], perm[D // 3: 2 * (D // 3)], perm[2 * (D // 3): 3 * (D // 3)])
            A = parts[0]
            NA = np.stack([pdz[p][0][A].sum(0) for p in PER]); PA = np.stack([pdz[p][1][A].sum(0) for p in PER])
            dA = (np.stack([pdz[p][0][A] for p in PER]), np.stack([pdz[p][1][A] for p in PER]))
            okb = (grp >= 0) & np.all([pdz[p][1][x].sum(0) > 0 for p in PER for x in parts], 0)
            for rule in ("paper", "leave", "back", "best"):
                if rule == "back":
                    rv = slice(None, None, -1); e = make_crit(NA[:, rv], PA[:, rv], ln[rv], tau, (dA[0][:, :, rv], dA[1][:, :, rv]))
                    lab, read, nu = divide(e, grp[rv], K, "paper"); lab = lab[rv]
                    err = make_crit(NA, PA, ln, tau, dA)
                else:
                    err = make_crit(NA, PA, ln, tau, dA); lab, read, nu = divide(err, grp, K, rule)
                M = lab.max() + 1; lnm = np.bincount(lab, weights=ln, minlength=M); nb = np.bincount(lab, minlength=M)
                keep = np.bincount(lab, weights=~okb, minlength=M) == 0
                first = np.array([np.flatnonzero(lab == i)[0] for i in range(M)])
                ann = np.array([err(first[i], first[i] + nb[i]) for i in range(M)])
                cols = {"line": line, "dir": d, "design": des, "rule": rule, "len_m": lnm[keep], "nb": nb[keep], "read": read[keep], "stopzone": stop[first][keep], "ann": ann[keep], "unread_by_rem": nu}
                for nm, idx in zip("ABC", parts): cols["v" + nm] = vals(pdz, idx, lab, M, lnm, tau)[keep]
                out.append(pl.DataFrame(cols))
    print(line, "ok", flush=True)
    return pl.concat(out, how="diagonal_relaxed")


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(5) as pool:
        o = pool.map(run, sys.argv[1:] or LINES10, chunksize=1)
    pl.concat(o, how="diagonal_relaxed").write_parquet("out/e17/merge.parquet" if len(o) > 2 else "out/e17/merge_test.parquet")
