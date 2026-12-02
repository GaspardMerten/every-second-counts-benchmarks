"""E8 test C: the procedure on the Brussels data (no truth: repeatability between halves of the days).
Per line and direction (display pattern, 30 m base grid, the platform's exclusions and passages): reports and
passages per day for the evening peak 16-19 h, the evening 20-24 h and the first runs 5-7 h.
Outputs out/e8/stib_seg.parquet (merged segments, all days), stib_half.parquet (odd/even test), stib_base.parquet
(base segments with both references), stib_lines.parquet."""
import sys, os, zlib, numpy as np, polars as pl
sys.path.insert(0, "scripts")
from e2_lib import *
import e8_trust as T
PM, EVE, FIRST_ = (16, 19), (20, 24), (5, 7)
LINES10 = ["55", "81", "7", "92", "4", "25", "71", "95", "87", "48"]


def per_day(an, d, dd, ks):
    est = an.estimate(d, W=np.eye(len(dd.days)))
    h = dd.cols[dd.hour_cols]
    out = {}
    for nm, (a, z) in (("pm", PM), ("eve", EVE), ("first", FIRST_)):
        sel = dd.hour_cols[(h >= a) & (h < z)]
        out[nm] = (np.nan_to_num(est["obs"][:, sel][:, :, ks].sum(1)), np.nan_to_num(est["passages"][:, sel][:, :, ks].sum(1)))
    return out


def run(line):
    rng = np.random.default_rng([8, zlib.crc32(str(line).encode())])   # one generator per line: the halves do not depend on which worker ran the line
    try:
        L = Line(line)
    except Exception as e:
        print(line, "FAILED", repr(e)[:200]); return None
    tau = L.tick; seg, half, base, lines = [], [], [], []
    for d, dd in L.an.dirs.items():
        if len(dd.days) < 10: continue
        ks, x0, ln, zone = display(dd)
        K = len(ks); stop = zone == "stop"; link = dd.seg_link[ks]
        grp = np.cumsum(np.r_[0, (stop[1:] != stop[:-1]) | ((link[1:] != link[:-1]) & ~stop[1:])])
        grp[~keep_mask(zone)] = -1                       # departure terminus zone: masked
        pdz = per_day(L.an, d, dd, ks); D = len(dd.days)
        Npm, Ppm = pdz["pm"]; Nev, Pev = pdz["eve"]; Nf, Pf = pdz["first"]
        run_ = ~stop & (grp >= 0)
        phi = {}
        for nm, (N_, P_) in pdz.items():
            phi[nm] = (T.dispersion(N_[:, run_], P_[:, run_], tau), T.dispersion(N_[:, stop & (grp >= 0)], P_[:, stop & (grp >= 0)], tau))
        def phv(pr, ps):                                  # per base segment: running or stop-zone dispersion, never below 1
            return np.where(stop, max(1.0, np.nan_to_num(ps, nan=1.0)), max(1.0, np.nan_to_num(pr, nan=1.0)))
        ph = lambda nm: phv(*phi[nm])
        lines.append({"line": line, "mode": L.mode, "dir": d, "days": D, "K": K, "km": float(ln.sum() / 1000), "P_pm": float(np.median(Ppm.sum(0))), "P_eve": float(np.median(Pev.sum(0))), "P_first": float(np.median(Pf.sum(0))),
                      **{f"phi_{nm}_run": phi[nm][0] for nm in phi}, **{f"phi_{nm}_stop": phi[nm][1] for nm in phi}})
        tot = lambda N_, P_: (N_.sum(0), P_.sum(0))
        with np.errstate(all="ignore"):
            t = {nm: tau * tot(*pdz[nm])[0] / tot(*pdz[nm])[1] for nm in pdz}
        base.append(pl.DataFrame({"line": line, "mode": L.mode, "dir": d, "k": np.arange(K), "x0": x0, "len_m": ln, "stop": stop, "masked": grp < 0,
                                  **{f"N_{nm}": tot(*pdz[nm])[0] for nm in pdz}, **{f"P_{nm}": tot(*pdz[nm])[1] for nm in pdz}, **{f"t_{nm}": t[nm] for nm in pdz},
                                  **{f"se_{nm}": T.se_time(*tot(*pdz[nm]), tau, ph(nm)) for nm in pdz}}))
        # all days: lost time pm - evening, and pm - first runs; time per vehicle at 20 % and 10 %
        jobs = [("lost_eve", "lost", None, ("pm", "eve")), ("lost_first", "lost", None, ("pm", "first")), ("time20", "time", 0.2, ("pm",)), ("time10", "time", 0.1, ("pm",))]
        for nm, mode, tg, per in jobs:
            NN = np.stack([tot(*pdz[p])[0] for p in per]); PP = np.stack([tot(*pdz[p])[1] for p in per])
            for kind in ("phi", "none", "days"):
                use_phi = kind != "none"
                mg = T.merge(NN, PP, ln, grp, tau, mode, tg, phi=np.stack([ph(p) if kind == "phi" else np.ones(K) for p in per]),
                             days=(np.stack([pdz[p][0] for p in per]), np.stack([pdz[p][1] for p in per])) if kind == "days" else None)
                seg.append(pl.DataFrame({"line": line, "mode": L.mode, "dir": d, "job": nm, "phi_used": use_phi, "kind": kind, "i": np.arange(len(mg.start)), "start": mg.start, "stop_": mg.stop, "x0": x0[mg.start],
                                         "len_m": mg.length, "trust": mg.trust, "stopzone": stop[mg.start], "masked": grp[mg.start] < 0,
                                         "t0": mg.time[0], "se0": mg.se[0], "t1": mg.time[-1], "se1": mg.se[-1], "N0": mg.N[0], "P0": mg.P[0]}))
        # halves: partition, phi and prediction from half A; value on A and on B
        for r in range(6):
            perm = rng.permutation(D); A, B = perm[: D // 2], perm[D // 2: 2 * (D // 2)]
            for nm, mode, tg, per in jobs:
                NA = np.stack([pdz[p][0][A].sum(0) for p in per]); PA = np.stack([pdz[p][1][A].sum(0) for p in per])
                NB = np.stack([pdz[p][0][B].sum(0) for p in per]); PB = np.stack([pdz[p][1][B].sum(0) for p in per])
                sz = stop & (grp >= 0)
                phA = np.stack([phv(T.dispersion(pdz[p][0][A][:, run_], pdz[p][1][A][:, run_], tau), T.dispersion(pdz[p][0][A][:, sz], pdz[p][1][A][:, sz], tau)) for p in per])
                dA = (np.stack([pdz[p][0][A] for p in per]), np.stack([pdz[p][1][A] for p in per]))
                for variant in ("adaptive", "adaptive_days", "fixed30", "fixed30_days"):
                    mg = None
                    if variant == "adaptive":
                        mg = T.merge(NA, PA, ln, grp, tau, mode, tg, phi=phA); lab = mg.lab; trust = mg.trust
                    elif variant == "adaptive_days":
                        mg = T.merge(NA, PA, ln, grp, tau, mode, tg, days=dA); lab = mg.lab; trust = mg.trust
                    elif variant == "fixed30_days":                   # the fixed grid with day-clustered errors: every segment its own group
                        mg = T.merge(NA, PA, ln, np.where(grp >= 0, np.arange(K), -1), tau, mode, tg, days=dA); lab = mg.lab; trust = np.zeros(K, int)
                    else:
                        lab = np.arange(K); trust = np.zeros(K, int)
                    M = lab.max() + 1; lnm = np.bincount(lab, weights=ln, minlength=M); cnt = np.bincount(lab, minlength=M)
                    okb = (grp >= 0) & np.all(PA > 0, 0) & np.all(PB > 0, 0)
                    keep = np.bincount(lab, weights=~okb, minlength=M) == 0
                    def val(N_, P_):
                        with np.errstate(all="ignore"):
                            tt = [np.bincount(lab, weights=np.where(okb, tau * N_[i] / P_[i], 0), minlength=M) for i in range(len(per))]
                            n = [np.bincount(lab, weights=N_[i], minlength=M) for i in range(len(per))]; p = [np.bincount(lab, weights=P_[i] * ln, minlength=M) / lnm for i in range(len(per))]
                            se = [T.se_time(n[i], p[i], tau, np.bincount(lab, weights=phA[i], minlength=M) / cnt) for i in range(len(per))]
                        return tt, se
                    tA, sA = val(NA, PA); tB, sB = val(NB, PB)
                    if mode == "lost":
                        vA = (tA[0] - tA[1]) * 30 / lnm; vB = (tB[0] - tB[1]) * 30 / lnm
                        pA = np.sqrt(sA[0] ** 2 + sA[1] ** 2) * 30 / lnm; pB = np.sqrt(sB[0] ** 2 + sB[1] ** 2) * 30 / lnm
                    else:
                        with np.errstate(all="ignore"):
                            mean = (tA[0] + tB[0]) / 2; vA = tA[0] / mean; vB = tB[0] / mean; pA = sA[0] / tA[0]; pB = sB[0] / tB[0]
                    if mg is not None and variant.endswith("days"):   # prediction of the day-clustered error, from half A
                        with np.errstate(all="ignore"):
                            pA = np.sqrt((mg.se[:2] ** 2).sum(0)) * 30 / lnm if mode == "lost" else mg.se[0] / mg.time[0]
                    half.append(pl.DataFrame({"line": line, "mode": L.mode, "dir": d, "job": nm, "variant": variant, "rep": r, "len_m": lnm[keep], "trust": trust[keep],
                                              "stopzone": (np.bincount(lab, weights=stop, minlength=M) > 0)[keep], "vA": vA[keep], "vB": vB[keep], "pA": pA[keep], "pB": pB[keep]}))
    cat = lambda x: pl.concat(x, how="vertical_relaxed") if x else None
    print(line, "ok", flush=True)
    return cat(seg), cat(half), cat(base), pl.DataFrame(lines)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ten"
    ls = LINES10 if which == "ten" else lines_all() if which == "all" else sys.argv[1:]
    from multiprocessing import Pool
    with Pool(5) as pool:
        out = [o for o in pool.map(run, ls) if o is not None and o[0] is not None]
    tagn = "" if which != "all" else "_all"
    for i, nm in enumerate(["seg", "half", "base", "lines"]):
        pl.concat([o[i] for o in out], how="diagonal_relaxed").write_parquet(f"out/e8/stib{tagn}_{nm}.parquet")
    print(pl.concat([o[3] for o in out], how="diagonal_relaxed"))
