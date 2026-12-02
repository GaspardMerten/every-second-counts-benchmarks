"""E18 item 5: merging rules for lost time, Brussels, ten lines (E17.6 set-up, thirds of the days, 4 splits, + all 69 days).
  paper : the package's rule (margin 0.7 for a base segment alone; the remainder joins the group before it, which becomes
          'not read' if that takes it over the target)
  lone  : as paper, but a base segment alone is read at the target itself (margin 1.0): the lone-segment case
  combo : as paper, but when the remainder would take the group before it over the target, the remainder stays alone
          and unread and the group before it stays read (join when within the target, otherwise leave)
  combo_lone : both changes
Scores: error of the choosing days A against held-out days, sqrt((ms(A-B)+ms(A-C)-ms(B-C))/2), on the groups read
between stops; announced error on A; groups and length read. Output out/e18/merge.parquet, out/e18/merge.md."""
import os
os.makedirs("out/e18", exist_ok=True)
import sys, os, zlib, numpy as np, polars as pl
sys.path.insert(0, os.path.dirname(__file__))
from e2_lib import *
import e8_trust as T
from e8_stib import per_day, LINES10
from e17_merge import make_crit, vals, PER


def divide(err, group, K, rule, target=T.LOST_TARGET):
    af = 1.0 if rule.endswith("lone") else T.ALONE_FACTOR
    combo = rule.startswith("combo")
    mt = T.ALONE_FACTOR * target if rule == "uniform" else target   # uniform: merged groups must meet the margin too
    lab = np.zeros(K, int); read = []; kind = []; unread_by_rem = 0
    def add(a, b, r, k):
        lab[a:b] = len(read); read.append(r); kind.append(k)
    cuts = np.r_[0, np.where(group[1:] != group[:-1])[0] + 1, K]
    for g0, g1 in zip(cuts[:-1], cuts[1:]):
        if group[g0] < 0:
            for k in range(g0, g1): add(k, k + 1, False, "masked")
            continue
        e1 = np.array([err(k, k + 1) for k in range(g0, g1)])
        alone = e1 <= af * target; k = g0
        while k < g1:
            if alone[k - g0]:
                add(k, k + 1, True, "lone_band" if e1[k - g0] > T.ALONE_FACTOR * target else "alone"); k += 1; continue
            r1 = k
            while r1 < g1 and not alone[r1 - g0]: r1 += 1
            first = len(read); a = k
            while a < r1:
                b = a + 2 if a + 2 <= r1 else r1
                while b < r1 and err(a, b) > mt: b += 1
                if b - a >= 2 and err(a, b) <= mt:
                    add(a, b, True, "merged")
                elif len(read) > first:
                    a0 = int(np.flatnonzero(lab[:a] == len(read) - 1)[0])
                    if err(a0, b) <= mt:
                        lab[a:b] = len(read) - 1
                    elif combo:
                        add(a, b, False, "remainder")
                    else:
                        lab[a:b] = len(read) - 1
                        if read[-1]: unread_by_rem += 1
                        read[-1] = False
                else:
                    add(a, b, False, "unread")
                a = b
            k = r1
    return lab, np.array(read), np.array(kind), unread_by_rem


OUTF = os.environ.get("OUTF") or ("out/e18/merge.parquet" if "NA" not in os.environ else f"out/e18/merge_na{os.environ['NA']}.parquet")
RULES = tuple(os.environ.get("RULES", "paper,lone,combo,combo_lone,uniform").split(","))


def run(line):
    rng = np.random.default_rng([18, 5, zlib.crc32(str(line).encode())]); L = Line(line); tau = L.tick; out = []
    for d, dd in L.an.dirs.items():
        if len(dd.days) < 30: continue
        ks, x0, ln, zone = display(dd); K = len(ks); stop = zone == "stop"; link = dd.seg_link[ks]
        grp = np.cumsum(np.r_[0, (stop[1:] != stop[:-1]) | ((link[1:] != link[:-1]) & ~stop[1:])]); grp[~keep_mask(zone)] = -1
        pdz = per_day(L.an, d, dd, ks); D = len(dd.days)
        designs = [("all", (np.arange(D),))] + [(f"third{r}", None) for r in range(4)]
        for des, parts in designs:
            if parts is None:
                perm = rng.permutation(D); nA = int(os.environ.get("NA", D // 3)); h = (D - nA) // 2; parts = (perm[:nA], perm[nA:nA + h], perm[nA + h:nA + 2 * h])
            A = parts[0]
            NA = np.stack([pdz[p][0][A].sum(0) for p in PER]); PA = np.stack([pdz[p][1][A].sum(0) for p in PER])
            dA = (np.stack([pdz[p][0][A] for p in PER]), np.stack([pdz[p][1][A] for p in PER]))
            okb = (grp >= 0) & np.all([pdz[p][1][x].sum(0) > 0 for p in PER for x in parts], 0)
            err = make_crit(NA, PA, ln, tau, dA)
            for rule in RULES:
                lab, read, kind, nu = divide(err, grp, K, rule)
                M = lab.max() + 1; lnm = np.bincount(lab, weights=ln, minlength=M); nb = np.bincount(lab, minlength=M)
                keep = np.bincount(lab, weights=~okb, minlength=M) == 0
                first = np.array([np.flatnonzero(lab == i)[0] for i in range(M)])
                ann = np.array([err(first[i], first[i] + nb[i]) for i in range(M)])
                cols = {"line": line, "dir": d, "design": des, "rule": rule, "len_m": lnm[keep], "nb": nb[keep], "read": read[keep], "kind": kind[keep],
                        "stopzone": stop[first][keep], "ann": ann[keep], "unread_by_rem": nu}
                for nm, idx in zip("ABC", parts): cols["v" + nm] = vals(pdz, idx, lab, M, lnm, tau)[keep]
                out.append(pl.DataFrame(cols))
    print(line, "ok", flush=True)
    return pl.concat(out, how="diagonal_relaxed")


def report():
    c = pl.col; pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(250); pl.Config.set_float_precision(3)
    h = pl.read_parquet(OUTF).filter(~c("stopzone"))
    ms = lambda e: (e.filter(e.is_finite()) ** 2).mean()
    o = ["```"]
    a = h.filter(c("design") == "all").group_by("rule").agg(c("read").sum().alias("groups read"), ((c("len_m") * c("read")).sum() / c("len_m").sum() * 100).alias("% length read"),
        (c("kind") == "lone_band").sum().alias("lone-band segments read"), ((c("len_m") * (c("kind") == "lone_band")).sum() / c("len_m").sum() * 100).alias("% length lone band"))
    o += ["## all 69 days, between stops", str(a.sort("rule"))]
    t = h.filter(c("design") != "all")
    def sc(x, by):
        return x.group_by(by).agg(pl.len().alias("n"), ((c("len_m")).sum() / 4 / 1000).alias("km per split"), ms(c("ann")).sqrt().alias("announced"), ms(c("vA") - c("vB")).alias("AB"), ms(c("vA") - c("vC")).alias("AC"), ms(c("vB") - c("vC")).alias("BC")) \
            .with_columns(((c("AB") + c("AC") - c("BC")) / 2).clip(0).sqrt().alias("measured A"), (c("BC") / 2).sqrt().alias("held-out B,C")).drop("AB", "AC", "BC").sort(by)
    o += ["## 23 days (thirds, 4 splits), groups read between stops", str(sc(t.filter(c("read")), ["rule"]))]
    o += ["## by kind of group read", str(sc(t.filter(c("read")), ["rule", "kind"]))]
    o += ["## share of length read, 23 days", str(t.group_by("rule").agg(((c("len_m") * c("read")).sum() / c("len_m").sum() * 100).alias("% read"), c("read").sum().alias("groups read"), (c("kind") == "lone_band").sum().alias("lone band read")).sort("rule"))]
    # the lone-band segments under the paper rule: what they become
    o += ["```"]
    open(OUTF.replace(".parquet", ".md"), "w").write("\n".join(o)); print("\n".join(o))


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report(); sys.exit()
    from multiprocessing import Pool
    with Pool(5) as pool:
        o = pool.map(run, LINES10, chunksize=1)
    pl.concat(o, how="diagonal_relaxed").write_parquet(OUTF)
    report()
