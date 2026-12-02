import os
"""D13: the day a spot changed. Daily time per vehicle (06-21 h, all days of the week) on the base segments next to a
point, against the rest of the same direction as control. Usage: d13_day.py <cache> <line> <from> <to> <lat> <lon>
<name from> <name to>. Writes out/d13/."""
import datetime as dt, sys, math, json
from pathlib import Path
import numpy as np
from microsegments import readable as R
from stibms import analysis as A
from stibms.data import Data
from stibms.queries import CompareQuery

cache, line, d0, d1 = sys.argv[1:5]
SPOTS = [((50.80458, 4.34217), "Boetendael", "Heros"), ((50.80423, 4.34199), "Heros", "Boetendael")]
data = Data(os.environ["MS_DATA"], cache_dir=cache)
P = (dt.date.fromisoformat(d0), dt.date.fromisoformat(d1))
cq = CompareQuery(line=line, a=P, b=P, dow=tuple(range(7)), holidays="include")
da, _ = A._compare_dates(data, cq)
ld = A.load(data, line, da, "x")
segs = A._segments(ld, cq)
an = A._analyse(data, A._count(ld, segs, cq), ld, segs, cq, da)[0]
tau = an.params.tick_s
names = {k: (f.lower(), t.lower()) for k, f, t in ld.net.links.select("link_key", "from_name", "to_name").unique("link_key").iter_rows()}
out = {}
for d, dd in an.dirs.items():
    ks, N, Pd = R.direction_days(an, d, peak=(6, 21))
    N, Pd = N[0], Pd[0]
    if "--hours" in sys.argv:
        H = {h: R.direction_days(an, d, peak=(h, h + 1)) for h in range(5, 24)}
    geo = {(r[0], r[1]): r[2] for r in segs.filter(segs["pattern_uid"] == dd.display_uid).select("seg_key", "seg_idx", "geometry").iter_rows()}
    path = [geo[(k, i)] for k, i in zip(dd.seg_keys[ks], dd.pattern_seg_idx[dd.display_uid])]
    link = [names.get(dd.link_keys[i], ("", "")) for i in dd.seg_link[ks]]
    zone = dd.seg_zone[ks]
    for (lat, lon), f, t in SPOTS:
        cand = [i for i in range(len(ks)) if link[i] == (f.lower(), t.lower()) and str(zone[i]) != "stop"]
        if not cand:
            continue
        i = min(cand, key=lambda i: math.hypot((np.mean([p[0] for p in path[i]]) - lon) * 70300, (np.mean([p[1] for p in path[i]]) - lat) * 110540))
        rest = np.array([str(z) != "stop" and l != (f.lower(), t.lower()) for z, l in zip(zone, link)])
        with np.errstate(all="ignore"):
            spot = tau * N[:, i] / Pd[:, i]
            other = tau * (N[:, rest] / np.where(Pd[:, rest] > 0, Pd[:, rest], np.nan))
        other = np.nansum(other, 1)
        if "--hours" in sys.argv:
            for j, day in enumerate(dd.days):
                for h, (_, Nh, Ph) in H.items():
                    out.setdefault(f"hours {t} {str(day)[:10]}", []).append((h, float(Nh[0, j, i]), float(Ph[0, j, i])))
        out[f"towards {t}"] = [(str(day)[:10], round(float(s), 1), int(p), round(float(o))) for day, s, p, o in zip(dd.days, spot, Pd[:, i], other) if p >= 20]
Path("out/d13").mkdir(parents=True, exist_ok=True)
Path(f"out/d13/line_{line}.json").write_text(json.dumps(out))
if "--hours" in sys.argv:
    Path(f"out/d13/hours_{line}.json").write_text(json.dumps({k: v for k, v in out.items() if k.startswith("hours")}))
    sys.exit()
for k, rows in out.items():
    v = np.array([r[1] for r in rows]); n = len(v)
    # least-squares single step
    sse = [(((v[:c] - v[:c].mean()) ** 2).sum() + ((v[c:] - v[c:].mean()) ** 2).sum(), c) for c in range(5, n - 4)]
    _, c = min(sse); a, b = v[:c], v[c:]; thr = (a.mean() + b.mean()) / 2
    print(f"line {line} {k}: {n} days; best step before {rows[c][0]}: {a.mean():.1f} -> {b.mean():.1f} s (sd {a.std():.1f}, {b.std():.1f}); "
          f"days on the wrong side of {thr:.1f}: {(a < thr).sum()}/{len(a)} before, {(b > thr).sum()}/{len(b)} after")
    print("  " + " ".join(f"{r[0][5:]}{'*' if dt.date.fromisoformat(r[0]).weekday() >= 5 else ''}:{r[1]:.0f}/{r[3]}" for r in rows[max(c - 16, 0):c + 16]))
