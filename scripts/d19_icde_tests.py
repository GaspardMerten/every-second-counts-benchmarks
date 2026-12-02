"""D19 (ICDE revision): the demo's before / after test with Student's t (Welch df) and Benjamini-Hochberg at 5 % per
direction, against the old 1.96 per-segment rule. (1) D10 placebo: random halves of Sep-Oct 2024 weekdays, 19 tram
lines, 5 draws, segments chosen on half A at 10 %. (2) Scenario 3: tram 9, Sep-Oct 2024 vs Sep-Oct 2025, 16-19 h,
10 %: flags per direction, and the Broustin-Miroir segments. Usage: d19_icde_tests.py <cache dir>. Writes out/d19/."""
import os
import datetime as dt, sys, zlib, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import d9_anatomy as D
from microsegments import readable as R
from stibms import demo
from stibms.data import Data
from stibms.queries import CompareQuery

OUT = Path("out/d19"); OUT.mkdir(parents=True, exist_ok=True)
data = Data(os.environ["MS_DATA"], cache_dir=sys.argv[1])
what = sys.argv[2] if len(sys.argv) > 2 else "both"
o = []

def flags(va, vb, ok):
    old = np.abs(vb["time"] - va["time"]) > R.Z * np.hypot(va["se_time"], vb["se_time"])
    df = R.welch_df(va["se_time"], vb["se_time"], va["days"], vb["days"])
    tq = np.array([R.t_crit(x) if np.isfinite(x) else R.Z for x in df])
    t_only = np.abs(vb["time"] - va["time"]) > tq * np.hypot(va["se_time"], vb["se_time"])
    v = R.verdicts(va["time"][ok], va["se_time"][ok], vb["time"][ok], vb["se_time"][ok], va["days"], vb["days"])
    bh = np.zeros(len(ok), bool); bh[np.flatnonzero(ok)] = [x in ("shorter", "longer") for x in v]
    return old & ok, t_only & ok, bh

if what in ("both", "placebo"):
    hit = np.zeros(3, int); n = 0; draws_with_bh = 0; draws = 0
    for ln in D.lines(data):
        try:
            prep = demo.prepare(data, CompareQuery(line=ln, a=D.P, b=D.P))
        except Exception as e:  # noqa: BLE001
            print(ln, "FAILED", repr(e)[:150]); continue
        rng = np.random.default_rng([10, zlib.crc32(ln.encode())])
        for p in prep["dirs"]:
            Nd, Pd = p["a"]; nd = Nd.shape[1]
            if nd < 20: continue
            run = (p["zone"] != "stop") & ~p["term"]
            for _ in range(5):
                x = rng.permutation(nd); h = nd // 2
                A = (Nd[:, x[:h]], Pd[:, x[:h]]); B = (Nd[:, x[h:2 * h]], Pd[:, x[h:2 * h]])
                m, va = R.readable(*A, p["len"], p["group"], prep["tau"], 0.1)
                vb = R.values(*B, m.lab, p["len"], prep["tau"])
                ok = (m.trust < 2) & run[m.start] & np.isfinite(va["time"]) & np.isfinite(vb["time"])
                f = flags(va, vb, ok)
                hit += [int(z.sum()) for z in f]; n += int(ok.sum()); draws += 1; draws_with_bh += int(f[2].any())
        print(ln, "ok", flush=True)
    o += ["## Placebo, random halves of Sep-Oct 2024 weekdays, 19 tram lines", f"segment comparisons {n}, direction draws {draws}",
          f"- 1.96 per segment: {100*hit[0]/n:.2f} % flagged", f"- Welch t per segment: {100*hit[1]/n:.2f} %",
          f"- Welch t + BH 5 % per direction: {100*hit[2]/n:.3f} % flagged; draws with any flag {draws_with_bh}/{draws}", ""]

if what == "months":
    hit = np.zeros(3, int); n = 0; dirs = 0; dirs_any = 0
    for ln in D.lines(data):
        try:
            sep = demo.prepare(data, CompareQuery(line=ln, a=(D.P[0], D.P[0] + dt.timedelta(days=27)), b=(dt.date(2024, 10, 1), D.P[1])))
        except Exception as e:  # noqa: BLE001
            print(ln, "FAILED", repr(e)[:150]); continue
        for p in sep["dirs"]:
            A, B = p["a"], p["b"]
            if A[0].shape[1] < 10 or B[0].shape[1] < 10: continue
            run = (p["zone"] != "stop") & ~p["term"]
            m, va = R.readable(*A, p["len"], p["group"], sep["tau"], 0.1)
            vb = R.values(*B, m.lab, p["len"], sep["tau"])
            ok = (m.trust < 2) & run[m.start] & np.isfinite(va["time"]) & np.isfinite(vb["time"])
            f = flags(va, vb, ok)
            hit += [int(z.sum()) for z in f]; n += int(ok.sum()); dirs += 1; dirs_any += int(f[2].any())
        print(ln, "ok", flush=True)
    o += ["## September against October 2024, 19 tram lines (no known intervention)", f"segment comparisons {n}, directions {dirs}",
          f"- 1.96: {100*hit[0]/n:.2f} %", f"- Welch t: {100*hit[1]/n:.2f} %", f"- Welch t + BH: {100*hit[2]/n:.2f} % ({hit[2]} flags); directions with any flag {dirs_any}/{dirs}", ""]

if what in ("both", "jette"):
    cq = CompareQuery(line="9", a=(dt.date(2024, 9, 1), dt.date(2024, 10, 31)), b=(dt.date(2025, 9, 1), dt.date(2025, 10, 31)))
    prep = demo.prepare(data, cq); res = demo.result(prep, cq, 0.1)
    o += ["## Scenario 3, tram 9, Sep-Oct 2024 vs 2025, 10 %"]
    for p, r in zip(prep["dirs"], res["dirs"]):
        m, va = R.readable(*p["a"], p["len"], p["group"], prep["tau"], 0.1)
        vb = R.values(*p["b"], m.lab, p["len"], prep["tau"])
        run = (p["zone"] != "stop") & ~p["term"]
        seen = np.array([s["b"] is not None for s in r["segments"]])
        ok = (m.trust < 2) & run[m.start] & np.isfinite(va["time"]) & np.isfinite(vb["time"]) & seen
        f = flags(va, vb, ok)
        jet = np.array([("Broustin" in s["from"] and "Miroir" in s["to"]) or ("Miroir" in s["from"] and "Broustin" in s["to"]) for s in r["segments"]])
        big = np.abs(vb["time"] - va["time"]) >= 0.2 * va["time"]
        o += [f"- direction {p['direction']} (to {r['terminus']}), days {r['days']}: resolved between stops {int(ok.sum())}; Jette segments {int((ok & jet).sum())}",
              f"  - 1.96: flagged {int(f[0].sum())} (Jette {int((f[0] & jet).sum())}, others {int((f[0] & ~jet).sum())} of {int((ok & ~jet).sum())}, of which >=20 %: {int((f[0] & ~jet & big).sum())})",
              f"  - t: flagged {int(f[1].sum())} (Jette {int((f[1] & jet).sum())}, others {int((f[1] & ~jet).sum())})",
              f"  - t + BH: flagged {int(f[2].sum())} (Jette {int((f[2] & jet).sum())}, others {int((f[2] & ~jet).sum())}, of which >=20 %: {int((f[2] & ~jet & big).sum())})",
              f"  - Jette time A {np.nansum(va['time'][ok & jet]):.1f} s, B {np.nansum(vb['time'][ok & jet]):.1f} s"]
(OUT / f"tests_{what}.md").write_text("\n".join(o) + "\n"); print("\n".join(o))
