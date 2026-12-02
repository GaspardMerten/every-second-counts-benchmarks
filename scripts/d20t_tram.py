"""D20 (ICDE): bus lines of Brussels with the demo (10 %): Sep-Oct 2024 against Sep-Oct 2025, evening peak. Per direction:
time decomposition of period A, largest slow spot, and runs of >= 3 consecutive resolved segments between stop areas all
flagged in the same direction (Welch t + BH). Usage: d20_bus.py <cache dir>. Writes out/d20/bus.json, bus.md."""
import os
import json, sys, datetime as dt
from pathlib import Path
from stibms import demo
from stibms.data import Data
from stibms.queries import CompareQuery
from stibms.api.meta import _lines
OUT = Path("out/d20t"); OUT.mkdir(parents=True, exist_ok=True)
data = Data(os.environ["MS_DATA"], cache_dir=sys.argv[1])
A = (dt.date(2024, 9, 2), dt.date(2024, 10, 31)); B = (dt.date(2025, 9, 1), dt.date(2025, 10, 31))
lines = [l["line"] for l in _lines(data, "2024-10-01")["lines"] if l.get("mode") == "tram"]; print(len(lines), "tram lines", flush=True)
import signal
def _alarm(*a): raise TimeoutError('line took over 300 s')
signal.signal(signal.SIGALRM, _alarm)
res = []
for ln in lines:
    signal.alarm(300)
    try:
        cq = CompareQuery(line=ln, a=A, b=B); r = demo.result(demo.prepare(data, cq), cq, 0.1)
        cq1 = CompareQuery(line=ln, a=A, b=A); r1 = demo.result(demo.prepare(data, cq1), cq1, 0.1)
    except Exception as e:  # noqa: BLE001
        print(ln, "FAILED", repr(e)[:120], flush=True); signal.alarm(0); continue
    signal.alarm(0)
    for d, d1 in zip(r["dirs"], r1["dirs"]):
        S = [s for s in d1["segments"] if not s["term"]]; runs, cur = [], []
        for s in S:
            if s.get("slow"): cur.append(s)
            elif cur: runs.append(cur); cur = []
        if cur: runs.append(cur)
        top = max(runs, key=lambda q: sum(x["a"]["time"] for x in q), default=None)
        # same-sign flagged runs on the compare
        C = [s for s in d["segments"] if not s["term"] and not s["stop_zone"] and s["level"] < 2]
        fr, cur = [], []
        for s in C:
            v = s["verdict"]
            if v in ("shorter", "longer") and (not cur or cur[-1]["verdict"] == v): cur.append(s)
            else:
                if len(cur) >= 3: fr.append(cur)
                cur = [s] if v in ("shorter", "longer") else []
        if len(cur) >= 3: fr.append(cur)
        tot = sum(d1["split"].values()) or 1
        res.append({"line": ln, "to": d["terminus"], "days": d["days"], "minutes": round(tot / 60, 1),
                    "shares": {k: round(100 * v / tot, 1) for k, v in d1["split"].items()},
                    "top_slow": None if top is None else {"from": top[0]["from"], "to": top[-1]["to"], "m": round(sum(x["len"] for x in top)),
                                                          "s": round(sum(x["a"]["time"] for x in top), 1), "x": round(sum(x["a"]["time"] for x in top) * 30 / sum(x["len"] for x in top) / d1["typical"], 2)},
                    "flag_runs": [{"verdict": q[0]["verdict"], "from": q[0]["from"], "to": q[-1]["to"], "n": len(q), "m": round(sum(x["len"] for x in q)),
                                   "a": round(sum(x["a"]["time"] for x in q), 1), "b": round(sum(x["b"]["time"] for x in q if x["b"]), 1)} for q in fr],
                    "flagged": sum(s["verdict"] in ("shorter", "longer") for s in C), "resolved": len(C)})
    print(ln, "ok", flush=True)
    json.dump(res, open(OUT / "bus.json", "w"), indent=1)
json.dump(res, open(OUT / "bus.json", "w"), indent=1)
