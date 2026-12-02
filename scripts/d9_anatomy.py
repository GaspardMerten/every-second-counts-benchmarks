"""D9: where the time goes on every Brussels tram line, Sep-Oct 2024, evening peak: stop areas, slow spots, the rest
(stibms.demo, error target 10 %), and whether slow spots sit next to a traffic signal (OpenStreetMap) more often than
other segments between stops. Usage: d9_anatomy.py <cache dir>. Writes out/d9/line_<n>.json and out/d9/anatomy.md."""
import os
import datetime as dt, json, math, sys, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
from stibms import demo
from stibms.data import Data
from stibms.queries import CompareQuery

OUT = Path(__file__).parent.parent / "out/d9"
P = (dt.date(2024, 9, 2), dt.date(2024, 10, 31))
AHEAD, SIDE, PIECE = 50.0, 20.0, 30.0


def lines(data):
    from stibms.api.meta import _lines
    return [l["line"] for l in _lines(data, "2024-10-15")["lines"] if l["mode"] == "tram"]


def signals():
    # the paper's copy of the Overpass response (OpenStreetMap, ODbL), so the run does not depend on Overpass
    f = Path(__file__).resolve().parent.parent / "data_static" / "osm_traffic_signals_brussels.json"
    if not f.exists():
        f = OUT / "signals.json"
    if not f.exists():
        q = '[out:json][timeout:90];(node["highway"="traffic_signals"](50.75,4.22,50.93,4.50);node["crossing"="traffic_signals"](50.75,4.22,50.93,4.50););out;'
        req = urllib.request.Request("https://overpass-api.de/api/interpreter", data=urllib.parse.urlencode({"data": q}).encode(),
                                     headers={"User-Agent": "research-script"})
        f.write_bytes(urllib.request.urlopen(req, timeout=120).read())
    return np.array([[e["lon"], e["lat"]] for e in json.loads(f.read_text())["elements"]])


def xy(p):
    p = np.asarray(p, float)
    return np.c_[p[..., 0].ravel() * 111320 * math.cos(math.radians(50.85)), p[..., 1].ravel() * 110540]


def along(rows, sig):
    """Distance along the direction of each segment's start and end, and of the signals within SIDE m of it."""
    pts, spans, s = [], [], 0.0
    for r in rows:
        q = xy(r["path"])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        # densify to 2 m so that the nearest point gives the position of a signal
        t = np.arange(0, d[-1] + 1e-9, 2.0)
        pts.append(np.c_[np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1]), s + t])
        spans.append((s, s + d[-1]))
        s += d[-1]
    pts = np.vstack(pts)
    pos = []
    for g in sig:
        h = np.hypot(pts[:, 0] - g[0], pts[:, 1] - g[1])
        i = h.argmin()
        if h[i] <= SIDE:
            pos.append(pts[i, 2])
    return spans, np.array(pos)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data(os.environ["MS_DATA"], cache_dir=sys.argv[1])
    for ln in lines(data):
        f = OUT / f"line_{ln}.json"
        if f.exists() and "--force" not in sys.argv:
            continue
        try:
            cq = CompareQuery(line=ln, a=P, b=P)
            f.write_text(json.dumps(demo.result(demo.prepare(data, cq), cq, 0.1)))
            print(ln, "ok", flush=True)
        except Exception as e:  # noqa: BLE001 - report and go on with the other lines
            print(ln, "FAILED", repr(e)[:150], flush=True)
    sig = xy(signals())
    tot, hit = {"stop": 0, "slow": 0, "regulation": 0, "moving": 0}, {True: [0, 0], False: [0, 0]}
    table, spots, n_dirs = [], [], 0
    for f in sorted(OUT.glob("line_*.json")):
        j = json.loads(f.read_text())
        for d in j["dirs"]:
            if d["days"][0] < 10:
                continue
            n_dirs += 1
            sp = d["split"]
            for k in tot:
                tot[k] += sp[k]
            T = sum(sp.values())
            table.append(f"| {j['line']} | {d['terminus']} | {d['days'][0]} | {T/60:.1f} | {100*sp['stop']/T:.0f} | {100*sp['slow']/T:.0f} | {d['typical']} |")
            spans, pos = along(d["segments"], sig)
            for r, (a, b) in zip(d["segments"], spans):
                if r["stop_zone"] or r["term"] or r["reg"] or r["level"] == 2:
                    continue
                n = max(1, round((b - a) / PIECE))
                e = np.linspace(a, b, n + 1)
                got = [bool(((pos >= x) & (pos <= y + AHEAD)).any()) for x, y in zip(e[:-1], e[1:])]
                hit[r["slow"]][0] += sum(got); hit[r["slow"]][1] += n
                if r["slow"]:
                    spots.append((r["a"]["time"] - d["typical"] * r["len"] / 30, j["line"], d["terminus"], r["from"], r["to"], r["len"],
                                  r["a"]["time"], r["a"]["se_time"], any(got), r["x0"]))
    T = sum(tot.values())
    o = [f"# D9 anatomy of the tram lines, {P[0]} .. {P[1]}, weekdays 16-19 h, error target 10 %", "",
         f"Directions: {n_dirs}. Terminal links left out. Shares of peak time per vehicle: " +
         ", ".join(f"{k} {100*v/T:.1f} %" for k, v in tot.items()), "",
         f"Slow spots: {len(spots)} segments. 30 m pieces between stops with a traffic signal within the piece or {AHEAD:.0f} m ahead: "
         f"slow {100*hit[True][0]/max(hit[True][1],1):.1f} % of {hit[True][1]}, others {100*hit[False][0]/max(hit[False][1],1):.1f} % of {hit[False][1]}.", "",
         "| line | to | days | minutes | stop areas % | slow spots % | typical s/30 m |", "|---|---|---|---|---|---|---|", *table, "",
         "## Largest slow spots (excess over typical, s)", "", "| excess | line | to | link | m | s | se | signal | x0 |", "|---|---|---|---|---|---|---|---|---|"]
    o += [f"| {e:.1f} | {l} | {t} | {a} -> {b} | {m:.0f} | {s:.1f} | {se:.1f} | {'yes' if g else 'no'} | {x:.0f} |" for e, l, t, a, b, m, s, se, g, x in sorted(spots, reverse=True)[:40]]
    (OUT / "anatomy.md").write_text("\n".join(o) + "\n")
    print("\n".join(o[:6]))
