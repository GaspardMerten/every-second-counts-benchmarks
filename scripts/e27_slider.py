"""E27b: time of one slider move (re-segmenting tram 9, both directions, from the pre-aggregated counts per base segment,
day and band) against preparing them from the stored reports. Sep-Oct 2024 vs 2025. Median of 7 runs after one."""
import os
import sys, time, statistics, datetime as dt, json
from stibms import demo
from stibms.data import Data
from stibms.queries import CompareQuery
data = Data(os.environ["MS_DATA"], cache_dir=sys.argv[1])
cq = CompareQuery(line="9", a=(dt.date(2024, 9, 1), dt.date(2024, 10, 31)), b=(dt.date(2025, 9, 1), dt.date(2025, 10, 31)))
def med(f, n=7):
    f(); t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return statistics.median(t)
prep = demo.prepare(data, cq)
r = {"prepare_s": med(lambda: demo.prepare(data, cq), 3)}
for tg in (0.05, 0.10, 0.20):
    r[f"resegment_{tg}_s"] = med(lambda: demo.result(prep, cq, tg))
json.dump(r, open("out/e27/slider.json", "w"), indent=1); print(r)
