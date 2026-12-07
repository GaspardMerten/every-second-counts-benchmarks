"""Table I of the paper in one command, from the prepared Helsinki data (Parquet), without the raw 1 Hz recordings.

Data: `helsinki_table1_parquet.tar` of the data-v1 release, extracted into data/hsl_hfp/work_d. It holds, per studied route,
the 1 Hz tracks placed on the route (`placed_1hz_<route>.parquet`, output of e22_prep.py) and its 30 m cells
(`segs_<route>.parquet`).

    gh release download data-v1 -R GaspardMerten/every-second-counts-benchmarks -p helsinki_table1_parquet.tar -D data/release
    mkdir -p data/hsl_hfp/work_d && tar -xf data/release/helsinki_table1_parquet.tar -C data/hsl_hfp/work_d
    python scripts/table1.py

Runs the three experiments behind Table I (fixed 30 m and error-bounded counting: e26; interpolation: e26b; confidence
levels: e26c), writes out/table1/report.md and compares each report with the reference output in results/.
"""
import os, subprocess, sys, difflib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
WORK = os.environ.setdefault("E6B_WORK", "data/hsl_hfp/work_d")
ROUTES = ["1003", "1004", "1006", "1007", "1009", "1023", "1055"]
STEPS = [("e26_hel_truth.py", "out/e26/report.md", "results/e26_report.md", "Fixed 30 m vs error-bounded, counting"),
         ("e26b_interp.py", "out/e26b/report.md", "results/e26b/report.md", "Interpolation"),
         ("e26c_conf.py", "out/e26c/report.md", "results/e26c/report.md", "Confidence levels")]

missing = [f for r in ROUTES for f in (f"{WORK}/placed_1hz_{r}.parquet", f"{WORK}/segs_{r}.parquet") if not os.path.exists(f)]
if missing:
    sys.exit(f"missing {len(missing)} files, e.g. {missing[0]}: extract helsinki_table1_parquet.tar into {WORK} (see the docstring)")

os.makedirs("out/table1", exist_ok=True)
parts, same = [], []
for script, out, ref, title in STEPS:
    print(f"== {title}: {script}", flush=True)
    subprocess.run([sys.executable, f"scripts/{script}"], check=True)
    got = open(out).read()
    parts.append(f"# {title} ({script})\n\n{got}")
    if os.path.exists(ref):
        diff = list(difflib.unified_diff(open(ref).read().splitlines(), got.splitlines(), ref, out, lineterm="", n=0))
        same.append(f"{title}: {'identical to ' + ref if not diff else f'{len(diff)} diff lines against ' + ref}")
open("out/table1/report.md", "w").write("\n\n".join(parts))
print("\n".join(["", "wrote out/table1/report.md"] + same))
