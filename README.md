# Every Second Counts: benchmark code

Code to reproduce the experiments of *Every Second Counts: Pinpointing Bus and
Tram Delays from Public Feeds* (ICDE 2027 demonstration). The method is in the
[`microsegments`](https://github.com/GaspardMerten/microsegments) library. The
demonstration platform is
[`StibMicrosegments`](https://github.com/GaspardMerten/StibMicrosegments).
Both are pinned in `requirements.txt` at the commits used for the paper.

The experiments fall into two groups:

- **Helsinki.** These use only public data from HSL (CC BY 4.0): the 1 Hz
  high-frequency positioning stream, the GTFS-Realtime feed and the GTFS
  timetable. Anyone can rerun them end to end.
- **Brussels.** These run on the platform's archive of located STIB reports.
  To rerun them you need an archive of the STIB vehicle-position feed processed
  by the platform's daily job. Point `MS_DATA` at it (a local folder or a
  `gs://` bucket).

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
docker compose up -d          # PostgreSQL 16 on port 55499, storage benchmarks only
```

Run every script from the repository root. Outputs are written to `out/` and
data to `data/`. Environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `ESC_ROOT` | Helsinki scripts | Repository root (default: the folder above `scripts/`) |
| `MS_DATA` | Brussels scripts | Platform archive (folder or `gs://` URL) |
| `MS_CACHE` | Brussels scripts | Local cache folder (default `cache`) |
| `PG_DSN` | E27, E27b | PostgreSQL connection string |

## Paper result → script

| Paper | Result | Script | Data |
|---|---|---|---|
| Table I, §II-F | Fixed 30 m vs error-bounded segments against 1 Hz truth at 20/40/60 s; measured/stated error ratio; γ = 1 | `e22_prep.py` then `e26_hel_truth.py`, then `e26_hel_truth.py report` | Helsinki |
| §II-A | Bytes per report and counting-query time: aggregator Parquet vs raw protobuf vs DuckDB vs PostgreSQL (Helsinki, 20 s) | `e27_storage_bench.py` | Helsinki |
| §II-A | Same comparison at demo scale, all Brussels lines, two months (8.1 vs 9.8 vs 100 B/report; 18 vs 114 vs 430 ms) | `e27b_scale_bench.py` | Brussels |
| §II-A | Slider: re-segmenting from counts (60 ms) vs recounting (2.7 s) | `e27_slider.py <cache>` | Brussels |
| §II-D | Safety factor γ against held-out days; γ on merged segments | `e18_merge.py`, then `e18_merge.py report` | Brussels |
| §II-E | Placebo: 4.7 % of 17,947 comparisons flagged; Sep vs Oct before/after BH; scenario 3 (avenue de Jette) | `d19_icde_tests.py <cache> [placebo\|jette\|months]` | Brussels |
| §III, scenarios 1–2 | Where the time goes on each tram line; traffic lights next to slow spots | `d9_anatomy.py <cache>` | Brussels |
| §III, scenario 2 | Bus network (63 lines) vs tram network (18 lines): share of time in slow spots | `d20_bus.py <cache>`, `d20t_tram.py <cache>` | Brussels |
| (supplementary) | End to end: GTFS-Realtime → gtfs-rt-aggregator → microsegments vs same-day 1 Hz truth | `e28_e2e.py` | Helsinki |

## Helsinki data

1. **1 Hz ground truth.** Record the HFP stream (public MQTT broker, no
   account needed):
   ```bash
   python scripts/e6_record.py --out data/hsl_hfp/raw_vm --until 2026-11-25T00:00:00
   ```
   The paper uses weekdays 19, 20, 23 and 24 November 2026, 6–21 h local time,
   on routes 1003, 1004, 1006, 1007, 1009 (tram) and 1023, 1055 (bus). The
   stream is live only, so a new recording gives other days. The method and the
   comparison are the same; the figures will differ slightly.
2. **Timetable.** Download the HSL GTFS valid on the recorded days to
   `data/hsl_hfp/gtfs/hsl.zip`, then cut it down to the studied routes:
   `python scripts/e6_gtfs.py`.
3. **Placement and comparison:**
   ```bash
   python scripts/e22_prep.py
   python scripts/e26_hel_truth.py && python scripts/e26_hel_truth.py report
   python scripts/e27_storage_bench.py
   ```
4. **End to end (optional).** Archive the HSL GTFS-Realtime VehiclePositions
   feed every 20 s with `gtfs-rt-aggregator` into `data/e28/archive`. Record
   the 1 Hz stream over the same hours into `data/e28/hfp`. Then run
   `python scripts/e28_e2e.py`.

## Benchmark protocol

Timings are the median of 7 warm runs after one discarded run. The scripts
print and store the hardware. PostgreSQL uses default settings except
`shared_buffers`. Each table has the indexes stated in the script docstring,
and the reported size includes them. DuckDB uses its native file format. Parquet
uses the compression the writer applies by default (zstd for the platform,
brotli for gtfs-rt-aggregator).

## Reference outputs

`results/` holds the outputs of the runs reported in the paper (JSON and Markdown
reports), so you can compare your rerun against them.

## Notes

- Script names (`e26`, `d19`, …) are the experiment identifiers of the paper's
  lab notebook. Helper modules (`e6_lib`, `e6_core`, `e2_lib`, `e8_*`,
  `e17_merge`, `common`) are imported by the scripts above.
- The scripts are kept as they were run for the paper. Only the paths were made
  configurable.

## License

MIT. HSL data is CC BY 4.0 (Helsinki Region Transport).
