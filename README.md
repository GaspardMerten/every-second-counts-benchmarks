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
- **Brussels.** These run on the platform's archive of located STIB-MIVB
  reports. The months used in the paper are published with this repository
  (see *Data*).

## Data

The data is attached to the
[`data-v1` release](https://github.com/GaspardMerten/every-second-counts-benchmarks/releases/tag/data-v1).
`SHA256SUMS` lists the checksums.

```bash
mkdir -p data/brussels data/hsl_hfp/gtfs
gh release download data-v1 -R GaspardMerten/every-second-counts-benchmarks -D data/release
(cd data/release && sha256sum -c SHA256SUMS)
for f in data/release/brussels_*.tar; do tar -xf "$f" -C data/brussels; done
tar -xf data/release/helsinki_hfp_1hz_2026-11.tar -C data/hsl_hfp
tar -xzf data/release/helsinki_gtfs_2026-11.tar.gz -C data/hsl_hfp/gtfs
export MS_DATA=$PWD/data/brussels
```

| Archive | Content |
|---|---|
| `data_static/` (in the repository) | OpenStreetMap traffic signals for Brussels and Helsinki (ODbL), as fetched for the paper |
| `brussels_base.tar` | STIB-MIVB GTFS archive, ingestion markers, line networks, per-segment counts (`linkcube`), passages, coverage, patterns |
| `brussels_placed_2024-autumn.tar` | Located reports, all lines, Sep–Oct 2024 |
| `brussels_placed_2025-spring.tar` | Located reports, all lines, Feb–May 2025 |
| `brussels_placed_2025-autumn.tar` | Located reports, all lines, Sep–Oct 2025 |
| `helsinki_hfp_1hz_2026-11.tar` | HSL HFP 1 Hz vehicle positions, hourly gzip CSV, 19–24 Nov 2026 (`raw_vm/`) |
| `helsinki_gtfs_2026-11.tar.gz` | HSL GTFS valid on those days (`hsl.zip`; cut it with `scripts/e6_gtfs.py`) |
| `helsinki_table1_parquet.tar` | The 1 Hz tracks already placed on the seven routes, and their 30 m cells (Parquet, output of `e22_prep.py`): enough for Table I |

Sources: STIB-MIVB open data (vehicle positions and GTFS), redistributed under
its licence. HSL open data, CC BY 4.0. Located reports are derived by the
platform's daily job (`StibMicrosegments`) from the STIB-MIVB feed.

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

## Table I in one command

Table I needs only the placed 1 Hz tracks, published as Parquet, so the raw
recordings and the placement step can be skipped:

```bash
gh release download data-v1 -R GaspardMerten/every-second-counts-benchmarks -p helsinki_table1_parquet.tar -D data/release
mkdir -p data/hsl_hfp/work_d && tar -xf data/release/helsinki_table1_parquet.tar -C data/hsl_hfp/work_d
python scripts/table1.py
```

It runs `e26_hel_truth.py`, `e26b_interp.py` and `e26c_conf.py`, writes
`out/table1/report.md` and compares each report with the reference output in
`results/`.

## Paper result → script

| Paper | Result | Script | Data |
|---|---|---|---|
| Fig. 1-3 | Hook, where the time goes, avenue de Jette (10 m cells) | `figures/figs_compact.py`, `figures/fig3_compact.py` (run inside `figures/`) | `figures/*.json` (demo API output) |
| Table I, §II-E | All rows, from the Parquet data | `table1.py` | Helsinki (`helsinki_table1_parquet.tar`) |
| Table I, §II-E | Fixed 30 m vs error-bounded counting against 1 Hz truth at 20/40/60 s; measured/stated error ratio | `e22_prep.py`, then `e26_hel_truth.py` (and `report`) | Helsinki |
| Table I, §II-E | Interpolation rows; interpolation's bias between stops (9–45 %) | `e26b_interp.py` (and `report`) | Helsinki |
| Table I, §II-E | Error bounds at 80/95/99 % confidence (z·σ ≤ ε) | `e26c_conf.py` (and `report`) | Helsinki |
| §II-E | 5 m GPS noise: totals unbiased, time moved to neighbours | `e24_hel.py`, `e24_sim.py`, then `e24_report.py` | Helsinki, simulation |
| §II-A, footnote | Passages rebuilt without vehicle identifiers within 3 % | `tests/test_tracks.py` in `microsegments` (simulated line) | simulation |
| §II-C | Exact dynamic program gains 0.4 % of segments over the greedy pass | `e17_merge.py`, rule `best` | Brussels |
| §II-D | Placebo: 4.7 % of 17,947 comparisons flagged; Sep vs Oct; scenario 3 (avenue de Jette) | `d19_icde_tests.py <cache> [placebo\|jette\|months]` | Brussels |
| §II-F | 8.9 bytes per report with gtfs-rt-aggregator (Helsinki, 20 s) | `e27_storage_bench.py` | Helsinki |
| §II-F | Slider: re-segmenting from counts (60 ms) vs recounting from reports | `e27_slider.py <cache>` | Brussels |
| §III, scenarios 1–2 | Where the time goes on each tram line; traffic lights next to slow spots (65 vs 23 %) | `d9_anatomy.py <cache>` (reads `data_static/osm_traffic_signals_brussels.json`) | Brussels |
| §III, scenario 2 | Bus network (63 lines) vs tram network (18 lines): share of time in slow spots | `d20_bus.py <cache>`, `d20t_tram.py <cache>` | Brussels |
| §III, scenario 3 | Héros junction, tram 92: change dated to the morning of 28 Oct 2025 | `d13_day.py <cache> 92 2025-09-01 2025-12-12 50.80458 4.34217` | Brussels (needs Nov–Dec 2025, not in `data-v1`) |
| (supplementary) | End to end: GTFS-Realtime → gtfs-rt-aggregator → microsegments vs same-day 1 Hz truth | `e28_e2e.py` | Helsinki |
| (not in the paper) | Merging rules against held-out days | `e18_merge.py` (counts may differ slightly from `results/merge_icde23.md`) | Brussels |

## Helsinki data

1. **1 Hz ground truth.** Record the HFP stream (public MQTT broker, no
   account needed):
   ```bash
   python scripts/e6_record.py --out data/hsl_hfp/raw_vm --until 2026-11-25T00:00:00
   ```
   The paper uses weekdays 19, 20, 23 and 24 November 2026, 6–21 h local time,
   on routes 1003, 1004, 1006, 1007, 1009 (tram) and 1023, 1055 (bus). These
   recordings are in the `data-v1` release, so this step is only needed for
   new days.
2. **Timetable.** `hsl.zip` from the release (or the HSL GTFS valid on your
   recorded days) goes in `data/hsl_hfp/gtfs/`, then cut it down to the studied routes:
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
