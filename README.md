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
| `brussels_base.tar` | STIB-MIVB GTFS archive, ingestion markers, line networks, per-segment counts (`linkcube`), passages, coverage, patterns |
| `brussels_placed_2024-autumn.tar` | Located reports, all lines, Sep–Oct 2024 |
| `brussels_placed_2025-spring.tar` | Located reports, all lines, Feb–May 2025 |
| `brussels_placed_2025-autumn.tar` | Located reports, all lines, Sep–Oct 2025 |
| `helsinki_hfp_1hz_2026-11.tar` | HSL HFP 1 Hz vehicle positions, hourly gzip CSV, 19–24 Nov 2026 (`raw_vm/`) |
| `helsinki_gtfs_2026-11.tar.gz` | HSL GTFS valid on those days (`hsl.zip`; cut it with `scripts/e6_gtfs.py`) |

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

## Paper result → script

| Paper | Result | Script | Data |
|---|---|---|---|
| Table I, §II-F | Fixed 30 m vs error-bounded segments against 1 Hz truth at 20/40/60 s; measured/stated error ratio; γ = 1 | `e22_prep.py` then `e26_hel_truth.py`, then `e26_hel_truth.py report` | Helsinki |
| Table I | Interpolation rows; error bounds at 80/95/99 % confidence (z·σ ≤ ε) | `e26b_interp.py`, `e26c_conf.py` (each with `report`) | Helsinki |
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
