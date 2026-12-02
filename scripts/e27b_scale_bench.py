"""E27b (ICDE): the counting query at the scale of the demo. Located reports of all 66 Brussels lines, February-March 2025
(two months), stored as (i) Parquet as the platform writes it (one zstd file per line and month), (ii) PostgreSQL 16
(docker, shared_buffers 4 GB), index (line, service_date), (iii) DuckDB 2.0 native table. Query: reports per base segment
(pattern, link, 30 m bin), service day and hour for one line (9) over the two months. Median of 7 warm runs after one.
Bench venv; writes out/e27/scale.json."""
import os, glob, time, json, statistics, platform, tempfile, shutil
import polars as pl, duckdb, psycopg
SRC = os.path.join(os.environ["MS_DATA"], "derived/v1/placed")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "e27"); TMP = tempfile.mkdtemp(dir=OUT)
PG = os.environ.get("PG_DSN", "host=127.0.0.1 port=55499 user=postgres password=bench"); LINE = "9"
files = sorted(f for f in glob.glob(f"{SRC}/line=*/month=2025-0[23].parquet"))
COLS = ["ts", "service_date", "hour", "pattern_uid", "link_idx", "pos_m", "track_id"]
res = {"hardware": f"{platform.machine()}, {os.cpu_count()} threads", "files": len(files)}
def med(f, n=7):
    f(); t = []
    for _ in range(n):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return statistics.median(t)
res["parquet_bytes"] = sum(os.path.getsize(f) for f in files)
def frames():
    for f in files:
        ln = f.split("line=")[1].split("/")[0]
        yield pl.read_parquet(f, columns=COLS).filter(pl.col("count")) if False else pl.read_parquet(f, columns=COLS + ["count"]).filter(pl.col("count")).drop("count").with_columns(pl.lit(ln).alias("line"))
rows = 0
with psycopg.connect(PG, autocommit=True) as c:
    c.execute("drop table if exists placed")
    c.execute("create unlogged table placed (ts timestamptz, service_date date, hour smallint, pattern_uid text, link_idx smallint, pos_m real, track_id text, line text)")
    con = duckdb.connect(f"{TMP}/b.duckdb"); first = True
    for df in frames():
        rows += df.height
        with c.cursor().copy("copy placed from stdin") as cp:
            for r in df.iter_rows(): cp.write_row(r)
        con.register("x", df.to_arrow())
        con.execute("create table placed as select * from x" if first else "insert into placed select * from x"); con.unregister("x"); first = False
    c.execute("alter table placed set logged")
    c.execute("create index on placed (line, service_date)"); c.execute("vacuum analyze placed")
    res["rows"] = rows
    res["pg_bytes"] = c.execute("select pg_total_relation_size('placed')").fetchone()[0]
    Q = "select pattern_uid, link_idx, floor(pos_m / 30)::int, service_date, hour, count(*) from placed where line = %s group by 1, 2, 3, 4, 5"
    res["q_pg_s"] = med(lambda: c.execute(Q, (LINE,)).fetchall())
    res["result_rows"] = len(c.execute(Q, (LINE,)).fetchall())
con.execute("checkpoint"); con.close(); res["duck_bytes"] = os.path.getsize(f"{TMP}/b.duckdb")
con = duckdb.connect(f"{TMP}/b.duckdb", read_only=True)
QD = "select pattern_uid, link_idx, floor(pos_m / 30)::int, service_date, hour, count(*) from placed where line = ? group by all"
res["q_duck_s"] = med(lambda: con.execute(QD, [LINE]).fetchall())
lf = lambda: (pl.scan_parquet(f"{SRC}/line={LINE}/month=2025-0[23].parquet").filter(pl.col("count"))
              .group_by("pattern_uid", "link_idx", (pl.col("pos_m") / 30).floor().cast(pl.Int32).alias("b"), "service_date", "hour").len().collect())
res["q_parquet_polars_s"] = med(lf)
mem = duckdb.connect()
QP = f"select pattern_uid, link_idx, floor(pos_m / 30)::int, service_date, hour, count(*) from read_parquet('{SRC}/line={LINE}/month=2025-0[23].parquet') where count group by all"
res["q_parquet_duckdb_s"] = med(lambda: mem.execute(QP).fetchall())
json.dump(res, open(f"{OUT}/scale.json", "w"), indent=1); print(json.dumps(res, indent=1)); shutil.rmtree(TMP, ignore_errors=True)
