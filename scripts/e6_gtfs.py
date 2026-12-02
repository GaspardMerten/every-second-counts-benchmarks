"""E6: cut the HSL GTFS down to the routes studied (the full stop_times is 1.1 GB)."""
import zipfile, os, polars as pl
SRC = "data/hsl_hfp/gtfs/hsl.zip"; OUT = "data/hsl_hfp/gtfs/sub"
ROUTES = ["1003", "1004", "1006", "1007", "1009", "1023", "1055"]
os.makedirs(OUT, exist_ok=True)
z = zipfile.ZipFile(SRC)
tmp = "data/hsl_hfp/gtfs/full"; os.makedirs(tmp, exist_ok=True)
for f in ["agency.txt", "calendar.txt", "calendar_dates.txt", "routes.txt", "shapes.txt", "stops.txt", "stop_times.txt", "trips.txt", "feed_info.txt"]:
    if not os.path.exists(f"{tmp}/{f}"):
        z.extract(f, tmp)
rd = lambda f: pl.scan_csv(f"{tmp}/{f}", infer_schema_length=0)
routes = rd("routes.txt").filter(pl.col("route_id").is_in(ROUTES)).collect()
trips = rd("trips.txt").filter(pl.col("route_id").is_in(ROUTES)).collect()
st = rd("stop_times.txt").join(trips.lazy().select("trip_id"), on="trip_id", how="semi").collect(engine="streaming")
stops = rd("stops.txt").collect()
stops = stops.filter(pl.col("stop_id").is_in(st["stop_id"].unique().to_list()) | pl.col("stop_id").is_in(stops.filter(pl.col("stop_id").is_in(st["stop_id"].unique().to_list()))["parent_station"].drop_nulls().unique().to_list()))
shapes = rd("shapes.txt").filter(pl.col("shape_id").is_in(trips["shape_id"].unique().to_list())).collect()
cal = rd("calendar.txt").filter(pl.col("service_id").is_in(trips["service_id"].unique().to_list())).collect()
cald = rd("calendar_dates.txt").filter(pl.col("service_id").is_in(trips["service_id"].unique().to_list())).collect()
for n, d in [("routes", routes), ("trips", trips), ("stop_times", st), ("stops", stops), ("shapes", shapes), ("calendar", cal), ("calendar_dates", cald), ("agency", rd("agency.txt").collect()), ("feed_info", rd("feed_info.txt").collect())]:
    d.write_csv(f"{OUT}/{n}.txt"); print(n, d.height)
os.remove(f"{tmp}/stop_times.txt")
