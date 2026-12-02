"""E6: record HSL high-frequency positioning (HFP, CC BY 4.0) from the public MQTT broker.

Subscribes to vehicle-position (vp) messages of all trams and of a few bus routes and
appends them to hourly gzip CSV files in data/hsl_hfp/raw/. Stops at --until (UTC ISO).
No credentials, no client identity beyond a random id.
"""
import argparse, csv, gzip, json, os, sys, time, uuid
from datetime import datetime, timezone
import paho.mqtt.client as mqtt

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--until", required=True)          # UTC ISO, e.g. 2026-11-20T23:00:00
ap.add_argument("--bus", default="2550,1055,1023")  # route ids
a = ap.parse_args()
until = datetime.fromisoformat(a.until).replace(tzinfo=timezone.utc).timestamp()
FIELDS = ["tsi", "veh", "oper", "desi", "route", "dir", "oday", "start", "lat", "long",
          "spd", "hdg", "odo", "drst", "stop", "loc", "dl", "jrn", "line", "occu"]
TOPICS = [("/hfp/v2/journey/ongoing/vp/tram/#", 0)] + \
         [(f"/hfp/v2/journey/ongoing/vp/bus/+/+/{r}/#", 0) for r in a.bus.split(",") if r]
state = {"hour": None, "fh": None, "w": None, "n": 0}

def writer(ts):
    hour = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y%m%dT%H")
    if hour != state["hour"]:
        if state["fh"]:
            state["fh"].close()
        path = os.path.join(a.out, f"vp_{hour}.csv.gz")
        new = not os.path.exists(path)
        state["fh"] = gzip.open(path, "at", newline="")
        state["w"] = csv.writer(state["fh"])
        if new:
            state["w"].writerow(["recv", "mode", "next_stop"] + FIELDS)
        state["hour"] = hour
    return state["w"]

def on_connect(c, u, f, rc, p=None):
    print("connected", rc, flush=True)
    c.subscribe(TOPICS)

def on_message(c, u, m):
    now = time.time()
    try:
        vp = json.loads(m.payload).get("VP")
        if not vp:
            return
        t = m.topic.split("/")
        mode = t[6] if len(t) > 6 else ""
        nxt = t[13] if len(t) > 13 else ""
        writer(now).writerow([f"{now:.3f}", mode, nxt] + [vp.get(k, "") for k in FIELDS])
        state["n"] += 1
        if state["n"] % 200000 == 0:
            print(datetime.now(timezone.utc).isoformat(), state["n"], flush=True)
    except Exception as e:  # keep recording
        print("err", e, flush=True)

c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="rec-" + uuid.uuid4().hex[:10])
c.on_connect = on_connect
c.on_message = on_message
c.tls_set()
c.reconnect_delay_set(1, 60)
c.connect("mqtt.hsl.fi", 8883, keepalive=60)
c.loop_start()
while time.time() < until:
    time.sleep(5)
c.loop_stop()
if state["fh"]:
    state["fh"].close()
print("done", state["n"], flush=True)
