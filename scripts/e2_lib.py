"""E2 helpers: one line loaded as the platform does, keeping the cube; per-line statistics."""
import datetime as dt, os, sys, time, resource
import numpy as np, polars as pl
sys.path.insert(0, os.path.dirname(__file__))
from common import data, query, OUT, FIGS, FIRST, LAST, TRAMS, ROOT  # noqa
from stibms import analysis as A
from microsegments.schema import Flag
from microsegments.dirdata import BAND_HOUR

SEED = 0
B = 200
AM, PM, DAY, EVE = (7, 9), (16, 19), (6, 21), (20, 24)
REASONS = [(Flag.LOW_COVERAGE, "low_coverage"), (Flag.FROZEN, "frozen"), (Flag.LINE_ABSENT, "line_absent"),
           (Flag.DEVIATION, "deviation"), (Flag.VEHICLE_RATIO, "vehicle_ratio")]


def lines_all():
    out = []
    for d in sorted(os.listdir(os.path.join(ROOT, "derived/v1/placed"))):
        ln = d.split("=")[1]
        if ln.isdigit() and ln not in ("1", "2", "5", "6"):
            out.append(ln)
    return sorted(out, key=int)


class Line:
    def __init__(self, line, **kw):
        t = time.time()
        self.data = data()
        self.q = query(line, **kw)
        self.dates = A.clamp(self.data, self.q.first, self.q.last)
        self.ld = A.load(self.data, self.q.line, self.dates)
        self.segs = A._segments(self.ld, self.q)
        self.cube = A._count(self.ld, self.segs, self.q)
        self.an, self.hd = A._analyse(self.data, self.cube, self.ld, self.segs, self.q, self.dates)
        self.mode = A.route_mode(self.data, self.q.line, self.dates)
        self.seconds = time.time() - t
        self.tick = self.an.params.tick_s

    def hotspots(self, B=B, seed=SEED):
        from microsegments.hotspots import hotspots
        return hotspots(self.an, B=B, seed=seed, links=self.ld.net.links)


def band(est, dd, hours, ks):
    """(O, P, N) per display segment over hours [a, z): ratio of sums."""
    hc = dd.hour_cols
    h = dd.cols[hc]
    sel = hc[(h >= hours[0]) & (h < hours[1])]
    N = est["obs"][0][sel][:, ks].sum(0)
    P = est["passages"][0][sel][:, ks].sum(0)
    with np.errstate(all="ignore"):
        O = np.where(P > 0, N / np.where(P > 0, P, 1), np.nan)
    return O, P, N


def display(dd):
    ks = dd.pattern_segs[dd.display_uid]
    return ks, dd.pattern_x0[dd.display_uid], dd.seg_len[ks], dd.seg_zone[ks]


def keep_mask(zone):
    """Segments of the line total: all but the first stop zone (terminus departure, platform rule)."""
    m = np.ones(len(zone), bool)
    if len(zone) and zone[0] == "stop":
        m[0] = False
    return m
