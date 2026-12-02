"""Shared loading for the paper experiments: the local mirror of the platform's derived files,
read exactly as the platform does (stibms.analysis)."""
import datetime as dt
import os
import polars as pl
from stibms.data import Data
from stibms import analysis as A
from stibms.queries import Query

ROOT = os.environ["MS_DATA"]
OUT = os.path.join(os.path.dirname(__file__), "..", "out")
FIGS = os.path.join(os.path.dirname(__file__), "..", "figs")
FIRST, LAST = dt.date(2025, 2, 17), dt.date(2025, 5, 30)
TRAMS = ["3", "4", "7", "8", "9", "10", "18", "19", "25", "35", "39", "51", "55", "62", "81", "82", "92", "93", "97"]

def data():
    return Data(ROOT, cache_dir=os.environ.get("MS_CACHE", "cache"))

def query(line, **kw):
    return Query(line=str(line), first=kw.pop("first", FIRST), last=kw.pop("last", LAST), **kw)

def run(line, **kw):
    return A.run(data(), query(line, **kw))
