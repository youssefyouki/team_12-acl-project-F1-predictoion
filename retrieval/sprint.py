"""
retrieval/sprint.py - add sprint-race points (from data/sprint_results.csv) to query rows.

The Neo4j graph only holds race results, so its point totals miss sprint points
(2021+). Race points + sprint points equal the official championship totals
(checked: Verstappen 395.5 / 454 / 575 for 2021-23, Perez 305 for 2022).

run_query() calls add_sprint_points() after a successful query. It only ADDS keys
and never changes existing ones:
    <points key>_incl_sprint   e.g. season_points_incl_sprint, points_incl_sprint
    sprint_points              (a_sprint_points / b_sprint_points for head-to-head)
When the CSVs are not found nothing is added and the caller keeps the caveat note.

Data directory: $F1_DATA_DIR, else <project root>/data.
"""
from __future__ import annotations

import os
import threading
from typing import Optional

import pandas as pd

_NA = [chr(92) + "N"]
_lock = threading.Lock()
_cache: dict = {}


def _data_dir() -> str:
    return os.environ.get("F1_DATA_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _tables() -> Optional[dict]:
    """sprint + race tables (cached per data dir), or None when the CSVs are missing."""
    d = _data_dir()
    with _lock:
        if d in _cache:
            return _cache[d]
        try:
            sp = pd.read_csv(os.path.join(d, "sprint_results.csv"), na_values=_NA)
            rc = pd.read_csv(os.path.join(d, "races.csv"), na_values=_NA)
            rs = pd.read_csv(os.path.join(d, "results.csv"), na_values=_NA,
                             usecols=["raceId", "driverId", "constructorId"])
        except (OSError, ValueError):
            _cache[d] = None
            return None
        races = rc[["raceId", "year", "circuitId"]]
        sp = sp[["raceId", "driverId", "constructorId", "points"]].merge(races, on="raceId")
        rs = rs.merge(races, on="raceId").drop_duplicates(["raceId", "driverId"])
        _cache[d] = {"sprint": sp, "results": rs}
        return _cache[d]


def _years(df, y0, y1):
    if y0 is not None:
        df = df[df.year >= y0]
    if y1 is not None:
        df = df[df.year <= y1]
    return df


def driver_points(driver_id, y0=None, y1=None):
    t = _tables()
    if t is None:
        return None
    s = _years(t["sprint"][t["sprint"].driverId == driver_id], y0, y1)
    return float(s.points.sum())


def constructor_points(constructor_id, y0=None, y1=None):
    t = _tables()
    if t is None:
        return None
    s = _years(t["sprint"][t["sprint"].constructorId == constructor_id], y0, y1)
    return float(s.points.sum())


def shared_driver_points(a, b, y0=None, y1=None, circuit_id=None,constructor_id=None):
    """Sprint points of each driver, in the races both started (same races as the h2h query)."""
    t = _tables()
    if t is None:
        return None
    rs = _years(t["results"], y0, y1)
    if circuit_id is not None:
        rs = rs[rs.circuitId == circuit_id]
    if constructor_id is not None:
        rs = rs[rs.constructorId == constructor_id]
    both = set(rs[rs.driverId == a].raceId) & set(rs[rs.driverId == b].raceId)
    s = t["sprint"][t["sprint"].raceId.isin(both)]
    return float(s[s.driverId == a].points.sum()), float(s[s.driverId == b].points.sum())


def _num(x):
    x = float(x)
    return int(x) if x.is_integer() else x


def add_sprint_points(intent: str, entities: dict, rows: list) -> bool:
    """Add the *_incl_sprint keys to rows in place. True when anything was added."""
    if not rows or _tables() is None:
        return False
    e = entities
    year, y0, y1 = e.get("year"), e.get("year_from"), e.get("year_to")
    if year and not (y0 or y1):
        y0 = y1 = year
    added = False
    r0 = rows[0]

    if intent == "driver_performance" and e.get("driver") and not e.get("circuit") \
            and not e.get("race"):
        key = next((k for k in ("season_points", "total_points", "career_points") if k in r0), None)
        if key:
            sp = driver_points(e["driver"], y0, y1)
            r0["sprint_points"] = _num(sp)
            r0[key + "_incl_sprint"] = _num(r0[key] + sp)
            added = True

    elif intent == "constructor_performance" and e.get("constructor") and "season_points" in r0:
        sp = constructor_points(e["constructor"], y0, y1)
        r0["sprint_points"] = _num(sp)
        r0["season_points_incl_sprint"] = _num(r0["season_points"] + sp)
        added = True

    elif intent == "season_history" and year and "points" in r0 and "driver_id" in r0:
        for r in rows:
            sp = driver_points(r["driver_id"], year, year)
            r["sprint_points"] = _num(sp)
            r["points_incl_sprint"] = _num(r["points"] + sp)
        added = True

    elif intent == "head_to_head" and "a_points" in r0 and e.get("driver") and e.get("driver_b") \
            and e.get("variant") != "teammates":
        both = shared_driver_points(e["driver"], e["driver_b"], y0, y1, e.get("circuit"),e.get("constructor"))
        if both is not None:
            r0["a_sprint_points"], r0["b_sprint_points"] = _num(both[0]), _num(both[1])
            r0["a_points_incl_sprint"] = _num(r0["a_points"] + both[0])
            r0["b_points_incl_sprint"] = _num(r0["b_points"] + both[1])
            added = True
    return added
