"""
build_case_features.py - rebuild M1's pre-race feature table from the raw F1 CSVs.

Mirrors the M1 notebook (cells 101, 111, 133, 135, 138):
  - non-starters F/W/E removed, one row per (raceId, driverId), Indy 500 removed
  - grid_filled = grid, or last_slot + 1 when grid == 0 (never 0); grid_is_zero flag
  - driver / constructor form over the PREVIOUS 5 races (shift(1), debut -> 0)
  - quali_pos / has_quali / quali_grid_gap
  - drv_*/con_* standings after the previous round (round + 1 shift, missing -> 0)
"""
from __future__ import annotations

import os

import pandas as pd

NON_STARTER = ["F", "W", "E"]
NA = ["\\N"]


def _read(data_dir: str, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir, name), na_values=NA, **kw)


def build_feature_table(data_dir: str = "data") -> pd.DataFrame:
    results = _read(data_dir, "results.csv")
    races = _read(data_dir, "races.csv")
    quali = _read(data_dir, "qualifying.csv")
    drivers = _read(data_dir, "drivers.csv")
    cons = _read(data_dir, "constructors.csv")
    circuits = _read(data_dir, "circuits.csv")
    drv_std = _read(data_dir, "driver_standings.csv")
    con_std = _read(data_dir, "constructor_standings.csv")

    m = results[~results["positionText"].astype(str).isin(NON_STARTER)].copy()
    m["_ret"] = (~m["positionText"].astype(str).str.isnumeric()).astype(int)
    m = (m.sort_values(["raceId", "driverId", "_ret", "positionOrder"])
          .drop_duplicates(["raceId", "driverId"], keep="first").drop(columns="_ret"))
    info = races[["raceId", "year", "round", "date", "circuitId", "name"]].rename(
        columns={"name": "race_name"})
    m = m.merge(info, on="raceId", how="left")
    m = m[~(m["race_name"].str.contains("Indianapolis 500", case=False, na=False)
            & (m["year"] <= 1960))]
    m["podium"] = (m["positionOrder"] <= 3).astype(int)
    m = (m[["raceId", "driverId", "constructorId", "year", "round", "date", "race_name",
            "circuitId", "grid", "positionOrder", "points", "podium"]]
         .sort_values(["date", "raceId", "driverId"]).reset_index(drop=True))

    m["grid_is_zero"] = (m["grid"] == 0).astype(int)
    last_slot = m.groupby("raceId")["grid"].transform("max")
    m["grid_filled"] = m["grid"].where(m["grid"] > 0, last_slot + 1)
    assert m["grid_filled"].min() >= 1

    out = m.sort_values(["year", "round", "raceId", "driverId"]).copy()
    g = out.groupby("driverId")
    out["driver_podium_rate_5"] = g["podium"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    out["driver_points_avg_5"] = g["points"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    out["is_first_race_driver"] = (g.cumcount() == 0).astype(int)

    team = (out.groupby(["constructorId", "raceId", "year", "round"], as_index=False)
               .agg(team_podium=("podium", "mean"), team_points=("points", "sum"))
               .sort_values(["year", "round", "raceId"]))
    tg = team.groupby("constructorId")
    team["constructor_podium_rate_5"] = tg["team_podium"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    team["constructor_points_avg_5"] = tg["team_points"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    team["is_first_race_constructor"] = (tg.cumcount() == 0).astype(int)
    out = out.merge(team[["constructorId", "raceId", "constructor_podium_rate_5",
                          "constructor_points_avg_5", "is_first_race_constructor"]],
                    on=["constructorId", "raceId"], how="left")
    for c in ["driver_podium_rate_5", "driver_points_avg_5",
              "constructor_podium_rate_5", "constructor_points_avg_5"]:
        out[c + "_filled"] = out[c].fillna(0)

    q = quali[["raceId", "driverId", "position"]].rename(columns={"position": "quali_pos"})
    out = out.merge(q, on=["raceId", "driverId"], how="left")
    out["has_quali"] = out["quali_pos"].notna().astype(int)
    out["quali_pos"] = out["quali_pos"].fillna(out["grid_filled"])
    out["quali_grid_gap"] = out["grid_filled"] - out["quali_pos"]

    rr = races[["raceId", "year", "round"]]
    d = (drv_std[["raceId", "driverId", "points", "position"]].merge(rr, on="raceId")
         .rename(columns={"points": "drv_pts_prev", "position": "drv_standing_prev"})
         .drop(columns="raceId"))
    d["round"] += 1
    c = (con_std[["raceId", "constructorId", "points", "position"]].merge(rr, on="raceId")
         .rename(columns={"points": "con_pts_prev", "position": "con_standing_prev"})
         .drop(columns="raceId"))
    c["round"] += 1
    out = out.merge(d, on=["driverId", "year", "round"], how="left")
    out = out.merge(c, on=["constructorId", "year", "round"], how="left")
    for col in ["drv_pts_prev", "drv_standing_prev", "con_pts_prev", "con_standing_prev"]:
        out[col] = out[col].fillna(0)

    out = out.merge(drivers[["driverId", "forename", "surname"]], on="driverId", how="left")
    out["driver_name"] = out["forename"] + " " + out["surname"]
    out = out.merge(cons[["constructorId", "name"]].rename(columns={"name": "constructor_name"}),
                    on="constructorId", how="left")
    out = out.merge(circuits[["circuitId", "name"]].rename(columns={"name": "circuit_name"}),
                    on="circuitId", how="left")
    return out.sort_values(["date", "raceId", "driverId"]).reset_index(drop=True)


FEATURE_COLS = [
    "grid_filled", "grid_is_zero", "quali_pos", "quali_grid_gap", "has_quali",
    "driver_podium_rate_5_filled", "driver_points_avg_5_filled", "is_first_race_driver",
    "constructor_podium_rate_5_filled", "constructor_points_avg_5_filled",
    "is_first_race_constructor", "drv_pts_prev", "drv_standing_prev",
    "con_pts_prev", "con_standing_prev",
]


def row_to_record(row) -> dict:
    """Model input record: 15 pre-race features plus the IDs used for target encoding."""
    rec = {c: (int(row[c]) if float(row[c]).is_integer() and c not in (
        "driver_podium_rate_5_filled", "driver_points_avg_5_filled",
        "constructor_podium_rate_5_filled", "constructor_points_avg_5_filled",
        "drv_pts_prev", "con_pts_prev") else float(row[c])) for c in FEATURE_COLS}
    rec["driverId"] = int(row["driverId"])
    rec["constructorId"] = int(row["constructorId"])
    rec["circuitId"] = int(row["circuitId"])
    return rec
