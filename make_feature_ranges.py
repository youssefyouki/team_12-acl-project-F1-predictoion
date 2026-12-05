"""
make_feature_ranges.py - derive prediction.FEATURE_RANGES from the full M1 modeling table.

Rebuilds the table (train 1950-2019 + validation 2020-21 + test 2022+) with
build_case_features.py, takes the observed min/max of every model feature, adds
10% headroom above the maximum (and below a negative minimum), and writes
model/feature_ranges.json. tests/test_prediction_validation.py checks that the
FEATURE_RANGES literal in prediction/__init__.py equals this file.

Usage:
    python make_feature_ranges.py [--data data] [--out model/feature_ranges.json]
"""
import argparse
import json
import math

from build_case_features import FEATURE_COLS, build_feature_table

HEADROOM = 0.10
INT_FEATURES = {
    "grid_filled", "grid_is_zero", "quali_pos", "quali_grid_gap", "has_quali",
    "is_first_race_driver", "is_first_race_constructor",
    "drv_standing_prev", "con_standing_prev",
}
FLAGS = {"grid_is_zero", "has_quali", "is_first_race_driver", "is_first_race_constructor"}
RATES = {"driver_podium_rate_5_filled", "constructor_podium_rate_5_filled"}


def derive(table):
    feats = {}
    for c in FEATURE_COLS:
        lo, hi = float(table[c].min()), float(table[c].max())
        if c in FLAGS or c in RATES:
            rmin, rmax = lo, hi              # natural bounds, no headroom
        else:
            rmin = math.floor(lo * (1 + HEADROOM)) if lo < 0 else lo
            rmax = math.ceil(hi * (1 + HEADROOM))
        typ = "int" if c in INT_FEATURES else "float"
        feats[c] = {"observed_min": lo, "observed_max": hi,
                    "min": int(rmin) if typ == "int" else float(rmin),
                    "max": int(rmax) if typ == "int" else float(rmax), "type": typ}
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="model/feature_ranges.json")
    args = ap.parse_args()
    t = build_feature_table(args.data)
    out = {"headroom": HEADROOM, "rows": int(len(t)),
           "years": [int(t.year.min()), int(t.year.max())],
           "features": derive(t)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for c, v in out["features"].items():
        print("%-34s observed %7.2f .. %7.2f   range %s .. %s (%s)"
              % (c, v["observed_min"], v["observed_max"], v["min"], v["max"], v["type"]))
    print("wrote", args.out, "from", out["rows"], "rows,", out["years"])


if __name__ == "__main__":
    main()
