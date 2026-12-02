"""Check the Appendix B data before replacing the metallicity figure.

On Engaging, run python metallicity.py for the estimates in the December 1 figure.
After running Changhyun's existing box-merge and table steps, run
python metallicity.py --whole-box /path/to/metallicity to check the new table
against the individual merged outputs and the epochs used in the figure.
Only CSV tables are read. Plotted curves and text still need to be updated together.
"""
import argparse
import csv
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

ROOT = Path("/orcd/data/mvogelsb/004/chcho/metallicity")
VARIANTS = [f"dTb_{i:02d}" for i in range(13)]


def read_table(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {(r["line"], r["source"], int(r["snap"])): r for r in rows}
    if len(rows) != len(result) or not rows:
        raise ValueError(f"Empty table or duplicate epochs in {path}")
    return result


def match(value, expected, label, tol=1e-10):
    value, expected = float(value), float(expected)
    if not (isfinite(value) and isfinite(expected) and isclose(value, expected, rel_tol=tol, abs_tol=1e-12)):
        raise ValueError(f"{label}: {value} versus {expected}")


def audit(archive, whole_box=None):
    published = read_table(archive / "cubes_merge_2026-11-29/metallicity_global.csv")
    expected = Counter((line, source) for line, source, snap in published)
    if expected != {("H", "cells"): 3, ("He", "cells"): 23, ("H", "map640"): 31}:
        raise ValueError("The reference figure's epoch list changed. Check the new figure selection.")
    table = read_table(whole_box / "metallicity_global.csv") if whole_box else published
    missing = sorted(published.keys() - table.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} reference epochs, beginning with {missing[:4]}")
    for key, reference in published.items():
        line, source, snap = key
        row = table[key]
        match(row["z"], reference["z"], f"redshift at {key}")
        if source == "map640":
            path = (whole_box or archive) / f"H640_{snap:03d}.csv"
            fid_col = "map_mean"
        elif whole_box:
            path = whole_box / f"box_{line}/box_{line}_{snap:03d}.csv"
            fid_col = "box_fid"
        else:
            path = archive / f"cubes_merge_2026-11-29/cells_{line}_{snap:03d}.csv"
            fid_col = "box_fid"
        records = read_table(path)
        if set(records) != {key}:
            raise ValueError(f"Unexpected identity in {path}")
        raw = records[key]
        if source == "map640" and (int(raw["stride"]) != 1 or int(raw["npix"]) != 640**3):
            raise ValueError(f"Incomplete grid in {path}")
        fid = float(raw[fid_col])
        if source == "map640" and not isfinite(fid):
            fid = float(raw["fid_here"])
        match(row["fiducial"], fid, f"fiducial at {key}")
        match(raw["z"], reference["z"], f"source redshift at {key}")
        if whole_box and source == "cells":
            deviation = float(raw["check_sum_V_tb"])
            if not 0 <= deviation <= 1e-6:
                raise ValueError(f"Fiducial scan residual {deviation} in {path}")
            match(fid, reference["fiducial"], f"whole-box scan at {key}", tol=1e-6)
        for col in VARIANTS:
            match(row[col], raw[col], f"{col} at {key}")
    print(f"Matched {len(published)} epochs and {len(published)*len(VARIANTS)} variant values.")
    for key in [("H", "cells", s) for s in (48, 57, 66)] + [("He", "cells", s) for s in (106, 116, 121, 126, 131)]:
        r = table[key]
        changes = [100 * (float(r[c])/float(r["fiducial"]) - 1) for c in VARIANTS]
        print(f"{key[0]} z={float(r['z']):.4f}  Z=1e-5 {changes[0]:+.4f}%  Z=0.04 {changes[-1]:+.4f}%")
    # The extrema can move to another output or another metallicity after a rerun.
    for line in ("H", "He"):
        changes = []
        for key in published:
            if key[0] == line:
                r = table[key]
                for col in VARIANTS:
                    changes.append((100*(float(r[col])/float(r["fiducial"])-1), float(r["z"]), col))
        for label, (diff, z, col) in [("min", min(changes)), ("max", max(changes))]:
            print(f"{line} {label} {diff:+.4f}% at z={z:.4f} ({col})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT)
    parser.add_argument("--whole-box", type=Path)
    args = parser.parse_args()
    audit(args.archive, args.whole_box)
