"""
cells1280_summary.py
====================
Whole-box means of the 3.46 cm signal of one full snapshot from the scan task files and the maps of test_cells_Tb.py (the
numbers of cell_test_summary.csv that come from the whole box; there are no cubes at 1280^3, so no resolution ladder).
  row  : one snapshot -> <out>/cells_summary_NNN.csv
         cell_uK       = sum V dT_b / sum V over all gas cells (the scans' sums, as test_cells_Tb.py merge prints)
         prod_uK       = mean of the map from the render inputs (dTb_production)
         igmC_share    = sum V dT_b of the cells with 1 + delta < C / the same sum over all cells
  table: all rows -> <out>/cells1280_summary.csv

  python cells1280_summary.py row   --dir <cells_158> --snap 158 --ntask 2 --out <dir>
  python cells1280_summary.py table --out <dir>
"""
import argparse
import csv
import glob
import os
import sys

import h5py
import numpy as np


def total(d):
    """float64 sum of a 3-D dataset, 64 planes at a time"""
    return sum(float(d[i:i + 64].astype(np.float64).sum()) for i in range(0, d.shape[0], 64))


def row(a):
    fs = sorted(glob.glob(os.path.join(a.dir, f"scan_He_{a.snap:03d}_[0-9][0-9][0-9].hdf5")))
    if len(fs) != a.ntask:
        sys.exit(f"STOP: {len(fs)} scan files in {a.dir}, expected {a.ntask}")
    sV = sVtb = 0.0
    n, igm = 0, {}
    for fn in fs:
        with h5py.File(fn, "r") as f:
            sV += float(f.attrs["sum_V"]); sVtb += float(f.attrs["sum_V_tb"]); n += int(f.attrs["n_cells"])
            for g in (k for k in f if k.startswith("V_tb_lt")):
                igm[float(g[7:])] = igm.get(float(g[7:]), 0.0) + total(f[g])
    with h5py.File(os.path.join(a.dir, f"cellmap_He_{a.snap:03d}.hdf5"), "r") as f:
        N = f["dTb_production"].shape[0]
        prod = total(f["dTb_production"]) / N**3
        z, render, jf = float(f.attrs["z"]), int(f.attrs["render_snap"]), f.attrs["J_files"]
    cell = sVtb / sV
    r = {"snap": a.snap, "z": f"{z:.5f}", "render": render, "grid": N, "n_cells": n, "prod_uK": f"{prod:.6e}",
         "cell_uK": f"{cell:.6e}", "prod_over_cell": f"{prod / cell:.5f}"}
    r.update({f"igm{c:g}_share": f"{igm[c] / sVtb:.5f}" for c in sorted(igm)})
    r["J_files"] = jf.decode() if isinstance(jf, bytes) else jf
    out = os.path.join(a.out, f"cells_summary_{a.snap:03d}.csv")
    with open(out + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader(); w.writerow(r)
    os.replace(out + ".part", out)
    print(", ".join(f"{k} {v}" for k, v in r.items()))


def table(a):
    rows = []
    for fn in sorted(glob.glob(os.path.join(a.out, "cells_summary_[0-9][0-9][0-9].csv"))):
        with open(fn) as f:
            rows += list(csv.DictReader(f))
    if not rows or any(list(r) != list(rows[0]) for r in rows):
        sys.exit(f"STOP: no rows in {a.out}, or rows with different columns")
    out = os.path.join(a.out, "cells1280_summary.csv")
    with open(out + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(out + ".part", out)
    print(f"wrote {out}: {len(rows)} snapshots")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="mode", required=True)
q = sub.add_parser("row")
q.add_argument("--dir", required=True); q.add_argument("--snap", type=int, required=True)
q.add_argument("--ntask", type=int, required=True); q.add_argument("--out", required=True)
sub.add_parser("table").add_argument("--out", required=True)
if __name__ == "__main__":
    a = p.parse_args()
    row(a) if a.mode == "row" else table(a)
