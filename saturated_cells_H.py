"""
saturated_cells_H.py
====================
21 cm signal without the spin-temperature calculation, on Lumina's gas cells (whole box; user, 2026-12-05: full
snapshots 48, 57, 66 at z = 10.01 / 8.90 / 8.00, where the 640^3 maps of saturated_H.py are least accurate; z < 8 from
the 640^3 maps). The gas-cell counterpart of saturated_H.py, for the spin-temperature appendix.

Every gas cell of the full snapshot, with the conventions of the gas-cell scan (test_cells_Tb.py: prep_cells, Phys;
star-forming cells neutral), two variants of delta T_b:
  sat : T_S >> T_gamma (saturated):                 dT_b = P x_HI (1+delta)
  tk  : T_S = T_K (full coupling, gas T kept):       dT_b = P x_HI (1+delta) (1 - T_g/T_K) x_CMB,
        x_CMB = (1 - e^-tau)/tau, tau_21 = tauTs_c n_HI / T_K (tb_physics.wf_xcmb, the production optical-depth factor)
with P, T_g, tauTs_c, rho_mean, rho_unit of tb_physics.Line('H', spin_model=1) / test_cells_Tb.Phys, i.e. the
constants and x_HI (1+delta) = rho (1 - x_HII) / (Omega_b rho_crit) of the scan's own delta T_b. Neither needs J_alpha or
a T_S solve. The production (full T_S) whole-box mean is the gas-cell scan's own sum (sum_V_tb / sum_V of its files);
it is not recomputed here.

Layout as metallicity_global.py box: each of the scan's row blocks is split into --split tasks. 'merge' requires the
task files to tile the snapshot exactly once and every block's sum V to equal the scan's (the same cells).

  python saturated_cells_H.py box   --snap 48 --snapdir <snapshots> --scan-dir <cell_test_H_48> --out <dir> --task 0
  python saturated_cells_H.py merge --snap 48 --scan-dir <cell_test_H_48> --out <dir>
Writes <out>/satcells_NNN_TTTT.npz (task sums) and <out>/satcells_NNN.csv (merge).
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

from metallicity_global import scan_files, task_rows
from tb_physics import wf_xcmb


def variants(P, c):
    """sat, tk delta T_b [mK] of the cells c (prep_cells)"""
    from tb_physics import X_H, M_H
    L = P.L
    sig = c["rho"] * (1.0 - c["xHII"]) / P.rho_mean                       # as Phys.tb (x_HI (1 + delta))
    nHI = (1.0 - c["xHII"]) * X_H * c["rho"] * P.rho_unit * (1.0 + P.z)**3 / M_H   # proper cm^-3
    T = c["T"]
    if not (np.all(np.isfinite(sig)) and np.all(np.isfinite(T)) and np.all(T > 0)):
        raise ValueError("non-finite x_HI (1+delta) or T, or T <= 0")
    sat = L.P * sig
    tk = L.P * sig * (1.0 - L.Tg / T) * wf_xcmb(L.tauTs_c * nHI / T)
    return sat, tk


def cmd_box(a):
    from test_cells_Tb import Snapshot, Phys, prep_cells
    a.line = "H"
    fs, A, A_all = scan_files(a)
    S = Snapshot(a.snapdir, a.snap)
    sm = int(A.get("spin_model", 1))
    if sm != 1:
        sys.exit(f"STOP: the H scan used spin model {sm}")
    P = Phys(S, "H", 1)
    if abs(S.z - float(A["z"])) > 1e-6 or abs(P.rho_mean / float(A["rho_mean"]) - 1) > 1e-9:
        sys.exit(f"STOP: snapshot z {S.z} / rho_mean {P.rho_mean} vs scan files {A['z']} / {A['rho_mean']}")
    if int(sum(int(x.get("n_cells", 0)) for x in A_all)) not in (0, S.n):
        sys.exit(f"STOP: the scan files hold {sum(int(x.get('n_cells', 0)) for x in A_all)} cells, the snapshot {S.n}")
    b, sub, r0, r1, blk = task_rows(A_all, a.task, a.split)
    if a.max_rows:
        r1 = min(r1, r0 + a.max_rows)
    print(f"H snapshot {a.snap}: z = {S.z:.5f}, P = {P.L.P:.6e} mK, T_g = {P.L.Tg:.4f} K; task {a.task} = scan block {b} "
          f"(rows {blk[0]:,}-{blk[1]:,}), part {sub}/{a.split}: rows {r0:,}-{r1:,} ({r1 - r0:,} cells)"
          f"{'  [TIMING RUN: --max-rows, no output written]' if a.max_rows else ''}", flush=True)
    SV = SVsat = SVtk = 0.0
    ncell = 0
    t0 = time.time()
    for i0 in range(r0, r1, a.rows):
        i1 = min(r1, i0 + a.rows)
        c = prep_cells(S, i0, i1)
        del c["pos"]
        sat, tk = variants(P, c)
        V = c["V"]
        SV += V.sum(); SVsat += np.sum(V * sat); SVtk += np.sum(V * tk)
        ncell += i1 - i0
        el = time.time() - t0
        print(f"  rows {ncell:,}/{r1 - r0:,}: {el / 60:.1f} min; {el / ncell * 1e6:.2f} us per cell; "
              f"<dT_b> sat {SVsat / SV:+.6g}, T_S=T_K {SVtk / SV:+.6g} mK", flush=True)
    rate = (time.time() - t0) / max(ncell, 1)
    if a.max_rows:
        print(f"TIMING: {rate * 1e6:.2f} us per cell on this node -> {rate * (blk[1] - blk[0]) / a.split / 3600:.2f} h per "
              f"task (--split {a.split}), {rate * S.n / 3600:.1f} task-hours for the whole snapshot ({S.n:,} cells)")
        return
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"satcells_{a.snap:03d}_{a.task:04d}.npz")
    np.savez(fn + ".part.npz", SV=SV, SVsat=SVsat, SVtk=SVtk, ncell=ncell, rows=np.array([r0, r1]), block=b, sub=sub,
             split=a.split, task=a.task, z=S.z, snap=a.snap, scan_dir=os.path.abspath(a.scan_dir))
    os.replace(fn + ".part.npz", fn)
    print(f"wrote {fn} ({(time.time() - t0) / 3600:.2f} h, {rate * 1e6:.2f} us per cell)")


def cmd_merge(a):
    a.line = "H"
    fs = sorted(f for f in glob.glob(os.path.join(a.out, f"satcells_{a.snap:03d}_*.npz")) if not f.endswith(".part.npz"))
    if not fs:
        sys.exit(f"no task files for snapshot {a.snap} in {a.out}")
    D = [np.load(f) for f in fs]
    split = {int(d["split"]) for d in D}
    if len(split) != 1:
        sys.exit(f"STOP: task files with different --split {sorted(split)}")
    split = split.pop()
    _, A, A_all = scan_files(a)
    blocks = sorted(tuple(int(v) for v in x["rows"]) for x in A_all)
    got = sorted(int(d["task"]) for d in D)
    if got != list(range(len(blocks) * split)):
        miss = sorted(set(range(len(blocks) * split)) - set(got))
        sys.exit(f"STOP: {len(D)} task files, need {len(blocks) * split}; missing tasks {miss[:20]}")
    rows = sorted(tuple(int(v) for v in d["rows"]) for d in D)
    if rows[0][0] != 0 or any(rows[i][1] != rows[i + 1][0] for i in range(len(rows) - 1)) or rows[-1][1] != blocks[-1][1]:
        sys.exit("STOP: the task rows do not tile the snapshot exactly once")
    # check: every block's sum V equals the gas-cell scan's (the same cells)
    sv_b = {}
    for d in D:
        sv_b[int(d["block"])] = sv_b.get(int(d["block"]), 0.0) + float(d["SV"])
    worst_v = max(abs(sv_b[blocks.index(tuple(int(v) for v in x["rows"]))] / float(x["sum_V"]) - 1.0) for x in A_all)
    if not np.isfinite(worst_v) or worst_v > 1e-9:
        sys.exit(f"STOP: sum V per block differs from the gas-cell scan by up to {worst_v:.1e}")
    SV = sum(float(d["SV"]) for d in D)
    sat = sum(float(d["SVsat"]) for d in D) / SV
    tk = sum(float(d["SVtk"]) for d in D) / SV
    prod = sum(float(x["sum_V_tb"]) for x in A_all) / sum(float(x["sum_V"]) for x in A_all)
    z = float(D[0]["z"])
    if any(abs(float(d["z"]) - float(A["z"])) > 1e-6 for d in D):
        sys.exit(f"STOP: task files at z {sorted({float(d['z']) for d in D})}, the scan at z {float(A['z'])}")
    sv = lambda k: (A[k].decode() if isinstance(A[k], bytes) else str(A[k])) if k in A else "-"
    if sv("J_files").strip() == "none":
        sys.exit("STOP: this scan used J = 0 (--J none): its sums are not the production delta T_b")
    n = int(sum(int(d["ncell"]) for d in D))
    print(f"H snapshot {a.snap}, z = {z:.4f}: {len(D)} task files, {n:,} cells (every cell of the snapshot); "
          f"max |sum V per block / scan - 1| = {worst_v:.1e}; production from the scan's J: J_files {sv('J_files')}, "
          f"J_b_files {sv('J_b_files')}, render_snap {sv('render_snap')}")
    print(f"  <dT_b> production (scan, full T_S) {prod:+.6g} mK; saturated {sat:+.6g} mK (ratio {sat / prod:.4f}); "
          f"T_S = T_K {tk:+.6g} mK (ratio {tk / prod:.4f}); 1 - prod/sat = {1 - prod / sat:.4f} (~ signal-weighted <T_g/T_S> "
          f"where tau_21 << 1; not exact: x_CMB < 1 in cold dense gas)")
    fn = os.path.join(a.out, f"satcells_{a.snap:03d}.csv")
    with open(fn, "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["snap", "z", "n_cells", "mean_prod", "mean_sat", "mean_tk", "sat_over_prod", "tk_over_prod",
                    "check_sum_V"])
        w.writerow([a.snap, repr(z), n, repr(prod), repr(sat), repr(tk), repr(sat / prod), repr(tk / prod), repr(worst_v)])
    print(f"wrote {fn}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("box", "merge"):
        c = sub.add_parser(nm)
        c.add_argument("--snap", type=int, required=True)
        c.add_argument("--scan-dir", required=True, help="the H gas-cell scan of this snapshot (row blocks, sums)")
        c.add_argument("--out", required=True)
        if nm == "box":
            c.add_argument("--snapdir", required=True)
            c.add_argument("--task", type=int, required=True, help="0 .. (scan blocks x --split) - 1")
            c.add_argument("--split", type=int, default=1, help="tasks per scan row block")
            c.add_argument("--rows", type=int, default=2_000_000, help="rows read at a time")
            c.add_argument("--max-rows", type=int, help="timing run: only this many rows, nothing written")
    a = p.parse_args()
    {"box": cmd_box, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
