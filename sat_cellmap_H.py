"""
sat_cellmap_H.py
================
Power spectrum of the saturated 21 cm signal (T_S >> T_gamma) on Lumina's gas cells, for the spin-temperature
appendix (user, 2026-12-06: compare the saturated assumption with the gas cells in the power spectrum too; full
snapshots 48, 57, 66, z = 10.01 / 8.90 / 8.00; below z = 8 the 640^3 maps). Option A of 2026-12-06: the H gas-cell scans are --grids slim (V and V_tb
only), so the saturated map needs one more pass over the cells.

Saturated dT_b of a cell (the 'sat' of saturated_cells_H.py, conventions of the gas-cell scan, test_cells_Tb.prep_cells):
    sat = P x_HI (1+delta) = P rho (1 - x_HII) / rho_mean,   x_HII = 0 for star-forming cells,   V = m / rho,
P = tb_physics.Line('H', spin_model=1).P, rho_mean = Omega_b rho_crit (test_cells_Tb.Phys). It needs only Coordinates,
Masses, Density, HII_Fraction and StarFormationRate, so the task reads those five fields (not InternalEnergy, HeII,
HeIII: the speed of these runs is set by the shared filesystem). On the first chunk of every task the result is checked
bit for bit against prep_cells + saturated_cells_H.variants.

  task : rows of one scan row block / --split; deposits sum V sat of the cells on the scan's 640^3 grid exactly as the
         scan deposits V and V_tb (test_cells_Tb.render_index, the scan's axis order, nearest pixel of the cell centre).
         Writes <out>/satgrid_NNN_TTTT.hdf5 (V_sat, float32, render index order; float64 sums as attributes).
  merge: sums the task grids; with the scan's V and V_tb grids builds the gas-cell maps
             production = V_tb / V   (= cellmap_H_NNN.hdf5:dTb_cell, checked per pixel)
             saturated  = V_sat / V
         Checks: the task files tile the snapshot once; sum V per scan block equals the scan's; the grids' sums equal
         the float64 sums; no empty pixel; the whole-box saturated mean equals satcells_NNN.csv (saturated_cells_H.py
         merge, every cell). Then both spectra with ps_from_map.spectrum (the C estimator and bins), and bands next to
         the 640^3 ones of saturated_H.py (saturated_H_<render>.npz) if --sat640-dir is given. Writes
         <out>/sat_cellmap_H_NNN.npz and <out>/PS_cell{prod,sat}_H_NNN.out. The maps themselves are not written.

  python -u sat_cellmap_H.py task  --snap 48 --snapdir <snapshots> --scan-dir cell_test_H_48 --out <dir> --task 0 --split 2
  python -u sat_cellmap_H.py merge --snap 48 --snapdir <snapshots> --scan-dir cell_test_H_48 --out <dir> \
      --satcells-csv saturated_cells_H/satcells_048.csv --sat640-dir saturated_H
"""
import argparse
import csv
import glob
import os
import sys
import time

import h5py
import numpy as np

from metallicity_global import scan_files, task_rows
from ps_from_map import spectrum, BINS_PS

KB = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)     # h/cMpc, printed bands


def band(kc, D2, cnt, k0):
    """mode-weighted Delta^2 over |log10(k / k0)| < 0.05, k0 in h/cMpc (kc in h/ckpc); as saturated_H.band"""
    k = kc * 1e3
    sel = (np.abs(np.log10(k / k0)) < 0.05) & (cnt > 0)
    return np.sum(D2[sel] * cnt[sel]) / np.sum(cnt[sel]) if sel.any() else np.nan


def write_ps(path, z, N, kc, D2, Pb, cnt):
    """C PS-file format (as saturated_H.write_ps)"""
    with open(path + ".part", "w") as fo:
        fo.write(f"{z:g}\n{BINS_PS}\n1\n1\n{N**3:15d}\n")
        for i in range(BINS_PS):
            fo.write(f"{kc[i]:g} {D2[i]:g} {Pb[i]:g} {cnt[i]:g} 0\n")
    os.replace(path + ".part", path)


def setup(a):
    """scan files, snapshot, physics; the scan's grid size and axis order"""
    from test_cells_Tb import Snapshot, Phys
    a.line = "H"
    fs, A, A_all = scan_files(a)
    if any(int(x.get("spin_model", 1)) != 1 for x in A_all):
        sys.exit("STOP: the H scan did not use spin model 1")
    S = Snapshot(a.snapdir, a.snap)
    P = Phys(S, "H", 1)
    if abs(S.z - float(A["z"])) > 1e-6 or abs(P.rho_mean / float(A["rho_mean"]) - 1) > 1e-9:
        sys.exit(f"STOP: snapshot z {S.z} / rho_mean {P.rho_mean} vs scan files {A['z']} / {A['rho_mean']}")
    if int(sum(int(x["n_cells"]) for x in A_all)) != S.n:
        sys.exit(f"STOP: the scan files hold {sum(int(x['n_cells']) for x in A_all)} cells, the snapshot {S.n}")
    order = tuple(int(v) for v in A["order"])
    with h5py.File(fs[0], "r") as f:
        N = f["V"].shape[0]
    return fs, A, A_all, S, P, order, N


def sat_cells(S, P, i0, i1):
    """position, V and saturated dT_b [mK] of rows i0:i1, from the five fields they need (as prep_cells + variants)"""
    pos = S.read("Coordinates", i0, i1)
    m = S.read("Masses", i0, i1)
    rho = S.read("Density", i0, i1)
    sf = S.read("StarFormationRate", i0, i1) > 0
    xHII = np.where(sf, 0.0, S.read("HII_Fraction", i0, i1))
    V = m / rho
    sat = P.L.P * (rho * (1.0 - xHII) / P.rho_mean)
    if not np.all(np.isfinite(sat)) or not np.all(np.isfinite(V)):
        raise ValueError(f"non-finite V or sat in rows {i0}-{i1}")
    return pos, V, sat


def cmd_task(a):
    from test_cells_Tb import prep_cells, render_index
    from saturated_cells_H import variants
    fs, A, A_all, S, P, order, N = setup(a)
    b, sub, r0, r1, blk = task_rows(A_all, a.task, a.split)
    if a.max_rows:
        r1 = min(r1, r0 + a.max_rows)
    print(f"H snapshot {a.snap}: z = {S.z:.5f}, P = {P.L.P:.6e} mK; grid {N}^3, axis order {order}; task {a.task} = scan "
          f"block {b} (rows {blk[0]:,}-{blk[1]:,}), part {sub}/{a.split}: rows {r0:,}-{r1:,} ({r1 - r0:,} cells)"
          f"{'  [TIMING RUN: --max-rows, no output written]' if a.max_rows else ''}", flush=True)
    fn = os.path.join(a.out, f"satgrid_{a.snap:03d}_{a.task:04d}.hdf5")
    if not a.max_rows and os.path.exists(fn):
        sys.exit(f"STOP: {fn} exists (snapshot {a.snap} task {a.task} already done)")
    G = np.zeros(N**3)
    SV = SVsat = 0.0
    ncell = 0
    t0 = time.time()
    t1, n1 = None, 0                               # time and cells after the first chunk (which also runs the check)
    for i0 in range(r0, r1, a.rows):
        i1 = min(r1, i0 + a.rows)
        pos, V, sat = sat_cells(S, P, i0, i1)
        if i0 == r0:                               # the five-field reader is the satcells / scan definition, bit for bit
            c = prep_cells(S, i0, i1)
            s0, _ = variants(P, c)
            same = np.array_equal(c["pos"], pos) and np.array_equal(c["V"], V) and np.array_equal(s0, sat)
            print(f"  check, first chunk ({i1 - i0:,} cells) vs prep_cells + saturated_cells_H.variants: "
                  f"{'identical' if same else 'DIFFERENT'}", flush=True)
            if not same:
                sys.exit("STOP: the five-field reader differs from prep_cells / variants")
            del c, s0
        i, j, k = render_index(pos, S.box, N, order)
        G += np.bincount((i * N + j) * N + k, V * sat, minlength=N**3)
        SV += V.sum(); SVsat += np.sum(V * sat)
        ncell += i1 - i0
        if t1 is None:
            t1, n1 = time.time(), ncell
        el = time.time() - t0
        print(f"  rows {ncell:,}/{r1 - r0:,}: {el / 60:.1f} min; {el / ncell * 1e6:.2f} us per cell; <dT_b,sat> "
              f"{SVsat / SV:+.6g} mK", flush=True)
    rate = (time.time() - t0) / max(ncell, 1)
    if a.max_rows:
        if ncell > n1:                             # without the first chunk: it rereads every field for the check
            rate = (time.time() - t1) / (ncell - n1)
        else:
            print("  (one chunk only: the rate includes the first-chunk check; use --max-rows >= 4 x --rows)")
        print(f"TIMING: {rate * 1e6:.2f} us per cell on this node -> {rate * (blk[1] - blk[0]) / a.split / 3600:.2f} h per "
              f"task (--split {a.split}), {rate * S.n / 3600:.1f} task-hours for the whole snapshot ({S.n:,} cells)")
        return
    os.makedirs(a.out, exist_ok=True)
    with h5py.File(fn + ".part", "w") as fo:
        fo.create_dataset("V_sat", data=G.reshape(N, N, N).astype(np.float32))
        fo.attrs.update({"SV": SV, "SVsat": SVsat, "SVsat_grid": float(G.sum()), "ncell": ncell,
                         "rows": np.array([r0, r1]), "block": b, "sub": sub, "split": a.split, "task": a.task, "z": S.z,
                         "snap": a.snap, "N": N, "order": np.array(order), "scan_dir": os.path.abspath(a.scan_dir)})
    os.replace(fn + ".part", fn)
    print(f"wrote {fn} ({(time.time() - t0) / 3600:.2f} h, {rate * 1e6:.2f} us per cell)")


def cmd_merge(a):
    fs, A, A_all, S, P, order, N = setup(a)
    render = int(A["render_snap"])
    print(f"H snapshot {a.snap}: z = {S.z:.5f}, render {render}, box {S.box:g} ckpc/h, P = {P.L.P:.9e} mK; "
          f"{len(fs)} scan files in {a.scan_dir}", flush=True)
    # inputs that can stop the run come first
    with open(a.satcells_csv) as f:
        row = next(csv.DictReader(f))
    if int(row["snap"]) != a.snap or abs(float(row["z"]) - S.z) > 1e-6:
        sys.exit(f"STOP: {a.satcells_csv} is snapshot {row['snap']} at z {row['z']}")
    mean_sat_cells = float(row["mean_sat"])
    s640 = None
    if a.sat640_dir:
        f640 = os.path.join(a.sat640_dir, f"saturated_H_{render}.npz")
        s640 = np.load(f640)
        if int(s640["snap"]) != render or abs(float(s640["z"]) - S.z) > 1e-4:
            sys.exit(f"STOP: {f640} is render {int(s640['snap'])} at z {float(s640['z'])}")
    cm = a.cellmap or os.path.join(a.scan_dir, f"cellmap_H_{a.snap:03d}.hdf5")
    if not os.path.exists(cm):
        sys.exit(f"STOP: no {cm}")

    # task files: complete, tiling the snapshot once, the same cells as the scan blocks
    tf = sorted(glob.glob(os.path.join(a.out, f"satgrid_{a.snap:03d}_*.hdf5")))
    if not tf:
        sys.exit(f"STOP: no task files satgrid_{a.snap:03d}_*.hdf5 in {a.out}")
    T = []
    for f in tf:
        with h5py.File(f, "r") as h:
            T.append({k: h.attrs[k] for k in h.attrs} | {"file": f})
    split = {int(t["split"]) for t in T}
    if len(split) != 1:
        sys.exit(f"STOP: task files with different --split {sorted(split)}")
    split = split.pop()
    blocks = sorted(tuple(int(v) for v in x["rows"]) for x in A_all)
    got = sorted(int(t["task"]) for t in T)
    if got != list(range(len(blocks) * split)):
        miss = sorted(set(range(len(blocks) * split)) - set(got))
        sys.exit(f"STOP: {len(T)} task files, need {len(blocks) * split}; missing tasks {miss[:20]}")
    rows = sorted(tuple(int(v) for v in t["rows"]) for t in T)
    if rows[0][0] != 0 or any(rows[i][1] != rows[i + 1][0] for i in range(len(rows) - 1)) or rows[-1][1] != blocks[-1][1]:
        sys.exit("STOP: the task rows do not tile the snapshot exactly once")
    if any(int(t["N"]) != N or tuple(int(v) for v in t["order"]) != order or abs(float(t["z"]) - S.z) > 1e-6 for t in T):
        sys.exit("STOP: a task file has another grid size, axis order or z than the scan")
    sv_b = {}
    for t in T:
        sv_b[int(t["block"])] = sv_b.get(int(t["block"]), 0.0) + float(t["SV"])
    worst_v = max(abs(sv_b[blocks.index(tuple(int(v) for v in x["rows"]))] / float(x["sum_V"]) - 1.0) for x in A_all)
    print(f"  check, {len(T)} task files (split {split}); sum V per scan block vs the scan: max {worst_v:.1e}")
    if not np.isfinite(worst_v) or worst_v > 1e-9:
        sys.exit("STOP: sum V per block differs from the gas-cell scan")

    # grids (float64 sums of the float32 files, in sorted file order as the scan merge)
    Gs = None
    worst_t = 0.0
    for t in T:
        with h5py.File(t["file"], "r") as h:
            g = h["V_sat"][()].astype(np.float64)
        # each task: its stored float32 grid vs the float64 grid it summed (SVsat_grid), and that vs its direct sum
        # (V sat >= 0, so float32 storage changes the grid sum by at most 2^-24 = 6e-8 of it; --tol-task 1e-7)
        worst_t = max(worst_t, abs(g.sum() / float(t["SVsat_grid"]) - 1), abs(float(t["SVsat_grid"]) / float(t["SVsat"]) - 1))
        if Gs is None:
            Gs = g
        else:
            Gs += g
        del g
    print(f"  check, {len(T)} task grids: max |grid sum / task float64 sums - 1| = {worst_t:.1e}", flush=True)
    if not worst_t <= a.tol_task:
        sys.exit("STOP: a task grid does not reproduce its own sums")
    GV = GVt = None
    sV = sVt = 0.0
    for fn in fs:
        with h5py.File(fn, "r") as f:
            if tuple(int(x) for x in f.attrs["order"]) != order:
                sys.exit(f"STOP: axis order differs in {fn}")
            if GV is None:
                GV, GVt = f["V"][()].astype(np.float64), f["V_tb"][()].astype(np.float64)
            else:
                GV += f["V"][()]; GVt += f["V_tb"][()]
            sV += float(f.attrs["sum_V"]); sVt += float(f.attrs["sum_V_tb"])
        print(f"  read {os.path.basename(fn)}", flush=True)
    SVsat = sum(float(t["SVsat"]) for t in T)
    SV = sum(float(t["SV"]) for t in T)
    d1, d2, d3 = GV.sum() / sV - 1, GVt.sum() / sVt - 1, Gs.sum() / SVsat - 1
    print(f"  check, grid sums vs float64 sums: scan V {d1:+.2e}, scan V dT_b {d2:+.2e}, task V sat {d3:+.2e}")
    if not max(abs(d1), abs(d2), abs(d3)) <= a.tol_sum:
        sys.exit("STOP: the grids do not reproduce the float64 sums")
    n_empty = int((GV == 0).sum())
    print(f"  check, pixels without a cell centre: {n_empty:,} of {N**3:,}")
    if n_empty:
        sys.exit("STOP: empty pixels (the production cell map holds the 640^3 value there; not handled here)")
    mean_sat = SVsat / SV
    dm = mean_sat / mean_sat_cells - 1
    print(f"  check, whole-box saturated mean {mean_sat:+.9g} mK vs satcells {mean_sat_cells:+.9g} ({dm:+.2e}); "
          f"production (scan) {sVt / sV:+.9g} mK")
    if not abs(dm) <= a.tol_mean:
        sys.exit("STOP: the saturated mean does not reproduce satcells")

    prod = (GVt / GV).reshape(N, N, N)
    del GVt
    with h5py.File(cm, "r") as f:
        ref = f["dTb_cell"][()]
    if ref.shape != prod.shape:
        sys.exit(f"STOP: {cm}:dTb_cell is {ref.shape}, the grids {prod.shape}")
    dmap = float(np.max(np.abs(prod - ref) / np.maximum(np.abs(prod), 1e-12 * float(np.max(np.abs(prod))))))
    print(f"  check, production map V_tb / V vs {os.path.basename(cm)}:dTb_cell: max per-pixel |diff| / |map| = {dmap:.2e}")
    del ref
    if not dmap <= a.tol_map:
        sys.exit("STOP: the production map differs from dTb_cell")
    sat = (Gs / GV).reshape(N, N, N)
    del Gs, GV
    if not (np.all(np.isfinite(sat)) and np.all(np.isfinite(prod))):
        sys.exit("STOP: non-finite map values")

    res = {"z": S.z, "snap": a.snap, "render": render, "box_ckpc_h": S.box, "N": N, "mean_prod_V": sVt / sV,
           "mean_sat_V": mean_sat, "mean_prod_map": prod.mean(), "mean_sat_map": sat.mean()}
    for nm, m in (("prod", prod), ("sat", sat)):
        kc, D2, Pb, cnt = spectrum(m, S.box)
        res[f"D2_cell_{nm}"] = D2
        write_ps(os.path.join(a.out, f"PS_cell{nm}_H_{a.snap:03d}.out"), S.z, N, kc, D2, Pb, cnt)
        print(f"  spectrum of the gas-cell {nm} map done", flush=True)
    del prod, sat
    res.update({"k_h_ckpc": kc, "count": cnt})
    if s640 is not None and not (np.allclose(s640["k_h_ckpc"], kc, rtol=1e-12) and np.array_equal(s640["count"], cnt)):
        print("  WARNING: the 640^3 npz has other k bins; no 640^3 columns")
        s640 = None

    print(f"  <dT_b> [mK], volume-weighted over the cells: prod {sVt / sV:.5f}, sat {mean_sat:.5f} "
          f"(x{mean_sat / (sVt / sV):.4f})")
    if s640 is not None:
        print(f"  640^3 render {render} (saturated_H.py; rho_mean = box-mean render Density, 0.4% above Omega_b rho_crit, "
              f"so ~0.8% in the P640/Pcell columns): means prod {float(s640['mean_prod']):.5f}, "
              f"sat {float(s640['mean_sat']):.5f} mK")
    hdr = "  k [h/cMpc]  D2 cell prod  D2 cell sat   cell sat/prod"
    if s640 is not None:
        hdr += "   640 sat/prod   P640/Pcell prod   P640/Pcell sat"
    print(hdr)
    for k0 in KB:
        dp, ds = band(kc, res["D2_cell_prod"], cnt, k0), band(kc, res["D2_cell_sat"], cnt, k0)
        res[f"band_{k0:g}_cell_prod"], res[f"band_{k0:g}_cell_sat"] = dp, ds
        line = f"  {k0:9g}   {dp:11.4g}   {ds:11.4g}   {ds / dp:13.4f}"
        if s640 is not None:
            p6, s6 = band(kc, s640["D2_prod"], cnt, k0), band(kc, s640["D2_sat"], cnt, k0)
            line += f"   {s6 / p6:12.4f}   {p6 / dp:15.4f}   {s6 / ds:14.4f}"
        print(line)
    out = os.path.join(a.out, f"sat_cellmap_H_{a.snap:03d}.npz")
    np.savez(out + ".part.npz", **res)
    os.replace(out + ".part.npz", out)
    print(f"  wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("task", "merge"):
        c = sub.add_parser(nm)
        c.add_argument("--snap", type=int, required=True)
        c.add_argument("--snapdir", required=True, help="full-snapshot directory")
        c.add_argument("--scan-dir", required=True, help="the H gas-cell scan (scan_H_NNN_TTT.hdf5, cellmap_H_NNN.hdf5)")
        c.add_argument("--out", required=True)
        if nm == "task":
            c.add_argument("--task", type=int, required=True, help="0 .. (scan blocks x --split) - 1")
            c.add_argument("--split", type=int, default=2, help="tasks per scan row block")
            c.add_argument("--rows", type=int, default=10_000_000, help="rows read at a time (~8 GB peak)")
            c.add_argument("--max-rows", type=int, help="timing run: only this many rows, nothing written")
        else:
            c.add_argument("--cellmap", help="production cell map (default <scan-dir>/cellmap_H_NNN.hdf5)")
            c.add_argument("--satcells-csv", required=True, help="satcells_NNN.csv of saturated_cells_H.py merge")
            c.add_argument("--sat640-dir", help="saturated_H.py output directory (saturated_H_<render>.npz; optional)")
            c.add_argument("--tol-mean", type=float, default=1e-6, help="saturated mean vs satcells, relative")
            c.add_argument("--tol-sum", type=float, default=1e-6, help="grid sums vs float64 sums, relative")
            c.add_argument("--tol-map", type=float, default=1e-6, help="V_tb / V vs dTb_cell, per pixel, relative")
            c.add_argument("--tol-task", type=float, default=1e-7, help="each task grid vs its own float64 sums, relative")
    a = p.parse_args()
    {"task": cmd_task, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
