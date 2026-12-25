"""
check_map_norm.py
=================
How much does the normalisation of the gas-cell 3.46 cm map change its statistics? (user, 2026-12-25)

Every gas cell is put whole into the pixel that holds its centre. With V = sum of the cell volumes in a pixel and
S = sum of (cell volume x cell delta T_b), both stored by test_cells_Tb.py scan:
  gas  : S / V          the map used until now (test_cells_Tb.py merge): volume-weighted average of the pixel's cells
  pixel: S / V_pixel    the signal in the pixel per pixel volume; its box mean is the gas-cell mean exactly
V differs from V_pixel because cells stick out of their pixel, more so for smaller pixels.

The two maps are compared on the scan's grid and, from the same sums added up over 2^3 pixels, on the grid with half
the pixels per side (1280^3 and 640^3, same cells and same J): mean, one-point statistics (make_vid.py vid_logbins),
VID in common bins, power spectrum (same modes for every map) and correlation coefficient of the two maps.
Also the spectrum of V / V_pixel - 1, which would be 0 everywhere for an exact deposit.

Only reads the scan files and the merged map (which must equal S / V). Writes only into --out (small tables):
  onepoint_NNN.csv, ps_NNN.csv, vid_NNN.csv

  python check_map_norm.py --scandir .../He1280/cells_158 --snap 158 --ntask 2 --out .../He1280/check_norm
"""
import argparse
import glob
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

from make_vid import BOX_CMPC, vid_logbins

NAMES = ("gas", "pixel")


def read_scans(scandir, line, snap, ntask):
    """V and S = V_tb summed over the task files [float64], box sums, axis order; stops unless every cell is in once"""
    files = sorted(f for f in glob.glob(os.path.join(scandir, f"scan_{line}_{snap:03d}_*.hdf5")))
    if len(files) != ntask:
        sys.exit(f"ERROR: {len(files)} task files in {scandir}, expected --ntask {ntask}")
    V = S = order = None
    rows, sV, sS, ncell = [], 0.0, 0.0, 0
    for fn in files:
        with h5py.File(fn, "r") as f:
            A = f.attrs
            o = tuple(int(x) for x in A["order"])
            if int(A["snap"]) != snap or (order is not None and o != order):
                sys.exit(f"ERROR: {fn}: snapshot {int(A['snap'])}, axis order {o}")
            order = o
            rows.append(tuple(int(x) for x in A["rows"]))
            sV += float(A["sum_V"]); sS += float(A["sum_V_tb"]); ncell += int(A["n_cells"])
            if V is None:
                V, S = f["V"][()].astype(np.float64), f["V_tb"][()].astype(np.float64)
            else:
                V += f["V"][()]; S += f["V_tb"][()]
        print(f"  read {os.path.basename(fn)}", flush=True)
    rows.sort()
    if rows[0][0] != 0 or any(rows[i][1] != rows[i + 1][0] for i in range(len(rows) - 1)) or ncell != rows[-1][1]:
        sys.exit(f"ERROR: the task files do not hold every cell exactly once: rows {rows}, {ncell} cells")
    return V, S, sV, sS, order, ncell


def coarsen(g):
    """sum over 2^3 pixels"""
    n = g.shape[0] // 2
    return g.reshape(n, 2, n, 2, n, 2).sum(axis=(1, 3, 5))


def spectra(fields, L, edges):
    """power spectra of the fields and the cross-spectrum of the first two, in the bins `edges` [2 pi / L = 1].
    The modes and their weights are those of ps_from_map.py (all rfft elements, kz = 0 plane counted twice)."""
    N = fields[0].shape[0]
    F = [np.fft.rfftn(m - m.mean(dtype=np.float64).astype(m.dtype)) for m in fields]
    n1 = np.fft.fftfreq(N, 1.0 / N)**2
    nz = np.arange(N // 2 + 1)**2
    nb = len(edges) - 1
    cnt, ksum = np.zeros(nb), np.zeros(nb)
    P, X = np.zeros((len(F), nb)), np.zeros(nb)
    for i in range(N):
        k = np.sqrt(n1[i] + n1[:, None] + nz[None, :])
        ok = (k >= 1.0) & (k < N / 2)
        k = k[ok]
        b = np.searchsorted(edges, k, side="right") - 1
        cnt += np.bincount(b, minlength=nb); ksum += np.bincount(b, k, minlength=nb)
        s = [f[i][ok].astype(np.complex128) for f in F]
        for j, q in enumerate(s):
            P[j] += np.bincount(b, q.real**2 + q.imag**2, minlength=nb)
        if len(s) > 1:
            X += np.bincount(b, s[0].real * s[1].real + s[0].imag * s[1].imag, minlength=nb)
    fac = L**3 / float(N)**6 / np.maximum(cnt, 1)
    return cnt, ksum / np.maximum(cnt, 1), P * fac, X * fac


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scandir", required=True, help="directory with scan_He_NNN_TTT.hdf5 and RIN_cell_He_NNN.hdf5")
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--line", default="He")
    ap.add_argument("--ntask", type=int, required=True, help="expected number of scan files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    V, S, sV, sS, order, ncell = read_scans(a.scandir, a.line, a.snap, a.ntask)
    N0 = V.shape[0]
    rin = os.path.join(a.scandir, f"RIN_cell_{a.line}_{a.snap:03d}.hdf5")
    with h5py.File(rin, "r") as f:
        box, z = float(f.attrs["box_ckpc_h"]), float(f.attrs["z"])
        if tuple(int(x) for x in f.attrs["order"]) != order:
            sys.exit(f"ERROR: axis order of {rin} differs from the scans")
        old = f["rin"][()]
    if old.shape != V.shape:
        sys.exit(f"ERROR: {rin} is {old.shape}, the scans {V.shape}")
    if (V <= 0).any():
        sys.exit(f"ERROR: {int((V <= 0).sum()):,} pixels without a gas cell: S / V is not defined there")
    L = box / 1e3                                       # cMpc/h
    kf = 2 * np.pi / L
    mean_cell = sS / sV
    m = (S / V).astype(np.float32)
    dmax = float(np.abs(m - old).max() / np.abs(old).max())
    drel = float((np.abs(m - old) / np.maximum(np.abs(old), 1e-30)).max())
    print(f"snapshot {a.snap}, z = {z:.5f}, {ncell:,} gas cells, {N0}^3")
    print(f"  check: S / V against {os.path.basename(rin)}: largest difference {drel:.1e} of the pixel, {dmax:.1e} of the map maximum")
    if drel > 1e-5:
        sys.exit("ERROR: S / V is not the merged map")
    print(f"  check: sum V / box volume = {V.sum() / box**3:.8f}; sum S (grid) / sum S (cells) = {S.sum() / sS:.8f}")
    print(f"  gas-cell mean {mean_cell:.6e} uK\n")
    del old, m
    os.makedirs(a.out, exist_ok=True)

    edges = 10**(-0.05 + 0.1 * np.arange(int(np.ceil(10 * np.log10(N0 / 2) + 0.5)) + 1))      # units of 2 pi / L
    one, ps, vids = [], {}, []
    for lev in range(2):
        N = N0 >> lev
        if lev:
            V, S = coarsen(V), coarsen(S)
        vpix = (box / N)**3
        cov = (V / vpix)
        print(f"{N}^3: gas volume / pixel volume: std {cov.std():.4f}, 1% {np.percentile(cov, 1):.4f}, 99% {np.percentile(cov, 99):.4f}", flush=True)
        maps = [(S / V).astype(np.float32), (S / vpix).astype(np.float32)]
        lo = min(float(q[q > 0].min()) for q in maps); hi = max(float(q.max()) for q in maps)
        ve = np.logspace(np.log10(max(lo, 1e-9)), np.log10(hi), 101)
        ve[-1] *= 1 + 1e-6
        for name, q in zip(NAMES, maps):
            st = vid_logbins(q.ravel(), BOX_CMPC / N, 100)[2]
            st["mean"] = float(q.mean(dtype=np.float64))
            one.append({"grid": N, "norm": name, "mean_over_cell": st["mean"] / mean_cell, **st})
            h = np.histogram(q, bins=ve)[0]
            vids.append(pd.DataFrame({"grid": N, "norm": name, "Tb_lo": ve[:-1], "Tb_hi": ve[1:],
                                      "vid_prob": h / (q.size * np.diff(ve)), "fraction": h / q.size}))
        cnt, kn, P, X = spectra(maps + [cov.astype(np.float32)], L, edges)
        del maps, cov
        with np.errstate(invalid="ignore", divide="ignore"):
            ps[N] = pd.DataFrame({"grid": N, "k": kn * kf, "modes": cnt, "P_gas": P[0], "P_pixel": P[1], "P_volume": P[2],
                                  "r_gas_pixel": X / np.sqrt(P[0] * P[1])})
        print(f"  spectra done, {(time.time() - t0) / 60:.1f} min", flush=True)

    one = pd.DataFrame(one)
    one.to_csv(os.path.join(a.out, f"onepoint_{a.snap:03d}.csv"), index=False)
    for q in ps.values():                               # False: the coarser grid holds only part of the modes of the bin
        q["same_modes"] = q["modes"].to_numpy() == ps[N0]["modes"].to_numpy()
    pd.concat(ps.values()).query("modes > 0").to_csv(os.path.join(a.out, f"ps_{a.snap:03d}.csv"), index=False)
    vids = pd.concat(vids)
    vids.to_csv(os.path.join(a.out, f"vid_{a.snap:03d}.csv"), index=False)

    print("\nONE-POINT STATISTICS [uK] (gas = S / V, used until now; pixel = S / pixel volume)")
    print(one[["grid", "norm", "mean", "mean_over_cell", "median", "std", "skewness", "kurtosis", "p05", "p95", "max"]].to_string(
        index=False, float_format=lambda x: f"{x:.5g}"))
    print("  mean_over_cell = 1 for pixel holds by construction.")
    H, Q = ps[N0], ps[N0 // 2]
    amp = {n: float(np.diff(np.log(one[one["grid"] == n]["mean"]))[0]) for n in ps}       # ln(mean pixel / mean gas)
    d = lambda k, P_: k**3 * P_ / (2 * np.pi**2)
    print(f"\nPOWER SPECTRUM: k [h/cMpc], modes, Delta^2 of the gas map at {N0}^3 [uK^2]; then ratios (same modes in each)")
    print(f"  pixel/gas at {N0}^3 | pixel/gas at {N0 // 2}^3 | {N0}^3/{N0 // 2}^3 for gas | for pixel | r(gas, pixel) at {N0}^3 | "
          f"Delta^2 of V / V_pixel at {N0}^3")
    kny2 = kf * N0 / 4                                  # Nyquist wavenumber of the coarser grid
    for i in np.flatnonzero(H["modes"] > 0):
        h, q = H.iloc[i], Q.iloc[i]
        both = q["modes"] == h["modes"]                 # the coarser grid holds all modes of this bin
        c = (f"{q['P_pixel'] / q['P_gas']:.4f}  {h['P_gas'] / q['P_gas']:.4f}  {h['P_pixel'] / q['P_pixel']:.4f}" if both
             else "   -       -       -  ")
        print(f"  {h['k']:8.4f} {int(h['modes']):11d}  {d(h['k'], h['P_gas']):.4e}  {h['P_pixel'] / h['P_gas']:.4f}  {c}  "
              f"{h['r_gas_pixel']:.5f}  {d(h['k'], h['P_volume']):.3e}")
    print(f"  (Nyquist wavenumber: {2 * kny2:.2f} at {N0}^3, {kny2:.2f} at {N0 // 2}^3)")
    print(f"  From the means alone, pixel/gas would be (mean pixel / mean gas)^2 = {np.exp(2 * amp[N0]):.4f} at {N0}^3, "
          f"{np.exp(2 * amp[N0 // 2]):.4f} at {N0 // 2}^3.")
    print(f"  {N0}^3/{N0 // 2}^3 for pixel tends to 1 at low k by construction; at higher k both columns include the smoothing by the "
          f"{N0 // 2}^3 pixel,\n  which is not an error of either map.")
    print(f"\nVID at {N0}^3: fraction of the pixels in each range of delta T_b [uK]")
    v = vids[vids["grid"] == N0]
    g, p = (v[v["norm"] == n].reset_index(drop=True) for n in NAMES)
    for i in range(0, 100, 5):
        fg, fp = g["fraction"][i:i + 5].sum(), p["fraction"][i:i + 5].sum()
        print(f"  {g['Tb_lo'][i]:.3e} - {g['Tb_hi'][i + 4]:.3e}:  gas {fg:.4e}  pixel {fp:.4e}  pixel/gas "
              + (f"{fp / fg:.4f}" if fg > 0 else "-"))
    print(f"\nwrote {a.out}/onepoint_{a.snap:03d}.csv, ps_{a.snap:03d}.csv, vid_{a.snap:03d}.csv; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
