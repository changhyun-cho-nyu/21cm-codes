"""
check_J_res.py
==============
Is J_alpha converged in resolution? J_alpha computed on the 1280^3 grid (SFR_eff and LuminosityAGN of ren_1280,
same codes) against the production 640^3 J, at one render, and what the difference does to delta T_b.

J is linear in the sources, and ren_640 is the 2x2x2 average of ren_1280, so the 1280^3 J averaged 2x2x2 should
be close to the 640^3 J; they differ by the shell quadrature (the innermost shell is one cell wide and the 200 log
shells start at one cell, so the shells change at every radius) and by the emission inside one 640^3 cell.
What 1280^3 adds is J inside a 640^3 cell, which matters for delta T_b only where it correlates with the gas
and where the coupling is not saturated (x_alpha not >> 1).

Printed:
  J      <J> of both; the 1280^3 J averaged 2x2x2 (J12b) against J640: per-cell ratio percentiles, J-weighted rms,
         P ratio and r(k); rms of J inside a 640^3 cell (J1280 / its 2x2x2 mean - 1); the H I-weighted J on the
         1280^3 fields with J1280 and with J640 repeated.
  dT_b   four maps on the 640^3 grid, physics of tb_physics.py (as test_resolution_Tb.py, real space):
           A  1280^3 fields, J1280, averaged 2x2x2
           B  1280^3 fields, J640 repeated 2x2x2, averaged  (= the "1280" level of test_resolution_Tb.py)
           C  640^3 fields, J640                            (= production)
           D  640^3 fields, J12b
           E  1280^3 fields, J12b repeated 2x2x2, averaged
         The J resolution effect is A vs B (1280^3 fields) and D vs C (640^3 fields): mean ratio,
         rms of the difference (its mean removed; the mean is the ratio) over std, P ratio and r(k).
         A vs B splits into E vs B (J on 640^3 scales: the quadrature) and A vs E (J inside a 640^3 cell).
         A vs C is fields and J together.
  Each J file's Redshift attribute (if present) must match the render's.

Usage
-----
  python check_J_res.py --line H --snap 156 --dir640 <ren_640> --dir1280 <ren_1280> \\
         --J640 Jalpha_H_156.hdf5 --J640 Jalpha_AGN_H_156.hdf5 \\
         --J1280 Jalpha_H_156.hdf5 --J1280 Jalpha_AGN_H_156.hdf5   (the 1280^3 files)  [--chunk 4]
Memory: ~25 GB peak (seven 640^3 maps, P(k), a 1280^3 slab); ~4 h at spin model 1 (printed after the first step).
"""
import argparse
import sys
import time

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

from tb_physics import SRC, X_H, Y_HE, M_H, OMEGA_L_DEFAULT, Line
from check_tb_choices import spectra
from test_resolution_Tb import FIELDS, Render, blk, rep


def open_J(files, shape, z):
    fs = [h5py.File(fn, "r") for fn in files]
    ds = [f[next(k for k in f if isinstance(f[k], h5py.Dataset) and f[k].ndim == 3)] for f in fs]
    for fn, d in zip(files, ds):
        if d.shape != shape:
            sys.exit(f"ERROR: {fn} has shape {d.shape}, expected {shape}")
        zj = d.attrs.get("Redshift", d.file.attrs.get("Redshift"))
        if zj is not None and abs(float(zj) - z) > 1e-3:
            sys.exit(f"ERROR: {fn} is at z = {float(zj):.4f}, the render at z = {z:.4f}")
        print(f"  {fn}: dataset {d.name}, z = {'n/a' if zj is None else '%.4f' % float(zj)}")
    return ds


def compare(tag, ref, x, box):
    """x against ref (both 640^3 float32): mean ratio, rms(x-ref)/std(ref), P ratio and r(k)"""
    mr, mx = float(ref.astype(np.float64).mean()), float(x.astype(np.float64).mean())
    d = (x.astype(np.float64) - ref)
    rms = float(np.sqrt(np.mean((d - d.mean())**2)) / ref.astype(np.float64).std())
    kc, cnt, P, X = spectra([ref, x], box)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = X[0] / np.sqrt(P[0] * P[1])
    sel = np.flatnonzero((cnt > 0) & (P[0] > 0))
    pick = sorted({int(sel[np.argmin(abs(kc[sel] - q))]) for q in (0.03, 0.1, 0.3, 1.0, 2.0, 5.0)})
    print(f"  {tag}: mean ratio {mx / mr if mr != 0 else np.nan:.6f}  ({mx:+.5e} / {mr:+.5e}),"
          f"  rms(diff - mean diff)/std {rms:.3e}")
    print("      P ratio / r(k):  " + "  ".join(f"k={kc[i]:.2f}: {P[1][i] / P[0][i]:.4f}/{r[i]:.4f}" for i in pick))
    pr = P[1][sel] / P[0][sel]
    print(f"      over all {len(sel)} bins: P ratio {pr.min():.4f} .. {pr.max():.4f}, r >= {np.nanmin(r[sel]):.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--line", choices=["H", "He"], default="H")
    p.add_argument("--spin-model", type=int, choices=[0, 1], default=1)
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--dir640", required=True)
    p.add_argument("--dir1280", required=True)
    p.add_argument("--J640", action="append", required=True, help="640^3 J files of the line (stars, AGN), summed")
    p.add_argument("--J1280", action="append", required=True, help="1280^3 J files, same sources, summed")
    p.add_argument("--chunk", type=int, default=4, help="640^3 planes per step")
    a = p.parse_args()
    if len(a.J640) != len(a.J1280):
        sys.exit("ERROR: give the same sources (stars, AGN) at both resolutions")

    R6, R12 = Render(a.dir640, a.snap), Render(a.dir1280, a.snap)
    N = R6.N
    if R12.N != 2 * N:
        sys.exit(f"ERROR: grids {N} and {R12.N} are not 1 : 2")
    hd = R6.hd
    z = float(hd["Redshift"]) if "Redshift" in hd else 1.0 / float(hd["Time"]) - 1.0
    if abs(float(R12.hd.get("Redshift", z)) - z) > 1e-4:
        sys.exit(f"ERROR: redshift of {R12.d} differs")
    h = float(hd["HubbleParam"])
    om, ob = float(hd.get("Omega0", 0.30964144)), float(hd.get("OmegaBaryon", 0.048975))
    ol = float(hd.get("OmegaLambda", OMEGA_L_DEFAULT))
    rho_unit = float(hd["UnitMass_in_g"]) * h**2 / float(hd["UnitLength_in_cm"])**3
    box = float(hd["BoxSize"]) / 1000.0                                   # cMpc/h
    L = Line(a.line, z, h, om, ob, ol, spin_model=a.spin_model)
    print(f"constants: {SRC}; snap {a.snap}, z = {z:.4f}, line {a.line}, spin model {a.spin_model}, "
          f"prefactor {L.P:.6e} {L.unit}")
    J6d, J12d = open_J(a.J640, (N,) * 3, z), open_J(a.J1280, (2 * N,) * 3, z)
    t0 = time.time()
    m6 = R6.mean_density()
    print(f"  <Density> 640^3 = {m6:.6e}")

    def tb_of(F, Jx):
        rho, T = F["Density"], F["Temperature"]
        xHII, fII, fIII = F["HII_Fraction"], F["HeII_Fraction"], F["HeIII_Fraction"]
        nH = X_H * rho * rho_unit * (1.0 + z)**3 / M_H
        sig = rho * (1.0 - xHII) / m6 if a.line == "H" else (fII / Y_HE) * rho / m6
        tb, xc, xa = L.tb(sig, nH, T, xHII, fII, fIII, Jx)
        return tb, sig, xa

    names = ["J640", "J12b", "A", "B", "C", "D", "E"]
    M = {k: np.empty((N, N, N), np.float32) for k in names}
    acc = dict(J12=0.0, sub2=0.0, sub_w=0.0, w12=0.0, wJ12=0.0, wJ6r=0.0, w6=0.0, wJ6=0.0, wxaA=0.0, wxaB=0.0)
    for i0 in range(0, N, a.chunk):
        i1 = min(N, i0 + a.chunk)
        J6 = sum(d[i0:i1].astype(np.float64) for d in J6d)
        J12 = sum(d[2 * i0:2 * i1].astype(np.float64) for d in J12d)
        J12b = blk(J12, 2)
        F6 = R6.slab(i0, i1, FIELDS)
        F12 = R12.slab(2 * i0, 2 * i1, FIELDS)
        tA, s12, xaA = tb_of(F12, J12)
        tB, _, xaB = tb_of(F12, rep(J6, 2))
        tC, s6, _ = tb_of(F6, J6)
        tD, _, _ = tb_of(F6, J12b)
        tE, _, _ = tb_of(F12, rep(J12b, 2))
        M["J640"][i0:i1], M["J12b"][i0:i1] = J6, J12b
        M["A"][i0:i1], M["B"][i0:i1] = blk(tA, 2), blk(tB, 2)
        M["C"][i0:i1], M["D"][i0:i1], M["E"][i0:i1] = tC, tD, blk(tE, 2)
        acc["J12"] += J12.sum()
        sub = J12 / np.where(rep(J12b, 2) > 0, rep(J12b, 2), np.inf) - 1.0      # J inside a 640^3 cell
        acc["sub2"] += float((J12 * sub**2).sum())
        acc["sub_w"] += float(J12.sum())
        acc["w12"] += s12.sum()                                                 # H I (or He II) weights
        acc["wJ12"] += (s12 * J12).sum()
        acc["wJ6r"] += (s12 * rep(J6, 2)).sum()
        acc["w6"] += s6.sum()
        acc["wJ6"] += (s6 * J6).sum()
        acc["wxaA"] += (s12 * xaA).sum()
        acc["wxaB"] += (s12 * xaB).sum()
        if i0 == 0:
            print(f"  ~{(time.time() - t0) / (i1 - i0) * N / 60:.0f} min for the maps", flush=True)

    J6m = float(M["J640"].astype(np.float64).mean())
    J12m = acc["J12"] / float(2 * N)**3
    print(f"\n  J (stars + AGN, {len(a.J640)} file(s) each)")
    print(f"  <J640> = {J6m:.6e}   <J1280> = {J12m:.6e}   ratio 1280/640 = {J12m / J6m:.6f}")
    pos = M["J640"] > 0
    ratio = M["J12b"][pos].astype(np.float64) / M["J640"][pos]
    pc = np.percentile(ratio, [0.1, 1, 16, 50, 84, 99, 99.9])
    w = M["J640"][pos].astype(np.float64)
    print(f"  J12b/J640 per 640^3 cell (J640 > 0: {pos.mean():.4f} of cells): percentiles 0.1/1/16/50/84/99/99.9 = "
          + " / ".join(f"{v:.4f}" for v in pc))
    print(f"      J-weighted rms of (J12b/J640 - 1) = {np.sqrt(np.sum(w * (ratio - 1)**2) / w.sum()):.3e}")
    compare("J12b vs J640", M["J640"], M["J12b"], box)
    print(f"  J inside a 640^3 cell: J-weighted rms of (J1280 / 2x2x2 mean - 1) = {np.sqrt(acc['sub2'] / acc['sub_w']):.3e}")
    wl = "H I" if a.line == "H" else "He II"
    print(f"  {wl}-weighted J: 1280^3 fields with J1280 {acc['wJ12'] / acc['w12']:.6e}, with J640 repeated "
          f"{acc['wJ6r'] / acc['w12']:.6e} (ratio {acc['wJ12'] / acc['wJ6r']:.6f}); 640^3 fields with J640 "
          f"{acc['wJ6'] / acc['w6']:.6e}")
    print(f"  {wl}-weighted x_alpha on the 1280^3 fields: with J1280 {acc['wxaA'] / acc['w12']:.4e}, "
          f"with J640 repeated {acc['wxaB'] / acc['w12']:.4e}")

    print(f"\n  delta T_b [{L.unit}]: <A> {M['A'].astype(np.float64).mean():+.5e}  <B> {M['B'].astype(np.float64).mean():+.5e}"
          f"  <C> {M['C'].astype(np.float64).mean():+.5e}  <D> {M['D'].astype(np.float64).mean():+.5e}"
          f"  <E> {M['E'].astype(np.float64).mean():+.5e}")
    compare("J resolution, 1280^3 fields (A vs B)", M["B"], M["A"], box)
    compare("  of which J on 640^3 scales (E vs B)", M["B"], M["E"], box)
    compare("  of which J inside a cell   (A vs E)", M["E"], M["A"], box)
    compare("J resolution, 640^3 fields  (D vs C)", M["C"], M["D"], box)
    compare("fields and J together       (A vs C)", M["C"], M["A"], box)
    compare("fields only, J640           (B vs C)", M["C"], M["B"], box)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
