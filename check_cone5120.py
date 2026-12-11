"""
check_cone5120.py
=================
Is the 5120^2 light cone (rlc_5120) the same cone as the 640^2 one (rlc_640), read the same way? For one 640 row R
and a z band, read the 5120 rows 8R ... 8R + 7 of the same slices and average every 8 x 8 x 8 block of 5120 pixels
(8 rows, 8 columns, 8 slices) back to one 640 pixel:
  Density: volume-weighted mean (sub-pixel volume  ~ r^2 dr; the 8 x 8 transverse pixels have the same solid angle
           to ~1e-5, since t = ((i + 0.5)/N - 0.5) OpeningAngle is linear in i);
  HII_Fraction, HeII_Fraction, HeIII_Fraction, Temperature: mass-weighted (the renders are mass-weighted; ren_640 is
           the mass-weighted 2 x 2 x 2 average of ren_1280 to 6e-8, JALPHA_NOTES §10).
First it checks that the 5120 slice edges nest in the 640 ones (8 per 640 slice, same comoving distances). Prints,
per field, the 640 / block-average ratio (median, 1st and 99th percentile, max |ratio - 1|) and the ratio of the band
means; ratios at ~1e-6 mean the row index, the slice order and the join of the two runs are read correctly.

Usage
-----
  python check_cone5120.py --row 64 --zrange 7.4 7.6 [--zrange2 3.9 4.1]
  (cones default to the rlc_640 and rlc_5120 directories of both runs)
"""
import argparse

import h5py  # noqa: F401  (hdf5plugin import order as in lightcone_tb)
import numpy as np

from lightcone_tb import read_cone

BASE = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL"
C640 = [f"{BASE}/Flagship_new/postprocessing/rlc_640", f"{BASE}/Flagship_below_z_4p75_new/postprocessing/rlc_640"]
C5120 = ["/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/lightcone/rlc_5120",
         "/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75/lightcone/rlc_5120"]
MASS_W = ("HII_Fraction", "HeII_Fraction", "HeIII_Fraction", "Temperature")
FIELDS = ("Density",) + MASS_W


def block_average(fine, fac, w_slice):
    """fine fields (fac*R rows, fac*N cols, fac*S slices) -> (R, N, S): Density volume-weighted, MASS_W mass-weighted.
    w_slice (fac*S,): relative volume of each fine slice (r^2 dr)."""
    rho = fine["Density"].astype(np.float64)
    nr, nc, ns = rho.shape
    shp = (nr // fac, fac, nc // fac, fac, ns // fac, fac)
    w = np.broadcast_to(w_slice, rho.shape)
    vol = w.reshape(shp).sum(axis=(1, 3, 5))
    m = (rho * w).reshape(shp).sum(axis=(1, 3, 5))
    out = {"Density": m / vol}
    for k in MASS_W:
        out[k] = (rho * w * fine[k].astype(np.float64)).reshape(shp).sum(axis=(1, 3, 5)) / m
    return out


def check_band(row, zr, c640, c5120, fac=8):
    zlo, zhi = min(zr), max(zr)
    coarse = read_cone(c640, fields=FIELDS, sel=np.s_[row:row + 1, :], zmin=zlo, zmax=zhi)
    ce = coarse["chi_edges"]
    # fine slices between the same comoving edges (a slightly wider z range, then cut on chi)
    fine = read_cone(c5120, fields=FIELDS, sel=np.s_[fac * row:fac * (row + 1), :],
                     zmin=coarse["z_edges"][-1] - 0.01, zmax=coarse["z_edges"][0] + 0.01)
    fe = fine["chi_edges"]
    j0 = int(np.argmin(np.abs(fe - ce[0])))
    nf = fac * (len(ce) - 1)
    sub = fe[j0:j0 + nf + 1]
    if len(sub) != nf + 1:
        raise RuntimeError(f"not enough fine slices: {len(sub) - 1} of {nf}")
    nest = np.abs(sub[::fac] - ce)
    tol = 1e-6 * ce.max()
    print(f"\nband z {zlo} - {zhi}: {len(ce) - 1} coarse slices (z {coarse['z_edges'][0]:.5f} - {coarse['z_edges'][-1]:.5f}), "
          f"{nf} fine slices; 5120 edges nest in 640 edges: max |chi diff| {nest.max():.3e} cMpc/h "
          f"({'yes' if nest.max() < tol else 'NO'}); fine z {fine['z_edges'][j0]:.5f} - {fine['z_edges'][j0 + nf]:.5f}")
    if nest.max() >= tol:
        print("  edges do not nest: block averages are not comparable; stop")
        return
    fsel = {k: fine[k][..., j0:j0 + nf] for k in FIELDS}
    rmid = 0.5 * (sub[:-1] + sub[1:])
    avg = block_average(fsel, fac, rmid**2 * np.abs(np.diff(sub)))
    wc = (0.5 * (ce[:-1] + ce[1:]))**2 * np.abs(np.diff(ce))
    for k in FIELDS:
        c = coarse[k].astype(np.float64)
        a = avg[k]
        ok = np.abs(c) > 0
        if not ok.any():
            print(f"  {k:15s} zero in every 640 pixel; block average max {np.abs(a).max():.3e}")
            continue
        r = c[ok] / a[ok]
        if k == "Density":
            mc, ma = np.sum(c * wc) / np.sum(wc * np.ones_like(c)), np.sum(a * wc) / np.sum(wc * np.ones_like(a))
        else:
            rc = coarse["Density"].astype(np.float64)
            mc, ma = np.sum(rc * c * wc) / np.sum(rc * wc), np.sum(avg["Density"] * a * wc) / np.sum(avg["Density"] * wc)
        print(f"  {k:15s} 640 / block avg: median {np.median(r):.7f}, 1-99% {np.percentile(r, 1):.6f} - "
              f"{np.percentile(r, 99):.6f}, max |r - 1| {np.abs(r - 1).max():.2e} ({(~ok).sum()} zero pixels); "
              f"band mean ratio {mc / ma:.7f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", type=int, default=64, help="640 row (the fan figure's SliceIndex: 64)")
    ap.add_argument("--zrange", type=float, nargs=2, default=[7.4, 7.6])
    ap.add_argument("--zrange2", type=float, nargs=2, default=None, help="a second band (e.g. below z = 4.75)")
    ap.add_argument("--c640", nargs=2, default=C640)
    ap.add_argument("--c5120", nargs=2, default=C5120)
    a = ap.parse_args()
    for zr in [a.zrange] + ([a.zrange2] if a.zrange2 else []):
        check_band(a.row, zr, a.c640, a.c5120)


if __name__ == "__main__":
    main()
