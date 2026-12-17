"""
opacity_cells.py
================
He II Lyman-band absorbers (n_HI, n_HeI) on the 1280^3 grid from Lumina's gas cells, with only the star-forming
Voronoi cells transparent, as in Lumina's radiative transfer (sfr_eEOS.cc: set_full_ionization_mrt). The production
fields (make_opacity_fields.py --sf-mask) zero every render pixel that contains star-forming gas, which also removes
the non-star-forming gas sharing that pixel (collaborator's point, 2026-12-11). This is the test of that choice at
full snapshots (JALPHA_NOTES 4.5).

Per gas cell (fractions per H nucleus as stored in the snapshot; N_H = X m / m_p):
    N_HI  = N_H clip(1 - x_HII, 0, 1)                N_HeI = y N_H clip(1 - (f_HeII + f_HeIII)/y, 0, 1)
    star-forming cells (StarFormationRate > 0): N_HI = N_HeI = 0, and their N_H goes to a separate grid
Each cell is deposited at the pixel of its centre (as the gas-cell scans, test_cells_Tb.render_index) on the
grid of the ren_1280 render, in the render's axis order (test_cells_Tb.choose_order on the first chunk, against the
ren_640 Density). Number densities are comoving cm^-3 (sum N / pixel volume), as make_opacity_fields.py.

  task : rows of the snapshot split evenly into --ntask parts. Writes <out>/cells/opgrid_SSS_TTTT.hdf5 with
         n_HI, n_HeI (1280^3, non-star-forming cells) and nH_SF (640^3, the star-forming cells' H) as float32 of
         float64 sums, float64 totals as attributes. --max-rows: timing run, no output.
  merge: sums the task grids (float64) and writes two opacity files that compute_transmission_He.c reads
         (--variants B: B1280 only, the production of 2026-12-17, without the A1280 and P comparisons):
             <out>/B1280/opacity_RRR.hdf5   only the star-forming cells transparent  (Lumina's RT)
             <out>/A1280/opacity_RRR.hdf5   the same cells, zeroed in every ren_1280 pixel with StarFormationRate > 0
                                            (the production pixel mask, on the cell deposit)
         attributes as make_opacity_fields.py (Redshift, BoxSize_cMpc, sf_mask = 1) and factor = N_640/N_1280 = 0.5,
         so the transmission's first radius stays one 640^3 render cell, as in production.
         Checks: the task files tile the snapshot once with one grid size, axis order and z; the grids reproduce the
         float64 totals; the cells with the render's convention (star-forming gas fully neutral) reproduce the
         ren_640 H I and He I per pixel (totals and per-pixel scatter: nearest-pixel vs overlap deposit);
         A1280 vs P1280 (make_opacity_fields.py on ren_1280, --factor 1 --sf-mask) per pixel, if --p1280 is given.
         Summary: <n_HI>, <n_HeI> and the 40.8 eV opacity <n_HI s_HI + n_HeI s_HeI> of P320 (production, if
         --p320), P1280, A1280, B1280, and what B1280 restores relative to A1280.

  python -u opacity_cells.py task  --snap 136 --render 501 --snapdir <snapshots> --out <dir> --task 0 --ntask 16
  python -u opacity_cells.py merge --snap 136 --render 501 --snapdir <snapshots> --out <dir> \
      [--p1280 <dir>/P1280/opacity_501.hdf5] [--p320 /orcd/.../opacity_He_sfmask/opacity_501.hdf5]
"""
import argparse
import glob
import os
import sys
import time

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401  (compressed renders)
except ImportError:
    pass

TREES = [
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing",
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_below_z_4p75_new/postprocessing",
]
# constants as make_opacity_fields.py, so that the fields compare with the production ones
X_H = 0.76
Y_HE = 0.24 / (4.0 * 0.76)
M_P = 1.67262192e-24
SIG_HI_408, SIG_HEI_408 = 2.885e-19, 3.040e-18      # Verner+96 at 40.8 eV [cm^2]
# density diagnostic: Lumina (MRT_TRANSPARENT_EOS, RT_gpu_thermochemistry.cu) skips the thermochemistry, hence the
# photon absorption, of every cell with physical density > PhysDensThresh, star-forming or not; B uses SFR > 0. The
# task histograms the non-star-forming cells' absorbers in log10 n_H (physical cm^-3) and records the lowest n_H of
# any star-forming cell (= the threshold: no MODIFIED_EOS, so star formation uses the same PhysDensThresh)
DIAG_EDGES = np.linspace(-8.0, 4.0, 1201)          # 0.01 dex
FIELDS = ("Coordinates", "Masses", "Density", "HII_Fraction", "HeII_Fraction", "HeIII_Fraction", "StarFormationRate")


def render_path(trees, res, render):
    """first existing <tree>/ren_<res>/All/All_RRR.hdf5"""
    for t in trees:
        p = os.path.join(t, f"ren_{res}", "All", f"All_{render:03d}.hdf5")
        if os.path.exists(p):
            return p
    sys.exit(f"STOP: no ren_{res}/All/All_{render:03d}.hdf5 in {trees}")


def render_header(path):
    with h5py.File(path, "r") as f:
        hd = f["Header"].attrs
        z, h, box = float(hd["Redshift"]), float(hd["HubbleParam"]), float(hd["BoxSize"])
        N = f["Density"].shape[0]
    return z, h, box, N


def grid_sizes(a):
    """the two render grids (N_lo = ren_640, N_hi = ren_1280) and their headers; z of the render vs the snapshot"""
    p_lo, p_hi = render_path(a.trees, a.res_lo, a.render), render_path(a.trees, a.res_hi, a.render)
    z_lo, h, box_lo, N_lo = render_header(p_lo)
    z_hi, _, box_hi, N_hi = render_header(p_hi)
    if N_hi != 2 * N_lo or abs(z_lo - z_hi) > 1e-6 or abs(box_lo / box_hi - 1) > 1e-12:
        sys.exit(f"STOP: renders {p_lo} ({N_lo}^3, z {z_lo}) and {p_hi} ({N_hi}^3, z {z_hi}) do not match")
    return p_lo, p_hi, z_lo, h, box_lo, N_lo, N_hi


def task_range(n, ntask, task):
    if not 0 <= task < ntask:
        sys.exit(f"ERROR: --task {task} not in 0 .. {ntask - 1}")
    e = np.linspace(0, n, ntask + 1).astype(np.int64)
    return int(e[task]), int(e[task + 1])


def cell_absorbers(S, i0, i1, n_unit):
    """rows i0:i1 -> positions, comoving n contributions of one pixel (n_unit = (g per code mass) / (m_p V_pix)),
    the star-forming flag, V (code units) for the cell-size check, and the fields read"""
    F = {k: S.read(k, i0, i1) for k in FIELDS}
    sf = F["StarFormationRate"] > 0
    nH = X_H * F["Masses"] * n_unit
    hi = nH * np.clip(1.0 - F["HII_Fraction"], 0.0, 1.0)
    hei = Y_HE * nH * np.clip(1.0 - (F["HeII_Fraction"] + F["HeIII_Fraction"]) / Y_HE, 0.0, 1.0)
    hi[sf] = 0.0
    hei[sf] = 0.0
    hsf = np.where(sf, nH, 0.0)
    V = F["Masses"] / F["Density"]
    if not (np.all(np.isfinite(hi)) and np.all(np.isfinite(hei)) and np.all(np.isfinite(V))):
        raise ValueError(f"non-finite values in rows {i0}-{i1}")
    return F["Coordinates"], hi, hei, hsf, sf, V, F


def deposit(Gs, idx, ws):
    """G[idx] += w for each (G, w), repeated idx, one sort for all, without a bincount of the whole grid per chunk"""
    u, inv = np.unique(idx, return_inverse=True)
    for G, w in zip(Gs, ws):
        G[u] += np.bincount(inv, weights=w, minlength=len(u))


def units(S, N_hi):
    """n_unit = grams per code mass / (m_p * comoving pixel volume [cm^3]) for the N_hi grid; also for N_hi / 2"""
    um = S.unit("UnitMass_in_g", -1.0)
    ul = S.unit("UnitLength_in_cm", -1.0)
    if um <= 0 or ul <= 0:
        sys.exit("STOP: the snapshot header has no UnitMass_in_g / UnitLength_in_cm")
    vpix = (S.box / N_hi * ul / S.h)**3
    return um / S.h / (M_P * vpix), um, ul


def cmd_task(a):
    from test_cells_Tb import Snapshot, choose_order, render_index
    S = Snapshot(a.snapdir, a.snap)
    p_lo, p_hi, z_r, h_r, box_r, N_lo, N_hi = grid_sizes(a)
    if abs(S.z - z_r) > 1e-4 or abs(S.box / box_r - 1) > 1e-9:
        sys.exit(f"STOP: snapshot {a.snap} (z {S.z}, box {S.box}) is not render {a.render} (z {z_r}, box {box_r})")
    r0, r1 = task_range(S.n, a.ntask, a.task)
    if a.max_rows:
        r1 = min(r1, r0 + a.max_rows)
    n_unit, um, ul = units(S, N_hi)
    print(f"snapshot {a.snap}: z = {S.z:.5f}, {S.n:,} cells, box {S.box:g} (code), render {a.render} (z {z_r:.5f}); "
          f"grids {N_hi}^3 (n_HI, n_HeI) and {N_lo}^3 (star-forming H); task {a.task}/{a.ntask}: rows {r0:,}-{r1:,}"
          f"{'  [TIMING RUN: --max-rows, no output written]' if a.max_rows else ''}", flush=True)
    fn = os.path.join(a.out, "cells", f"opgrid_{a.snap:03d}_{a.task:04d}.hdf5")
    if not a.max_rows and os.path.exists(fn):
        sys.exit(f"STOP: {fn} exists (snapshot {a.snap} task {a.task} already done)")
    with h5py.File(p_lo, "r") as f:
        Rd = f["Density"][()]
    order = choose_order(S, (r0, min(r1, r0 + a.rows)), Rd, S.box)
    del Rd
    print(f"  render axis order {order}", flush=True)
    G_hi, G_hei = np.zeros(N_hi**3), np.zeros(N_hi**3)
    G_sf = np.zeros(N_lo**3)
    tot = dict(hi=0.0, hei=0.0, hsf=0.0, nsf=0, vbig=0.0, hibig=0.0, vtot=0.0)
    nb = len(DIAG_EDGES) + 1                        # bin b: edges[b-1] < log n_H <= edges[b]; 0 and nb-1 open
    D_hi, D_hei, D_n, D_nsf = np.zeros(nb), np.zeros(nb), np.zeros(nb), np.zeros(nb)
    nH_phys_fac = X_H * S.unit("UnitMass_in_g", -1.0) * S.h**2 / S.unit("UnitLength_in_cm", -1.0)**3 \
        * (1.0 + S.z)**3 / M_P                      # code density -> physical n_H [cm^-3]
    sf_nH_min, sf_nH_max = np.inf, 0.0
    vpix_code = (S.box / N_hi)**3
    lmax = 0.0
    ncell = 0
    t0 = time.time()
    t1, n1 = None, 0
    for i0 in range(r0, r1, a.rows):
        i1 = min(r1, i0 + a.rows)
        pos, hi, hei, hsf, sf, V, F = cell_absorbers(S, i0, i1, n_unit)
        if i0 == r0 and sf.any():          # what the snapshot stores for star-forming cells (expected: fully ionized)
            print(f"  first chunk: {int(sf.sum()):,} star-forming cells; their stored x_HII {F['HII_Fraction'][sf].min():.6g}"
                  f"..{F['HII_Fraction'][sf].max():.6g}, f_HeII {F['HeII_Fraction'][sf].min():.3g}.."
                  f"{F['HeII_Fraction'][sf].max():.3g}, f_HeIII {F['HeIII_Fraction'][sf].min():.6g}.."
                  f"{F['HeIII_Fraction'][sf].max():.6g} (y = {Y_HE:.6f}); set to N_HI = N_HeI = 0 here", flush=True)
        F_rho = F["Density"]
        del F
        i, j, k = render_index(pos, S.box, N_hi, order)
        deposit((G_hi, G_hei), (i * N_hi + j) * N_hi + k, (hi, hei))
        if sf.any():
            il, jl, kl = i[sf] // 2, j[sf] // 2, k[sf] // 2
            deposit((G_sf,), (il * N_lo + jl) * N_lo + kl, (hsf[sf],))
        lnH = np.log10(F_rho * nH_phys_fac)
        b = np.searchsorted(DIAG_EDGES, lnH)
        ns = ~sf
        bns = b[ns]
        D_hi += np.bincount(bns, weights=hi[ns], minlength=nb)
        D_hei += np.bincount(bns, weights=hei[ns], minlength=nb)
        D_n += np.bincount(bns, minlength=nb)
        del bns
        if sf.any():
            D_nsf += np.bincount(b[sf], minlength=nb)
            sf_nH_min = min(sf_nH_min, float(10 ** lnH[sf].min()))
            sf_nH_max = max(sf_nH_max, float(10 ** lnH[sf].max()))
        big = V > vpix_code
        tot["hi"] += hi.sum(); tot["hei"] += hei.sum(); tot["hsf"] += hsf.sum(); tot["nsf"] += int(sf.sum())
        tot["vbig"] += V[big].sum(); tot["hibig"] += hi[big].sum(); tot["vtot"] += V.sum()
        lmax = max(lmax, float(V.max()) ** (1.0 / 3.0))
        ncell += i1 - i0
        if t1 is None:
            t1, n1 = time.time(), ncell
        el = time.time() - t0
        print(f"  rows {ncell:,}/{r1 - r0:,}: {el / 60:.1f} min; {el / ncell * 1e6:.2f} us per cell", flush=True)
    pix = S.box / N_hi
    print(f"  cell size check: largest cell (V^1/3) {lmax / pix:.3f} pixel; cells larger than a pixel hold "
          f"{100 * tot['vbig'] / tot['vtot']:.3f}% of the volume and {100 * tot['hibig'] / max(tot['hi'], 1e-300):.3f}% "
          f"of the non-star-forming H I (in this task)", flush=True)
    print(f"  star-forming cells: physical n_H {sf_nH_min:.5g} .. {sf_nH_max:.4g} cm^-3; non-star-forming cells above "
          f"the lowest: {int(D_n[np.searchsorted(DIAG_EDGES, np.log10(sf_nH_min)):].sum()) if sf_nH_min < np.inf else 0:,} "
          f"(0.01 dex bins, from the bin that holds it)", flush=True)
    rate = (time.time() - t0) / max(ncell, 1)
    if a.max_rows:
        if ncell > n1:
            rate = (time.time() - t1) / (ncell - n1)
        print(f"TIMING: {rate * 1e6:.2f} us per cell -> {rate * S.n / a.ntask / 3600:.2f} h per task (--ntask "
              f"{a.ntask}), {rate * S.n / 3600:.1f} task-hours for the snapshot ({S.n:,} cells)")
        return
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with h5py.File(fn + ".part", "w") as fo:
        for name, G, N in (("n_HI", G_hi, N_hi), ("n_HeI", G_hei, N_hi), ("nH_SF", G_sf, N_lo)):
            fo.create_dataset(name, data=G.reshape(N, N, N).astype(np.float32), chunks=(min(16, N), N, N))
            fo[name].attrs["sum64"] = float(G.sum())
        for name, D in (("diag_hi", D_hi), ("diag_hei", D_hei), ("diag_n_nonsf", D_n), ("diag_n_sf", D_nsf)):
            fo.create_dataset(name, data=D)
        fo["diag_edges"] = DIAG_EDGES
        fo.attrs.update({"sf_nH_min": sf_nH_min, "sf_nH_max": sf_nH_max})
        fo.attrs.update({"tot_hi": tot["hi"], "tot_hei": tot["hei"], "tot_hsf": tot["hsf"], "n_sf": tot["nsf"],
                         "ncell": ncell, "rows": np.array([r0, r1]), "ntask": a.ntask, "task": a.task, "snap": a.snap,
                         "render": a.render, "z": S.z, "N_hi": N_hi, "N_lo": N_lo, "order": np.array(order),
                         "n_unit": n_unit, "n_cells_snapshot": S.n, "lmax_pix": lmax / pix,
                         "vbig": tot["vbig"], "vtot": tot["vtot"], "hibig": tot["hibig"]})
    os.replace(fn + ".part", fn)
    print(f"wrote {fn} ({(time.time() - t0) / 3600:.2f} h, {rate * 1e6:.2f} us per cell)")


def render_absorbers(path, planes, sfr_only=False):
    """n_HI, n_HeI (comoving cm^-3, star-forming pixels kept, as make_opacity_fields.py without --sf-mask) of a
    render, or with sfr_only its StarFormationRate > 0 mask"""
    with h5py.File(path, "r") as fr:
        hd = fr["Header"].attrs
        h = float(hd["HubbleParam"]); ulen = float(hd["UnitLength_in_cm"])
        umass = float(hd.get("UnitMass_in_g", 1.98847e43))
        rho_unit = umass * h**2 / ulen**3
        N = fr["Density"].shape[0]
        if sfr_only:
            M = np.empty((N, N, N), bool)
        else:
            hi_o, hei_o = np.empty((N, N, N), np.float64), np.empty((N, N, N), np.float64)
        for i0 in range(0, N, planes):
            sl = slice(i0, min(N, i0 + planes))
            if sfr_only:
                M[sl] = fr["StarFormationRate"][sl] > 0
                continue
            nH = X_H * fr["Density"][sl].astype(np.float64) * rho_unit / M_P
            hi_o[sl] = nH * np.clip(1.0 - fr["HII_Fraction"][sl].astype(np.float64), 0.0, 1.0)
            fion = fr["HeII_Fraction"][sl].astype(np.float64) + fr["HeIII_Fraction"][sl].astype(np.float64)
            hei_o[sl] = Y_HE * nH * np.clip(1.0 - fion / Y_HE, 0.0, 1.0)
    return M if sfr_only else (hi_o, hei_o)


def block2(a):
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5), dtype=np.float64)


def compare(name, x, y, slab=32):
    """per-pixel comparison of two 3-d fields (y the reference), in slabs of the first axis (no full-size
    temporaries): sum ratio, |x/y - 1| percentiles over pixels with x, y > 0 weighted by y (histogram in log10, bins
    of 0.01 dex), corr(log10 x, log10 y), pixels zero in one field only"""
    edges = np.linspace(-9.0, 6.0, 1501)
    H = np.zeros(len(edges) + 1)
    sx = sy = 0.0
    m = np.zeros(5)                                 # sum lx, ly, lx^2, ly^2, lx ly
    nok = nzero = 0
    for i0 in range(0, x.shape[0], slab):
        xs, ys = x[i0:i0 + slab].astype(np.float64), y[i0:i0 + slab].astype(np.float64)
        sx += xs.sum(); sy += ys.sum()
        nzero += int(np.sum((xs > 0) != (ys > 0)))
        ok = (xs > 0) & (ys > 0)
        xo, yo = xs[ok], ys[ok]
        r = np.abs(xo / yo - 1.0)
        H += np.bincount(np.searchsorted(edges, np.log10(np.maximum(r, 1e-30))), weights=yo, minlength=len(edges) + 1)
        lx, ly = np.log10(xo), np.log10(yo)
        m += [lx.sum(), ly.sum(), (lx * lx).sum(), (ly * ly).sum(), (lx * ly).sum()]
        nok += int(ok.sum())
    cw = np.cumsum(H) / H.sum()
    ib = [int(np.searchsorted(cw, q)) for q in (0.5, 0.9, 0.99)]   # bin b holds edges[b-1] < log r <= edges[b]
    pct = [f"{10 ** edges[b]:.3g}" if b < len(edges) else f">{10 ** edges[-1]:.0e}" for b in ib]
    mx, my = m[0] / nok, m[1] / nok
    c = (m[4] / nok - mx * my) / np.sqrt((m[2] / nok - mx * mx) * (m[3] / nok - my * my))
    print(f"  {name}: sum ratio {sx / sy:.6f}; |ratio - 1| weighted median / 90% / 99% <= "
          f"{pct[0]} / {pct[1]} / {pct[2]}; corr(log) {c:.5f}; pixels zero in one only {nzero:,} of "
          f"{x.size:,}", flush=True)
    return c


def write_opacity(path, hi, hei, z, box_cmpc, factor, variant, extra):
    N = hi.shape[0]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path + ".part", "w") as fo:
        for name, arr in (("n_HI", hi), ("n_HeI", hei)):
            d = fo.create_dataset(name, data=arr, dtype=np.float32, chunks=(min(16, N), N, N),
                                  compression="gzip", compression_opts=4)
            d.attrs["units"] = "comoving cm^-3"
        fo.attrs.update({"Redshift": z, "BoxSize_cMpc": box_cmpc, "factor": factor, "sf_mask": 1, "variant": variant})
        fo.attrs.update(extra)
    os.replace(path + ".part", path)
    print(f"  wrote {path}", flush=True)


def diag_report(tf, T):
    """non-star-forming cells above Lumina's transparency threshold (= the lowest n_H of any star-forming cell): their
    share of B's absorbers, bracketed by the 0.01 dex bin that holds the threshold"""
    if any("sf_nH_min" not in t for t in T):
        print("density diagnostic: not in every task file (written before it was added): skipped")
        return
    D = {k: 0.0 for k in ("diag_hi", "diag_hei", "diag_n_nonsf", "diag_n_sf")}
    for f in tf:
        with h5py.File(f, "r") as h:
            if not np.array_equal(h["diag_edges"][()], DIAG_EDGES):
                print(f"density diagnostic: {f} has other bins: skipped")
                return
            for k in D:
                D[k] = D[k] + h[k][()]
    thr = min(float(t["sf_nH_min"]) for t in T)
    top = max(float(t["sf_nH_max"]) for t in T)
    kap = SIG_HI_408 * D["diag_hi"] + SIG_HEI_408 * D["diag_hei"]
    bt = int(np.searchsorted(DIAG_EDGES, np.log10(thr)))      # the bin holding the threshold
    print(f"transparency threshold (MRT_TRANSPARENT_EOS: n > PhysDensThresh; the lowest n_H of a star-forming cell): "
          f"n_H = {thr:.5g} cm^-3 (star-forming cells up to {top:.4g})")
    nsf = D["diag_n_sf"]
    be = int(np.searchsorted(DIAG_EDGES, np.log10(thr) + 0.05))
    print(f"  star-forming cells in the bins up to 0.05 dex above it: {100 * nsf[bt:be + 1].sum() / nsf.sum():.2f}% of "
          f"{int(nsf.sum()):,}")
    c = np.cumsum(nsf) / nsf.sum()                  # the minimum rests on one cell: low quantiles as a cross-check
    for q in (1e-6, 1e-4, 1e-2):
        b = min(int(np.searchsorted(c, q)), len(DIAG_EDGES) - 1)
        print(f"  star-forming n_H quantile {q:g}: <= {10 ** DIAG_EDGES[b]:.4g} cm^-3 (bin upper edge)")
    for nm, w in (("cells", D["diag_n_nonsf"]), ("H I", D["diag_hi"]), ("He I", D["diag_hei"]), ("kappa(40.8 eV)", kap)):
        lo, hi_ = w[bt + 1:].sum() / w.sum(), w[bt:].sum() / w.sum()
        print(f"  non-star-forming {nm:>14} above the threshold: {100 * lo:.4g}% .. {100 * hi_:.4g}% of B's "
              f"(without / with the threshold's bin)")
    for x in (0.3, 1.0, 3.0):                                # absorbers above x times the threshold
        b = int(np.searchsorted(DIAG_EDGES, np.log10(x * thr)))
        print(f"    above {x:g} x threshold: kappa share {100 * kap[b + 1:].sum() / kap.sum():.4g}% .. "
              f"{100 * kap[b:].sum() / kap.sum():.4g}%, cells {int(D['diag_n_nonsf'][b + 1:].sum()):,} .. "
              f"{int(D['diag_n_nonsf'][b:].sum()):,}")


def means(hi, hei):
    """<n_HI>, <n_HeI> and kappa = <n_HI> s_HI + <n_HeI> s_HeI at 40.8 eV (comoving cm^-1)"""
    mh, me = float(hi.mean(dtype=np.float64)), float(hei.mean(dtype=np.float64))
    return mh, me, SIG_HI_408 * mh + SIG_HEI_408 * me


def cmd_merge(a):
    from test_cells_Tb import Snapshot
    S = Snapshot(a.snapdir, a.snap)
    p_lo, p_hi, z_r, h_r, box_r, N_lo, N_hi = grid_sizes(a)
    box_cmpc = box_r / h_r / 1000.0
    if sorted(a.variants) not in (["A", "B"], ["B"]):
        sys.exit(f"STOP: --variants {a.variants}: 'A B' (test) or 'B' (production)")
    if a.variants == ["B"] and (a.p1280 or a.p320):
        sys.exit("STOP: --variants B writes no comparison: leave out --p1280 and --p320")
    a.variants = sorted(set(a.variants))
    for p in (a.p1280, a.p320):
        if p and not os.path.exists(p):
            sys.exit(f"STOP: no {p}")
    outs = {v: os.path.join(a.out, f"{v}{N_hi}", f"opacity_{a.render:03d}.hdf5") for v in a.variants}
    for p in outs.values():
        if os.path.exists(p):
            sys.exit(f"STOP: {p} exists")
    tf = sorted(glob.glob(os.path.join(a.out, "cells", f"opgrid_{a.snap:03d}_*.hdf5")))
    if not tf:
        sys.exit(f"STOP: no task files in {os.path.join(a.out, 'cells')}")
    T = []
    for f in tf:
        with h5py.File(f, "r") as h:
            T.append(dict(h.attrs))
    nt = {int(t["ntask"]) for t in T}
    if len(nt) != 1 or len(tf) != nt.pop() or sorted(int(t["task"]) for t in T) != list(range(len(tf))):
        sys.exit(f"STOP: {len(tf)} task files, ntask {sorted({int(t['ntask']) for t in T})}: incomplete or mixed")
    for k in ("order", "N_hi", "N_lo", "z", "render", "n_cells_snapshot", "n_unit"):
        vals = {tuple(np.atleast_1d(t[k]).tolist()) for t in T}
        if len(vals) != 1:
            sys.exit(f"STOP: task files differ in {k}: {vals}")
    if int(T[0]["N_hi"]) != N_hi or int(T[0]["N_lo"]) != N_lo or int(T[0]["render"]) != a.render \
            or int(T[0]["n_cells_snapshot"]) != S.n:
        sys.exit("STOP: task files are for another grid, render or snapshot")
    rows = sorted(tuple(int(v) for v in t["rows"]) for t in T)
    if rows[0][0] != 0 or rows[-1][1] != S.n or any(rows[i][1] != rows[i + 1][0] for i in range(len(rows) - 1)):
        sys.exit(f"STOP: the task rows do not tile the snapshot ({S.n:,} cells)")
    if sum(int(t["ncell"]) for t in T) != S.n:
        sys.exit("STOP: the task files did not process every cell")
    print(f"snapshot {a.snap} = render {a.render}, z = {S.z:.5f}; {len(tf)} task files tile the {S.n:,} cells; "
          f"axis order {tuple(int(v) for v in T[0]['order'])}", flush=True)

    # sum the task grids in float64, one field at a time; keep the merged fields as float32 (what is written)
    tot = {k: sum(float(t[k]) for t in T) for k in ("tot_hi", "tot_hei", "tot_hsf", "vbig", "vtot", "hibig")}
    worst = 0.0
    out = {}
    for name, k, N in (("n_HI", "tot_hi", N_hi), ("n_HeI", "tot_hei", N_hi), ("nH_SF", "tot_hsf", N_lo)):
        acc = np.zeros((N,) * 3)
        for f in tf:
            with h5py.File(f, "r") as h:
                g = h[name][()]
                s = float(h[name].attrs["sum64"])
            gs = float(g.sum(dtype=np.float64))
            if s > 0:
                worst = max(worst, abs(gs / s - 1.0))
            acc += g
            del g
        if tot[k] > 0 and abs(float(acc.sum()) / tot[k] - 1.0) > a.tol_sum:
            sys.exit(f"STOP: merged {name} grid {float(acc.sum()):.9e} vs the cells' float64 totals {tot[k]:.9e}")
        out[name] = acc.astype(np.float32) if N == N_hi else acc
        del acc
    print(f"  check, task grids vs their float64 sums: max |1 - ratio| {worst:.1e} (tolerance of the merged grids "
          f"{a.tol_sum:g}: passed)")
    print(f"  cells larger than a {N_hi}^3 pixel: {100 * tot['vbig'] / tot['vtot']:.4f}% of the gas volume, "
          f"{100 * tot['hibig'] / max(tot['tot_hi'], 1e-300):.4f}% of the non-star-forming H I; largest cell "
          f"{max(float(t['lmax_pix']) for t in T):.3f} pixel", flush=True)
    hiB, heiB = out["n_HI"], out["n_HeI"]
    hsf_lo = out["nH_SF"] / 8.0       # n per N_hi-pixel volume summed into an N_lo pixel (8 sub-pixels) -> N_lo n
    del out

    # check: the cells with the render's convention (star-forming gas neutral) vs the ren_640 absorbers, unmasked
    hi_r, hei_r = render_absorbers(p_lo, a.planes)
    print(f"check vs ren_{a.res_lo} render {a.render} (star-forming gas neutral in both; nearest pixel vs overlap "
          f"deposit):")
    hi_c = block2(hiB)
    compare("n_HI ", hi_c + hsf_lo, hi_r)
    compare("n_HeI", block2(heiB) + Y_HE * hsf_lo, hei_r)
    M_lo = render_absorbers(p_lo, a.planes, True)
    print(f"  star-forming cells hold {100 * hsf_lo.sum() / (hi_c.sum() + hsf_lo.sum()):.2f}% of the H I with the "
          f"render convention; ren_{a.res_lo} pixels with SFR > 0 hold {100 * hi_r[M_lo].sum() / hi_r.sum():.2f}%",
          flush=True)
    del hi_r, hei_r, hi_c, M_lo, hsf_lo

    if a.variants == ["B"]:                        # production (2026-12-17): Lumina's rule only, no A or P comparison
        summ = [(f"B{N_hi}",) + means(hiB, heiB)]
        print(f"summary, z = {z_r:.4f} (comoving cm^-3; kappa = <n_HI> s_HI + <n_HeI> s_HeI at 40.8 eV, comoving cm^-1):")
        _, mh, me, kp = summ[0]
        print(f"  B{N_hi}: <n_HI> {mh:.5e}  <n_HeI> {me:.5e}  kappa {kp:.5e}  He I share of kappa "
              f"{100 * SIG_HEI_408 * me / kp:.1f}%", flush=True)
        extra = {"snap": a.snap, "render": a.render, "z_snapshot": S.z, "source": os.path.abspath(a.out),
                 "deposit": "nearest pixel of the cell centre"}
        write_opacity(outs["B"], hiB, heiB, z_r, box_cmpc, N_lo / N_hi, "cells, star-forming cells only transparent",
                      extra)
        diag_report(tf, T)
        print("done")
        return

    # A: the production pixel mask (ren_1280 StarFormationRate > 0) applied to the same cell deposit
    M = render_absorbers(p_hi, a.planes, True)
    rem_hi = float(hiB[M].sum(dtype=np.float64)) / float(hiB.sum(dtype=np.float64))
    rem_hei = float(heiB[M].sum(dtype=np.float64)) / float(heiB.sum(dtype=np.float64))
    print(f"ren_{a.res_hi} pixels with StarFormationRate > 0: {100 * M.mean():.4f}% of the volume; they hold "
          f"{100 * rem_hi:.3f}% of the non-star-forming H I and {100 * rem_hei:.3f}% of its He I (what the pixel mask "
          f"removes besides the star-forming cells)", flush=True)
    hiA, heiA = hiB.copy(), heiB.copy()
    hiA[M] = 0.0
    heiA[M] = 0.0
    del M
    summ = []
    if a.p320:
        with h5py.File(a.p320, "r") as f:
            if int(f.attrs.get("sf_mask", 0)) != 1 or abs(float(f.attrs["Redshift"]) - z_r) > 1e-4:
                sys.exit(f"STOP: {a.p320} is not the masked field at z {z_r}")
            summ.append(("P320",) + means(f["n_HI"][()], f["n_HeI"][()]))
    if a.p1280:
        with h5py.File(a.p1280, "r") as f:
            if int(f.attrs.get("sf_mask", 0)) != 1 or abs(float(f.attrs["Redshift"]) - z_r) > 1e-4 \
                    or f["n_HI"].shape[0] != N_hi:
                sys.exit(f"STOP: {a.p1280} is not the masked {N_hi}^3 field at z {z_r}")
            print(f"A{N_hi} (cells, pixel mask) vs P{N_hi} (ren_{a.res_hi}, pixel mask): the deposit difference alone")
            hP = f["n_HI"][()]
            c = compare("n_HI ", hiA, hP)
            eP = f["n_HeI"][()]
            compare("n_HeI", heiA, eP)
            summ.append((f"P{N_hi}",) + means(hP, eP))
            del hP, eP
            if c < 0.5:
                print(f"WARNING: corr(log) {c:.3f} between A{N_hi} and P{N_hi}: check the ren_{a.res_hi} axis order")
    summ.append((f"A{N_hi}",) + means(hiA, heiA))
    summ.append((f"B{N_hi}",) + means(hiB, heiB))
    print(f"summary, z = {z_r:.4f} (comoving cm^-3; kappa = <n_HI> s_HI + <n_HeI> s_HeI at 40.8 eV, comoving cm^-1):")
    for nm, mh, me, kp in summ:
        print(f"  {nm:>6}: <n_HI> {mh:.5e}  <n_HeI> {me:.5e}  kappa {kp:.5e}  He I share of kappa "
              f"{100 * SIG_HEI_408 * me / kp:.1f}%")
    (_, hA, eA, kA), (_, hB_, eB_, kB) = summ[-2], summ[-1]
    print(f"  B{N_hi} / A{N_hi}: <n_HI> {hB_ / hA:.4f}, <n_HeI> {eB_ / eA:.4f}, kappa {kB / kA:.4f}", flush=True)
    extra = {"snap": a.snap, "render": a.render, "z_snapshot": S.z, "source": os.path.abspath(a.out),
             "deposit": "nearest pixel of the cell centre"}
    write_opacity(outs["A"], hiA, heiA, z_r, box_cmpc, N_lo / N_hi, f"cells, zeroed in ren_{a.res_hi} pixels with SFR > 0",
                  extra)
    del hiA, heiA
    write_opacity(outs["B"], hiB, heiB, z_r, box_cmpc, N_lo / N_hi, "cells, star-forming cells only transparent", extra)
    diag_report(tf, T)                               # after the files: it can only print
    print("done")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    for name in ("task", "merge"):
        c = sp.add_parser(name)
        c.add_argument("--snap", type=int, required=True, help="full snapshot")
        c.add_argument("--render", type=int, required=True, help="the render at the same z")
        c.add_argument("--snapdir", required=True)
        c.add_argument("--out", required=True)
        c.add_argument("--trees", nargs="+", default=TREES, help="render postprocessing directories")
        c.add_argument("--res-lo", type=int, default=640)
        c.add_argument("--res-hi", type=int, default=1280)
        if name == "task":
            c.add_argument("--task", type=int, required=True)
            c.add_argument("--ntask", type=int, default=16)
            c.add_argument("--rows", type=int, default=20_000_000, help="cells per chunk")
            c.add_argument("--max-rows", type=int, default=0, help="timing run on this many rows, no output")
        else:
            c.add_argument("--p1280", default="", help="make_opacity_fields.py output on ren_1280 (--factor 1 --sf-mask)")
            c.add_argument("--p320", default="", help="production opacity file (opacity_He_sfmask) of the render")
            c.add_argument("--planes", type=int, default=32)
            c.add_argument("--tol-sum", type=float, default=1e-6)
            c.add_argument("--variants", nargs="+", default=["A", "B"], choices=["A", "B"],
                           help="fields to write; B alone (production) skips A and the P comparisons")
    a = p.parse_args()
    {"task": cmd_task, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
