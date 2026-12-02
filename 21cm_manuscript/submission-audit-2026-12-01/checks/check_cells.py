"""Test the archived H maps, He coupling prescription and 50 cMpc comparison on Engaging.

Reads small pieces of four hydrogen renders and three native helium snapshots.
The pointwise hydrogen reference uses a separate Python spin solver and the
archived mean gas density. The helium comparison changes only the optical
depth in the coupling factor on exactly the same cells. Spatially correlated
sample blocks are diagnostic and do not yield a whole-volume error bound.
"""
import argparse
import csv
import sys
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def hydrogen(root, sim, physics):
    means = dict(np.loadtxt(root / "global/means_Density.txt"))
    ren = sim / "Flagship_new/postprocessing/ren_640"
    positions = ((41, 109, 213), (190, 412, 27), (453, 57, 329), (586, 275, 489))
    for s in (17, 114, 156, 300):
        with h5py.File(ren / f"All/All_{s:03d}.hdf5") as f:
            hd = dict(f["Header"].attrs)
        z, h = hd["Redshift"], hd["HubbleParam"]
        line = physics.Line("H", z, h, hd["Omega0"], hd["OmegaBaryon"], hd.get("OmegaLambda", physics.OMEGA_L_DEFAULT), solver="bisect")
        conv = physics.X_H * hd["UnitMass_in_g"] * h**2 / hd["UnitLength_in_cm"]**3 * (1+z)**3 / physics.M_H
        def get(name, sl):
            fpath = ren / name / f"{name}_{s:03d}.hdf5"
            if not fpath.exists():
                fpath = ren / f"All/All_{s:03d}.hdf5"
            with h5py.File(fpath) as f:
                return f[name][sl].astype(float)
        expected, measured = [], []
        for pos in positions:
            sl = tuple(slice(i, i+8) for i in pos)
            rho, temp, xh, fhe, f3 = [get(n, sl) for n in ("Density", "Temperature", "HII_Fraction", "HeII_Fraction", "HeIII_Fraction")]
            j = np.zeros_like(rho)
            for tag in ("H", "AGN_H"):
                with h5py.File(root / f"Jalpha/Jalpha_{tag}_{s}.hdf5") as f:
                    ds, = [v for v in f.values() if isinstance(v, h5py.Dataset) and v.ndim == 3]
                    j += ds[sl]
            t = line.tb(rho*(1-xh)/means[s], conv*rho, temp, xh, fhe, f3, j)[0]
            with h5py.File(root / f"Tb_maps_prod/H_real_wf/RIN_{s}.hdf5") as f:
                assert "SPIN_MODEL 1" in str(f["rin"].attrs["content"])
                measured.extend(f["rin"][sl].ravel())
            expected.extend(t.ravel())
        y, ref = np.asarray(measured), np.asarray(expected)
        diff = np.abs(y-ref)
        mask = abs(ref) > 1.e-6
        print(f"H render {s}, z={z:.4f}, N={len(y)}, cells with |Tb|>1e-6 mK={mask.sum()}, "
              f"max |delta|={diff.max():.3g} mK, max fractional error above cut={max(diff[mask]/abs(ref[mask]), default=0):.3g}, "
              f"rms error / rms signal={np.linalg.norm(diff)/np.linalg.norm(ref):.3g}")


def helium(root, archive, physics, native):
    for snap, render, run in ((116,406,"above"), (136,501,"below"), (158,705,"below")):
        sd = archive / f"Lumina_{run}_z_4p75/snapshots"
        shot = native.Snapshot(str(sd), snap)
        phys = native.Phys(shot, "He")
        line, z = phys.L, shot.z
        # V * rho = m. The tabulated m_xHeII already divides by n_He/n_H.
        # Setting the line factor to unity at the same abundances gives an
        # upper envelope for positive spin temperatures in the selected gas.
        with (root / f"dens_He_Ly/dens_He_{snap}.csv").open() as handle:
            bins = list(csv.DictReader(row for row in handle if not row.startswith("#")))
        box = sum(float(r["V_tb"]) for r in bins)
        for lo, hi, label in ((-np.inf, 1, "IGM"), (2, np.inf, "dense")):
            region = [r for r in bins if r["log10_1pd_lo"] and float(r["log10_1pd_lo"]) >= lo
                      and float(r["log10_1pd_hi"]) <= hi]
            sat = line.P / phys.rho_mean * sum(float(r["m_xHeII"]) for r in region)
            actual = sum(float(r["V_tb"]) for r in region)
            print(f"He {snap} {label}: ion-weighted brightness factor={actual/sat:.5f}; "
                  f"extra box mean if only this component were saturated={(sat-actual)/box:.5f} of fiducial")
        num = den = bright = wing_delta = 0.
        changes, density, s_new, temperatures = [], [], [], []
        js = [h5py.File(root / f"Jalpha/Jalpha_{tag}_{render}_tr_sfmask.hdf5") for tag in ("He","AGN_He")]
        try:
            fields = [native.first_3d(f) for f in js]
            for fraction in (0.07,0.18,0.36,0.53,0.72,0.91):
                first = int(shot.n*fraction)
                c = native.prep_cells(shot, first, first+256)
                f2, xh, f3, temp, rho, volume = (c[n] for n in ("fII","xHII","fIII","T","rho","V"))
                idx = np.floor(c["pos"] * (640./shot.box)).astype(int) % 640
                keys, inv = np.unique(idx, axis=0, return_inverse=True)
                table = [sum(float(field[tuple(ijk)]) for field in fields) for ijk in keys]
                j = np.asarray(table)[inv.ravel()]
                nh = physics.X_H * rho * phys.rho_unit * (1+z)**3 / physics.M_H
                sig = f2/physics.Y_HE * rho/phys.rho_mean
                new, xc, _ = line.tb(sig, nh, temp, xh, f2, f3, j)
                tau0 = 6000 * f2/physics.Y_HE * ((1+z)/7.)**1.5
                def correction(tau):
                    return np.exp(-.803 * temp**(-2/3) * (1e-6*tau)**(1/3))
                def emission(sa):
                    coupling = xc + line.xa_c * j * sa
                    return line.P * sig * coupling/(1+coupling) * (1-line.Tg/temp)
                old = emission(correction(tau0))
                new_sa = correction(line.gp_c*f2*nh)
                np.testing.assert_allclose(new, emission(new_sa), rtol=2e-7, atol=2e-13)
                # The helium wing coefficient is about four times the H I value.
                # Vary this separately from the local optical-depth change.
                wing_delta += np.dot(volume, emission(new_sa**4) - old)
                luminous = abs(old) > 1e-12
                changes.extend(abs((new[luminous]-old[luminous])/old[luminous]))
                density.extend(rho[luminous]/phys.rho_mean)
                s_new.extend(new_sa[luminous])
                temperatures.extend(temp[luminous])
                num += np.dot(volume,new-old)
                den += np.dot(volume,old)
                bright += np.dot(volume,abs(new-old))
        finally:
            shot.f.close()
            for f in js:
                f.close()
        print(f"He {snap}, render {render}, z={z:.4f}, 1536 sampled native cells, {len(changes)} emitting above cut, "
              f"density range={min(density):.2g}..{max(density):.2g}, Tmin={min(temperatures):.2f} K, "
              f"min local S={min(s_new):.6f}, max |relative change|={max(changes):.4g}, "
              f"volume-sum change={num/den:.4g}, absolute-change sum / brightness sum={bright/den:.4g}, "
              f"volume-sum change with local tau and fourfold wing coefficient={wing_delta/den:.4g}")


def small_boxes(root):
    base = root / "21cm-codes/xray/data"
    for r in read_csv(base / "cells_Tb_xray_global.csv"):
        if abs(float(r["z"])-12) < 0.5:
            print("50 cMpc", r["run"], r["z"], "128-grid/native [mK]", r["pix128_mK"], r["cells_mK"])
    for r in read_csv(base / "floor_box_summary.csv"):
        if abs(float(r["z"])-30) < .2:
            print("source-free", r["variant"], r["z"], "median 0.5-1 / adiabatic [K]", r["d0.5-1_Tmed"], r["d0.5-1_Tad"],
                  "mass-weighted mean [K]", r["T_M"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/orcd/data/mvogelsb/004/chcho"))
    ap.add_argument("--renders", type=Path, default=Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL"))
    ap.add_argument("--snapshots", type=Path, default=Path("/orcd/data/mvogelsb/005/Lumina"))
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.root/"21cm-codes"))
    import tb_physics
    import test_cells_Tb
    small_boxes(a.root)
    hydrogen(a.root, a.renders, tb_physics)
    helium(a.root, a.snapshots, tb_physics, test_cells_Tb)


if __name__ == "__main__":
    main()
