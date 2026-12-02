"""Reproduce the numerical checks from small tables and bounded HDF5 reads on Engaging.

Run with Python, NumPy, h5py and hdf5plugin. Supply the Overleaf checkout for
the figure checks. All data access is read-only. Standard output is the report.
"""
import argparse
import csv
import hashlib
import re
from pathlib import Path

import h5py
import hdf5plugin  # Registers the filters used for simulation snapshots.
import numpy as np


def records(path):
    with path.open() as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def power(path, targets=(0.1, 0.5)):
    with path.open() as handle:
        z, _, total, volume, _ = map(float, [next(handle) for _ in range(5)])
        data = np.loadtxt(handle)
    k, delta, modes = data[data[:, 3] > 0][:, [0, 1, 3]].T
    k *= 1000  # h/ckpc to h/cMpc
    bins = np.floor(10 * np.log10(k)).astype(int)
    bins -= bins.min()
    weights = np.bincount(bins, modes)
    keep = weights > 0
    k_bin = np.bincount(bins, modes * np.log(k))[keep] / weights[keep]
    delta_bin = np.bincount(bins, modes * delta)[keep] / weights[keep] * (total / volume)**2
    assert np.all(delta_bin > 0) and min(k_bin) <= min(np.log(targets)) <= max(np.log(targets)) <= max(k_bin)
    return [z, *np.exp(np.interp(np.log(targets), k_bin, np.log(delta_bin)))]


def hydrogen_power(root):
    files = [p for p in (root / "Tb_maps_prod/H_real_wf").glob("PS_*.out") if 156 <= int(p.stem[3:]) <= 406]
    print("H power-spectrum outputs in the plotting interval:", len(files))
    samples = [power(path) for path in files]
    z, *bands = np.array(sorted(samples)).T
    for k, band in zip((0.1, 0.5), bands):
        for name, low, high, select in (("minimum", 8, 10, np.argmin), ("peak", 5, 8, np.argmax)):
            idx = np.flatnonzero((z >= low) & (z <= high))
            j = idx[select(band[idx])]
            print(f"H k={k} {name}: z={z[j]:.4f}, Delta2={band[j]:.5f} mK^2")
        for inst, hours in (("ska_low", "100.0"), ("lofar_hba", "1000.0")):
            if inst == "lofar_hba" and k == 0.5:
                continue
            path = root / f"PS_21cm/obs/simu_noise_ps_{inst}_z5.0-10.0_{hours}h_k{k}.txt"
            data = np.loadtxt(path)
            inside = (z >= data[0, 0]) & (z <= data[-1, 0])
            grid = z[inside]
            delta = band[inside] - np.interp(grid, data[:, 0], data[:, 5])
            i = np.flatnonzero(np.diff(np.sign(delta)))
            crossings = grid[i] - delta[i] * np.diff(grid)[i] / np.diff(delta)[i]
            print(f"  {inst} column 6, crossings in tabulated redshift range:", np.round(crossings, 3))
    for s in (116, 136, 139, 158):
        for tag in ("cell", "prod"):
            print("He", s, tag, "z, Delta2 at k=0.1,0.5 [uK^2]:", *power(root / f"cell_test_ps/PS_{tag}_He_{s:03d}.out"))


def helium_cross(root):
    directory = root / "cross_he_igm"
    hist = {int(r["snap"]): r for r in records(root / "ion_history/ionization_history.csv")}
    epochs = sorted(directory.glob("cross_x_rho_*.npz"))
    print("Available cross-spectrum epochs:", len(epochs), "density-only controls:", len(list(directory.glob("cross_igm_null_all_*.npz"))))
    print("Cross-spectra: z, xHeIII, 1-rho_corr^2, partial r, incremental R^2 at k=0.1,"
          " nearest-bin R^2, signed residual cross-power share <10/<100; null R^2 if available")
    for path in epochs:
        snap = path.stem.rsplit("_", 1)[1]
        with np.load(path) as fields:
            k, n = fields["k"], fields["N_modes"]
            x, d, xd = fields["P_AA"], fields["P_BB_0"], fields["P_AB_0"]
            render = int(re.search(r"_(\d+)\.hdf5", str(fields["A"]))[1])
            history = hist[render]
            xf, z = float(history["xHeIII_V"]), float(history["z"])
        at = lambda a: np.interp(np.log(0.1), np.log(k), a)
        i = np.abs(k - 0.1).argmin()
        def project(name):
            with np.load(directory / f"cross_igm_{name}_{snap}.npz") as f:
                assert np.array_equal(f["k"], k) and np.array_equal(f["N_modes"], n)
                np.testing.assert_allclose(x, f["P_BB_0"], rtol=1e-10, atol=0)
                np.testing.assert_allclose(d, f["P_BB_1"], rtol=1e-10, atol=0)
                t, tx, td = f["P_AA"], f["P_AB_0"], f["P_AB_1"]
            cr = tx - td * xd / d
            vt, vx = t - td**2 / d, x - xd**2 / d
            assert np.all(vt > 0) and np.all(vx > 0)
            rp, rd = cr / np.sqrt(vt * vx), td / np.sqrt(t * d)
            assert np.max(abs(rp)) < 1.000001
            residual, partial = 1 - at(rd)**2, at(rp)
            return residual, partial, residual * partial**2, cr[i]**2 / (t[i] * vx[i]), cr
        real = {cut: project("dTb_cell" + (f"_igm_lt{cut}" if cut else "")) for cut in (0, 3, 10, 30, 100)}
        res, rp, inc, near, full = real[0]
        # Interpolate the signed bin-wise ratio. This is linear in each contribution at fixed k.
        shares = [at(real[j][4] / full) for j in (10, 100)]
        null = []
        if (directory / f"cross_igm_null_all_{snap}.npz").exists():
            null = [project(f"null_{tag}") for tag in ("all", "lt3", "lt10", "lt30", "lt100")]
        print(f"{snap} {z:.4f} {xf:.4f} {res:.5f} {rp:+.5f} {inc:.5f} {near:.5f}",
              *(f"{v:.4f}" for v in shares), "IGM partial", round(real[10][1], 4),
              "IGM incremental", round(float(real[10][2]), 5),
              "null incremental all/IGM", tuple(round(float(null[j][2]), 5) for j in (0, 2)) if null else "-",
              "null IGM partial", round(float(null[2][1]), 4) if null else "-")
    print("Nearest native k and number of independent modes:", k[i], n[i])


def density_and_sed(root):
    print("He density bins: snap, <Tb> [uK], dense/total, IGM/total, (all - collisions)/all, same within IGM")
    for s in (116, 136, 158):
        rows = records(root / f"dens_He_Ly/dens_He_{s}.csv")
        dense = [r for r in rows if r["log10_1pd_lo"] and float(r["log10_1pd_lo"]) >= 2]
        igm = [r for r in rows if r["log10_1pd_hi"] and float(r["log10_1pd_hi"]) <= 1]
        def total(rr, field):
            return sum(float(r[field]) for r in rr)
        line = total(rows, "V_tb")
        print(s, *(f"{v:.6f}" for v in [line / total(rows, "V"), total(dense, "V_tb") / line,
              total(igm, "V_tb") / line, 1 - total(rows, "V_tb0") / line,
              1 - total(igm, "V_tb0") / total(igm, "V_tb")]))
    r = records(root / "21cm-codes/cell_test_summary.csv")
    print("Resolution comparison (archived full-volume summary):", len(r), "snapshots")
    for a in r:
        if int(a["snap"]) in (36, 48, 116, 136, 158):
            print(a["snap"], "grid/cell mean", a["prod_over_cell"], "large-scale P ratio", a["P_ratio_ls"],
                  "large-scale minimum cross-correlation", a["r_min_ls"])
    r = records(root / "metallicity/cubes_merge_2026-11-29/metallicity_global.csv")
    for line in ("H", "He"):
        a = [i for i in r if i["line"] == line]
        rel = np.array([[float(i[f"dTb_{j:02d}"]) / float(i["fiducial"]) - 1 for j in range(13)] for i in a])
        print("Metallicity", line, "sources/counts", {j: sum(i["source"] == j for i in a) for j in sorted({i["source"] for i in a})},
              "range[%]", 100 * np.array([rel.min(), rel.max()]))
    weights = np.loadtxt(root / "21cm-codes/Z_weights.txt")[:, 1:]
    assert weights.shape[1] == 13 and np.all(weights >= 0)
    print("13 young-star metallicity weights, largest departure from unit sum (populated epochs):",
          np.max(abs(weights.sum(1)[weights.sum(1) > 0] - 1)))
    with h5py.File(root / "Jalpha/Jalpha_H_156.hdf5") as f:
        attrs = f["J_alpha"].attrs
        assert attrs["tau_max_Myr"] == 300 and b"effective SFR" in attrs["SFR_input"]
        print("Hydrogen stellar field 156: age window [Myr], units", attrs["tau_max_Myr"], attrs["Units"])
    for band, component, age in (("H", "All", 300), ("He", "StarFormationRate", 100)):
        with h5py.File(root / f"SFR_eff/{band}/{component}/{component}_304.hdf5") as f:
            sfr = f["StarFormationRate"]
            assert sfr.attrs["tau_max_Myr"] == age and sfr.attrs["stride"] == 1
            print("Effective SFR", band, "shape, window [Myr]", sfr.shape, age)
    for s in (304, 406, 501, 705):
        with h5py.File(root / f"transmission_He_sfmask/transmission_He_{s}.hdf5") as f:
            radius = f["R_cMpc"][:]
            t = f["mean_T_n2"][:]
            assert np.all(np.diff(radius) > 0) and np.all((0 <= t) & (t <= 1.000001))
            print("Transmission", s, "directions", int(f.attrs["N_DIR"]), "sf_mask", int(f.attrs["sf_mask"]),
                  "mean at 5,20 cMpc", np.interp([5, 20], radius, t))
        if s != 304:
            for tag, field in (("He", "J_alpha_He"), ("AGN_He", "Jalpha_AGN_He")):
                with h5py.File(root / f"Jalpha/Jalpha_{tag}_{s}_tr_sfmask.hdf5") as f:
                    a = f[field].attrs
                    assert Path(a["IGM_transmission"].decode()).name == f"transmission_He_{s}.hdf5"
                    if tag == "He":
                        assert np.isclose(a["f_esc_star"], .18) and a["tau_max_Myr"] == 100
                    print("Helium field", tag, s, "redshift, mean intensity", a["Redshift"], a["J_mean"])
    with h5py.File(root / "21cm-codes/agn_sed_full.hdf5") as f:
        nu, lum = f["freq"][:], f["L_nu"][:]
    # Integrate power laws in dnu. Use log spacing only for interpolation.
    E = nu * 4.135667696e-15
    valid = (E > 0) & (lum > 0)
    E, lum = E[valid], lum[valid]
    def integral(lo, hi):
        nodes = np.r_[lo, E[(E > lo) & (E < hi)], hi]
        a = np.exp(np.interp(np.log(nodes), np.log(E), np.log(lum)))
        ratio = np.log(nodes[1:] / nodes[:-1])
        slope = np.log(a[1:] / a[:-1]) / ratio + 1
        factor = ratio.copy()
        mask = np.abs(slope) > 1e-10
        factor[mask] = np.expm1(slope[mask] * ratio[mask]) / slope[mask]
        return np.sum(a[:-1] * nodes[:-1] * factor) / 4.135667696e-15
    assert np.all(np.diff(E) > 0)
    bol = integral(E.min(), min(E.max(), 5e5))
    print("AGN SED energy span [eV]", E.min(), E.max(), "bolometric and two band fractions (to 500 keV)",
          bol, *(integral(lo, hi)/bol for lo,hi in [(10.2,13.6),(40.8,54.4)]))


def shapes(root):
    print("Bispectrum normalization and sign changes; radii in cMpc, candidates with 0.5 <= cos(theta) <= 1")
    for field, snaps, selected in (("xHI", (177,203,220,242,264), (1.1681,1.6655,3.3187,5.0455,12.0323)),
                                   ("xHeII", (406,428,452,476), (3.1086,3.1518,8.4493,14.6379)),
                                   ("xnotHeIII_bin", (406,428,452,476), (6.0977,6.3451,9.1430,14.5355))):
        for snap, chosen in zip(snaps, selected):
            candidates = []
            for p in sorted((root / "bispec_prod" / field).glob(f"BS_iso_{field}_{snap}_k*.txt")):
                k3, b, _, k1, k2, p1, p2, p3, counts, _, raw = np.loadtxt(p, ndmin=2).T
                keep = (p1 * p2 * p3 > 0) & (counts > 0) & (k3 > 0)
                np.testing.assert_allclose(b[keep], (raw * np.sqrt(k1*k2*k3/(p1*p2*p3)))[keep], rtol=1e-5, atol=2e-7)
                angle = (k3*k3-k1*k1-k2*k2) / (2*k1*k2)
                indices = np.argsort(angle[keep])
                c, y = np.clip(angle[keep][indices], -1, 1), b[keep][indices]
                for j in np.flatnonzero(y[1:] * y[:-1] < 0):
                    crossing = c[j] - y[j] * (c[j+1]-c[j]) / (y[j+1]-y[j])
                    if .5 <= crossing <= 1 and y[j] < 0 < y[j+1]:
                        radius = np.pi/(k1[0]*np.sqrt(2*(1+crossing))*.6766)
                        candidates.append((k1[0], radius))
            lowest = min(k for k, _ in candidates)
            at_lowest = [r for k, r in candidates if np.isclose(k, lowest)]
            assert min(abs(r-chosen) for r in at_lowest) < .002
            higher = sorted((k, r) for k, r in candidates if k > lowest and not np.isclose(k, lowest))
            print(field, snap, "reported radius", chosen, "lowest allowed k", lowest,
                  "radii at that k", np.round(at_lowest, 4), "next accepted (k, radius)",
                  tuple(round(value, 5) for value in higher[0]) if higher else None)
    for species, snap in (("hydrogen",177), ("helium",450)):
        mfp_quantiles(root / f"mfp_rerun/LUMINA_{species}_Vol/mfp_{snap}.hdf5")
    for line, sub, s in (("H", "H_wf", 406), ("He", "He_cell",136)):
        row = records(root / f"VID/{sub}/VID_{line}_{s:03d}_stats.csv")[0]
        print("VID", line, s, "mean, skewness, excess kurtosis, BC", *(row[n] for n in ("mean","skewness","kurtosis","bimodality")))
    moments = [records(p)[0] for p in sorted((root / "VID/H_wf").glob("*stats.csv"))]
    shown = [r for r in moments if 156 <= int(r["snap"]) <= 406]
    print("H VID bimodality coefficient: plotted range", min(float(r["bimodality"]) for r in shown),
          max(float(r["bimodality"]) for r in shown), "all archived maximum", max(float(r["bimodality"]) for r in moments))
    for snap in (116, 150, 152, 158):
        row = records(root / f"VID/He_cell/VID_He_{snap:03d}_stats.csv")[0]
        print("He VID change near self-shielding", snap, *(row[n] for n in ("z", "skewness", "kurtosis")))
    for tag in ("iso_{}_k0.1", "iso_{}_k0.2", "iso_{}_k0.4", "iso_{}_k1.2", "gen_{}_k0.3_0.6"):
        values = []
        for snap in (116,121,126,131,136,139,141,144,146,150):
            name = "BS_" + tag.format(f"He_{snap}") + ".txt"
            bins = np.loadtxt(root / "bispec_prod/He" / name, ndmin=2)
            values.extend(bins[bins[:,8] > 0, 1])
        print("He brightness bispectrum", tag, "populated bins, minimum", len(values), min(values))


def mfp_quantiles(path):
    """Native histogram and the BSD figure convention, without reading a map."""
    with h5py.File(path) as f:
        hd = f["Header"].attrs
        ds = f["mfp_hist"]
        counts = ds[:].astype(np.int64)
        if np.any(counts < 0):
            assert ds.dtype.itemsize == 4
            counts[counts < 0] += 2**32
        cell = hd["BoxSize"] / (1000 * hd["HubbleParam"] * hd["NumPixels"])
        dx = cell / hd["NumBinsPerCell"]
        assert hd["NumDirections"] == 192
    edges = np.arange(counts.size + 1) * dx
    cdf = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    if cdf[-1] == 0:
        raise ValueError(f"No completed rays in {path}")
    # Piecewise-linear cumulative counts integrate the overlap of native and plot bins.
    plot_edges = np.r_[.1, np.geomspace(cell, 1000, 1_000_001)]
    weights = np.diff(np.interp(plot_edges, edges, cdf))
    keep = weights > 0
    centres = np.sqrt(plot_edges[1:] * plot_edges[:-1])
    centres[0] = cell
    quantiles = np.interp([.16,.5,.84], np.cumsum(weights[keep])/weights[keep].sum(), centres[keep])
    native = (np.searchsorted(cdf[1:], cdf[-1] * np.array([.5,.84])) + .5) * dx
    print(path.parent.name, path.name, "rays", cdf[-1], "native median/p84 mid-bins [cMpc]", native,
          "plotted p16/50/84 [cMpc]", quantiles, "subcell fraction", np.interp(cell, edges, cdf)/cdf[-1])
    return quantiles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/orcd/data/mvogelsb/004/chcho"))
    p.add_argument("--draft", type=Path, default=Path.cwd(), help="original Overleaf checkout")
    p.add_argument("--mfp-production", type=Path, help="only read the six production histograms in these two LUMINA_*_Vol folders")
    a = p.parse_args()
    if a.mfp_production:
        for hs, hes in ((177,406),(264,500),(338,596)):
            h = mfp_quantiles(a.mfp_production / f"LUMINA_hydrogen_Vol/mfp_{hs}.hdf5")
            he = mfp_quantiles(a.mfp_production / f"LUMINA_helium_Vol/mfp_{hes}.hdf5")
            print("He/H ratio of plotted MFP medians", hs, hes, he[1]/h[1])
        return
    for fn in (helium_cross, density_and_sed, hydrogen_power, shapes):
        fn(a.root)
    tex = (a.draft / "oja_template.tex").read_text()
    tex = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", tex, flags=re.S)
    tex = "\n".join(line.split("%", 1)[0] for line in tex.splitlines())
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{(figs/[^}]+)\}",tex)))
    for name in figs:
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        f = a.draft / name
        same = digest(f) == digest(a.root / "21cm-codes/21cm_manuscript" / name)
        print("Figure mirror", name, "identical" if same else "different", digest(f))


if __name__ == "__main__":
    main()
