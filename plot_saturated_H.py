"""
plot_saturated_H.py
===================
Draft figure (user, 2026-12-03): how much the 21 cm signal changes if T_S is not computed, as a ratio to the production
map against z. Reads the outputs of saturated_H.py (run_saturated_H.sh; nothing is recomputed):
  <dir>/saturated_H_<snap>.npz : mean_{prod,sat,tk}, band_<k0>_{prod,sat,tk} (Delta^2 averaged over |log10(k/k0)| < 0.05,
                                 mode-weighted, k0 = 0.1, 0.5, 1 h/cMpc), z, snap
  (a) saturated (T_S >> T_gamma) / production, (b) T_S = T_K / production; black = <dT_b>, colours = Delta^2(k0).
Only renders with z <= --zmax are drawn (default 9.0: the 640^3 maps are quantitative at z <~ 9 only); every render
found is listed in the CSV with a flag. Writes <dir>/saturated_H_ratios.csv and <dir>/saturated_H_ratio_z.{png,pdf}
(not into 21cm_manuscript/figs: the user makes the paper figure).

  python plot_saturated_H.py /orcd/data/mvogelsb/004/chcho/saturated_H
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

K0 = ("0.1", "0.5", "1")
SNAPS = (156, 177, 184, 203, 209, 220, 242, 264, 283, 300, 318, 338, 364)   # run_saturated_H.sh
VAR = (("sat", r"saturated, $T_{\rm S} \gg T_\gamma$"), ("tk", r"$T_{\rm S} = T_{\rm K}$"))
KCOL = {"0.1": "#2166ac", "0.5": "#6a3d9a", "1": "#b2182b"}

# format of plot_metallicity_z10.py / visual.ipynb cell 5
mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 11,
    "axes.titlesize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
    "ytick.major.width": 1.0, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8, "xtick.major.size": 4,
    "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2, "legend.frameon": False, "figure.dpi": 300,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", help="saturated_H.py output directory")
    p.add_argument("--zmax", type=float, default=9.0, help="largest z drawn (default 9.0)")
    a = p.parse_args()

    allf = sorted(glob.glob(os.path.join(a.dir, "saturated_H_*.npz")))
    files = [f for f in allf if ".part" not in os.path.basename(f)]
    for f in sorted(set(allf) - set(files)):
        print(f"skipped {f} (a task still writing, or left by a failed one)")
    if not files:
        sys.exit(f"STOP: no saturated_H_*.npz in {a.dir}")
    rows = []
    for fn in files:
        d = np.load(fn)
        snap = int(d["snap"])
        if os.path.basename(fn) != f"saturated_H_{snap}.npz":
            sys.exit(f"STOP: {fn} holds snapshot {snap}")
        r = {"snap": snap, "z": float(d["z"]), "mean_prod_mK": float(d["mean_prod"])}
        for v, _ in VAR:
            r[f"ratio_mean_{v}"] = float(d[f"mean_{v}"]) / float(d["mean_prod"])
            for k in K0:
                r[f"ratio_D2_{v}_k{k}"] = float(d[f"band_{k}_{v}"]) / float(d[f"band_{k}_prod"])
        bad = [c for c, x in r.items() if not np.isfinite(x)]
        if bad:
            sys.exit(f"STOP: snapshot {snap}: non-finite {bad}")
        r["drawn"] = int(r["z"] <= a.zmax)
        rows.append(r)
    rows.sort(key=lambda r: -r["z"])
    snaps = [r["snap"] for r in rows]
    if len(set(snaps)) != len(snaps):
        sys.exit(f"STOP: repeated snapshots {snaps}")

    cols = list(rows[0].keys())
    out = os.path.join(a.dir, "saturated_H_ratios.csv")
    with open(out + ".part", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(f"{r[c]:d}" if isinstance(r[c], int) else f"{r[c]:.6g}" for c in cols) + "\n")
    os.replace(out + ".part", out)
    miss = sorted(set(SNAPS) - set(snaps))
    if miss:
        print(f"NOTE: no output for renders {miss} (of run_saturated_H.sh)")
    print(f"{len(rows)} renders: {snaps}; drawn (z <= {a.zmax:g}): {[r['snap'] for r in rows if r['drawn']]}")
    print(f"{'snap':>5} {'z':>6} {'prod mK':>8} | " + " | ".join(
        f"{v}: mean, D2 k=" + "/".join(K0) for v, _ in VAR))
    for r in rows:
        print(f"{r['snap']:5d} {r['z']:6.3f} {r['mean_prod_mK']:8.3f} | " + " | ".join(
            f"{r[f'ratio_mean_{v}']:.4f}, " + " ".join(f"{r[f'ratio_D2_{v}_k{k}']:.4f}" for k in K0) for v, _ in VAR)
            + ("" if r["drawn"] else "  (not drawn)"))
    print(f"wrote {out}")

    D = [r for r in rows if r["drawn"]]
    if len(D) < 2:
        sys.exit(f"STOP: fewer than two renders at z <= {a.zmax:g}")
    z = np.array([r["z"] for r in D])
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True, gridspec_kw={"hspace": 0.03})
    for ax, (v, lab), tag in zip(axes, VAR, ("(a)", "(b)")):
        ax.axhline(1.0, color="black", lw=0.8, alpha=0.5)
        ax.plot(z, [r[f"ratio_mean_{v}"] for r in D], color="black", lw=1.5, marker="o", ms=2.5,
                label=r"$\langle\delta T_b\rangle$")
        for k in K0:
            ax.plot(z, [r[f"ratio_D2_{v}_k{k}"] for r in D], color=KCOL[k], lw=1.2, marker="o", ms=2.5,
                    label=rf"$\Delta^2(k = {k}\,h\,{{\rm cMpc}}^{{-1}})$")
        ax.set_ylabel("ratio to computed $T_{\\rm S}$")
        ax.text(0.040, 0.92, tag + " " + lab, transform=ax.transAxes, fontsize=9, ha="left", va="top")
        ax.tick_params(which="both", direction="in", top=True, right=True, pad=2)
        ax.minorticks_on()
        ax.yaxis.set_major_locator(MaxNLocator(4))
    lo = min(min(r[c] for r in D for c in r if c.startswith("ratio_")), 1.0)
    hi = max(max(r[c] for r in D for c in r if c.startswith("ratio_")), 1.0)
    pad = 0.08 * (hi - lo)
    for ax in axes:
        ax.set_ylim(lo - pad, hi + 3 * pad)                # room for the panel label
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel(r"Redshift $z$")
    axes[1].set_xlim(z.max() + 0.1, z.min() - 0.1)         # high z on the left, as the other z figures
    axes[1].legend(loc="upper right", fontsize=7, handlelength=2.0, borderpad=0.1, labelspacing=0.2)
    for ext in ("png", "pdf"):
        fn = os.path.join(a.dir, f"saturated_H_ratio_z.{ext}")
        fig.savefig(fn + ".part." + ext, bbox_inches="tight")
        os.replace(fn + ".part." + ext, fn)
        print(f"wrote {fn}")


if __name__ == "__main__":
    main()
