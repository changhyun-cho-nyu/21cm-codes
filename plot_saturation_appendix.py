"""
plot_saturation_appendix.py
===========================
Figure of the appendix "The saturated limit of the 21 cm signal" (app:saturation, fig:saturation), drawn 2026-12-07.
Ratio of the saturated 21 cm signal (T_S >> T_gamma) to the computed (production) signal against z:
  (a) mean dT_b, (b) Delta^2 at k = 0.1, 0.5, 1 h/cMpc.
Top axis: volume-weighted ionized fraction. One line per quantity, points joined by straight lines (no smoothing): whole-box gas cells at z = 10.0, 8.9, 8.0
(full snapshots 48, 57, 66) and 640^3 grids at z < 8 (renders 220-364; the 640^3 z = 8.00 point is replaced by the
gas cells).

The numbers are typed in (nothing is read from ORCD); their sources (JALPHA_NOTES section 10.8):
  GAS cells, mean   : saturated_cells_H/satcells_{048,057,066}.csv (merge 31821953)
  GAS cells, Delta^2: saturated_cells_H/grid/PS_cell{prod,sat}_H_NNN.out (sat_cellmap_H.py, merge 32085057)
  GRID (640^3)      : saturated_H/saturated_H_NNN.npz (saturated_H.py, run_saturated_H.sh; results table of 10.8)
Delta^2 ratios are band averages over |log10(k/k0)| < 0.05, as in plot_saturated_H.py.

  python plot_saturation_appendix.py [outdir]      -> outdir/saturation.{png,pdf}  (default: current directory)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "figure.dpi": 200})

# columns: z, <dT_b,sat>/<dT_b>, Delta^2_sat/Delta^2 at k = 0.1, 0.5, 1 h/cMpc
GAS = np.array([[10.014, 1.5093, 0.2770, 0.7480, 1.0679],     # snapshot 48
                [8.897, 1.1723, 0.8035, 1.2303, 1.2352],      # snapshot 57
                [7.995, 1.0856, 1.3540, 1.1860, 1.1649]])     # snapshot 66
GRID = np.array([[7.63, 1.055, 1.186, 1.121, 1.104],
                 [7.21, 1.042, 1.117, 1.094, 1.086],
                 [6.87, 1.035, 1.085, 1.077, 1.072],
                 [6.59, 1.029, 1.068, 1.065, 1.062],
                 [6.35, 1.025, 1.057, 1.056, 1.054],
                 [6.10, 1.022, 1.048, 1.048, 1.046],
                 [5.83, 1.018, 1.041, 1.041, 1.039],
                 [5.50, 1.013, 1.034, 1.033, 1.029]])
K0 = ("0.1", "0.5", "1")
KCOL = {"0.1": "#2166ac", "0.5": "#6a3d9a", "1": "#b2182b"}
LW = 1.8
XBAR = (0.1, 0.3, 0.5, 0.7, 0.9)                 # top axis: <x_HII>_V (volume-weighted)
XBAR_Z = (9.17, 7.63, 6.87, 6.35, 5.83)          # z of each label (CLAUDE.md; JALPHA_NOTES 10.8 table)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    d = np.vstack([GAS, GRID])
    d = d[np.argsort(d[:, 0])]
    z = d[:, 0]

    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.9), sharex=True)
    a = ax[0]
    a.plot(z, d[:, 1], "k-", lw=LW)
    a.set_ylabel(r"$\langle\delta T_{b,\rm sat}^{\rm H}\rangle / \langle\delta T_b^{\rm H}\rangle$")
    a.text(0.93, 0.90, "(a)", transform=a.transAxes, ha="right")
    b = ax[1]
    for j, k in enumerate(K0):
        b.plot(z, d[:, 2 + j], "-", color=KCOL[k], lw=LW, label=rf"$k = {k}\,h\,{{\rm cMpc}}^{{-1}}$")
    b.set_ylabel(r"$\Delta^2_{\rm sat} / \Delta^2$")
    b.text(0.93, 0.90, "(b)", transform=b.transAxes, ha="right")
    b.legend(loc="lower right", fontsize=8)
    for x in ax:
        x.axhline(1, color="0.6", lw=0.7, ls=":")
        x.set_xlim(10.4, 5.3)
        x.tick_params(direction="in", top=True, right=True)
    b.set_xlabel(r"$z$")
    a.tick_params(top=False)
    top = a.twiny()
    top.set_xlim(a.get_xlim())
    top.set_xticks(XBAR_Z)
    top.set_xticklabels([f"{x:.1f}" for x in XBAR])
    top.minorticks_off()
    top.tick_params(direction="in")
    top.set_xlabel(r"$\bar{x}_{\rm H\,II}$")
    fig.tight_layout(h_pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"saturation.{ext}"), dpi=200)
    print("wrote", os.path.join(outdir, "saturation.{png,pdf}"))


if __name__ == "__main__":
    main()
