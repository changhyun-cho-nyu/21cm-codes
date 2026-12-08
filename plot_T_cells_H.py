"""
plot_T_cells_H.py
=================
Draft figure (user, 2026-12-08): H I-weighted gas temperature of Lumina from every gas cell (whole box, no sampling),
full snapshots 66 74 80 86 92 97 102 106 (z = 8.00 ... 5.50), from the merged tables of T_cells_H.py
(merge job 32272978, scan job 32147613). Not for the paper.

Drawn, all H I-weighted <1/T>^-1 (the temperature the 21 cm signal sees):
  all gas cells; non-star-forming cells; neutral IGM (non-SF, x_HII < 1e-3); non-SF 1+delta < 1 and 1+delta = 1-2
  (any ionization, H I-weighted); the 10-90 per cent range of the H I-weighted T of all cells (shaded); T_gamma.

  python plot_T_cells_H.py <dir with Tcells_NNN.csv> [outdir]   -> outdir/T_cells_H.{png,pdf}  (default outdir = dir)
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

SNAPS = (66, 74, 80, 86, 92, 97, 102, 106)
TCMB0 = 2.7255
CLS = (("all", "all gas", "k", "-", 1.8),
       ("nonSF", "non-star-forming", "0.45", "-", 1.1),
       ("nIGM", r"neutral IGM ($x_{\rm H\,II}<10^{-3}$)", "#1b7837", "-.", 1.3),
       ("d<1", r"$1+\delta<1$", "#2166ac", "--", 1.3),
       ("d1-2", r"$1+\delta=1$–$2$", "#b2182b", "--", 1.3))

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "figure.dpi": 300, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42})


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    d = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else d
    rows = {}
    for s in SNAPS:
        with open(os.path.join(d, f"Tcells_{s:03d}.csv")) as f:
            for r in csv.DictReader(f):
                if int(r["snap"]) != s:
                    sys.exit(f"STOP: snapshot {r['snap']} in Tcells_{s:03d}.csv")
                rows[(s, r["cls"])] = r
    for s in SNAPS:
        for c, *_ in CLS:
            if (s, c) not in rows:
                sys.exit(f"STOP: class {c} missing for snapshot {s}")

    def col(c, k):
        return np.array([float(rows[(s, c)][k]) for s in SNAPS])

    z = col("all", "z")
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.fill_between(z, col("all", "T_p10"), col("all", "T_p90"), color="0.88", lw=0, label="all gas, 10–90 %")
    for c, lab, color, ls, lw in CLS:
        ax.plot(z, col(c, "T_harm"), color=color, ls=ls, lw=lw, marker="o", ms=2.8, label=lab)
    zz = np.linspace(5.3, 8.2, 30)
    ax.plot(zz, TCMB0 * (1 + zz), color="0.4", lw=0.9, ls=":", label=r"$T_\gamma$")
    ax.set_yscale("log")
    ax.set_xlim(8.2, 5.3)
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"$\langle 1/T_{\rm K}\rangle_{\rm H\,I}^{-1}$ [K]")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.07), fontsize=6.3, handlelength=2.2, labelspacing=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fn = os.path.join(outdir, f"T_cells_H.{ext}")
        fig.savefig(fn, bbox_inches="tight")
        print("wrote", fn)
    print(" snap      z  T_gamma   all<1/T>^-1  nonSF  nIGM   d<1   d1-2   T_gamma/T_all")
    for i, s in enumerate(SNAPS):
        print(f"{s:5d} {z[i]:6.3f} {TCMB0 * (1 + z[i]):7.2f} " + " ".join(
            f"{col(c, 'T_harm')[i]:7.0f}" for c in ("all", "nonSF", "nIGM", "d<1", "d1-2"))
            + f"   {TCMB0 * (1 + z[i]) / col('all', 'T_harm')[i]:.4f}")


if __name__ == "__main__":
    main()
