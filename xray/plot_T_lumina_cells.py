"""
plot_T_lumina_cells.py
======================
Draft figure (user, 2026-12-07): temperature of Lumina's neutral IGM from the gas cells, z = 15 -> 8.
Reads xray/data/T_evolution_noX.csv (compare_TX_lumina.py evolution run, 2026-11-20), rows case = lumina_X only:
non-star-forming gas cells with x_HII < 1e-3, H I-weighted, full snapshots 24 / 36 / 48 / 57 / 66
(z = 15.02 / 11.93 / 10.01 / 8.90 / 8.00), in the 64 test cubes (seed 12345), not the whole box.
Drawn: H I-weighted <1/T>^-1 of all neutral IGM, of the voids (1+delta < 1) and of 1+delta = 1-2; the 10-90 per cent
range of the H I-weighted T of all neutral IGM (shaded); T_gamma; the adiabatic T of mean-density gas,
2.7255 (1+z)^2 / 125.8 K (xray/NOTES.md); MinGasTemp = 5 K.

  python xray/plot_T_lumina_cells.py [outdir]   -> outdir/T_lumina_cells.{png,pdf}  (default xray/data)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TCMB0 = 2.7255
CLS = (("all neutral IGM", "all neutral IGM", "k", "-", 1.8),
       ("voids, 1+delta < 1", r"voids, $1+\delta<1$", "#2166ac", "--", 1.3),
       ("1+delta = 1-2", r"$1+\delta=1$–$2$", "#b2182b", "--", 1.3))

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "figure.dpi": 300, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42})


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
    # the class "voids, 1+delta < 1" holds an unquoted comma, so rejoin it before splitting the rest
    with open(os.path.join(HERE, "data", "T_evolution_noX.csv")) as f:
        head = f.readline().strip().split(",")
        rows = []
        for line in f:
            p = line.strip().split(",")
            if len(p) == len(head) + 1:
                p = p[:2] + [p[2] + "," + p[3]] + p[4:]
            if len(p) != len(head):
                sys.exit(f"STOP: cannot parse {line!r}")
            r = dict(zip(head, p))
            if r["case"] == "lumina_X":
                rows.append(r)
    if len(rows) != 15:
        sys.exit(f"STOP: expected 15 lumina_X rows, found {len(rows)}")

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    allr = sorted([r for r in rows if r["class"] == "all neutral IGM"], key=lambda r: -float(r["z"]))
    z = np.array([float(r["z"]) for r in allr])
    ax.fill_between(z, [float(r["T_p10"]) for r in allr], [float(r["T_p90"]) for r in allr], color="0.85", lw=0,
                    label="all neutral IGM, 10–90 %")
    for c, lab, col, ls, lw in CLS:
        rr = sorted([r for r in rows if r["class"] == c], key=lambda r: -float(r["z"]))
        ax.plot([float(r["z"]) for r in rr], [float(r["hm_K"]) for r in rr], color=col, ls=ls, lw=lw, marker="o",
                ms=3, label=lab + r", $\langle 1/T\rangle^{-1}$" if c == "all neutral IGM" else lab)
    zz = np.linspace(7.5, 15.5, 60)
    ax.plot(zz, TCMB0 * (1 + zz), color="0.4", lw=0.9, ls=":", label=r"$T_\gamma$")
    ax.plot(zz, TCMB0 * (1 + zz) ** 2 / 125.8, color="0.4", lw=0.9, ls="-.", label="adiabatic, mean density")
    ax.axhline(5.0, color="0.6", lw=0.7, ls=(0, (1, 3)))
    ax.text(9.6, 5.3, "5 K floor", fontsize=7, color="0.4", va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(15.5, 7.5)
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"$T_{\rm K}$ of neutral IGM [K]")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(loc="upper left", fontsize=6.3, handlelength=2.2, labelspacing=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fn = os.path.join(outdir, f"T_lumina_cells.{ext}")
        fig.savefig(fn, bbox_inches="tight")
        print("wrote", fn)


if __name__ == "__main__":
    main()
