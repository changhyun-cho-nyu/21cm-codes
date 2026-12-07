"""
plot_T_compare.py
=================
Draft figure (user, 2026-12-07): the gas temperature that sets the 21 cm signal, Lumina against the 21cmFAST Park+19
models of plot_sat_compare.py, against z (a) and <x_HII>_V (b). Not for the paper.

Quantity, the same for both codes and read from existing outputs (nothing recomputed):
  T_eff = T_gamma / (1 - <dT_b(T_S = T_K)> / <dT_b,sat>),
the H I-weighted harmonic mean <1/T_K>^-1 of the gas that emits (exact in the optically thin limit; for 21cmFAST it
equals T_gamma / TgTk_w, the x_HI(1+delta)-weighted <T_gamma/T_K>, to <= 0.3 %).
  Lumina   : whole-box gas cells, full snapshots 48 / 57 / 66 (z = 10.0 / 8.9 / 8.0), <satdir_cells>/satcells_NNN.csv
             (saturated_cells_H.py, merge 31821953); x_HII_V of the matching render (156 / 184 / 209) from <ion>.
             The 640^3 maps are not used: their pixel T is a mass-weighted arithmetic mean (biased high, x1.4-1.7 here).
  21cmFAST : <semidir>/sat21cmfast_<model>.npz (run_21cmfast_sat.py; T_K = kinetic_temp_neutral, 1.95 cMpc cells),
             x_HII_V of the box itself. Fully ionized boxes (nan) are left out.
T_gamma = 2.7255 (1+z) K is drawn for reference (T_eff >> T_gamma: saturated).

  python semi_analytic/plot_T_compare.py --cells /orcd/data/mvogelsb/004/chcho/saturated_cells_H \
      --ion /orcd/data/mvogelsb/004/chcho/ion_history/ionization_history.csv \
      --semidir /orcd/data/mvogelsb/004/chcho/sat21cmfast --out /orcd/data/mvogelsb/004/chcho/sat21cmfast
Writes <out>/T_compare.{png,pdf,csv}.
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

SEMI = (("park19_lx39.5", r"21cmFAST Park+19, $L_X/{\rm SFR}=10^{39.5}$", "#9ecae1", "--"),
        ("park19_lx40.5", r"21cmFAST Park+19, $10^{40.5}$", "#3182bd", "--"),
        ("park19_lx41.5", r"21cmFAST Park+19, $10^{41.5}$", "#08519c", "--"))
CELLS = ((48, 156), (57, 184), (66, 209))            # full snapshot, matching render
TCMB0 = 2.7255

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
    "ytick.major.width": 1.0, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8, "xtick.major.size": 4,
    "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2, "legend.frameon": False, "figure.dpi": 300,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})


def teff(z, mean_tk, mean_sat):
    return TCMB0 * (1 + z) / (1 - mean_tk / mean_sat)


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--cells", required=True)
    pa.add_argument("--ion", required=True)
    pa.add_argument("--semidir", required=True)
    pa.add_argument("--out", required=True)
    a = pa.parse_args()

    with open(a.ion) as f:
        xion = {int(r["snap"]): (float(r["z"]), float(r["xHII_V"]))
                for r in csv.DictReader(line for line in f if not line.startswith("#"))}
    rows = []
    for fs, ren in CELLS:
        with open(os.path.join(a.cells, f"satcells_{fs:03d}.csv")) as f:
            r = next(csv.DictReader(f))
        z = float(r["z"])
        if int(r["snap"]) != fs or ren not in xion or abs(xion[ren][0] - z) > 1e-3:
            sys.exit(f"STOP: full snapshot {fs} (z = {z}) does not match render {ren}")
        rows.append(("Lumina_cells", fs, z, xion[ren][1], teff(z, float(r["mean_tk"]), float(r["mean_sat"]))))
    for m, *_ in SEMI:
        d = np.load(os.path.join(a.semidir, f"sat21cmfast_{m}.npz"))
        for s, z, x, tk, sat in zip(d["snap"], d["z"], d["xHII_V"], d["mean_tk"], d["mean_sat"]):
            rows.append((m, int(s), float(z), float(x), teff(float(z), float(tk), float(sat)) if sat > 0 else np.nan))

    out = os.path.join(a.out, "T_compare.csv")
    with open(out + ".part", "w") as f:
        f.write("set,snap,z,xHII_V,T_eff_K,T_gamma_K\n")
        for st, s, z, x, t in rows:
            f.write(f"{st},{s},{z:.4f},{x:.5f},{t:.6g},{TCMB0 * (1 + z):.4f}\n")
    os.replace(out + ".part", out)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw={"wspace": 0.25})
    for ax, key in zip(axes, ("z", "x")):
        i = 2 if key == "z" else 3
        if key == "z":
            zz = np.linspace(5.3, 10.3, 50)
            ax.plot(zz, TCMB0 * (1 + zz), color="0.5", lw=0.8, ls=":", label=r"$T_\gamma$")
        for m, ml, c, ls in SEMI:
            rr = [r for r in rows if r[0] == m and np.isfinite(r[4])]
            ax.plot([r[i] for r in rr], [r[4] for r in rr], color=c, ls=ls, lw=1.2, marker="s", ms=2.5, label=ml)
        rr = [r for r in rows if r[0] == "Lumina_cells"]
        ax.plot([r[i] for r in rr], [r[4] for r in rr], "k-", lw=1.6, marker="o", ms=3.5, zorder=5, label="Lumina")
        ax.set_yscale("log")
        ax.set_ylabel(r"$\langle 1/T_{\rm K}\rangle_{\rm H\,I}^{-1}$ [K]")
        if key == "z":
            ax.set_xlim(10.3, 5.3)
            ax.set_xlabel(r"Redshift $z$")
        else:
            ax.set_xlim(0, 1)
            ax.set_xlabel(r"$\langle x_{\rm H\,II}\rangle_V$")
        ax.tick_params(which="both", direction="in", top=True, right=True, pad=2)
        ax.text(0.03, 0.95, "(a)" if key == "z" else "(b)", transform=ax.transAxes, ha="left", va="top")
    h, l = axes[0].get_legend_handles_labels()
    axes[1].legend(h, l, loc="lower right", fontsize=6.5, handlelength=2.2, labelspacing=0.25)
    for ext in ("png", "pdf"):
        fn = os.path.join(a.out, f"T_compare.{ext}")
        fig.savefig(fn + ".part." + ext, bbox_inches="tight")
        os.replace(fn + ".part." + ext, fn)
        print(f"wrote {fn}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
