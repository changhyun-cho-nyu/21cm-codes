"""
plot_sat_compare.py
===================
Draft figure (user, 2026-12-04): how far the 21 cm signal is from saturation in Lumina and in 21cmFAST models, as the
ratio saturated / computed T_S, for the mean and Delta^2 at k = 0.1 h/cMpc, against <x_HII>_V (top row) and z (bottom).
Reads (nothing recomputed):
  Lumina    : <satdir>/saturated_H_ratios.csv (plot_saturated_H.py) and <ion> (check_ionization_history.py, column xHII_V)
  21cmFAST  : <semidir>/sat21cmfast_<model>.csv (run_21cmfast_sat.py; xHII_V of the box itself)
Ratios <= 0 (production map in absorption) or nan (fully ionized box) cannot go on the log axis and are left out;
the script lists them.
Lumina as in the App. B figure (plot_saturation_appendix.py; user, 2026-12-07): whole-box gas cells at z = 10.0, 8.9, 8.0
(full snapshots 48, 57, 66 = renders 156, 184, 209; values typed in from JALPHA_NOTES 10.8, mean from merge 31821953,
Delta^2 from merge 32085057) and 640^3 renders at z < 8; the 640^3 renders 177 and 203 (z = 9.2, 8.2) are not drawn.
x_HII_V of a gas-cell point is that of its render. All Lumina points filled.
Writes <out>/sat_compare.{png,pdf} and <out>/sat_compare.csv (every point, drawn or not; set Lumina = drawn,
Lumina_640 = all 640^3 renders).

  python semi_analytic/plot_sat_compare.py --satdir /orcd/data/mvogelsb/004/chcho/saturated_H \
      --ion /orcd/data/mvogelsb/004/chcho/ion_history/ionization_history.csv \
      --semidir /orcd/data/mvogelsb/004/chcho/sat21cmfast --out /orcd/data/mvogelsb/004/chcho/sat21cmfast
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
        ("park19_lx41.5", r"21cmFAST Park+19, $10^{41.5}$", "#08519c", "--"),
        ("lumina", r"21cmFAST, Lumina-matched", "#d95f02", "-."))
NOT_DRAWN = ("lumina",)                                # in the csv, not in the figure (user, 2026-12-07)
QTY = (("mean", r"$\langle\delta T_b\rangle_{\rm sat}/\langle\delta T_b\rangle$"),
       ("k0.1", r"$\Delta^2_{\rm sat}/\Delta^2\ (k=0.1\,h\,{\rm cMpc}^{-1})$"))
# Lumina gas cells: render -> (full snapshot, z, <dT_b,sat>/<dT_b>, Delta^2_sat/Delta^2 at k = 0.1)
GAS = {156: (48, 10.014, 1.5093, 0.2770), 184: (57, 8.897, 1.1723, 0.8035), 209: (66, 7.995, 1.0856, 1.3540)}
ZCELL = 7.99                                           # renders at z >= this: gas cells only (640^3 not drawn)

mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
    "ytick.major.width": 1.0, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8, "xtick.major.size": 4,
    "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2, "legend.frameon": False, "figure.dpi": 300,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})


def read(fn):
    with open(fn) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        sys.exit(f"STOP: {fn} is empty")
    return rows


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--satdir", required=True)
    pa.add_argument("--ion", required=True)
    pa.add_argument("--semidir", required=True)
    pa.add_argument("--out", required=True)
    a = pa.parse_args()

    xion = {int(r["snap"]): (float(r["z"]), float(r["xHII_V"])) for r in read(a.ion)}
    lum = []
    for r in read(os.path.join(a.satdir, "saturated_H_ratios.csv")):
        s, z = int(r["snap"]), float(r["z"])
        if s not in xion or abs(xion[s][0] - z) > 1e-3:
            sys.exit(f"STOP: render {s} (z = {z}) not in {a.ion} at that z")
        lum.append({"set": "Lumina", "snap": s, "z": z, "x": xion[s][1], "mean": float(r["ratio_mean_sat"]),
                    "k0.1": float(r["ratio_D2_sat_k0.1"])})
    if len(lum) != 13:
        print(f"NOTE: Lumina has {len(lum)} of the 13 satH renders: {[r['snap'] for r in lum]}")
    lum640 = lum
    lum = []
    for r in lum640:
        if r["snap"] in GAS:
            fs, zc, m, k = GAS[r["snap"]]
            if abs(zc - r["z"]) > 2e-3:
                sys.exit(f"STOP: gas-cell z {zc} does not match render {r['snap']} z {r['z']}")
            lum.append(dict(r, mean=m, **{"k0.1": k}))
        elif r["z"] < ZCELL:
            lum.append(r)
    if len(lum) != len(GAS) + sum(r["z"] < ZCELL for r in lum640):
        sys.exit("STOP: a gas-cell render is missing from the 640^3 table")
    sets = {"Lumina": lum, "Lumina_640": lum640}
    for m, *_ in SEMI:
        fn = os.path.join(a.semidir, f"sat21cmfast_{m}.csv")
        rows = []
        for r in read(fn):
            rows.append({"set": m, "snap": int(r["snap"]), "z": float(r["z"]), "x": float(r["xHII_V"]),
                         "mean": float(r["ratio_mean_sat"]), "k0.1": float(r["ratio_D2_k0.1_sat"])})
        sets["21cmFAST_" + m] = rows

    out = os.path.join(a.out, "sat_compare.csv")
    with open(out + ".part", "w") as f:
        f.write("set,snap,z,xHII_V,ratio_mean_sat,ratio_D2_k0.1_sat\n")
        for nm, rows in sets.items():
            for r in rows:
                f.write(f"{nm},{r['snap']},{r['z']:.4f},{r['x']:.5f},{r['mean']:.6g},{r['k0.1']:.6g}\n")
    os.replace(out + ".part", out)
    for nm, rows in sets.items():
        skip = [(r["snap"], q) for r in rows for q, _ in QTY if not (np.isfinite(r[q]) and r[q] > 0)]
        if skip:
            print(f"{nm}: not drawn (ratio <= 0 or nan) {skip}")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4), gridspec_kw={"hspace": 0.32, "wspace": 0.28})
    for col, (q, lab) in enumerate(QTY):
        for row, xkey in enumerate(("x", "z")):
            ax = axes[row, col]
            ax.axhline(1.0, color="0.5", lw=0.8)
            for m, ml, c, ls in SEMI:
                if m in NOT_DRAWN:
                    continue
                rr =[r for r in sets["21cmFAST_" + m] if np.isfinite(r[q]) and r[q] > 0]
                ax.plot([r[xkey] for r in rr], [r[q] for r in rr], color=c, ls=ls, lw=1.2, marker="s", ms=2.5,
                        label=ml)
            rr = [r for r in lum if np.isfinite(r[q]) and r[q] > 0]
            ax.plot([r[xkey] for r in rr], [r[q] for r in rr], color="k", lw=1.6, zorder=5, label="Lumina")
            for r in rr:
                ax.plot(r[xkey], r[q], "o", ms=3.5, color="k", zorder=6)
            ax.set_yscale("log")
            ax.set_ylabel(lab)
            ax.set_xlabel(r"$\langle x_{\rm H\,II}\rangle_V$" if xkey == "x" else r"Redshift $z$")
            if xkey == "z":
                ax.set_xlim(10.3, 5.3)
            else:
                ax.set_xlim(0, 1)
            ax.tick_params(which="both", direction="in", top=True, right=True, pad=2)
            ax.text(0.03, 0.95, "(" + "abcd"[2 * row + col] + ")", transform=ax.transAxes, ha="left", va="top")
    axes[0, 0].legend(loc="upper right", fontsize=6.5, handlelength=2.2, labelspacing=0.25)
    for ext in ("png", "pdf"):
        fn = os.path.join(a.out, f"sat_compare.{ext}")
        fig.savefig(fn + ".part." + ext, bbox_inches="tight")
        os.replace(fn + ".part." + ext, fn)
        print(f"wrote {fn}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
