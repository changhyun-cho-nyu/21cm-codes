# Fig. metallicity (z = 10-3): visual.ipynb cell 5 format, data from the cube merge of metallicity_global.py (commit 1254a9e),
# regime shading as PS_redshift.ipynb cell 8. Usage: python plot_metallicity_z10.py <dir with metallicity_global.csv>
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

SP = sys.argv[1]   # folder holding metallicity_global.csv (ORCD: /orcd/data/mvogelsb/004/chcho/metallicity/cubes_merge_2026-11-29)
# format of visual.ipynb cell 5 (the paper figure), unchanged
mpl.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})

T = pd.read_csv(f"{SP}/metallicity_global.csv")
Z_values = np.array([1e-5, 1e-4, 1e-3, 2e-3, 3e-3, 4e-3, 6e-3, 8e-3, 1e-2, 1.4e-2, 2e-2, 3e-2, 4e-2])
H = T[T.line == "H"].sort_values("z")
He = T[T.line == "He"].sort_values("z")
datasets = [(Z, j) for j, Z in enumerate(Z_values)]
norm = LogNorm(vmin=Z_values.min(), vmax=Z_values.max())
cmap = LinearSegmentedColormap.from_list("Z_blue_red", ["#2166ac", "#6a3d9a", "#b2182b"])
colors = cmap(norm(Z_values))

# ionization model of the simulation (as PS_redshift.ipynb cell 8 and VID.ipynb cell 11)
Z_RESTART, Z_SHIELD = 4.75, 3.35
REGIMES = [(Z_SHIELD, Z_RESTART, "#e8eef7", "unshielded\nUVB"), (0.0, Z_SHIELD, "#f6eadf", "shielded UVB")]

fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.0), sharex=True, gridspec_kw={"hspace": 0.03})
for ax in axes:
    for z_lo, z_hi, col, lab in REGIMES:
        ax.axvspan(z_lo, z_hi, color=col, lw=0, zorder=0)

ax = axes[0]
for (Z, j), color in reversed(list(zip(datasets, colors))):
    ax.plot(H.z, H[f"dTb_{j:02d}"], color=color, linewidth=1.5)
ax.axhline(y=0, linestyle="-", color="black", linewidth=0.8, alpha=0.5)
ax.plot(H.z, H.fiducial, color="black", linewidth=1)
ax.set_ylabel(r"$\delta T_b^{\rm H}\ [{\rm mK}]$")
ax.set_ylim(-10, 25)
# regime labels in the empty lower part of panel (a)
for z_lo, z_hi, col, lab in REGIMES:
    rot = 90 if z_hi == Z_SHIELD else 0                    # the narrow shielded band: vertical label
    y_lab = 10 if rot else -5                              # vertical label in the empty upper part of the narrow band
    ax.text(0.5 * (max(z_lo, 3.0) + z_hi), y_lab, lab, ha="center", va="center", fontsize=6, color="0.35", rotation=rot)
ax.text(0.5 * (Z_RESTART + 10.0), -5, "stellar RT", ha="center", va="center", fontsize=6, color="0.35")

ax = axes[1]
for (Z, j), color in zip(datasets, colors):
    ax.plot(He.z, He[f"dTb_{j:02d}"], color=color, linewidth=1.5)
ax.axhline(y=0, linestyle="-", color="black", linewidth=0.8, alpha=0.5)
ax.plot(He.z, He.fiducial, color="black", linewidth=1.5, label=r"Fiducial")
ax.set_ylabel(r"$\delta T_b^{\rm He}\ [\mu{\rm K}]$")
ax.set_xlabel(r"Redshift $z$")

for i, ax in enumerate(axes):
    ax.set_xlim(3, 10)
    ax.tick_params(which="both", direction="in", top=True, right=True, pad=2)
    ax.minorticks_on()
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if i < len(axes) - 1:
        ax.tick_params(labelbottom=False)
axes[-1].invert_xaxis()

for ax, label in zip(axes, ["(a)", "(b)"]):
    ax.text(0.040, 0.92, label, transform=ax.transAxes, fontsize=11, ha="left", va="top")

axes[1].legend(loc="upper left", bbox_to_anchor=(0.45, 0.52), frameon=False, fontsize=7, ncol=2, columnspacing=1.2,
               handlelength=2.0, handletextpad=0.5, borderpad=0.1, labelspacing=0.2)
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cax = axes[1].inset_axes([0.45, 0.28, 0.50, 0.05])
cbar = plt.colorbar(sm, cax=cax, orientation="horizontal")
cbar.set_label(r"$Z_\star$", fontsize=8, labelpad=1)
cbar.set_ticks([1e-5, 1e-4, 1e-3, 1e-2])
cbar.set_ticklabels([r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
cbar.ax.tick_params(direction="in", length=2, width=0.8, pad=2, labelsize=6)
fig.savefig("21cm_manuscript/figs/metallicity.png", bbox_inches="tight", dpi=600)
print("ok")
