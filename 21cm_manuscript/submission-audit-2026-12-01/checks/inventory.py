"""Write a tab-separated inventory of inputs to the December audit to stdout.

Use the original Overleaf checkout as the working directory. Small inputs and
figure notebooks are hashed. For large arrays inspect the size and mtime, VDS
header, field identities and the bounded values exercised by check_cells.py.
"""
import datetime
import hashlib
import subprocess
from pathlib import Path

ROOT = Path("/orcd/data/mvogelsb/004/chcho")
CODE = ROOT / "21cm-codes"
RENDER = Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL")
SNAP = Path("/orcd/data/mvogelsb/005/Lumina")
patterns = {
    Path.cwd(): ["oja_template.tex", "oja_template.bib", "openjournal.cls", "figs/*", ".vscode/latexmk.sh"],
    CODE: ["*.c", "*.h", "*.py", "run_*.sh", "agn_sed_full.hdf5", "Z_weights.txt", "cell_test_summary.csv",
           "maps.ipynb", "fan_diagram.ipynb", "visual_PS.ipynb", "VID.ipynb", "bispec_*.ipynb", "BSD.ipynb",
           "PS_redshift.ipynb", "PS2Bubble.ipynb", "signflip_check.ipynb", "mfp/*py", "mfp/*cc", "mfp/*sh", "xray/floor_box/*py",
           "xray/floor_box/logs/floorbox_30752150*.out", "xray/data/floor_box_summary.csv",
           "xray/data/cells_Tb_xray_global.csv", "xray/data/lumina_noX_global.csv", "21cm_manuscript/figs/*",
           "logs/mfpCheck_29698613.out", "logs/crossIGM_30757136_12.out", "logs/*25888662*.out",
           "logs/Jprod_30148501_0.out", "logs/Jprod_30148501_3.out", "logs/covJ_25857758*.out",
           "logs/cellDec_26073868.out", "rlc_fan_prod.png"],
    ROOT: ["cross_he_igm/*.npz", "cross_he_igm/*summary.csv", "cross_he_rho/*.npz", "cell_test_ps/PS_*He*.out",
           "dens_He_Ly/*.csv", "ion_history/ionization_history.csv", "metallicity/cubes_merge_2026-11-29/*.csv",
           "metallicity/H640*.csv", "SFR_eff/SFR_eff_summary.csv", "metallicity/R_Z.csv", "global/means_Density.txt",
           "SFR_eff/H/All/All_304.hdf5", "SFR_eff/He/StarFormationRate/StarFormationRate_304.hdf5",
           "bispec_prod/*/*.txt", "ps_peak/*", "xfield_ps/PS_*.out", "cell_by_cell/Thesan-1/PS*.out",
           "PS_21cm/obs/simu_noise_ps_ska_low*100.0h*.txt", "PS_21cm/obs/simu_noise_ps_lofar_hba*1000.0h_k0.1.txt",
           "cell_test*/cellmap_He_*.hdf5", "igm_cells_136/cellmap_He_136.hdf5", "mfp_rerun/*/mfp_*.hdf5",
           "VID/H_wf/*stats.csv", "VID/He_cell/*stats.csv", "VID/subbox/subbox_VID.png",
           "VID/subbox/H_177/*.csv", "VID/subbox/He_116/*.csv", "wf_variants/*.csv"],
}
paths = {p for parent, globs in patterns.items() for glob in globs for p in parent.glob(glob) if p.is_file()}
paths.add(ROOT.parent / "ozier/ZOOM_XL/sharedData/bpass_spectra_bin_chab100_v2.2.1.hdf5")
paths.add(ROOT / "cell_by_cell/hydrogen/Z_weights.txt")
for s in range(190, 305):
    paths.add(RENDER / f"Flagship_new/postprocessing/ren_640/StarFormationRate/StarFormationRate_{s:03d}.hdf5")
paths.update(p for p in (ROOT/"Tb_maps_prod/H_real_wf").glob("PS_*.out") if 156 <= int(p.stem[3:]) <= 406)
for r in (17, 114, 156, 300):
    ren = RENDER / "Flagship_new/postprocessing/ren_640"
    for name in ("All", "Density", "HII_Fraction", "HeII_Fraction", "HeIII_Fraction", "Temperature"):
        path = ren / name / f"{name}_{r:03d}.hdf5"
        if path.is_file():
            paths.add(path)
    paths.update([ROOT / f"Jalpha/Jalpha_{tag}_{r}.hdf5" for tag in ("H","AGN_H")])
    paths.add(ROOT / f"Tb_maps_prod/H_real_wf/RIN_{r}.hdf5")
for full, r, phase in ((116,406,"above"), (136,501,"below"), (158,705,"below")):
    sd = SNAP / f"Lumina_{phase}_z_4p75/snapshots"
    paths.add(sd / f"snap_{full:03d}.hdf5")
    paths.update((sd / "PartType0").glob(f"*_{full:03d}.hdf5"))
    paths.update([ROOT / f"Jalpha/Jalpha_{tag}_{r}_tr_sfmask.hdf5" for tag in ("He","AGN_He")])
for r in (304,406,501,705):
    paths.add(ROOT / f"transmission_He_sfmask/transmission_He_{r}.hdf5")
for v in ("fid","fid_exact","nofloor","noclamp","entropy","clean","fid_hr","clean_hr"):
    paths.update(ROOT / "xray/floor_box" / v / p for p in ("Config.sh","param.txt","output/end"))
# Additional sources used in the submission review. Slurm progress logs for active
# jobs are described separately because they can grow between the two inventories.
for species in ("hydrogen", "helium"):
    paths.update((ROOT / "mfp-bubbles-thesan/output" / f"LUMINA_{species}_Vol").glob("mfp_*.hdf5"))
for pattern in ("metallicity/cubes_merge_2026-11-29/*.csv", "metallicity/cubes_merge_2026-11-29/merge*.log",
                "metallicity/H640_*.csv", "ps_peak/PS_bubble_size_*.dat", "ion_history/ionization_history.csv",
                "PS_21cm/past/original/PS_21cm_THESAN.c", "PS_21cm/past/original/engaging1.sub",
                "PS_21cm/past/original/THESAN1_11690476.out", "PS_21cm/obs/simu_noise_ps*.txt",
                "cell_by_cell/Thesan-1/PS*.out", "cell_by_cell/hydrogen/f_HII/PS_177.out"):
    paths.update(ROOT.glob(pattern))
for s in ("above", "below"):
    paths.add(SNAP / "Lumina_simulation_codes" / f"{s}_z4p75/param.txt")
for s, snap in (("above", 48), ("below", 139)):
    paths.add(SNAP / f"Lumina_{s}_z_4p75/snapshots/snap_{snap:03d}.hdf5")
paths.update((CODE / "logs").glob("covJ_25857758_*.out"))
paths.update(CODE / "logs" / name for name in ("cellMerge_26141689.out", "cellMerge_30757107.out"))
for label, repo in [("manuscript",Path.cwd()), ("analysis",CODE)]:
    commit = subprocess.check_output(["git", "-c", f"safe.directory={repo}", "-C", str(repo), "rev-parse","HEAD"],text=True).strip()
    print(f"# {label} commit {commit}")
print("path\tbytes\tmtime_UTC\tsha256_or_stat_only")
for path in sorted(paths):
    st = path.stat()
    # Notebook exports include the original plotting code and embedded images.
    sha = "stat_only"
    if st.st_size <= 16_000_000 or path.suffix == ".ipynb":
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1<<20), b""):
                h.update(block)
        sha = h.hexdigest()
    stamp = datetime.datetime.fromtimestamp(st.st_mtime_ns // 10**9, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    print(f"{path}\t{st.st_size}\t{stamp}.{st.st_mtime_ns%10**9:09d}Z\t{sha}")
