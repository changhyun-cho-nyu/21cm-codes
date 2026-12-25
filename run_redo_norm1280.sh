#!/bin/bash
#SBATCH --job-name=redoNorm
#SBATCH --output=logs/cellMerge_%j.out
#SBATCH --error=logs/cellMerge_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=360G
#SBATCH --time=24:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Write the 1280^3 gas-cell maps of one full snapshot again, divided by the pixel volume (test_cells_Tb.py merge --map-norm
# pixel; user, 2026-12-25). Submitted by submit_redo_norm1280.sh with the settings of run_cells_merge.sh, which it runs.
# First the maps divided by the gas volume in the pixel, and every statistic made from them, are moved (nothing is deleted)
# to $ROOT/old_gas_norm/<SNAP>/, same directories below. What does not depend on the map normalisation stays: scan files,
# gas-cell density, whole-box means, spectra of the render map and of the density.
ROOT=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
[ -n "${SKIP_ENV:-}" ] || { source ~/.bashrc; conda activate jupyter_env; }
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f run_cells_merge.sh ] || { echo "submit from the 21cm-codes directory"; exit 1; }
[ "$OUT_DIR" = "$ROOT/cells_${SNAP:?set SNAP}" ] || { echo "ERROR: OUT_DIR=$OUT_DIR is not $ROOT/cells_$SNAP"; exit 1; }
S=$(printf %03d "$SNAP"); OLD=$ROOT/old_gas_norm/$SNAP
for t in 000 001; do [ -s "$OUT_DIR/scan_He_${S}_$t.hdf5" ] || { echo "ERROR: no $OUT_DIR/scan_He_${S}_$t.hdf5"; exit 1; }; done
if [ -e "$OLD/moved" ]; then echo "the old files were moved before: $(cat "$OLD/moved")"
else
    # maps made by a merge that had just started with the new code when the redo was submitted: nothing to do
    M=$OUT_DIR/RIN_cell_He_$S.hdf5
    NORM=$([ ! -s "$M" ] || python -c 'import h5py, sys; print(h5py.File(sys.argv[1], "r").attrs.get("map_norm", "gas"))' "$M")
    if [ "$NORM" = pixel ]; then echo "$M is divided by the pixel volume already"; echo "done $(date)"; exit 0; fi
    cd "$ROOT"; shopt -s nullglob
    for f in cells_$SNAP/{cellmap,RIN_cell,RIN_cell_igm3,RIN_cell_igm10,RIN_cell_igm30,RIN_cell_igm100}_He_$S.hdf5 \
        cell_ps/PS_cell_He_$S.out VID/He_cell/VID_He_$S.csv VID/He_cell/VID_He_${S}_stats.csv VID/subbox/He_${SNAP}_1280 \
        cross_he/cross_cell_He_$S.npz cross_he_rho/cross_cellHe_rho_$S.npz cross_he_igm/cross_igm_*_$S.npz \
        null_igm/nullmap_$S.hdf5 bispec/He/BS_*_He_${S}_k*.txt; do
        [ -e "$f" ] || continue
        [ ! -e "$OLD/$f" ] || { echo "ERROR: $OLD/$f exists"; exit 1; }
        mkdir -p "$OLD/$(dirname "$f")"; mv "$f" "$OLD/$f"; echo "moved $f"
    done
    shopt -u nullglob
    mkdir -p "$OLD"; echo "maps divided by the gas volume in the pixel, moved $(date)" > "$OLD/moved"
    cd "$OLDPWD"
fi
exec bash run_cells_merge.sh
