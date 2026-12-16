#!/bin/bash
#SBATCH --job-name=mfpVol
#SBATCH --output=logs/mfpVol_%A_%a.out
#SBATCH --error=logs/mfpVol_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=7-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# MFP bubble sizes from the VOLUME-weighted ionized fractions (user decision 2026-11-19), with 64-bit histograms:
# the snapshots of the bubble-size figure (BSD.ipynb) that have no volume-weighted output yet. Outputs go next to the
# existing volume-weighted ones (made with the same field; their 32-bit counters never overflowed):
#   $OUT_ROOT/LUMINA_hydrogen_Vol/mfp_NNN.hdf5,  $OUT_ROOT/LUMINA_helium_Vol/mfp_NNN.hdf5
# Existing outputs are skipped. Build first (once): bash mfp/build_mfp.sh. Then, from the 21cm-codes directory:
#   mkdir -p logs
#   LINE=H  sbatch --array=0-7%8   mfp/run_mfp.sh
#   LINE=He sbatch --array=0-46%12 mfp/run_mfp.sh
# Other snapshots: SNAPS_OVERRIDE="374" (space-separated render numbers; the array size must match), e.g.
#   LINE=H SNAPS_OVERRIDE=374 sbatch --array=0 mfp/run_mfp.sh
# A rerun of existing snapshots into another directory (to compare with check_mfp_outputs.py):
#   LINE=H SNAPS_OVERRIDE="112 338" OUT_ROOT=/orcd/data/mvogelsb/004/chcho/mfp_rerun sbatch --array=0-1 mfp/run_mfp.sh
# Run time grows with the bubble size: minutes at z >~ 8, about a day for the latest He snapshots (660, 695); the
# 2026-05 runs used 32 threads.

LINE=${LINE:?set LINE=H or LINE=He}
RES=${RES:-640}                    # render grid: 640 (production) or 1280 (ren_1280, 2026-12-16)
DEF_ROOT=/orcd/data/mvogelsb/004/chcho/mfp-bubbles-thesan/output
OUT_ROOT=${OUT_ROOT:-$DEF_ROOT}
# 1280^3: RES=1280 OUT_ROOT=/orcd/data/mvogelsb/004/chcho/mfp_1280 LINE=H SNAPS_OVERRIDE="..." \
#           sbatch --array=0-N --cpus-per-task=64 --mem=128G mfp/run_mfp.sh
#   (Ngrid comes from the render header; ~60 GB: x, its float3 gradient, log T, log delta, mfp_avgs, 4 bytes each per
#    pixel. Work ~16x the 640^3 run: 8x start pixels, 2x steps per ray, since the 1000 cMpc cap is 2560 pixels.
#    Use a new, empty OUT_ROOT: existing files are skipped whatever their grid. mfp_avgs is 8.4 GB per snapshot and the
#    program does not check its HDF5 writes: check df -h first. check_mfp_outputs.py reads ren_640 only)
case $RES in 640|1280) ;; *) echo "RES must be 640 or 1280"; exit 1 ;; esac
[ "$RES" = 640 ] || [ "$(realpath -m "$OUT_ROOT")" != "$(realpath -m "$DEF_ROOT")" ] || { echo "RES=$RES: set OUT_ROOT to another directory than $DEF_ROOT"; exit 1; }
R=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
if [ "$LINE" = H ]; then
    SNAPS=(244 266 285 302 320 340 352 360)
    OUT=$OUT_ROOT/LUMINA_hydrogen_Vol
else
    SNAPS=(112 132 154 165 179 190 206 212 223 233 244 255 266 277 285 300 318 338 343 349 352 360 364 366 368 370
           374 378 380 387 394 403 406 445 452 469 473 489 502 513 516 525 558 598 624 660 695)
    OUT=$OUT_ROOT/LUMINA_helium_Vol
fi
[ -z "$SNAPS_OVERRIDE" ] || SNAPS=($SNAPS_OVERRIDE)

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ "${#SNAPS[@]}" -ge "${SLURM_ARRAY_TASK_COUNT:-0}" ] || { echo "ERROR: ${#SNAPS[@]} snapshots, array of $SLURM_ARRAY_TASK_COUNT"; exit 1; }
[ -n "${SNAPS[$SLURM_ARRAY_TASK_ID]}" ] || { echo "ERROR: no snapshot for task $SLURM_ARRAY_TASK_ID"; exit 1; }
EXE=mfp/lumina-mfp-$LINE
[ -x "$EXE" ] || { echo "ERROR: no $EXE: run bash mfp/build_mfp.sh first"; exit 1; }
[ "$EXE" -nt mfp/lumina-mfp-hist-grid.cc ] || { echo "ERROR: $EXE is older than the source: rebuild (bash mfp/build_mfp.sh)"; exit 1; }
module load gcc openmpi/4.1.4 hdf5 >/dev/null 2>&1 || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export HDF5_PLUGIN_PATH=$(python -c "import hdf5plugin; print(hdf5plugin.PLUGINS_PATH)")${HDF5_PLUGIN_PATH:+:$HDF5_PLUGIN_PATH}

S=${SNAPS[$SLURM_ARRAY_TASK_ID]}
if [ "$S" -le 428 ]; then REN=$R/Flagship_new/postprocessing/ren_$RES; else REN=$R/Flagship_below_z_4p75_new/postprocessing/ren_$RES; fi
mkdir -p "$OUT"
F=$OUT/mfp_$(printf %03d $S).hdf5
echo "MFP $LINE render $S ($REN) -> $F, $(date), commit $(git rev-parse --short HEAD), $OMP_NUM_THREADS threads"
[ -f "$F" ] && { echo "$F exists: skipped"; exit 0; }
# one writer per snapshot: a lock directory (mkdir is atomic); a second job for the same snapshot stops here
LOCK=$F.lock
mkdir "$LOCK" 2>/dev/null || { echo "ERROR: $LOCK exists: another job is running this snapshot (remove it if none is)"; exit 1; }
trap 'rm -rf "$LOCK"' EXIT
# write into a private directory, move into place only when complete (a killed job leaves no partial mfp_NNN.hdf5)
TMP=$OUT/.tmp_${SLURM_JOB_ID}_$S
mkdir -p "$TMP"
./$EXE "$REN" "$TMP" $S
mv "$TMP/$(basename "$F")" "$F" && rmdir "$TMP"
echo "done $(date) -> $F"
