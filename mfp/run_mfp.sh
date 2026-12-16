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
#    Use a new, empty OUT_ROOT: existing files are skipped whatever their grid. mfp_avgs is 8.4 GB per snapshot: check
#    df -h first. check_mfp_outputs.py reads ren_640 only)
# Checkpoints (2026-12-16; CKPT=0 turns them off): the program writes $OUT/.ckpt_NNN/ckpt_NNN.hdf5 every CKPT_EVERY_S
# (default 1 day) and when this job's remaining time (squeue %L) minus MARGIN_S (default 1800 s) runs out; it then exits
# with code 3, this script exits 0, and the next job for the snapshot resumes. Renders longer than one job: submit a
# chain of arrays, each task waiting for the same task of the previous array (aftercorr: it starts when that task
# exits 0, which a checkpoint stop does; tasks whose snapshot is finished then skip in seconds):
#   J=$(RES=1280 ... sbatch --parsable --array=0-4 ... mfp/run_mfp.sh)
#   for i in 2 3 4 5 6 7; do J=$(RES=1280 ... sbatch --parsable --dependency=aftercorr:$J --array=0-4 ... mfp/run_mfp.sh); done
# A task killed by the time limit (exit != 0) stops its own chain; resubmit it and it resumes from the last checkpoint.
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
if ! mkdir "$LOCK" 2>/dev/null; then
    # a lock left by a job that no longer runs (killed at its time limit, so its EXIT trap never ran) is taken over
    OLD=$(cat "$LOCK/job" 2>/dev/null || true)
    # gone = squeue answers and lists nothing, or says the job id is invalid (purged); any other squeue failure: locked
    GONE=0
    if [ -n "$OLD" ] && [ "$OLD" = "$SLURM_JOB_ID" ]; then
        GONE=1                                          # this job's own lock, from before a requeue
    elif [ -n "$OLD" ]; then
        QRC=0; Q=$(squeue -h -j "$OLD" 2>&1) || QRC=$?     # (set -e: a bare failing assignment would end the script)
        if { [ $QRC = 0 ] && [ -z "$Q" ]; } || { [ $QRC != 0 ] && echo "$Q" | grep -qi "invalid job id"; }; then GONE=1; fi
    fi
    if [ $GONE = 1 ]; then
        echo "stale lock of job $OLD (not running): taken over"; rm -rf "$LOCK"; mkdir "$LOCK"
    else
        echo "ERROR: $LOCK exists: job ${OLD:-?} is running this snapshot (or squeue failed; remove the lock if none is)"; exit 1
    fi
fi
echo "$SLURM_JOB_ID" > "$LOCK/job"
trap 'rm -rf "$LOCK"' EXIT
# write into a private directory, move into place only when complete (a killed job leaves no partial mfp_NNN.hdf5)
TMP=$OUT/.tmp_${SLURM_JOB_ID}_$S
mkdir -p "$TMP"
if [ "${CKPT:-1}" = 1 ]; then
    CKDIR=$OUT/.ckpt_$(printf %03d $S)
    # seconds left in this job: squeue %L is [D-]HH:MM:SS, MM:SS or UNLIMITED
    LEFT=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
    SECS=$(echo "$LEFT" | awk -F'[-:]' '/^[0-9]+-[0-9]+:[0-9]+:[0-9]+$/ {print $1*86400+$2*3600+$3*60+$4; next}
                                        /^[0-9]+:[0-9]+:[0-9]+$/ {print $1*3600+$2*60+$3; next}
                                        /^[0-9]+:[0-9]+$/ {print $1*60+$2; next}')
    if [ -n "$SECS" ] && [ "$SECS" -gt $((${MARGIN_S:-1800} + 600)) ]; then BUDGET=$((SECS - ${MARGIN_S:-1800}))
    else BUDGET=0; echo "WARNING: remaining time '$LEFT' not usable: no time budget, periodic checkpoints only"; fi
    export MFP_CKPT_DIR=$CKDIR MFP_BUDGET_S=$BUDGET MFP_CKPT_EVERY_S=${CKPT_EVERY_S:-86400}
    echo "checkpoints in $CKDIR: time left $LEFT, budget $BUDGET s, every $MFP_CKPT_EVERY_S s"
fi
set +e
./$EXE "$REN" "$TMP" $S
RC=$?
set -e
if [ $RC = 3 ]; then
    rmdir "$TMP"
    echo "checkpointed $(date): the next job for render $S resumes from $CKDIR"; exit 0
fi
[ $RC = 0 ] || { echo "ERROR: $EXE exited with $RC"; exit $RC; }
mv "$TMP/$(basename "$F")" "$F" || { echo "ERROR: could not move the output into place (it is in $TMP); checkpoint kept"; exit 1; }
rmdir "$TMP"
rm -rf "$OUT/.ckpt_$(printf %03d $S)"   # the checkpoint of this snapshot, also one left by an earlier run
echo "done $(date) -> $F"
