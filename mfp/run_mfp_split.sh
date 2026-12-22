#!/bin/bash
#SBATCH --job-name=mfpSplit
#SBATCH --output=logs/mfpSplit_%A_%a.out
#SBATCH --error=logs/mfpSplit_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# MFP bubble sizes at 1280^3 with each render split over several nodes (user, 2026-12-21). The output is the same as that
# of the single-node run_mfp.sh, whose checkpoint is used for the first slabs. Build once: bash mfp/build_mfp_split.sh
# RENDERS is a list of LINE:render. Every render is cut into 1280/BLOCK pieces (default BLOCK=20, 64 pieces); the array
# goes through the renders in the order given, and in each render from the last piece to the first. From 21cm-codes:
#   RENDERS="He:624 H:360 He:660" sbatch --array=0-191%8 mfp/run_mfp_split.sh          (3 renders x 64 pieces, 8 nodes)
# More or fewer nodes while it runs: scontrol update JobId=<id> ArrayTaskThrottle=<n>
# Finished slabs and slabs in the checkpoint are skipped, so the same command again completes what is missing.
# The single-node run of a render may go on while its pieces run. Before the merge cancel it together with its queued
# follow-up jobs, the follow-up jobs first (an afterany chain starts the next job when the running one is cancelled).
# When every piece is done, one merge job per render:
#   MERGE=1 RENDERS="He:624 H:360 He:660" sbatch --array=0-2 --cpus-per-task=16 --time=04:00:00 mfp/run_mfp_split.sh
#   -> $OUT_ROOT/LUMINA_{hydrogen,helium}_Vol/mfp_NNN.hdf5
# FAST=1: the pieces use the fast ray loop (mfp/lumina-mfp-fast.cc, 2026-12-22; build: bash mfp/build_mfp_fast.sh). It
# gives bit-for-bit the same slab files (check on the real renders: mfp/run_check_fast.sh), so slabs of both versions can be merged. The merge itself takes no FAST.
# Timing and check, writes no data: both loops on one row in EVERY (default 10) of slab TIME_SLAB, every ray compared:
#   FAST=1 TIME_SLAB=640 RENDERS="H:360 He:660" sbatch --array=0-1 --time=06:00:00 mfp/run_mfp_split.sh
# The slab files ($OUT/.slabs_NNN, 10 MB each) and the checkpoint are kept.

OUT_ROOT=${OUT_ROOT:-/orcd/data/mvogelsb/004/chcho/mfp_1280}
R=${REN_ROOT:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL}
NGRID=${NGRID:-1280}
BLOCK=${BLOCK:-20}
LIST=(${RENDERS:?set RENDERS, for example "He:624 H:360 He:660"})
for X in "${LIST[@]}"; do [[ $X =~ ^(H|He):[0-9]+$ ]] || { echo "ERROR: bad entry $X in RENDERS (LINE:render)"; exit 1; }; done
[[ $OUT_ROOT = /* ]] || { echo "ERROR: OUT_ROOT must be an absolute path"; exit 1; }
[ $((NGRID % BLOCK)) = 0 ] || { echo "ERROR: $NGRID is not a multiple of BLOCK=$BLOCK"; exit 1; }

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
T=${SLURM_ARRAY_TASK_ID:?submit as an array}
NP=$((NGRID / BLOCK))
if [ -n "$TIME_SLAB" ]; then
    [ "${FAST:-0}" = 1 ] && [ "${MERGE:-0}" != 1 ] || { echo "ERROR: TIME_SLAB needs FAST=1 and no MERGE"; exit 1; }
fi
if [ "${MERGE:-0}" = 1 ] || [ -n "$TIME_SLAB" ]; then I=$T; NT=${#LIST[@]}; else I=$((T / NP)); NT=$((NP * ${#LIST[@]})); fi
[ "$T" -lt "$NT" ] || { echo "ERROR: task $T, but only $NT tasks for RENDERS=\"$RENDERS\""; exit 1; }
LINE=${LIST[$I]%%:*}; S=$((10#${LIST[$I]##*:})); S3=$(printf %03d "$S")

if [ "${FAST:-0}" = 1 ] && [ "${MERGE:-0}" != 1 ]; then
    V=v3; ! grep -m1 '^flags' /proc/cpuinfo | grep -qw avx512vl || V=v4
    EXE=mfp/lumina-mfp-fast-$LINE-$V; SRC=mfp/lumina-mfp-fast.cc; BUILD=mfp/build_mfp_fast.sh
else
    EXE=mfp/lumina-mfp-split-$LINE; SRC=mfp/lumina-mfp-split.cc; BUILD=mfp/build_mfp_split.sh
fi
[ -x "$EXE" ] || { echo "ERROR: no $EXE: run bash $BUILD first"; exit 1; }
for F in $SRC mfp/lumina-mfp-hist-grid.cc; do
    [ "$EXE" -nt "$F" ] || { echo "ERROR: $EXE is older than $F: rebuild (bash $BUILD)"; exit 1; }
done
module load gcc openmpi/4.1.4 hdf5 >/dev/null 2>&1 || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
export HDF5_PLUGIN_PATH=$(python -c "import hdf5plugin; print(hdf5plugin.PLUGINS_PATH)")${HDF5_PLUGIN_PATH:+:$HDF5_PLUGIN_PATH}

if [ "$S" -le 428 ]; then REN=$R/Flagship_new/postprocessing/ren_$NGRID; else REN=$R/Flagship_below_z_4p75_new/postprocessing/ren_$NGRID; fi
if [ $LINE = H ]; then OUT=$OUT_ROOT/LUMINA_hydrogen_Vol; else OUT=$OUT_ROOT/LUMINA_helium_Vol; fi
F=$OUT/mfp_$S3.hdf5
SLABS=$OUT/.slabs_$S3
CKDIR=$OUT/.ckpt_$S3                       # of the single-node run (it may not exist)
if [ -n "$TIME_SLAB" ]; then
    echo "timing MFP $LINE render $S, slab $TIME_SLAB, $(date), commit $(git rev-parse --short HEAD), $EXE, $(grep -m1 'model name' /proc/cpuinfo)"
    MFP_CKPT_DIR=$CKDIR "./$EXE" time "$REN" "$SLABS" $S "$TIME_SLAB" "${EVERY:-10}"
    exit 0
fi
[ -f "$F" ] && { echo "$F exists: skipped"; exit 0; }
mkdir -p "$SLABS"

if [ "${MERGE:-0}" = 1 ]; then
    echo "merge MFP $LINE render $S -> $F, $(date), commit $(git rev-parse --short HEAD)"
    TMP=$OUT/.merge_${SLURM_ARRAY_JOB_ID}_$S3
    mkdir -p "$TMP/ckpt"
    # a link in a private directory: the program would remove a .tmp of the single-node run next to its checkpoint
    [ ! -f "$CKDIR/ckpt_$S3.hdf5" ] || ln -sfn "$CKDIR/ckpt_$S3.hdf5" "$TMP/ckpt/ckpt_$S3.hdf5"
    MFP_CKPT_DIR=$TMP/ckpt "./$EXE" merge "$REN" "$SLABS" $S "$TMP"
    mv -n "$TMP/mfp_$S3.hdf5" "$F"
    [ ! -e "$TMP/mfp_$S3.hdf5" ] || { echo "ERROR: $F appeared meanwhile; the merged file is in $TMP"; exit 1; }
    rm -f "$TMP/ckpt/ckpt_$S3.hdf5"; rmdir "$TMP/ckpt" "$TMP"
    echo "done $(date) -> $F"
else
    P=$((NP - 1 - T % NP)); A=$((P * BLOCK)); B=$((A + BLOCK - 1))
    echo "MFP $LINE render $S, slabs $A-$B -> $SLABS, $(date), commit $(git rev-parse --short HEAD), $OMP_NUM_THREADS threads, $EXE"
    MFP_CKPT_DIR=$CKDIR "./$EXE" slabs "$REN" "$SLABS" $S $A $B
    echo "done $(date): $(ls "$SLABS" | grep -c '^slab_.*[0-9]\.hdf5$' || true) slab files of render $S"
fi
