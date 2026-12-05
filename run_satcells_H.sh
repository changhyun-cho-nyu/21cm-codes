#!/bin/bash
#SBATCH --job-name=satCells
#SBATCH --output=logs/satCells_%A_%a.out
#SBATCH --error=logs/satCells_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Spin-temperature appendix, gas-cell part (saturated_cells_H.py box; user, 2026-12-05): whole-box <dT_b> of Lumina's
# gas cells with T_S >> T_gamma (saturated) and T_S = T_K, at full snapshots 48, 57, 66 (z = 10.01 / 8.90 / 8.00); the
# production (full T_S) mean is the gas-cell scan's. z < 8 from the 640^3 maps (saturated_H.py). Each of the scan's 32
# row blocks is split into SPLIT tasks: array = (number of SNAPS) x 32 x SPLIT. No J_alpha, no T_S solve.
#   1. timing (one task, MAXROWS rows, nothing written):
#        mkdir -p logs && MAXROWS=4000000 SNAPS=48 sbatch --array=0 --time=01:00:00 run_satcells_H.sh
#   2. production, SPLIT from the timing (per-task hours = block hours / SPLIT, keep < 24 h), e.g.
#        SPLIT=1 sbatch --array=0-95 run_satcells_H.sh
#   3. rerun of chosen array indices (same SNAPS, SPLIT; never overwrites a finished task), e.g.
#        RERUN=1 SPLIT=1 sbatch --time=2-00:00:00 --array=5,40 run_satcells_H.sh
#   4. merge (every snapshot of SNAPS; seconds, reads the small task files and the scan attributes):
#        MERGE=1 sbatch --time=00:10:00 run_satcells_H.sh
# Writes $OUT/satcells_NNN_TTTT.npz (small) and, from merge, $OUT/satcells_NNN.csv.
D=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$D/saturated_cells_H}
SNAPS=(${SNAPS:-48 57 66})
NBLOCK=32
SPLIT=${SPLIT:-1}
MAXROWS=${MAXROWS:-}
RERUN=${RERUN:-0}
MERGE=${MERGE:-0}
PER=$(( NBLOCK * SPLIT ))
NTOT=$(( ${#SNAPS[@]} * PER ))

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f saturated_cells_H.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
if [ "$MERGE" = 1 ]; then
    [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "ERROR: MERGE=1 is a single job, not an array"; exit 1; }
    echo "satcells merge: snapshots ${SNAPS[*]}, $(date), commit $(git rev-parse --short HEAD)"
    for S in "${SNAPS[@]}"; do
        python -u saturated_cells_H.py merge --snap $S --scan-dir $D/cell_test_H_$S --out "$OUT"
    done
    echo "done $(date)"; exit 0
fi
if [ "$RERUN" = 1 ]; then
    [ -z "$MAXROWS" ] || { echo "ERROR: RERUN=1 with MAXROWS"; exit 1; }
    [ "$SLURM_ARRAY_TASK_ID" -ge 0 ] && [ "$SLURM_ARRAY_TASK_ID" -lt "$NTOT" ] || \
        { echo "ERROR: RERUN index $SLURM_ARRAY_TASK_ID outside 0-$(( NTOT - 1 )) (${#SNAPS[@]} snapshots x 32 x SPLIT=$SPLIT)"; exit 1; }
elif [ -z "$MAXROWS" ]; then
    [ "$NTOT" = "${SLURM_ARRAY_TASK_COUNT:-$NTOT}" ] || \
        { echo "ERROR: ${#SNAPS[@]} snapshots x 32 blocks x SPLIT=$SPLIT, array of $SLURM_ARRAY_TASK_COUNT (sbatch --array=0-$(( NTOT - 1 )); RERUN=1 for chosen indices)"; exit 1; }
fi
SNAP=${SNAPS[$((SLURM_ARRAY_TASK_ID / PER))]}
TASK=$((SLURM_ARRAY_TASK_ID % PER))
FN=$OUT/$(printf 'satcells_%03d_%04d.npz' "$SNAP" "$TASK")
if [ -z "$MAXROWS" ] && [ -e "$FN" ]; then echo "ERROR: $FN exists (snapshot $SNAP task $TASK already done)"; exit 1; fi
SD=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots          # 48, 57, 66 are all above z = 4.75
[ "$SNAP" -le 121 ] || { echo "ERROR: snapshot $SNAP is below z = 4.75 (not set up here)"; exit 1; }
SCAN=$D/cell_test_H_$SNAP
mkdir -p "$OUT"
echo "satcells: snapshot $SNAP task $TASK/$PER (split $SPLIT), $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u saturated_cells_H.py box --snap $SNAP --snapdir $SD --scan-dir $SCAN --out "$OUT" --task $TASK --split $SPLIT \
    ${MAXROWS:+--max-rows $MAXROWS}
echo "done $(date)"
