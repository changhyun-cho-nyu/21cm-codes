#!/bin/bash
#SBATCH --job-name=satMap
#SBATCH --output=logs/satMap_%A_%a.out
#SBATCH --error=logs/satMap_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Spin-temperature appendix (user, 2026-12-06, option A): the saturated (T_S >> T_gamma) 21 cm map of Lumina's gas cells
# on the 640^3 grid of the gas-cell scan, and its power spectrum next to the gas-cell production map's
# (sat_cellmap_H.py). The H scans are --grids slim, so each task reads its rows of the full snapshot again (five fields
# only) and deposits sum V dT_b,sat; the merge adds the scan's V and V_tb grids. Each of the scan's 32 row blocks is split
# into SPLIT tasks: array = (number of SNAPS) x 32 x SPLIT.
#   1. timing (one task, MAXROWS rows, nothing written):
#        mkdir -p logs && MAXROWS=40000000 SNAPS=48 sbatch --array=0 --time=01:00:00 run_sat_cellmap_H.sh
#      (4 chunks of --rows 1e7; the TIMING line leaves out the first chunk, which also runs the bit-for-bit check)
#   2. production (default SNAPS 48 57 66, SPLIT=2 -> 3 x 32 x 2 = 192 tasks):
#        sbatch --array=0-191 run_sat_cellmap_H.sh
#   3. rerun of chosen array indices (same SNAPS, SPLIT; never overwrites a finished task), e.g.
#        RERUN=1 sbatch --array=5,40 run_sat_cellmap_H.sh
#   4. merge (every snapshot of SNAPS; reads the task grids, the scan's V and V_tb grids; ~1 h):
#        MERGE=1 sbatch --time=04:00:00 --mem=48G run_sat_cellmap_H.sh
# Writes $OUT/satgrid_NNN_TTTT.hdf5 (1 GB each), and from merge $OUT/sat_cellmap_H_NNN.npz, $OUT/PS_cell{prod,sat}_H_NNN.out.
D=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$D/saturated_cells_H/grid}
SNAPS=(${SNAPS:-48 57 66})    # z = 10.01, 8.90, 8.00 (user, 2026-12-06: 66 too, for the mean and Delta^2 ratios)
NBLOCK=32
SPLIT=${SPLIT:-2}
MAXROWS=${MAXROWS:-}
RERUN=${RERUN:-0}
MERGE=${MERGE:-0}
PER=$(( NBLOCK * SPLIT ))
NTOT=$(( ${#SNAPS[@]} * PER ))
SD=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots          # 48, 57, 66 are all above z = 4.75

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f sat_cellmap_H.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
for S in "${SNAPS[@]}"; do [ "$S" -le 121 ] || { echo "ERROR: snapshot $S is below z = 4.75 (not set up here)"; exit 1; }; done
if [ "$MERGE" = 1 ]; then
    [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "ERROR: MERGE=1 is a single job, not an array"; exit 1; }
    echo "satMap merge: snapshots ${SNAPS[*]}, $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
    for S in "${SNAPS[@]}"; do
        python -u sat_cellmap_H.py merge --snap $S --snapdir $SD --scan-dir $D/cell_test_H_$S --out "$OUT" \
            --satcells-csv $D/saturated_cells_H/$(printf 'satcells_%03d.csv' $S) --sat640-dir $D/saturated_H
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
echo "satMap: snapshot $SNAP task $TASK/$PER (split $SPLIT), $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u sat_cellmap_H.py task --snap $SNAP --snapdir $SD --scan-dir $D/cell_test_H_$SNAP --out "$OUT" \
    --task $TASK --split $SPLIT ${MAXROWS:+--max-rows $MAXROWS}
echo "done $(date)"
