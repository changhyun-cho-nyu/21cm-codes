#!/bin/bash
#SBATCH --job-name=Tcells
#SBATCH --output=logs/Tcells_%A_%a.out
#SBATCH --error=logs/Tcells_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# H I gas temperature from every gas cell (T_cells_H.py; user, 2026-12-07): full snapshots 66 (z = 8.00, overlap check
# with saturated_cells_H) and 74 80 86 92 97 102 106 (z = 7.46 ... 5.50). Array = (number of SNAPS) x NTASK, each task
# one contiguous 1/NTASK of the snapshot's rows. No J, no T_S solve, no scan files needed.
#   1. timing (one task, MAXROWS rows, nothing written):
#        mkdir -p logs && MAXROWS=4000000 SNAPS=74 sbatch --array=0 --time=01:00:00 run_T_cells_H.sh
#   2. production (NTASK from the timing, keep each task < 24 h and SNAPS x NTASK <= 500), e.g.
#        NTASK=48 sbatch --array=0-383 run_T_cells_H.sh
#   3. rerun of chosen indices (same SNAPS, NTASK; never overwrites a finished task):
#        RERUN=1 NTASK=48 sbatch --time=2-00:00:00 --array=5,40 run_T_cells_H.sh
#   4. merge (seconds): MERGE=1 sbatch --time=00:10:00 run_T_cells_H.sh
# Writes $OUT/Tcells_NNN_TTTT.npz (small) and, from merge, $OUT/Tcells_NNN.csv.
D=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$D/T_cells_H}
SNAPS=(${SNAPS:-66 74 80 86 92 97 102 106})
NTASK=${NTASK:-48}
MAXROWS=${MAXROWS:-}
RERUN=${RERUN:-0}
MERGE=${MERGE:-0}
NTOT=$(( ${#SNAPS[@]} * NTASK ))

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f T_cells_H.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
if [ "$MERGE" = 1 ]; then
    [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "ERROR: MERGE=1 is a single job, not an array"; exit 1; }
    echo "Tcells merge: snapshots ${SNAPS[*]}, $(date), commit $(git rev-parse --short HEAD)"
    for S in "${SNAPS[@]}"; do
        python -u T_cells_H.py merge --snap $S --out "$OUT"
    done
    echo "done $(date)"; exit 0
fi
if [ "$RERUN" = 1 ]; then
    [ -z "$MAXROWS" ] || { echo "ERROR: RERUN=1 with MAXROWS"; exit 1; }
    [ "$SLURM_ARRAY_TASK_ID" -ge 0 ] && [ "$SLURM_ARRAY_TASK_ID" -lt "$NTOT" ] || \
        { echo "ERROR: RERUN index $SLURM_ARRAY_TASK_ID outside 0-$(( NTOT - 1 ))"; exit 1; }
elif [ -z "$MAXROWS" ]; then
    [ "$NTOT" = "${SLURM_ARRAY_TASK_COUNT:-$NTOT}" ] || \
        { echo "ERROR: ${#SNAPS[@]} snapshots x NTASK=$NTASK = $NTOT tasks, array of $SLURM_ARRAY_TASK_COUNT (sbatch --array=0-$(( NTOT - 1 )))"; exit 1; }
fi
SNAP=${SNAPS[$((SLURM_ARRAY_TASK_ID / NTASK))]}
TASK=$((SLURM_ARRAY_TASK_ID % NTASK))
FN=$OUT/$(printf 'Tcells_%03d_%04d.npz' "$SNAP" "$TASK")
if [ -z "$MAXROWS" ] && [ -e "$FN" ]; then echo "ERROR: $FN exists (snapshot $SNAP task $TASK already done)"; exit 1; fi
SD=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots          # 66 ... 106 are all above z = 4.75
[ "$SNAP" -le 121 ] || { echo "ERROR: snapshot $SNAP is below z = 4.75 (not set up here)"; exit 1; }
[ -e "$SD/PartType0/Density_$(printf '%03d' $SNAP).hdf5" ] || [ -e "$SD/PartType0/PartType0_$(printf '%03d' $SNAP).hdf5" ] || \
    echo "NOTE: no PartType0/Density_$(printf '%03d' $SNAP).hdf5; T_cells_H.py checks the gas fields itself"
mkdir -p "$OUT"
echo "Tcells: snapshot $SNAP task $TASK/$NTASK, $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u T_cells_H.py task --snap $SNAP --snapdir $SD --out "$OUT" --task $TASK --ntask $NTASK ${MAXROWS:+--max-rows $MAXROWS}
echo "done $(date)"
