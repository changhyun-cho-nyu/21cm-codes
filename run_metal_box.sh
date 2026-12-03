#!/bin/bash
#SBATCH --job-name=metalBox
#SBATCH --output=logs/metalBox_%A_%a.out
#SBATCH --error=logs/metalBox_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Appendix sec:metallicity, step 3 (metallicity_global.py box): gas-cell <dT_b> for the 13 BPASS metallicities over
# EVERY gas cell of the full snapshot (whole box; user 2026-11-24: no cubes or samples). Each of the gas-cell scan's 32
# row blocks is split into SPLIT tasks: array = (number of SNAPS) x 32 x SPLIT. J of each cell = the scan's J + (R_j - 1)
# J_star; the J files are identified from the scan, and box-merge checks every block's fiducial sums against it.
# 21 cm T_S: tb_physics.solve_ts_wf_fast (box --solver fast, default since 2026-11-25; the Illinois solver projected
# 113 us per cell, 6,800 task-hours per H snapshot, job 30532575).
#   1. timing (one task, MAXROWS rows, nothing written; prints us per cell and the task-hours of the whole snapshot):
#        mkdir -p logs && MAXROWS=4000000 LINE=H  SNAPS=48  sbatch -p ou_mki --array=0 --time=02:00:00 run_metal_box.sh
#        MAXROWS=4000000 LINE=He SNAPS=116 sbatch -p ou_mki --array=0 --time=02:00:00 run_metal_box.sh
#   2. production, SPLIT from the timing (per-task hours = block hours / SPLIT, keep < 24 h); e.g.
#        LINE=He SPLIT=2 SNAPS="48 57 66 74 80 86 92" sbatch -p ou_mki --array=0-447 run_metal_box.sh
#      (keep each submission within the account's submit limit)
#   3. rerun of chosen tasks (e.g. TIMEOUT; same LINE, SNAPS, SPLIT as the first submission, longer --time), e.g.
#        RERUN=1 LINE=H SPLIT=4 SNAPS="48 57 66" sbatch -p ou_mki --time=3-00:00:00 --array=26,52-54 run_metal_box.sh
#   (full snapshot 136, z = 4.0: no gas-cell scan files left, so no row blocks or J identification: not in the He list)
# Then run_metal_table.sh (box-merge of every snapshot + the table). Writes $OUT/box_<LINE>/box_NNN_TTTT.npz (small).
D=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$D/metallicity}
LINE=${LINE:-H}
if [ "$LINE" = H ]; then
    SNAPS=(${SNAPS:-17 24 36 48 57 66})          # not 11 (z = 22.97): the figure takes z >= 23 from the 640^3 maps (user, 2026-11-25)
else
    SNAPS=(${SNAPS:-48 57 66 74 80 86 92 97 102 106 111 116 121 126 131 139 141 144 146 150 152 155 158})
fi
NBLOCK=32
SPLIT=${SPLIT:-1}
MAXROWS=${MAXROWS:-}
JDIRS=${JDIRS:-"$D/Jalpha $D/Jalpha_fullsnap $D/Jalpha_test"}
PER=$(( NBLOCK * SPLIT ))

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f metallicity_global.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
[ -f "$OUT/R_Z.csv" ] || { echo "no $OUT/R_Z.csv: run run_metal_R.sh first"; exit 1; }
RERUN=${RERUN:-0}
NTOT=$(( ${#SNAPS[@]} * PER ))
if [ "$RERUN" = 1 ]; then
    # rerun of chosen array indices of an earlier submission (same LINE, SNAPS, SPLIT): each index must map to a
    # listed snapshot, and its task file must not exist yet (so a finished task is never recomputed or overwritten)
    [ -z "$MAXROWS" ] || { echo "ERROR: RERUN=1 with MAXROWS"; exit 1; }
    [ "$SLURM_ARRAY_TASK_ID" -ge 0 ] && [ "$SLURM_ARRAY_TASK_ID" -lt "$NTOT" ] || \
        { echo "ERROR: RERUN index $SLURM_ARRAY_TASK_ID outside 0-$(( NTOT - 1 )) (${#SNAPS[@]} snapshots x 32 x SPLIT=$SPLIT)"; exit 1; }
elif [ -z "$MAXROWS" ]; then
    [ "$NTOT" = "${SLURM_ARRAY_TASK_COUNT:-$NTOT}" ] || \
        { echo "ERROR: ${#SNAPS[@]} snapshots x 32 blocks x SPLIT=$SPLIT, array of $SLURM_ARRAY_TASK_COUNT (sbatch --array=0-$(( NTOT - 1 )); RERUN=1 for chosen indices)"; exit 1; }
fi
SNAP=${SNAPS[$((SLURM_ARRAY_TASK_ID / PER))]}
TASK=$((SLURM_ARRAY_TASK_ID % PER))
if [ "$RERUN" = 1 ]; then
    FN=$OUT/box_$LINE/$(printf 'box_%03d_%04d.npz' "$SNAP" "$TASK")
    [ ! -e "$FN" ] || { echo "ERROR: RERUN of $LINE snapshot $SNAP task $TASK, but $FN exists"; exit 1; }
fi
if [ "$SNAP" -le 121 ]; then SD=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots
else SD=/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75/snapshots; fi
if [ "$LINE" = H ]; then SCAN=$D/cell_test_H_$SNAP; else SCAN=$D/cell_test_$SNAP; fi
echo "box: $LINE snapshot $SNAP task $TASK/$PER (split $SPLIT), $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u metallicity_global.py box --line $LINE --snap $SNAP --snapdir $SD --scan-dir $SCAN --rcsv "$OUT/R_Z.csv" \
    --jdir $JDIRS --task $TASK --split $SPLIT --out "$OUT" ${MAXROWS:+--max-rows $MAXROWS}
echo "done $(date)"
