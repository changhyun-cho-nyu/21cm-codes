#!/bin/bash
#SBATCH --job-name=heGP
#SBATCH --output=logs/heGP_%A_%a.out
#SBATCH --error=logs/heGP_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --partition=ou_mki
#SBATCH --array=0-31
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# check_he_gp_form.py task: delta T_b^He of every gas cell of one scan row block, with the exact local tau_GP^He
# (current tb_physics) and with the old 6e3 x_HeII form the He scans used (user, 2026-12-05; the metallicity merge of
# He 111 stopped at 1.1e-6). One array task per scan row block (32). Writes $OUT/gpform_NNN_BBB.npz (small).
#   test (first 4 million rows of block 0, nothing written):
#       mkdir -p logs && MAXROWS=4000000 SNAP=111 sbatch --array=0 --time=01:00:00 run_he_gp_form.sh
#   all blocks:   SNAP=111 sbatch run_he_gp_form.sh
#   then (login node, seconds):   python check_he_gp_form.py merge --snap 111 --out $OUT
D=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$D/metallicity/gpform}
SNAP=${SNAP:?set SNAP}
MAXROWS=${MAXROWS:-}

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f check_he_gp_form.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
echo "heGP: snapshot $SNAP block ${SLURM_ARRAY_TASK_ID}, $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u check_he_gp_form.py task --snap "$SNAP" --task "$SLURM_ARRAY_TASK_ID" --out "$OUT" ${MAXROWS:+--max-rows $MAXROWS}
echo "done $(date)"
