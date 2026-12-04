#!/bin/bash
#SBATCH --job-name=sat21cf
#SBATCH --output=logs/sat21cf_%A_%a.out
#SBATCH --error=logs/sat21cf_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --partition=ou_mki
#SBATCH --array=0-3
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# 21cmFAST counterpart of the satH test (semi_analytic/run_21cmfast_sat.py; user, 2026-12-03). One array task per model:
#   0 park19_lx39.5   1 park19_lx40.5 (option A)   2 park19_lx41.5   (option C: Park+19 defaults, L_X/SFR varied)
#   3 lumina (option B: Lumina-matched SFRD, f_esc, L_X, alpha_X; semi_analytic/fit_lumina_params.py)
# 500 cMpc box (= Lumina's), HII_DIM 256, DIM 768, seed 12345, Lumina's 13 satH redshifts. Writes
# $OUT/sat21cmfast_<model>.{npz,csv} only (21cmFAST cache off). Needs a conda env with 21cmFAST 4.3.2 (ENV).
#   mkdir -p logs && sbatch semi_analytic/run_21cmfast_sat.sh            (from the 21cm-codes directory)
U=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$U/sat21cmfast}
ENV=${ENV:-p21c}
MODELS=(park19_lx39.5 park19_lx40.5 park19_lx41.5 lumina)

source ~/.bashrc
conda activate "$ENV"
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f semi_analytic/run_21cmfast_sat.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
M=${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "host $(hostname), $(date), commit $(git rev-parse --short HEAD), model $M, $(python -c 'import py21cmfast as p; print("21cmFAST", p.__version__)')"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u semi_analytic/run_21cmfast_sat.py --model "$M" --out "$OUT" --threads "$SLURM_CPUS_PER_TASK"
echo "done $(date)"
