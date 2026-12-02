#!/bin/bash
#SBATCH --job-name=satH
#SBATCH --output=logs/satH_%A_%a.out
#SBATCH --error=logs/satH_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --partition=ou_mki
#SBATCH --array=0-12
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# 21 cm signal without the spin-temperature calculation (user, 2026-12-02): saturated (T_S >> T_gamma) and fully
# coupled (T_S = T_K) maps from the same render fields as the production map, and their power spectra next to the
# production one (saturated_H.py; nothing existing is modified). One array task per render:
#   the nine renders of Figure 6 (x_HII = 0.1 ... 0.9: 177 203 220 242 264 283 300 318 338) and 156 (z = 10.0),
#   184 (8.9), 209 (8.0), 364 (5.5).
# Each task first runs check_Tb_maps.py (unchanged) on the production map, to confirm that the render fields and
# constants used here reproduce it; it stops if they do not.
# Output: $OUT/PS_{sat,tk}_<snap>.out, $OUT/saturated_H_<snap>.npz, logs/satH_<job>_<task>.out (summary).
#   mkdir -p logs && sbatch run_saturated_H.sh

U=/orcd/data/mvogelsb/004/chcho
R=${R:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_640}
H=${H:-$U/Tb_maps_prod/H_real_wf}
J_DIR=${J_DIR:-$U/Jalpha}
OUT=${OUT:-$U/saturated_H}
SNAPS=(156 177 184 203 209 220 242 264 283 300 318 338 364)

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f saturated_H.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
mkdir -p "$OUT"
S=${SNAPS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "host $(hostname), $(date), commit $(git rev-parse --short HEAD), render $S"
for f in "$H/RIN_$S.hdf5" "$J_DIR/Jalpha_H_$S.hdf5" "$J_DIR/Jalpha_AGN_H_$S.hdf5"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
python -u check_Tb_maps.py --line H --dir "$R" --snap "$S" --real-space \
    --J "$J_DIR/Jalpha_H_$S.hdf5" --J "$J_DIR/Jalpha_AGN_H_$S.hdf5" --rin "$H/RIN_$S.hdf5"
python -u saturated_H.py --dir "$R" --snap "$S" --rin "$H/RIN_$S.hdf5" --out "$OUT"
echo "done $(date)"
