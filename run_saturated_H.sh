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
# RES=1280 (user, 2026-12-23): the ren_1280 fields and the 1280^3 maps (Tb_maps_1280/H_real_wf, J at 640^3), only the eight
# renders below z = 8 of the appendix figure (z >= 8 comes from the gas cells) -> saturated_H_1280/:
#   RES=1280 sbatch --array=0-7 --mem=160G --time=2-00:00:00 run_saturated_H.sh

U=/orcd/data/mvogelsb/004/chcho
RES=${RES:-640}
SNAPS=(156 177 184 203 209 220 242 264 283 300 318 338 364)
case $RES in
    640)  H=${H:-$U/Tb_maps_prod/H_real_wf}; OUT=${OUT:-$U/saturated_H} ;;
    1280) H=${H:-$U/Tb_maps_1280/H_real_wf}; OUT=${OUT:-$U/saturated_H_1280}; SNAPS=(220 242 264 283 300 318 338 364)
          case "$OUT" in *1280*) ;; *) echo "RES=1280: OUT must be a 1280 directory, not $OUT"; exit 1 ;; esac ;;
    *) echo "RES must be 640 or 1280"; exit 1 ;;
esac
R=${R:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_$RES}
J_DIR=${J_DIR:-$U/Jalpha}

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f saturated_H.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
mkdir -p "$OUT"
S=${SNAPS[${SLURM_ARRAY_TASK_ID:-0}]}
[ -n "$S" ] || { echo "no render for array task $SLURM_ARRAY_TASK_ID (${#SNAPS[@]} renders for RES=$RES)"; exit 1; }
echo "host $(hostname), $(date), commit $(git rev-parse --short HEAD), render $S"
for f in "$H/RIN_$S.hdf5" "$J_DIR/Jalpha_H_$S.hdf5" "$J_DIR/Jalpha_AGN_H_$S.hdf5"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
python -u check_Tb_maps.py --line H --dir "$R" --snap "$S" --real-space \
    --J "$J_DIR/Jalpha_H_$S.hdf5" --J "$J_DIR/Jalpha_AGN_H_$S.hdf5" --rin "$H/RIN_$S.hdf5"
python -u saturated_H.py --dir "$R" --snap "$S" --rin "$H/RIN_$S.hdf5" --out "$OUT"
echo "done $(date)"
