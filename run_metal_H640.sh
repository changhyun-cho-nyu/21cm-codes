#!/bin/bash
#SBATCH --job-name=metalH640
#SBATCH --output=logs/metalH640_%A_%a.out
#SBATCH --error=logs/metalH640_%A_%a.err
#SBATCH --array=0-30
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Appendix sec:metallicity, step 2 (metallicity_global.py map640): 21 cm global <dT_b> on the 640^3 render pixels
# for the 13 BPASS metallicities, J = R_j(z) J_star + J_AGN (production J files), spin model 1, real space,
# mass-weighted fields, as run_21cm.sh; the fiducial mean is checked against the production map (H_real_wf).
# One render per array task (~12-13 h on ORCD, job 30279062: 2.6e8 pixels x 14 variants). Low z only (z <= 7.45; z >= 8 from all gas cells,
# run_metal_box.sh). The default list: about every 0.15 in z from 7.45 to 3.1, plus 620 (just after the
# self-shielding step at z = 3.35).
#     mkdir -p logs && sbatch -p ou_mki run_metal_H640.sh        (after run_metal_R.sh)
# Writes $OUT/H640_NNN.csv (one row each).
# RES=1280 (user, 2026-12-23): the ren_1280 fields with the 640^3 J, as the 1280^3 maps (Tb_maps_1280/H_real_wf); the R table
# is the same (box means of the same J). Writes metallicity_1280/H1280_NNN.csv; metallicity/ is not touched. All cores of
# the task share one render (same result for any number of cores); existing outputs are skipped.
#     RES=1280 [SOLVER=fast] sbatch -p ou_mki --cpus-per-task=16 --mem=32G --time=2-00:00:00 run_metal_H640.sh
# Reproduction test of the parallel code and the fast solver on a 640^3 row of the paper (compare with metallicity/H640_264.csv):
#     U=/orcd/data/mvogelsb/004/chcho; OUT=$U/metallicity_test RCSV=$U/metallicity/R_Z.csv SNAPS=264 NPROC=16 PLANES=4 SOLVER=fast \
#         sbatch -p ou_mki --array=0 --cpus-per-task=16 --mem=32G run_metal_H640.sh
# SOLVER: bisect (default, as the 640^3 rows) or fast (tb_physics.solve_ts_wf_fast, as the gas-cell rows of the figure).
D=/orcd/data/mvogelsb/004/chcho
RES=${RES:-640}
case $RES in
    640)  OUT=${OUT:-$D/metallicity}; MAPS=$D/Tb_maps_prod/H_real_wf; RCSV=${RCSV:-$OUT/R_Z.csv}; PLANES=${PLANES:-16}; NPROC=${NPROC:-1} ;;
    1280) OUT=${OUT:-$D/metallicity_1280}; MAPS=$D/Tb_maps_1280/H_real_wf; RCSV=$D/metallicity/R_Z.csv; PLANES=1
          NPROC=${SLURM_CPUS_PER_TASK:-1}
          case "$OUT" in *1280*) ;; *) echo "RES=1280: OUT must be a 1280 directory, not $OUT"; exit 1 ;; esac ;;
    *) echo "RES must be 640 or 1280"; exit 1 ;;
esac
SOLVER=${SOLVER:-bisect}
if [ "$NPROC" -gt 1 ]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; fi
SNAPS=(${SNAPS:-227 237 242 255 264 273 283 295 309 318 328 340 353 364 376 389 403 414 427 443 456 471 487 501 518 535 569 610 620 640 680})
JDIR=$D/Jalpha
BASE=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f metallicity_global.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
[ "${#SNAPS[@]}" = "${SLURM_ARRAY_TASK_COUNT:-${#SNAPS[@]}}" ] || \
    { echo "ERROR: ${#SNAPS[@]} snapshots, array of $SLURM_ARRAY_TASK_COUNT tasks (sbatch --array=0-$(( ${#SNAPS[@]} - 1 )))"; exit 1; }
[ -f "$RCSV" ] || { echo "no $RCSV: run run_metal_R.sh first"; exit 1; }
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
if [ "$SNAP" -le 428 ]; then REN=$BASE/Flagship_new/postprocessing/ren_$RES; else REN=$BASE/Flagship_below_z_4p75_new/postprocessing/ren_$RES; fi
if [ "$RES" = 1280 ] && [ -s "$OUT/H1280_$(printf %03d $SNAP).csv" ]; then echo "$OUT/H1280_$(printf %03d $SNAP).csv exists, skipped"; exit 0; fi
echo "map$RES: render $SNAP, $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u metallicity_global.py map640 --snap $SNAP --dir $REN --rcsv "$RCSV" --jdir $JDIR \
    --rin $MAPS/RIN_$SNAP.hdf5 --planes $PLANES --nproc $NPROC --solver $SOLVER --out "$OUT"
echo "done $(date)"
