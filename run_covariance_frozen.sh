#!/bin/bash
#SBATCH --job-name=covJfz
#SBATCH --output=logs/covJfz_%A_%a.out
#SBATCH --error=logs/covJfz_%A_%a.err
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Angular-covariance test of the He-band J (check_angular_covariance.py --opa-file) on the frozen absorber fields of
# render 501 (full snapshot 136, z = 4.00; JALPHA_NOTES 4.5): does "shell-averaged emissivity x direction-averaged
# transmission" (the J codes) miss the absorption by the gas around the sources, now that the per-cell mask (B1280)
# keeps that gas? Task 0 = B1280 (gas cells, only star-forming cells transparent, 1280^3), task 1 = P320 (production
# pixel mask, 320^3); same points (same --seed), same directions, same sources. Writes nothing but the logs.
#   timing:  N_POINTS=20 sbatch --time=2:00:00 run_covariance_frozen.sh    (the log prints "~N min for N_POINTS points"
#            after 10 points; scale it to 10,000)
#   run:     sbatch run_covariance_frozen.sh
# Load nothing extra: the python environment as for the other checks.

N_POINTS=${N_POINTS:-10000}
SNAP=501
BASE=/orcd/data/mvogelsb/004/chcho/opacity_1280/snap_136
FILES=("$BASE/B1280/opacity_501.hdf5" "/orcd/data/mvogelsb/004/chcho/opacity_He_sfmask/opacity_501.hdf5")
SFR=/orcd/data/mvogelsb/004/chcho/SFR_eff/He
ZCSV=/orcd/data/mvogelsb/004/chcho/SFR_eff/SFR_eff_summary.csv
RA=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_640
RB=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_below_z_4p75_new/postprocessing/ren_640

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[01]$ ]] || { echo "ERROR: submit with sbatch (array 0-1)"; exit 1; }
F=${FILES[$SLURM_ARRAY_TASK_ID]}
[ -s "$F" ] || { echo "ERROR: missing $F"; exit 1; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "task $SLURM_ARRAY_TASK_ID: $F, $N_POINTS points, $(date), commit $(git rev-parse --short HEAD)"
python -u check_angular_covariance.py --snap $SNAP --opa-file "$F" --sfr $SFR --render $RA $RB --zcsv $ZCSV \
    --n-points $N_POINTS --ndir 192 --sources stars agn --seed 1
echo "done $(date)"
