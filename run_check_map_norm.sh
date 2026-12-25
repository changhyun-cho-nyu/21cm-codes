#!/bin/bash
#SBATCH --job-name=mapNorm
#SBATCH --output=logs/mapNorm_%j.out
#SBATCH --error=logs/mapNorm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# The gas-cell 3.46 cm map divided by the gas volume in the pixel (used until now) against divided by the pixel volume,
# for one full snapshot at 1280^3 (check_map_norm.py). Reads the scan files and the merged map, changes nothing, writes
# three small tables to $ROOT/check_norm.
#   mkdir -p logs && sbatch run_check_map_norm.sh            # SNAP=158
SNAP=${SNAP:-158}
ROOT=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "map normalisation, snapshot $SNAP, $(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u check_map_norm.py --scandir $ROOT/cells_$SNAP --snap $SNAP --ntask 2 --out $ROOT/check_norm
echo "done $(date)"
