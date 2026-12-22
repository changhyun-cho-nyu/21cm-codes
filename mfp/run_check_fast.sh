#!/bin/bash
#SBATCH --job-name=mfpCheck
#SBATCH --output=logs/mfpCheck_%A_%a.out
#SBATCH --error=logs/mfpCheck_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Does the fast MFP program give exactly what the original programs gave, on the real 1280^3 renders? Each task computes
# one slab again that already exists in the production directory and compares it bit for bit (check_mfp_fast.py); the time
# per slab in the log is the speed. Production files are only read. From 21cm-codes, after bash mfp/build_mfp_fast.sh:
#   sbatch --array=0-5 mfp/run_check_fast.sh
# LIST: LINE:render:slab:version. 624 has a slab file (averages and histograms); the others a checkpoint (averages).
LIST=(${CHECK_LIST:-He:624:700:v4 He:624:700:v3 H:360:100:v4 He:660:60:v4 H:374:60:v4 He:695:45:v4})
OUT_ROOT=${OUT_ROOT:-/orcd/data/mvogelsb/004/chcho/mfp_1280}
TEST_ROOT=${TEST_ROOT:-/orcd/data/mvogelsb/004/chcho/mfp_fast_check}
R=${REN_ROOT:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL}
NGRID=${NGRID:-1280}

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
IFS=: read -r LINE S I V <<< "${LIST[${SLURM_ARRAY_TASK_ID:?submit as an array}]}"
[ -n "$V" ] || { echo "ERROR: no entry $SLURM_ARRAY_TASK_ID in the list"; exit 1; }
EXE=mfp/lumina-mfp-fast-$LINE-$V
[ -x "$EXE" ] || { echo "ERROR: no $EXE: run bash mfp/build_mfp_fast.sh first"; exit 1; }
for F in mfp/lumina-mfp-fast.cc mfp/lumina-mfp-hist-grid.cc; do
    [ "$EXE" -nt "$F" ] || { echo "ERROR: $EXE is older than $F: rebuild (bash mfp/build_mfp_fast.sh)"; exit 1; }
done
module load gcc openmpi/4.1.4 hdf5 >/dev/null 2>&1 || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-64}
export HDF5_PLUGIN_PATH=$(python -c "import hdf5plugin; print(hdf5plugin.PLUGINS_PATH)")${HDF5_PLUGIN_PATH:+:$HDF5_PLUGIN_PATH}
S3=$(printf %03d $S); I4=$(printf %04d $I)
if [ "$S" -le 428 ]; then REN=$R/Flagship_new/postprocessing/ren_$NGRID; else REN=$R/Flagship_below_z_4p75_new/postprocessing/ren_$NGRID; fi
if [ $LINE = H ]; then REF=$OUT_ROOT/LUMINA_hydrogen_Vol; else REF=$OUT_ROOT/LUMINA_helium_Vol; fi
D=$TEST_ROOT/${SLURM_ARRAY_JOB_ID}_${LINE}${S3}_$V    # new for every submission
mkdir -p "$D/no_ckpt"
echo "check $LINE render $S, slab $I, $EXE, $(date), commit $(git rev-parse --short HEAD), $(hostname),$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
MFP_CKPT_DIR=$D/no_ckpt "./$EXE" slabs "$REN" "$D" $S $I $I
python mfp/check_mfp_fast.py "$D/slab_${S3}_$I4.hdf5" "$REF"
