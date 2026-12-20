#!/bin/bash
#SBATCH --job-name=dimHe
#SBATCH --output=logs/dimHe_%j.out
#SBATCH --error=logs/dimHe_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Source dimming for the He-band J with the per-cell absorbers (user, 2026-12-18; JALPHA_NOTES 4.5), and its check at
# render 501 (full snapshot 136, z = 4.00).
#   MODE=map    compute_source_dimming.c on the B1280 field: the transmission from every 1280^3 voxel out to r0, whole
#               box. Compiled in the job, for its node. -> $ROOT/dimming/dimming_n2_501.hdf5 (4 radii, 34 GB)
#               LINE=n2 (default: the n = 2 line) or LINE=n4 (the lines n >= 4); the J codes need both files
#   MODE=check  check_angular_covariance.py with the dimmed sources, SRC=agn or stars, 1280^3 sources as the production
#               J: J_dir/J_avg(dimmed) should be close to 1 (without the dimming, 640^3 sources: 0.66 for stars and
#               0.59 for AGN, job 33474872). Writes only the log. SRC=stars needs the finished SFR_eff_1280: its files
#               exist while the job still fills them, so submit with a dependency on that job.
#   j=$(MODE=map sbatch --parsable --cpus-per-task=32 --mem=80G --time=12:00:00 run_dimming.sh)
#   MODE=check SRC=agn   sbatch --cpus-per-task=4 --mem=180G --time=1-00:00:00 --dependency=afterok:$j run_dimming.sh
#   MODE=check SRC=stars sbatch --cpus-per-task=4 --mem=180G --time=1-00:00:00 --dependency=afterok:$j:<SFR job> run_dimming.sh
# The modules come from ~/.bashrc, the python environment is the one of the other checks.

ROOT=${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}
RENDER=501
RADII="2 5 10 20"                                  # r0 [cMpc] to test; one is then chosen for the J codes
N_POINTS=${N_POINTS:-10000}
OPA=$ROOT/opacity/B1280/opacity_$RENDER.hdf5
LINE=${LINE:-n2}
case $LINE in n2|n4) ;; *) echo "ERROR: LINE must be n2 or n4"; exit 1 ;; esac
DIM=$ROOT/dimming/dimming_${LINE}_$RENDER.hdf5
SFR=/orcd/data/mvogelsb/004/chcho/SFR_eff_1280/He      # finished there with RESUME_FROM (2026-12-20)
ZCSV=/orcd/data/mvogelsb/004/chcho/SFR_eff/SFR_eff_summary.csv
T=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
RA=$T/Flagship_new/postprocessing/ren_1280
RB=$T/Flagship_below_z_4p75_new/postprocessing/ren_1280

source ~/.bashrc
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit with sbatch (see the header)"; exit 1; }
[ -s "$OPA" ] || { echo "ERROR: missing $OPA"; exit 1; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "MODE=${MODE:-} ${SRC:-}  render $RENDER  host $(hostname)  $(date)  commit $(git rev-parse --short HEAD)"

case ${MODE:-} in
map)
    [ -e "$DIM" ] && { echo "ERROR: $DIM exists"; exit 1; }
    H=$(dirname "$(dirname "$(command -v h5pcc || command -v h5cc)")")
    [ -f "$H/include/hdf5.h" ] || { echo "ERROR: hdf5.h not found (module hdf5 not loaded?)"; exit 1; }
    L=""; for l in "$H/lib" "$H/lib64"; do [ -d "$l" ] && L="$L -L$l -Wl,-rpath,$l"; done
    mkdir -p bin "$ROOT/dimming"
    B=bin/source_dimming_$SLURM_JOB_ID
    mpicc -O3 -march=native -fopenmp -I"$H/include" compute_source_dimming.c -o $B $L -lhdf5 -lm
    $B "$OPA" $LINE "$DIM" $RADII
    ls -l "$DIM"
    ;;
check)
    [ $LINE = n2 ] || { echo "ERROR: the check is for LINE=n2"; exit 1; }
    [ -s "$DIM" ] || { echo "ERROR: missing $DIM (MODE=map first)"; exit 1; }
    case ${SRC:-} in agn|stars) ;; *) echo "ERROR: set SRC=agn or SRC=stars"; exit 1 ;; esac
    conda activate jupyter_env
    python -u check_angular_covariance.py --snap $RENDER --opa-file "$OPA" --dim-file "$DIM" --sfr $SFR \
        --render $RA $RB --zcsv $ZCSV --n-points $N_POINTS --ndir 192 --sources $SRC --seed 1 --alphas 0 \
        --step-mean --step-frac 0.25
    ;;
*)  echo "MODE=${MODE:-}: map or check"; exit 1 ;;
esac
echo "done $(date)"
