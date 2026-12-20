#!/bin/bash
#SBATCH --job-name=srcTr
#SBATCH --output=logs/srcTr_%j.out
#SBATCH --error=logs/srcTr_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Light left of every source voxel after the distance R through the gas around it, absorbed by Lumina's rule (B1280: only
# star-forming cells are transparent), for the He-band J codes (compute_source_transmission.c, JALPHA_NOTES 4.5).
#   RENDER=501 LINE=n2 sbatch run_source_transmission.sh      # the n = 2 line:     45 radii to 576 cMpc, ~190 GB
#   RENDER=501 LINE=n4 sbatch run_source_transmission.sh      # the lines n >= 4:   26 radii to  ~80 cMpc, ~110 GB
# -> $ROOT/srctrans/srctrans_{n2,n4}_NNN.hdf5. Compiled in the job, for its node. The modules come from ~/.bashrc.

ROOT=${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}
case ${RENDER:-} in [0-9]*) ;; *) echo "ERROR: set RENDER (e.g. 501)"; exit 1 ;; esac
case ${LINE:-} in n2) NEED=250 ;; n4) NEED=150 ;; *) echo "ERROR: set LINE=n2 or LINE=n4"; exit 1 ;; esac
RENDER=$(printf %03d "$((10#$RENDER))")
OPA=$ROOT/opacity/B1280/opacity_$RENDER.hdf5
OUT=$ROOT/srctrans/srctrans_${LINE}_$RENDER.hdf5

source ~/.bashrc
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit with sbatch (see the header)"; exit 1; }
[ -s "$OPA" ] || { echo "ERROR: missing $OPA"; exit 1; }
[ ! -e "$OUT" ] || { echo "ERROR: $OUT exists"; exit 1; }
mkdir -p bin "$ROOT/srctrans"
FREE=$(df -BG --output=avail "$ROOT/srctrans" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge $NEED ] || { echo "ERROR: only $FREE GB free, $NEED GB needed"; exit 1; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores
echo "render $RENDER, $LINE, host $(hostname), $(date), commit $(git rev-parse --short HEAD), $FREE GB free"

H=$(dirname "$(dirname "$(command -v h5pcc || command -v h5cc)")")
[ -f "$H/include/hdf5.h" ] || { echo "ERROR: hdf5.h not found (module hdf5 not loaded?)"; exit 1; }
L=""; for l in "$H/lib" "$H/lib64"; do [ -d "$l" ] && L="$L -L$l -Wl,-rpath,$l"; done
B=bin/source_transmission_$SLURM_JOB_ID
mpicc -O3 -march=native -fopenmp -I"$H/include" compute_source_transmission.c -o $B $L -lhdf5 -lm
$B "$OPA" $LINE "$OUT"
ls -l "$OUT"
echo "done $(date)"
