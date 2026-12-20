#!/bin/bash
#SBATCH --job-name=He640
#SBATCH --output=logs/He640_%j.out
#SBATCH --error=logs/He640_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Everything the He-band J at 640^3 needs for one render, with Lumina's absorption rule (JALPHA_NOTES 4.5), in one job:
#   1. the absorbers B1280 averaged to 640^3 (coarsen_opacity.py)          -> $ROOT/opacity/B640/opacity_NNN.hdf5
#   2. the absorption seen from the receiver, same gas, frozen (for the check in the J codes) -> $ROOT/trans640/
#   3. the light left of every source voxel after the distance R, n2 and n4 -> $ROOT/srctrans640/srctrans_{n2,n4}_NNN.hdf5
#   RENDER=501 sbatch run_He640.sh
# Finished files are kept: the same line again makes only what is missing. ~40 GB per render.
# Then J:  ONLY_TR=1 TR_TAG=tr_cell640 TRANS_DIR=/orcd/data/mvogelsb/004/chcho/He1280/trans640 bash run_Jalpha_test.sh compile      (once)
#          BAND=He TR_TAG=tr_cell640 ONLY="501" SRC_TRANS_DIR=/orcd/data/mvogelsb/004/chcho/He1280/srctrans640 bash run_Jalpha_prod.sh count

ROOT=${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}
case ${RENDER:-} in [0-9]*) ;; *) echo "ERROR: set RENDER (e.g. 501)"; exit 1 ;; esac
R3=$(printf %03d "$((10#$RENDER))")
FINE=$ROOT/opacity/B1280/opacity_$R3.hdf5
OPA=$ROOT/opacity/B640/opacity_$R3.hdf5
TRA=$ROOT/trans640/transmission_He_$R3.hdf5

source ~/.bashrc
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit with sbatch (see the header)"; exit 1; }
[ -s "$FINE" ] || { echo "ERROR: missing $FINE"; exit 1; }
mkdir -p bin "$ROOT/opacity/B640" "$ROOT/trans640" "$ROOT/srctrans640"
FREE=$(df -BG --output=avail "$ROOT/srctrans640" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge 80 ] || { echo "ERROR: only $FREE GB free, 80 GB needed"; exit 1; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores
echo "render $R3, host $(hostname), $(date), commit $(git rev-parse --short HEAD), $FREE GB free"

H=$(dirname "$(dirname "$(command -v h5pcc || command -v h5cc)")")
[ -f "$H/include/hdf5.h" ] || { echo "ERROR: hdf5.h not found (module hdf5 not loaded?)"; exit 1; }
L=""; for l in "$H/lib" "$H/lib64"; do [ -d "$l" ] && L="$L -L$l -Wl,-rpath,$l"; done
BS=bin/source_transmission_$SLURM_JOB_ID; BT=bin/transmission_He_frozen_$SLURM_JOB_ID
mpicc -O3 -march=native -fopenmp -I"$H/include" compute_source_transmission.c -o $BS $L -lhdf5 -lm
mpicc -O3 -march=native -fopenmp -I"$H/include" -DFROZEN_FIELD -DLLS_A=0 compute_transmission_He.c -o $BT $L -lhdf5 -lm

if [ -s "$OPA" ]; then echo "$OPA exists, kept"
else ( conda activate jupyter_env && python -u coarsen_opacity.py "$FINE" "$OPA" ); fi       # python's libraries stay in here
if [ -s "$TRA" ]; then echo "$TRA exists, kept"
else $BT "$RENDER" "$ROOT/opacity/B640" "$TRA.part"; mv "$TRA.part" "$TRA"; fi
for g in n2 n4; do
    O=$ROOT/srctrans640/srctrans_${g}_$R3.hdf5
    if [ -s "$O" ]; then echo "$O exists, kept"; else echo "== $g, $(date)"; $BS "$OPA" $g "$O"; fi
done
ls -l "$OPA" "$TRA" "$ROOT"/srctrans640/srctrans_n?_$R3.hdf5
echo "done $(date)"
