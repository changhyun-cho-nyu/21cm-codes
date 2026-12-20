#!/bin/bash
#SBATCH --job-name=SFR_eff
#SBATCH --output=logs/SFR_eff_%j.out
#SBATCH --error=logs/SFR_eff_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Effective SFR boxes (make_SFR_eff.py) for compute_Jalpha.c and compute_Jalpha_He.c.
# Serial job: one Python process. Submit from the repository directory:
#     mkdir -p logs && sbatch run_SFR_eff.sh
# Memory: sparse buffers of the past snapshots inside the 300 Myr window, a slab of
# PLANES planes each; lower PLANES (multiple of 16) if the job runs out of memory.

# Overridable from the environment (2026-12-11, for the 1280^3 J_alpha test; defaults = the production run):
#   SFR_OUT (output root), PLANES, MIN_FREE_GB; DIRS (render directories, high z first), N_SNAPS (only renders 0 .. N_SNAPS-1:
#   SFR_eff at render k uses only renders <= k, so a prefix is identical to the full run's), BANDS ("H He").
#   1280^3 test: SFR_OUT=/orcd/scratch/orcd/003/chcho/SFR_eff_1280 DIRS="<ren_1280 above>" N_SNAPS=158 BANDS=H \
#                PLANES=128 MIN_FREE_GB=300 sbatch -p ou_mki --mem=180G --time=72:00:00 run_SFR_eff.sh
#   (PLANES = 128, the first chunk dimension of the ren_1280 fields, so each compressed chunk is read once)
#   RESUME_FROM=OLD: finish the interrupted run in OLD (2026-12-19); OLD is only read, the finished files go to SFR_OUT,
#                which must be another directory (make_SFR_eff.py --resume-from)
OUT=${SFR_OUT:-/orcd/data/mvogelsb/004/chcho/SFR_eff}
WEIGHTS=/orcd/data/mvogelsb/004/chcho/cell_by_cell/hydrogen/Z_weights.txt
PLANES=${PLANES:-32}
MIN_FREE_GB=${MIN_FREE_GB:-600}      # refuse to start with less free space than this on $OUT (expected ~0.2-0.4 TB)
EXTRA_ARGS=()
[ -n "${DIRS:-}" ]    && EXTRA_ARGS+=(--dirs $DIRS)
[ -n "${N_SNAPS:-}" ] && EXTRA_ARGS+=(--n-snaps "$N_SNAPS")
[ -n "${BANDS:-}" ]   && EXTRA_ARGS+=(--bands $BANDS)
[ -n "${RESUME_FROM:-}" ] && EXTRA_ARGS+=(--resume-from "$RESUME_FROM")

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
[ -f make_SFR_eff.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
[ -f "$WEIGHTS" ]      || { echo "missing $WEIGHTS (run make_Z_snapshots.py first)"; exit 1; }
python -c "import h5py, hdf5plugin" || { echo "h5py/hdf5plugin not importable"; exit 1; }

mkdir -p "$OUT"
echo "host $(hostname), start $(date), commit $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
df -h "$OUT" | tail -1
FREE_GB=$(df --output=avail -BG "$OUT" | tail -1 | tr -dc '0-9')
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "ERROR: only ${FREE_GB} GB free on $OUT (MIN_FREE_GB = $MIN_FREE_GB); not starting"; exit 1
fi

echo "OUT=$OUT PLANES=$PLANES extra: ${EXTRA_ARGS[*]:-none}"
python -u make_SFR_eff.py --out "$OUT" --weights "$WEIGHTS" --planes "$PLANES" "${EXTRA_ARGS[@]}"

echo "done $(date)"
du -sh "$OUT"/H "$OUT"/He 2>/dev/null || true     # a BANDS=H run has no He/
