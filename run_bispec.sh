#!/bin/bash
#SBATCH --job-name=bispec
#SBATCH --output=logs/bispec_%A_%a.out
#SBATCH --error=logs/bispec_%A_%a.err
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Bispectra of the production maps with BiFFT (bispec_maps.py), k in h/cMpc (box 338.3 cMpc/h).
# Needs the patched BiFFT (double-precision sums, ~/apps/bifft/src rebuilt 2026-11-19). Check it once first:
#   mkdir -p logs && SELFTEST=1 sbatch -p ou_mki --array=0 run_bispec.sh
# Then, settings from the command line (no defaults for SNAPS / K1: they are your choice), e.g.
#   FIELD=H  CONFIG=iso SNAPS="177 203 220 242" K1="0.1 0.3 0.6" sbatch -p ou_mki run_bispec.sh
#   FIELD=He CONFIG=iso SNAPS="126 131 136 141" K1="0.1 0.3"     sbatch -p ou_mki run_bispec.sh   # FULL snapshots
#   FIELD=xHeII CONFIG=iso SNAPS="450 500" K1="0.1 0.3"         sbatch -p ou_mki run_bispec.sh   # render snapshots
#   FIELD=H  CONFIG=equi SNAPS="242" KFAC="1.1"                  sbatch -p ou_mki run_bispec.sh
# FIELD: H (Tb_maps_prod/H_real_wf, render snapshots), He (gas-cell maps cell_test*/, full snapshots),
#        xHII / xHI (= 1 - xHII) / xHeIII / xHeII (render *_VolumeFraction, He ones / y; B flips sign between x and
#        1 - x: pair xHI with xHeII, or xHII with xHeIII). Tests of the early He sign flip (render snapshots):
#        xnotHeIII (1 - x_HeIII, x_HeII without He I), xnotHeIII_bin (1 - [x_HeIII > 0.5], the MFP's split),
#        xHI_bin (1 - [x_HII > 0.5]). Task i does every NTASK-th (snapshot, k) job
#        (NTASK = the --array size); existing outputs are skipped, so a resubmission finishes what is missing.
# Memory: ~45 GB per 640^3 BiFFT call; the selftest also builds a float64 reference (~25 GB more).
# NUM_TH: BiFFT threads (the old jobs used 1 to avoid FFTW/OpenMP crashes); raise --cpus-per-task with it.
U=/orcd/data/mvogelsb/004/chcho
R=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
RES=${RES:-640}                    # render grid of the x fields: 640 (production) or 1280 (ren_1280, 2026-12-16)
OUT=${OUT:-$U/bispec_prod}
# 1280^3 (x fields and the 21 cm maps): RES=1280 OUT=$U/bispec_1280 FIELD=xHI ... sbatch -p ou_mki --mem=360G run_bispec.sh
#   FIELD=H reads the 1280^3 21 cm maps of run_21cm.sh (H_MAPS, default the scratch Tb_maps_1280/H_real_wf)
#   (~320-340 GiB per BiFFT call: 40.1 GiB measured at 640^3 x 8; 148 B/pixel counted from the code = 289 GiB. 360G =
#    368640 MiB fits every ou_mki node (377840-386000 MiB); 370G fits only 5 of 28. BiFFT's int pixel index holds up to
#    2147483647 > 1280^3 = 2097152000, so 1280 is the largest grid it can take. Use a new, empty OUT: existing files
#    are skipped whatever their grid)
case $RES in 640|1280) ;; *) echo "RES must be 640 or 1280"; exit 1 ;; esac
if [ "$RES" = 640 ]; then
    case "$OUT ${H_MAPS:-}" in *1280*) echo "RES=640 with a 1280 directory ($OUT ${H_MAPS:-}): set RES=1280"; exit 1 ;; esac
else
    [ "$(realpath -m "$OUT")" != "$(realpath -m "$U/bispec_prod")" ] || { echo "RES=$RES: set OUT to another directory than $U/bispec_prod"; exit 1; }
    [ "${FIELD:-}" != He ] || { echo "RES=$RES: FIELD=He reads the gas-cell maps, not the renders"; exit 1; }
    [ "${SELFTEST:-0}" != 1 ] || { echo "RES=$RES: the selftest builds its own field (--n), RES does not apply"; exit 1; }
fi
DIRS="--dir-a $R/Flagship_new/postprocessing/ren_$RES --dir-b $R/Flagship_below_z_4p75_new/postprocessing/ren_$RES"
if [ "$RES" = 1280 ] && [ "${FIELD:-}" = H ]; then
    DIRS="$DIRS --h-maps ${H_MAPS:-/orcd/scratch/orcd/003/chcho/Tb_maps_1280/H_real_wf} --grid 1280"   # stops on another grid
fi
NUM_TH=${NUM_TH:-1}
NTASK=${SLURM_ARRAY_TASK_COUNT:-1}

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "bispec task $SLURM_ARRAY_TASK_ID/$NTASK, $(date), commit $(git rev-parse --short HEAD), host $(hostname), renders ren_$RES -> $OUT"
if [ "${SELFTEST:-0}" = 1 ]; then
    python -u bispec_maps.py selftest --n 640 --k1 ${K1:-0.2} --num-th $NUM_TH
    python -u bispec_maps.py selftest --n 640 --k1 ${K1:-0.2} --theta 0.1 --num-th $NUM_TH
    echo "done $(date)"; exit 0
fi
: "${FIELD:?set FIELD (H, He, xHII, xHI, xHeIII, xHeII, xnotHeIII, xnotHeIII_bin, xHI_bin)}" "${CONFIG:?set CONFIG (iso, gen, equi)}" "${SNAPS:?set SNAPS}"
KARGS=""
if [ "$CONFIG" = equi ]; then KARGS="--kfac ${KFAC:-1.1}"
else : "${K1:?set K1 [h/cMpc]}"; KARGS="--k1 $K1"; [ "$CONFIG" = gen ] && KARGS="$KARGS --k2 ${K2:?set K2 for gen}"; fi
python -u bispec_maps.py run --field $FIELD --config $CONFIG --snaps $SNAPS $KARGS --out $OUT $DIRS \
    --task $SLURM_ARRAY_TASK_ID --ntask $NTASK --num-th $NUM_TH
echo "done $(date)"
