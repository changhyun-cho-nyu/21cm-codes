#!/bin/bash
#SBATCH --job-name=heLast
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# The last two pieces of the 1280^3 He production (user, 2026-12-24); both read the He J with evolving gas (24 snapshots).
# Submitted by submit_he_last1280.sh. A finished output is skipped.
#   STEP=R       metallicity/R_Z_He.csv: J_star of the 13 BPASS metallicities relative to the production mix, with the light of
#                the stars left at each distance as in the J runs (metallicity_global.py R)
#   STEP=box SNAP=  (array 0-1 = the 2 row blocks of the gas-cell scan)  metallicity/box_He/box_NNN_TTTT.npz: 3.46 cm mean over
#                every gas cell for the 13 metallicities, J_AGN only and J = 0 (metallicity_global.py box, as run_metal_box.sh)
#   STEP=table   box-merge of the 24 snapshots (every row block's fiducial must equal the scan), then
#                metallicity/metallicity_global.{csv,png} with the 21 cm rows of metallicity_1280 and metallicity/box_H
#   STEP=cone    lightcone_5120/lightcone_dTb_He.hdf5: the fan row (512) of the 5120^2 cone with this J (linear in z between
#                the 24 snapshots, held outside; make_lightcone_tb.py, as job 34471662 with the 640^3 J)
D=${DATA:-/orcd/data/mvogelsb/004/chcho}
ROOT=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
LUM=${LUM_BASE:-/orcd/data/mvogelsb/005/Lumina}
JDIR=$ROOT/Jalpha_1280
TR_TAG=tr_cell1280_evo_src
OUT=$ROOT/metallicity
JLOGS=${JLOGS:-logs/Jprod_*_0.out}
RENDS="156 184 209 226 256 280 304 326 346 364 386 406 428 452 476 501 516 528 552 582 614 641 672 705"
SNAPS="48 57 66 74 80 86 92 97 102 106 111 116 121 126 131 136 139 141 144 146 150 152 155 158"

[ -n "${SKIP_ENV:-}" ] || { source ~/.bashrc; conda activate jupyter_env; }
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f metallicity_global.py ] && [ -f make_lightcone_tb.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "${STEP:?set STEP} ${SNAP:-} task ${SLURM_ARRAY_TASK_ID:-0}, $(date), host $(hostname), commit $(git rev-parse --short HEAD 2>/dev/null)"
R() {       # J directory, tag, output, renders ...
    local j=$1 t=$2 o=$3; shift 3
    python -u metallicity_global.py R --lines He --snaps "$@" --jdir "$j" --tr-tag "$t" --sfr-summary "$D/SFR_eff/SFR_eff_summary.csv" \
        --weights "$D/cell_by_cell/hydrogen/Z_weights.txt" --weights-he "$D/cell_by_cell/hydrogen/Z_weights.txt" --unit-from "$D/SFR_eff/H" \
        --logs "$JLOGS" --sfr-he "$D/SFR_eff_1280/He/StarFormationRate" ${BPASS:+--bpass $BPASS} --out "$o.part"
    mv "$o.part" "$o"
}
snapdir() { if [ "$1" -le 121 ]; then echo "$LUM/Lumina_above_z_4p75/snapshots"; else echo "$LUM/Lumina_below_z_4p75/snapshots"; fi; }
mkdir -p "$OUT"
case $STEP in
R)  [ -s "$OUT/R_Z_He.csv" ] && { echo "$OUT/R_Z_He.csv exists"; exit 0; }
    R "$JDIR" "$TR_TAG" "$OUT/R_Z_He.csv" $RENDS ;;
box)
    T=${SLURM_ARRAY_TASK_ID:?}; F=$OUT/box_He/$(printf 'box_%03d_%04d.npz' "${SNAP:?set SNAP}" "$T")
    [ -s "$F" ] && { echo "$F exists"; exit 0; }
    python -u metallicity_global.py box --line He --snap "$SNAP" --snapdir "$(snapdir "$SNAP")" --scan-dir "$ROOT/cells_$SNAP" \
        --rcsv "$OUT/R_Z_He.csv" --jdir "$JDIR" --task "$T" --split 1 --nproc "${WORKERS:-$SLURM_CPUS_PER_TASK}" --rows ${CHUNK:-2000000} --out "$OUT" ;;
table)
    for S in ${TABLE_SNAPS:-$SNAPS}; do
        python -u metallicity_global.py box-merge --line He --snap $S --scan-dir "$ROOT/cells_$S" --out "$OUT" --tol-sum 1e-9
    done
    python -u metallicity_global.py table --out "$OUT" --map-dir "$D/metallicity_1280" --box-dir "$D/metallicity" --he-dir "$OUT" --png ;;
cone)
    for r in $RENDS; do for f in "$JDIR"/Jalpha_{He,AGN_He}_${r}_$TR_TAG.hdf5; do [ -s "$f" ] || { echo "ERROR: missing $f"; exit 1; }; done; done
    n=$(ls "$JDIR"/Jalpha_He_*_$TR_TAG.hdf5 | wc -l); [ "$n" -eq 24 ] || { echo "ERROR: $n He J files in $JDIR, not 24"; exit 1; }
    python -u make_lightcone_tb.py --out "$ROOT/lightcone_5120" --lines He --jdir "$JDIR" --tag $TR_TAG --rows 512 513 --chunk 1024 \
        --cones "$LUM/Lumina_above_z_4p75/lightcone/rlc_5120" "$LUM/Lumina_below_z_4p75/lightcone/rlc_5120" ;;
*)  echo "STEP must be R, box, table or cone"; exit 1 ;;
esac
echo "done $(date)"
