#!/bin/bash
#SBATCH --job-name=metalTab
#SBATCH --output=logs/metalTab_%j.out
#SBATCH --error=logs/metalTab_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Appendix sec:metallicity, step 4: sum the whole-box task files of every snapshot (metallicity_global.py box-merge;
# checks every row block's fiducial against the gas-cell scan) and collect them with the 640^3 rows into
# $OUT/metallicity_global.{csv,png}. Minutes.
#     sbatch -p ou_mki run_metal_table.sh          (after run_metal_box.sh for H and He, and run_metal_H640.sh)
# RES=1280 (2026-12-23): the 1280^3 map rows (run_metal_H640.sh RES=1280) with the same gas-cell rows (already merged in
# metallicity/box_H, box_He; not merged again) -> metallicity_1280/metallicity_global.{csv,png}:
#     RES=1280 sbatch -p ou_mki run_metal_table.sh
D=/orcd/data/mvogelsb/004/chcho
OUT=${OUT:-$D/metallicity}
# He: tolerance of the fiducial-vs-scan check (box-merge --tol-sum). The He scans predate the exact local tau_GP^He in
# S_alpha^He (tb_physics.py, 2026-11-29) that the box tasks use: offsets 1e-7 to 1.1e-6 (snapshot 111). User, 2026-12-05.
TOL_HE=${TOL_HE:-1e-5}

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f metallicity_global.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
echo "table: $(date), commit $(git rev-parse --short HEAD)"
if [ "${RES:-640}" = 1280 ]; then
    O=$D/metallicity_1280; n=0
    for f in "$D"/metallicity/H640_*.csv; do                      # the same renders as the 640^3 rows
        g=$(basename "$f" | sed 's/H640/H1280/'); [ -s "$O/$g" ] || { echo "missing $O/$g"; n=$((n + 1)); }
    done
    [ $n -eq 0 ] || { echo "ERROR: $n renders missing"; exit 1; }
    python -u metallicity_global.py table --out "$O" --box-dir "$D/metallicity" --png
    echo "done $(date)"; exit 0
fi
for LINE in H He; do
    for SNAP in $(ls "$OUT/box_$LINE"/box_*_0000.npz 2>/dev/null | xargs -n1 basename | cut -d_ -f2 | sed 's/^0*//'); do
        if [ "$LINE" = H ]; then SCAN=$D/cell_test_H_$SNAP; TOL=1e-6; else SCAN=$D/cell_test_$SNAP; TOL=$TOL_HE; fi
        python -u metallicity_global.py box-merge --line $LINE --snap $SNAP --scan-dir $SCAN --out "$OUT" --tol-sum $TOL
    done
done
python -u metallicity_global.py table --out "$OUT" --png
echo "done $(date)"
