#!/bin/bash
#SBATCH --job-name=psX
#SBATCH --output=logs/psX_%j.out
#SBATCH --error=logs/psX_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Power spectra of the ionized-fraction fields of the 640^3 renders, in the PS_NNN.out format (ps_from_map.py), to
# replace cell_by_cell/hydrogen/f_HII and helium/f_HeIII (April 2026, no code in the repo; their stored mean, line 3 /
# line 4, is 0.025 at every z, not x-bar, so their amplitude is not reliable):
#   $OUT/PS_xHII_NNN.out   : x_HII   = HII_VolumeFraction            (volume-weighted, as the maps' x labels)
#   $OUT/PS_xHeIII_NNN.out : x_HeIII = HeIII_VolumeFraction / y      (the field is per H nucleus; y = 0.0789)
#   $OUT/PS_xHeII_NNN.out  : x_HeII  = HeII_VolumeFraction / y       (2026-11-19: the field the 3.46 cm work uses; P equals
#                            P(x_HeIII) where He I is negligible, z < 4.75, and differs above, where He I follows H I)
# No x_HI file: P is computed from m - <m>, so P(1 - x_HII) = P(x_HII) exactly.
# NNN = render snapshot. z and BoxSize from the render's All_NNN.hdf5 header. FIELDS picks which to do (default all
# three); existing outputs are skipped, so adding x_HeII to a finished OUT computes only the new files.
#   mkdir -p logs && sbatch run_ps_xfield.sh
#   FIELDS=xHeII sbatch run_ps_xfield.sh

U=/orcd/data/mvogelsb/004/chcho
R=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
RES=${RES:-640}                    # render grid: 640 (production) or 1280 (ren_1280, 2026-12-15 resolution test)
OUT=${OUT:-$U/xfield_ps}
# 1280^3: RES=1280 OUT=$U/xfield_ps_1280 sbatch -p ou_mki --mem=96G --time=12:00:00 run_ps_xfield.sh
#   (~68 GB peak per field: float64 map, its mean-subtracted copy and two complex128 rfft arrays, 4.3 GB at 512^3;
#    output bins run to the 1280^3 Nyquist, 11.9 h/cMpc)
case $RES in 640|1280) ;; *) echo "RES must be 640 or 1280"; exit 1 ;; esac
[ "$RES" = 640 ] || [ "$(realpath -m "$OUT")" != "$(realpath -m "$U/xfield_ps")" ] || { echo "RES=$RES: set OUT to another directory than $U/xfield_ps"; exit 1; }
# x_HII: the snapshots of visual_PS cells 3-5 (and PS2Bubble); x_HeIII: visual_PS cell 10's renders and the renders of
# the full snapshots used for the gas-cell delta T_b^He spectra (116 ... 146 -> 406, 428, 452, 476, 501, 516, 528, 552, 582)
H_SNAPS=${H_SNAPS:-"177 203 220 242 264 283 300 318 338"}
HE_SNAPS=${HE_SNAPS:-"406 428 450 452 471 476 487 500 501 514 516 528 529 552 558 582 596 614"}
Y_INV=12.666666666666666          # 1/y, y = (1 - 0.76) / (4 x 0.76)
FIELDS=${FIELDS:-"xHII xHeIII xHeII"}

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f ps_from_map.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
mkdir -p "$OUT"
echo "host $(hostname), $(date), commit $(git rev-parse --short HEAD), renders ren_$RES -> $OUT"
rdir() { if [ "$1" -le 428 ]; then echo $R/Flagship_new/postprocessing/ren_$RES; else echo $R/Flagship_below_z_4p75_new/postprocessing/ren_$RES; fi; }
field() {   # $1 render dir, $2 field, $3 snapshot (3 digits): the per-field file, else All
    local p="$1/$2/$2_$3.hdf5"; [ -f "$p" ] && echo "$p" || echo "$1/All/All_$3.hdf5"
}
ps() {   # $1 tag, $2 render field, $3 scale, $4 snapshots
    for s in $4; do
        local o="$OUT/PS_$1_$s.out" S=$(printf %03d $s) D=$(rdir $s)
        [ -f "$o" ] && { echo "$o exists, skipped"; continue; }
        python -u ps_from_map.py --map "$(field $D $2 $S)" --dset $2 --scale $3 --header "$D/All/All_$S.hdf5" --out "$o"
    done
}
for F in $FIELDS; do
    case $F in
        xHII)   ps xHII   HII_VolumeFraction   1      "$H_SNAPS" ;;
        xHeIII) ps xHeIII HeIII_VolumeFraction $Y_INV "$HE_SNAPS" ;;
        xHeII)  ps xHeII  HeII_VolumeFraction  $Y_INV "$HE_SNAPS" ;;
        *) echo "unknown field $F (xHII, xHeIII, xHeII)"; exit 1 ;;
    esac
done
echo "done $(date)"
