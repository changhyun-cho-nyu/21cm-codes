#!/bin/bash
#SBATCH --job-name=cellMerge
#SBATCH --output=logs/cellMerge_%j.out
#SBATCH --error=logs/cellMerge_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Cell-level delta T_b test, step 2 (test_cells_Tb.py merge): sums the scan tasks (run_cells_Tb.sh), compares the
# whole-box cell level with the production calculation (mean, P(k)), and runs the resolution ladder on the cubes.
#   sbatch --dependency=afterok:<scan job id> run_cells_merge.sh
# Keep the settings below the same as in run_cells_Tb.sh. Writes the 640^3 cell-level and production maps
# (cellmap_<line>_<snap>.hdf5, 2 GB) to OUT_DIR.
# RES=1280: the 1280^3 production (see run_cells_Tb.sh, same variables); estimated peak ~320 GB (10 grids of 1280^3
# float64, the render inputs, the check temporaries; numpy 2 FFTs), so --mem=360G on ou_mki.

# RES=1280 (2026-12-17): the 1280^3 He production with Lumina's absorber rule (run_he1280.sh). Production settings, as
# the 640^3 production scans (GRIDS=full, IGM_CUTS="3 10 30 100") without cubes (NCUBE=0); J at the render itself
# (JSNAP = RSNAP, or none for snapshot 36) from the 1280^3 He J (TR_TAG tr_cell1280); ren_1280; outputs in He1280/cells_SNAP,
# never in the 640^3 production directories. SNAP, RSNAP and RUN must be given.
RES=${RES:-640}
if [ "$RES" = 1280 ]; then
    [ "${LINE:-He}" = He ] || { echo "RES=1280: He only"; exit 1; }
    [ -n "${SNAP:-}" ] && [ -n "${RSNAP:-}" ] && [ -n "${RUN:-}" ] || { echo "RES=1280: set SNAP, RSNAP and RUN"; exit 1; }
    if [ "$SNAP" -le 121 ]; then [ "$RUN" = above ]; else [ "$RUN" = below ]; fi || { echo "RES=1280: RUN=$RUN is wrong for snapshot $SNAP"; exit 1; }
    [ -z "${NCUBE:-}" ] || [ "$NCUBE" = 0 ] || { echo "RES=1280 is production: no cubes (NCUBE=0)"; exit 1; }
    [ -z "${GRIDS:-}" ] || [ "$GRIDS" = full ] || { echo "RES=1280 is production: GRIDS=full"; exit 1; }
    [ -z "${IGM_CUTS:-}" ] || [ "$IGM_CUTS" = "3 10 30 100" ] || { echo "RES=1280 is production: IGM_CUTS=\"3 10 30 100\""; exit 1; }
    [ -z "${RSNAP_B:-}" ] || { echo "RES=1280: no J interpolation (RSNAP_B)"; exit 1; }
    NCUBE=0; GRIDS=full; IGM_CUTS="3 10 30 100"
    JSNAP=${JSNAP:-$RSNAP}
    [ "$JSNAP" = "$RSNAP" ] || [ "$JSNAP" = none ] || { echo "RES=1280: JSNAP must be RSNAP ($RSNAP) or none"; exit 1; }
    [ "$JSNAP" != none ] || [ "$SNAP" = 36 ] || { echo "RES=1280: J = 0 (JSNAP=none) only for snapshot 36 (no He J above z = 10.01)"; exit 1; }
    # J_RES (2026-12-21): grid of the He J. 1280 (default) or 640 = the 640^3 J with the same absorption rule (run_He640.sh,
    # TR_TAG tr_cell640_src), each value repeated over its 2^3 cells as in run_21cm.sh; its maps go to cells_<SNAP>_J640
    J_RES=${J_RES:-1280}
    case $J_RES in
        1280) JDIR=${JDIR:-/orcd/data/mvogelsb/004/chcho/Jalpha_1280}; TR_TAG=${TR_TAG:-tr_cell1280}; JSUF= ;;
        640)  JDIR=${JDIR:-/orcd/data/mvogelsb/004/chcho/Jalpha}; TR_TAG=${TR_TAG:-tr_cell640_src}; JSUF=_J640
              [ "$JSNAP" != none ] || { echo "J_RES=640 needs J files (JSNAP=none given)"; exit 1; } ;;
        *) echo "J_RES must be 640 or 1280"; exit 1 ;;
    esac
    case $TR_TAG in tr_cell$J_RES*) ;; *) echo "RES=1280, J_RES=$J_RES: TR_TAG must start with tr_cell$J_RES (got $TR_TAG)"; exit 1 ;; esac
    OUT_DIR=${OUT_DIR:-${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}/cells_$SNAP$JSUF}
    if [ "$J_RES" = 640 ]; then case "$(basename "$(realpath -m "$OUT_DIR")")" in *J640*) ;; *) echo "J_RES=640: OUT_DIR must have J640 in its name"; exit 1 ;; esac
    else case "$(basename "$(realpath -m "$OUT_DIR")")" in *J640*) echo "J_RES=1280: $OUT_DIR is for the 640^3 J"; exit 1 ;; esac; fi
    case "$(realpath -m "$OUT_DIR")" in
        /orcd/data/mvogelsb/004/chcho/He1280/?*) ;;
        /orcd/data/mvogelsb/004/chcho/*)
            echo "RES=1280: under /orcd/data/mvogelsb/004/chcho OUT_DIR must be in He1280/ (elsewhere: the 640^3 production maps)"; exit 1 ;; esac
elif [ "$RES" != 640 ]; then echo "RES must be 640 or 1280"; exit 1
elif [ -n "${J_RES:-}" ]; then echo "J_RES is for RES=1280 only"; exit 1; fi

LINE=${LINE:-He}
RUN=${RUN:-below}
SNAP=${SNAP:-136}
RSNAP=${RSNAP:-501}
JDIR=${JDIR:-/orcd/data/mvogelsb/004/chcho/Jalpha_test}   # production He J at 501 not yet made (2026-10-15): the test J
JSNAP=${JSNAP:-500}                      # snapshot of the J files (render 500, z = 4.0116, dz = 0.0074; same J on both sides of the ratio)
TR_TAG=${TR_TAG:-tr_sfmask}
OUT_DIR=${OUT_DIR:-/orcd/data/mvogelsb/004/chcho/cell_test}

SNAP_ABOVE=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots
SNAP_BELOW=/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75/snapshots
BASE=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
if [ "$RUN" = above ]; then SD=$SNAP_ABOVE; else SD=$SNAP_BELOW; fi
if [ "$RSNAP" -le 428 ]; then REN=$BASE/Flagship_new/postprocessing/ren_$RES; else REN=$BASE/Flagship_below_z_4p75_new/postprocessing/ren_$RES; fi
if [ "$LINE" = H ]; then J1=$JDIR/Jalpha_H_$JSNAP.hdf5; J2=$JDIR/Jalpha_AGN_H_$JSNAP.hdf5
else J1=$JDIR/Jalpha_He_${JSNAP}_$TR_TAG.hdf5; J2=$JDIR/Jalpha_AGN_He_${JSNAP}_$TR_TAG.hdf5; fi
JARGS="--J $J1 --J $J2"
if [ "$JSNAP" = none ]; then J1=none; J2=; JARGS="--J none"; fi   # JSNAP=none: J = 0 (He above z = 10.01, no J files)
MAX_DZ=${MAX_DZ:-1e-4}                 # largest |z_snapshot - z_render RSNAP| accepted
RSNAP_B=${RSNAP_B:-}                   # second render bracketing the snapshot z: J linear in z between RSNAP and RSNAP_B
JSNAP_B=${JSNAP_B:-$RSNAP_B}           # (full snapshots 11, 17, 24, which fall between renders; user decision 2026-11-17)
JB1=; JB2=
if [ -n "$RSNAP_B" ]; then
    if [ "$JSNAP" != "$RSNAP" ] || [ "$JSNAP_B" != "$RSNAP_B" ]; then echo "RSNAP_B needs J at the renders themselves (JSNAP = RSNAP, JSNAP_B = RSNAP_B)"; exit 1; fi
    if [ $(( RSNAP <= 428 )) != $(( RSNAP_B <= 428 )) ]; then echo "RSNAP and RSNAP_B must be in the same render directory"; exit 1; fi
    if [ "$LINE" = H ]; then JB1=$JDIR/Jalpha_H_$JSNAP_B.hdf5; JB2=$JDIR/Jalpha_AGN_H_$JSNAP_B.hdf5
    else JB1=$JDIR/Jalpha_He_${JSNAP_B}_$TR_TAG.hdf5; JB2=$JDIR/Jalpha_AGN_He_${JSNAP_B}_$TR_TAG.hdf5; fi
    JARGS="$JARGS --J-b $JB1 --J-b $JB2 --render-snap-b $RSNAP_B"
fi
JARGS="$JARGS --max-dz $MAX_DZ"
[ "${J_RES:-}" != 640 ] || JARGS="$JARGS --J-grid 640"

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "merge (RES=$RES): $LINE, $RUN snapshot $SNAP, render $RSNAP${RSNAP_B:+ (J linear in z with $RSNAP_B)}, J $J1 $J2 $JB1 $JB2, $(date), commit $(git rev-parse --short HEAD)"
python -u test_cells_Tb.py merge --snapdir $SD --snap $SNAP --line $LINE $JARGS --render $REN --render-snap $RSNAP \
    --out $OUT_DIR --save-map
echo "done $(date)"
