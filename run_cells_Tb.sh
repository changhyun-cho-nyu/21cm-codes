#!/bin/bash
#SBATCH --job-name=cellScan
#SBATCH --output=logs/cellScan_%A_%a.out
#SBATCH --error=logs/cellScan_%A_%a.err
#SBATCH --array=0-31
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Cell-level delta T_b test, step 1 (test_cells_Tb.py scan): each task reads all gas fields of 1/NTASK of the
# rows of one full snapshot, adds the cells into 640^3 sums (whole box) and keeps the cells of 64 random cubes.
# Then step 2: sbatch --dependency=afterok:<this job id> run_cells_merge.sh   (same settings, set them there too)
#   mkdir -p logs && sbatch run_cells_Tb.sh
# Reads all fields of the snapshot once (~8.6 TB in total). Disk in OUT_DIR: ~6.3 GB per task (640^3 sums) plus the
# cube cells (~75 GB); the task files can be deleted after the merge.
# A task whose output exists is skipped, so a resubmission redoes only the failed tasks.
# Settings can be given on the command line, e.g. for the slim run at full snapshot 92:
#   RUN=above SNAP=92 RSNAP=304 JDIR=/orcd/data/mvogelsb/004/chcho/Jalpha JSNAP=304 GRIDS=slim NCUBE=16 \
#   OUT_DIR=/orcd/data/mvogelsb/004/chcho/cell_test_92 sbatch run_cells_Tb.sh   (the same variables for run_cells_merge.sh)
# 1280^3 production (RES=1280, below), e.g. snapshot 136. Estimated (not yet measured): memory per task ~200 GB (10 grids
# of 1280^3 float64 sums), ~90 GB per task file (2.9 TB per snapshot with 32 tasks, on the shared 004 disk: check df first):
#   RES=1280 RUN=below SNAP=136 RSNAP=501 sbatch -p ou_mki --mem=250G --time=48:00:00 run_cells_Tb.sh
#   RES=1280 RUN=below SNAP=136 RSNAP=501 sbatch -p ou_mki --mem=360G --time=24:00:00 --dependency=afterok:<id> run_cells_merge.sh
#   with the 640^3 J: add J_RES=640 to both lines; at 136 with the 1280^3 J: add TR_TAG=tr_cell1280_frozen_src to both

# WORKERS (2026-12-22, 1280^3): processes per task, sharing its rows and one set of grids (test_cells_Tb.py --workers); the
# default for RES=1280 is --cpus-per-task. The disk goes with the number of tasks (~87 GiB each), so few tasks with many cores:
#   NTASK=8 RES=1280 RUN=below SNAP=136 RSNAP=501 sbatch -p ou_mki --array=0-7 --cpus-per-task=32 --mem=250G --time=2-00:00:00 run_cells_Tb.sh
# (estimated memory: 172 GiB of grids and J + ~1.5 GiB per process). CHUNK: rows per read of one process.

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
RUN=${RUN:-below}                      # snapshot directory: above | below z = 4.75
SNAP=${SNAP:-136}                       # full snapshot (z = 4.00417)
RSNAP=${RSNAP:-501}                      # render snapshot at the same z (inspect: dz = 0)
JDIR=${JDIR:-/orcd/data/mvogelsb/004/chcho/Jalpha_test}   # production He J at 501 not yet made (2026-10-15): the test J
JSNAP=${JSNAP:-500}                      # (none: J = 0) snapshot of the J files (render 500, z = 4.0116, dz = 0.0074; same J on both sides of the ratio)
TR_TAG=${TR_TAG:-tr_sfmask}
OUT_DIR=${OUT_DIR:-/orcd/data/mvogelsb/004/chcho/cell_test}
NTASK=${NTASK:-32}                       # = the --array size
if [ "$RES" = 1280 ]; then WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-1}}; else WORKERS=${WORKERS:-1}; fi
if [ "$WORKERS" -gt 1 ]; then CHUNK=${CHUNK:-4000000}; export OMP_NUM_THREADS=1; else CHUNK=${CHUNK:-20000000}; fi
GRIDS=${GRIDS:-full}           # full (render checks, ~7.3 GB per task) or slim (volume and volume x dT_b, 2.1 GB)
NCUBE=${NCUBE:-64}             # cubes kept for the ladder (~1.6 GB each in total)
IGM_CUTS=${IGM_CUTS:-}         # e.g. "3 10 30 100": whole-box IGM-only maps (cells with 1 + delta < cut), ~1 GB per cut per task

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
# NTASK must be the array size: else part of the snapshot is never scanned (audit 2026-11-19; the merge now stops too)
[ -z "$SLURM_ARRAY_TASK_COUNT" ] || [ "$SLURM_ARRAY_TASK_COUNT" = "$NTASK" ] || \
    { echo "ERROR: NTASK=$NTASK but the array has $SLURM_ARRAY_TASK_COUNT tasks (sbatch --array=0-$((NTASK - 1)))"; exit 1; }
[ "$JSNAP" = none ] || for f in "$J1" "$J2" $JB1 $JB2; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "$RES" = 1280 ]; then             # 92.3 GB per task file (44 B per pixel), written at the end: room for all missing ones
    mkdir -p "$OUT_DIR"
    LEFT=$((NTASK - $(find "$OUT_DIR" -maxdepth 1 -name "scan_${LINE}_*.hdf5" | wc -l)))
    [ "$LEFT" -ge 0 ] || { echo "ERROR: $OUT_DIR holds more than $NTASK scan files (from a run with another NTASK?)"; exit 1; }
    FREE=$(df -B1G --output=avail "$OUT_DIR" | tail -1 | tr -dc 0-9)
    [ "$FREE" -ge $((LEFT * 87)) ] || { echo "ERROR: $FREE GiB free in $OUT_DIR, the $LEFT missing task files need $((LEFT * 87))"; exit 1; }
fi
echo "scan task $SLURM_ARRAY_TASK_ID/$NTASK (RES=$RES): $LINE, $RUN snapshot $SNAP, render $RSNAP${RSNAP_B:+ (J linear in z with $RSNAP_B)}, J $J1 $J2 $JB1 $JB2, $(date), commit $(git rev-parse --short HEAD)"
python -u test_cells_Tb.py scan --snapdir $SD --snap $SNAP --line $LINE $JARGS --render $REN --render-snap $RSNAP \
    --out $OUT_DIR --task $SLURM_ARRAY_TASK_ID --ntask $NTASK --grids $GRIDS --n-cube $NCUBE --workers $WORKERS --chunk $CHUNK ${IGM_CUTS:+--igm-cuts $IGM_CUTS}
echo "done $(date)"
