#!/bin/bash
#SBATCH --job-name=PS_21cm
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/PS_21cm_%A_%a.out
#SBATCH --error=logs/PS_21cm_%A_%a.err
#SBATCH --array=0-7
#
# 21 cm delta T_b maps (RIN_NNN.hdf5) and power spectra (PS_NNN.out)
#   1. bash run_21cm.sh compile     (needs the MPI + FFTW + HDF5 modules: mpicc, fftw3-mpi.h, parallel hdf5.h)
#   2. mkdir -p logs && sbatch run_21cm.sh   (an array of NTASK = 8 tasks: task i does every 8th snapshot of SNAPS;
#      resumable: resubmit the whole array or single tasks, e.g. --array=3, to finish what a task did not reach).
#      The compile flags are stored in bin/PS_21cm_mpi.flags and must equal EXTRA_CFLAGS at run time; change
#      OUT_DIR together with SPIN_MODEL (H_real = SPIN_MODEL 0, H_real_wf = SPIN_MODEL 1). Partition: sbatch -p ou_mki while orcd_ug_pi_mki_mvogelsb_all
#      does not exist (JALPHA_NOTES §6.1 item 6).
# Spin-temperature physics: SPIN_MODEL=1 (2026-11-15, WF_PHYSICS.md: Hirata S~/T_c, exact local tau_GP, x_CMB);
#   -DSPIN_MODEL=0 reproduces the maps made before (Tb_maps_prod/H_real) bit for bit.
# Spin-temperature inputs and the signal convention are compile-time options of PS_21cm_mpi.c:
#   EXTRA_CFLAGS="-DTS_VOLUME_WEIGHTED=1" (volume-weighted T, fractions)
#   EXTRA_CFLAGS="-DH_REDSHIFT_SPACE=0"   (real-space H I signal: the choice made here, 2026-10-14, so that every
#     factor of delta T_b belongs to the same gas and H matches the real-space He maps. Empty EXTRA_CFLAGS gives
#     the code default: SpectralDensityHI (redshift space) x the spin factor of the real-space pixel)

# -------------------------
# Environment
# -------------------------
FFTW_PREFIX=/orcd/software/core/001/spack/pkg/fftw/3.3.10/2qziucy
HDF5_PREFIX=/orcd/software/community/001/spack/pkg/hdf5/1.14.3/suffu3v
EXTRA_CFLAGS="-DH_REDSHIFT_SPACE=0 -DSPIN_MODEL=1"
TK_REF_SNAPMAX=330         # reference runs only: snapshots <= this (z >~ 6; the reference means little after)
TK_REF_STRIDE=2            # reference runs only: every n-th snapshot of SNAPS (disk: ~1 GB per map)
TK_REF=""                  # no-heating reference: an x_HII threshold, e.g. 1e-3 (the default of the code option).
                           # Empty since 2026-11-15 (the reference is not being redone; its maps were made with SPIN_MODEL 0).
                           # Non-empty: compile also builds bin/PS_21cm_mpi_tkref and the run uses it. Empty: the fiducial maps.
TK_REF_ANCHOR=1            # 1 (decided 2026-10-19): cells below the threshold get each pixel's own T at render snapshot
                           #   TK_REF_SNAP0, carried adiabatically: T(p,z0) [(1+z)/(1+z0)]^2 [rho(p,z)/rho(p,z0)]^(2/3);
                           #   output ${OUT_DIR}_tkref<threshold>_pix<TK_REF_SNAP0>.
                           # 0: the analytic Zier+26 Eq. 27 law T_CMB,0 (1+z)^2/(1+124.8) (1+delta)^(2/3) (colder than
                           #   Lumina's unheated gas at z ~ 25-30); output ${OUT_DIR}_tkref<threshold> (the 2026-10-16 run).
TK_REF_SNAP0=0             # anchor render snapshot (z0 = 29.43 for snapshot 0)
export LD_LIBRARY_PATH=$FFTW_PREFIX/lib:$HDF5_PREFIX/lib:$LD_LIBRARY_PATH
export HDF5_PLUGIN_PATH=/home/chcho/.local/lib/python3.12/site-packages/hdf5plugin/plugins
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ "$1" = "compile" ]; then
    mkdir -p bin
    INC=""; LIBS="-lfftw3_mpi -lfftw3 -lhdf5 -lm"
    for d in "$FFTW_PREFIX" "$HDF5_PREFIX"; do
        INC="$INC -I$d/include"
        for l in "$d/lib" "$d/lib64"; do [ -d "$l" ] && LIBS="-L$l -Wl,-rpath,$l $LIBS"; done
    done
    # the code uses the HDF5 1.6 API names (H5Dopen/H5Gopen with 2 arguments)
    mpicc -O3 -fopenmp -DH5_USE_16_API $EXTRA_CFLAGS $INC PS_21cm_mpi.c functions.c collisions.c -o bin/PS_21cm_mpi.new $LIBS \
        && mv bin/PS_21cm_mpi.new bin/PS_21cm_mpi \
        || { echo "COMPILE FAILED: bin/PS_21cm_mpi was not rebuilt; do not submit"; exit 1; }
    echo "$EXTRA_CFLAGS" > bin/PS_21cm_mpi.flags
    echo "built bin/PS_21cm_mpi (EXTRA_CFLAGS: ${EXTRA_CFLAGS:-none})   commit $(git rev-parse --short HEAD)"
    if [ -n "$TK_REF" ]; then
        mpicc -O3 -fopenmp -DH5_USE_16_API $EXTRA_CFLAGS -DTK_REFERENCE -DTK_REF_XTHRESH=$TK_REF \
            -DTK_REF_ANCHOR=$TK_REF_ANCHOR -DTK_REF_SNAP0=$TK_REF_SNAP0 $INC \
            PS_21cm_mpi.c functions.c collisions.c -o bin/PS_21cm_mpi_tkref.new $LIBS \
            && mv bin/PS_21cm_mpi_tkref.new bin/PS_21cm_mpi_tkref \
            || { echo "COMPILE FAILED: bin/PS_21cm_mpi_tkref was not rebuilt; do not submit"; exit 1; }
        echo "$TK_REF $TK_REF_ANCHOR $TK_REF_SNAP0" > bin/PS_21cm_mpi_tkref.thr
        echo "built bin/PS_21cm_mpi_tkref (no-heating reference, x_HII < $TK_REF, anchor $TK_REF_ANCHOR, snapshot $TK_REF_SNAP0)"
    fi
    exit 0
fi
BIN=bin/PS_21cm_mpi
if [ -n "$TK_REF" ]; then
    BIN=bin/PS_21cm_mpi_tkref
    [ "$(cat bin/PS_21cm_mpi_tkref.thr 2>/dev/null)" = "$TK_REF $TK_REF_ANCHOR $TK_REF_SNAP0" ] || { echo "bin/PS_21cm_mpi_tkref was not built with TK_REF = $TK_REF, TK_REF_ANCHOR = $TK_REF_ANCHOR, TK_REF_SNAP0 = $TK_REF_SNAP0: run 'bash $0 compile'"; exit 1; }
fi
[ -x $BIN ] || { echo "run 'bash $0 compile' first"; exit 1; }
[ "$(cat bin/PS_21cm_mpi.flags 2>/dev/null)" = "$EXTRA_CFLAGS" ] || { echo "bin/PS_21cm_mpi was built with other flags (\"$(cat bin/PS_21cm_mpi.flags 2>/dev/null)\") than EXTRA_CFLAGS (\"$EXTRA_CFLAGS\"): run 'bash $0 compile'"; exit 1; }
for f in PS_21cm_mpi.c functions.c collisions.c spin_wf.h; do    # a binary older than its source was not rebuilt
    [ $BIN -nt $f ] || { echo "$BIN is older than $f: run 'bash $0 compile' (and check it succeeds)"; exit 1; }
done

# -------------------------
# Paths
# -------------------------
# RES (2026-12-16): 640 = production (below). 1280 = ren_1280 fields; maps 8.4 GB each, 2.6 TB for the 305 snapshots.
# J_RES (RES=1280 only): 640 (default, decided 2026-12-20) = the production 640^3 J, each value repeated over its 2^3
#   cells (check_J_res.py, job 33468020: J at 1280^3 changes the mean by <= 0.15% and P by <= 1.4% at z = 10-14.4);
#   1280 = the 1280^3 J of run_Jalpha_prod.sh RES=1280 (only the test map of render 156 exists, on scratch).
#   J_IN and TB_OUT override the 1280 directories; maps made with different J_RES must not share a directory.
# The code reads N from the render header and refuses a J map that is not on the J_RES grid. Memory: the code holds the whole box on
# one node (9 shared N^3 double windows + the read, FFT and J arrays: peak ~128-136 B per pixel = 250-266 GiB at 1280^3,
# counted from the code; the 640^3 jobs' MaxRSS of exactly 64G is page cache, the same count gives 31-33 GiB there).
# Measure one snapshot first:
#   RES=1280 NTASK=1 ONLY_SNAPS=156 sbatch -p ou_mki --array=0 --mem=360G --time=48:00:00 run_21cm.sh
# NTASK (default 8) must equal the --array size; ONLY_SNAPS replaces the SNAPS list (any RES), and with it a missing J
# file counts as a failure. The 1280^3 PS_NNN.out have other k bins than 640^3 (Kmax = Kmin N/2, 2000 bins).
RES=${RES:-640}
J_ARG=""                                                      # the J grid, given to the code for RES=1280
TH=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
case $RES in
    640)
        INPUT_DIR="$TH/Flagship_new/postprocessing/ren_640/"
        INPUT_NEW_DIR="$TH/Flagship_below_z_4p75_new/postprocessing/ren_640/"
        J_DIR=/orcd/data/mvogelsb/004/chcho/Jalpha            # run_Jalpha_prod.sh outputs (BAND=H)
        OUT_DIR=/orcd/data/mvogelsb/004/chcho/Tb_maps_prod/H_real_wf # production maps from 2026-11-15 (SPIN_MODEL 1), real space
                                                              # (Tb_maps_prod/H_real: the SPIN_MODEL 0 maps, 2026-10-15)
        ;;
    1280)
        [ -z "$TK_REF" ] || { echo "RES=1280: no no-heating reference (TK_REF must be empty)"; exit 1; }
        INPUT_DIR="$TH/Flagship_new/postprocessing/ren_1280/"
        INPUT_NEW_DIR="$TH/Flagship_below_z_4p75_new/postprocessing/ren_1280/"
        J_RES=${J_RES:-640}
        TB_SCR=/orcd/scratch/orcd/003/chcho/Tb_maps_1280/H_real_wf               # J_RES=1280 maps (render 156)
        TB_004=/orcd/data/mvogelsb/004/chcho/Tb_maps_1280/H_real_wf              # J_RES=640 maps
        case $J_RES in
            640)  J_DIR=${J_IN:-/orcd/data/mvogelsb/004/chcho/Jalpha}; OUT_DIR=${TB_OUT:-$TB_004}; OTHER=$TB_SCR ;;
            1280) J_DIR=${J_IN:-/orcd/scratch/orcd/003/chcho/Jalpha_1280}; OUT_DIR=${TB_OUT:-$TB_SCR}; OTHER=$TB_004 ;;
            *) echo "J_RES must be 640 or 1280"; exit 1 ;;
        esac
        J_ARG=$J_RES
        [ "$(realpath -m "$OUT_DIR")" != "$(realpath -m "$OTHER")" ] \
            || { echo "J_RES=$J_RES: $OTHER holds the maps made with the other J grid"; exit 1; }
        [ "$(realpath -m "$OUT_DIR")" != "$(realpath -m /orcd/data/mvogelsb/004/chcho/Tb_maps_prod/H_real_wf)" ] \
            || { echo "RES=1280: TB_OUT must not be the production 640^3 map directory"; exit 1; }
        ;;
    *) echo "RES must be 640 or 1280"; exit 1 ;;
esac
if [ -n "$TK_REF" ]; then
    if [ "$TK_REF_ANCHOR" = 1 ]; then OUT_DIR=${OUT_DIR}_tkref${TK_REF}_pix${TK_REF_SNAP0}; else OUT_DIR=${OUT_DIR}_tkref${TK_REF}; fi
    export TK_REF_DIR0=$INPUT_DIR                     # the anchor snapshot is in the first render directory
fi
case "$EXTRA_CFLAGS" in                                  # OUT_DIR must match the spin model
    *SPIN_MODEL=0*) case "$OUT_DIR" in *H_real_wf*) echo "SPIN_MODEL=0 must not write to $OUT_DIR"; exit 1;; esac ;;
    *)              case "$OUT_DIR" in *H_real_wf*) ;; *) echo "SPIN_MODEL=1 maps go to .../H_real_wf, not $OUT_DIR"; exit 1;; esac ;;
esac
mkdir -p "$OUT_DIR"
if [ -n "$J_ARG" ]; then                                 # RES=1280: one J grid per directory, recorded in $OUT_DIR/J_RES
    if [ ! -f "$OUT_DIR/J_RES" ]; then
        if [ "$OUT_DIR" != "$TB_SCR" ] && ls "$OUT_DIR" | grep -q '^RIN_.*\.hdf5$'; then
            echo "$OUT_DIR has maps but no J_RES file: their J grid is unknown"; exit 1; fi
        T="$OUT_DIR/.J_RES.${SLURM_JOB_ID:-$$}"; echo "$J_ARG" > "$T" && mv "$T" "$OUT_DIR/J_RES"   # rename: tasks starting together
    fi
    [ "$(cat "$OUT_DIR/J_RES")" = "$J_ARG" ] || { echo "$OUT_DIR holds maps with J at $(cat "$OUT_DIR/J_RES")^3, not $J_ARG^3"; exit 1; }
fi
MIN_FREE_GB=${MIN_FREE_GB:-100}                          # stop before a map if less is free (8.4 GB per 1280^3 map, shared disk)

# -------------------------
# Snapshots List
# -------------------------
SNAPS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
       24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
       48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71
       72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
       96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119
       120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143
       144 145 146 147 148 149 150 151 152 153 154 155
       156 159 162 165 168 171 174 177 181 184 187 190 193 196 200 203 209 212 215 218 220 224 227 230
       234 237 242 250 255 260 264 269 273 278 283 289 295 300 304 309 314 318 320 321 323 325 328 331
       332 334 337 338 340 343 346 349 350 353 356 359 361 364 366 370 373 376 379 382 385 389 392 395
       398 400 403 405 406 408 411 414 417 420 423 427 430 431 433 434 436 437 440 443 444 446 448 450
       452 456 460 463 464 467 471 475 476 478 481 482 484 487 490 491 493 496 500 501 504 507 510 514
       518 525 529 535 540 545 549 554 558 565 569 574 578 582 585 589 592 596 610 620 630 640 650 660
       670 680 690 700 705)

if [ -n "$TK_REF" ]; then              # the reference: a subset of SNAPS (TK_REF_SNAPMAX, TK_REF_STRIDE)
    SUB=(); n=0
    for S in "${SNAPS[@]}"; do
        [ "$S" -le "$TK_REF_SNAPMAX" ] || continue
        [ $((n % TK_REF_STRIDE)) -eq 0 ] && SUB+=("$S"); n=$((n + 1))
    done
    SNAPS=("${SUB[@]}")
    echo "no-heating reference (x_HII < $TK_REF): ${#SNAPS[@]} snapshots, ${SNAPS[0]} .. ${SNAPS[${#SNAPS[@]}-1]}"
fi

[ -n "${ONLY_SNAPS:-}" ] && SNAPS=($ONLY_SNAPS)   # these snapshots instead of the list (after the list, so run_Jalpha_prod.sh reads the full one)
NTASK=${NTASK:-8}; TASK=${SLURM_ARRAY_TASK_ID:-0}   # = the --array size (0-7 by default); a partial resubmission (--array=3) keeps its share
[ "$TASK" -lt "$NTASK" ] || { echo "task $TASK >= NTASK $NTASK"; exit 1; }
nfail=0; n=-1
echo "commit $(git rev-parse --short HEAD), host $(hostname), $(date), task $TASK of $NTASK, $(grep -o 'SPIN_MODEL=[0-9]' <<< "$EXTRA_CFLAGS"), RES=$RES: renders ${INPUT_DIR%/} | ${INPUT_NEW_DIR%/}, J $J_DIR${J_ARG:+ (${J_ARG}^3)} -> $OUT_DIR"
for SNAP in "${SNAPS[@]}"; do
    n=$((n + 1)); [ $((n % NTASK)) -eq "$TASK" ] || continue
    echo "=================================================="
    echo "Snapshot $SNAP"
    if [ "$SNAP" -le 428 ]; then DIR=$INPUT_DIR; else DIR=$INPUT_NEW_DIR; fi
    JALPHA_FILE="$J_DIR/Jalpha_H_${SNAP}.hdf5"; JALPHA_AGN_FILE="$J_DIR/Jalpha_AGN_H_${SNAP}.hdf5"
    for f in "$JALPHA_FILE" "$JALPHA_AGN_FILE"; do
        [ -f "$f" ] || { echo "WARNING: $f not found, skipping snapshot $SNAP"; [ -n "${ONLY_SNAPS:-}" ] && nfail=$((nfail + 1)); continue 2; }
    done
    # resumable: a snapshot with both outputs is skipped; outputs are written as .part and renamed on success
    if [ -f "$OUT_DIR/PS_${SNAP}.out" ] && [ -f "$OUT_DIR/RIN_${SNAP}.hdf5" ]; then echo "done already, skipped"; continue; fi
    rm -f "$OUT_DIR/PS_${SNAP}.out.part" "$OUT_DIR/RIN_${SNAP}.hdf5.part"
    FREE_GB=$(df --output=avail -BG "$OUT_DIR" | tail -1 | tr -dc '0-9')
    [ "${FREE_GB:-0}" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB:-?} GB free on $OUT_DIR (MIN_FREE_GB=$MIN_FREE_GB)"; nfail=$((nfail + 1)); break; }
    if mpirun -np 1 $BIN $SNAP $DIR $OUT_DIR/PS_${SNAP}.out.part $OUT_DIR/RIN_${SNAP}.hdf5.part 3 "$JALPHA_FILE" "$JALPHA_AGN_FILE" $J_ARG; then
        mv "$OUT_DIR/PS_${SNAP}.out.part" "$OUT_DIR/PS_${SNAP}.out"; mv "$OUT_DIR/RIN_${SNAP}.hdf5.part" "$OUT_DIR/RIN_${SNAP}.hdf5"
        echo "finished snapshot $SNAP"
    else
        echo "FAILED snapshot $SNAP"; nfail=$((nfail + 1))
    fi
done
echo "done, $nfail failed, $(date)"
[ $nfail -eq 0 ]
