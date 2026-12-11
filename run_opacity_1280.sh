#!/bin/bash
#SBATCH --job-name=op1280
#SBATCH --output=logs/op1280_%A_%a.out
#SBATCH --error=logs/op1280_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Test of the star-forming mask of the He II Lyman-band absorbers at 1280^3, at one full snapshot (JALPHA_NOTES 4.5).
# Four absorber fields of the same render, each run through the same frozen-field transmission and J^He:
#   P320   production: ren_640 with every pixel that holds star-forming gas transparent, 320^3 (opacity_He_sfmask)
#   P1280  the same mask on ren_1280 (make_opacity_fields.py --factor 1 --sf-mask)
#   A1280  gas cells, zeroed in every ren_1280 pixel with star-forming gas (P1280's mask on the cell deposit)
#   B1280  gas cells, only the star-forming cells transparent (Lumina's RT)
# P1280 vs B1280: can the 1280^3 renders stand in for Lumina's RT? A1280 separates the two differences between them
# (A1280 - P1280: the deposit; B1280 - A1280: the mask). P320 vs the rest: what changes for the paper.
#
# Steps (one at a time; resources on the sbatch line, the defaults above are only the common part). Load the same
# MPI + HDF5 modules as for the J_alpha jobs before compile AND before every sbatch (run_transmission.sh: the binaries
# need those libraries at run time); logs/ must exist before sbatch (mkdir -p logs).
#   bash run_opacity_1280.sh compile                                    # bin/transmission_He_frozen
#   SNAP=136 MODE=p1280  sbatch --mem=64G  --time=6:00:00  run_opacity_1280.sh
#        also makes P320 in $BASE/P320 if the production directory has no file for this render (odd renders:
#        run_opacity.sh made every second one); never written into the production directory
#   SNAP=136 MODE=cells  MAXROWS=100000000 sbatch --mem=64G --time=2:00:00 --array=0 run_opacity_1280.sh  # timing
#   SNAP=136 MODE=cells  sbatch --mem=64G  --time=... --array=0-15 run_opacity_1280.sh
#   SNAP=136 MODE=merge  sbatch --mem=128G --time=6:00:00  run_opacity_1280.sh
#   SNAP=136 MODE=trans  sbatch --mem=64G  --cpus-per-task=64 --time=... --array=0-3 run_opacity_1280.sh
#        task 0..3 = P320 P1280 A1280 B1280: frozen transmission, then mfp912 and mfpE
#   J^He for each variant (existing scripts; one J binary per transmission directory): the exact commands with the
#   real paths are printed by
#        SNAP=136 bash run_opacity_1280.sh jcmds
# Disk: the cell task files are 16 x 18 GB = 290 GB per snapshot (removed only after the merge output is checked).

NTASK=16
P320DIR=/orcd/data/mvogelsb/004/chcho/opacity_He_sfmask            # production absorbers (make_opacity_fields.py --sf-mask)
TREE_A=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing
TREE_B=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_below_z_4p75_new/postprocessing
VARIANTS=(P320 P1280 A1280 B1280)
CONDA_ENV=jupyter_env

source ~/.bashrc
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ "$1" = "compile" ]; then                    # the compiler choice of run_transmission.sh
    HDF5_PREFIX=${HDF5_PREFIX:-}
    for w in h5pcc h5cc; do
        [ -z "$HDF5_PREFIX" ] && command -v $w >/dev/null && HDF5_PREFIX=$(dirname "$(dirname "$(command -v $w)")")
    done
    [ -z "$HDF5_PREFIX" ] && [ -n "${HDF5_ROOT:-}" ] && HDF5_PREFIX=$HDF5_ROOT
    INC=""; LIB=""
    if [ -n "$HDF5_PREFIX" ]; then
        INC="-I$HDF5_PREFIX/include"
        for l in "$HDF5_PREFIX/lib" "$HDF5_PREFIX/lib64"; do [ -d "$l" ] && LIB="$LIB -L$l -Wl,-rpath,$l"; done
    fi
    CC=gcc
    PUBCONF=""; [ -n "$HDF5_PREFIX" ] && PUBCONF="$HDF5_PREFIX/include/H5pubconf.h"
    if [ -n "$PUBCONF" ] && grep -qE '^#define H5_HAVE_PARALLEL 1' "$PUBCONF" 2>/dev/null || ! echo '#include <hdf5.h>' | gcc $INC -fsyntax-only -x c - 2>/dev/null; then
        command -v mpicc >/dev/null || { echo "hdf5.h needs mpicc: load the MPI module"; exit 1; }
        CC=mpicc
    fi
    mkdir -p bin
    $CC -O3 -fopenmp $INC -DFROZEN_FIELD -DLLS_A=0 compute_transmission_He.c -o bin/transmission_He_frozen $LIB -lhdf5 -lm
    echo "built bin/transmission_He_frozen with $CC (FROZEN_FIELD, LLS_A = 0)"
    exit 0
fi

[ "$1" = "jcmds" ] && MODE=jcmds
[ -n "${SNAP:-}" ] && [ -n "${MODE:-}" ] || { echo "set SNAP and MODE (see the header)"; exit 1; }
case $SNAP in                                    # full snapshot -> render at the same z (JALPHA_NOTES 7.1)
    116) RENDER=406 ;;
    136) RENDER=501 ;;
    150) RENDER=614 ;;
    158) RENDER=705 ;;
    *)   echo "SNAP=$SNAP: no render given for it in this script (add it after checking the z match)"; exit 1 ;;
esac
if [ "$SNAP" -le 121 ]; then SNAPDIR=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots
else SNAPDIR=/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75/snapshots; fi
S3=$(printf %03d $SNAP); R3=$(printf %03d $RENDER)
BASE=/orcd/data/mvogelsb/004/chcho/opacity_1280/snap_$S3
P320F=$P320DIR/opacity_$R3.hdf5                  # production file of this render, else the test's own copy
[ -f "$P320F" ] || P320F=$BASE/P320/opacity_$R3.hdf5
if [ "$MODE" = jcmds ]; then                     # print only: the J^He commands of the four variants
    echo "# J^He at render $RENDER (snapshot $SNAP), after MODE=trans: run one variant at a time, from $(pwd)"
    for V in "${VARIANTS[@]}"; do
        echo "TRANS_DIR=$BASE/trans_$V TR_TAG=tr_$V bash run_Jalpha_test.sh compile"
        echo "ONLY=$RENDER BAND=He TR_TAG=tr_$V J_OUT=$BASE/J sbatch -p ou_mki --array=0-1 run_Jalpha_prod.sh"
    done
    exit 0
fi
mkdir -p "$BASE" logs
conda activate $CONDA_ENV
export HDF5_PLUGIN_PATH=${HDF5_PLUGIN_PATH:-$(python -c 'import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)')}
echo "MODE=$MODE  snapshot $SNAP = render $RENDER  host $(hostname)  $(date)  commit $(git rev-parse --short HEAD)"
df -h /orcd/data/mvogelsb/004 | tail -1

case $MODE in
p1280)
    F="$BASE/P1280/opacity_$R3.hdf5"
    [ -f "$F" ] && [ -f "$P320F" ] && { echo "$F and $P320F exist"; exit 0; }
    if [ -f "$F" ]; then echo "$F exists"; else
    python -u make_opacity_fields.py --out "$BASE/P1280.tmp" --snaps $RENDER $RENDER --every 1 --factor 1 --sf-mask \
        --dirs "$TREE_A/ren_1280" "$TREE_B/ren_1280"
    # 'factor' sets the transmission's first radius, BOX / (N * factor) = one ren_640 cell for every variant: written
    # as 640 / 1280 = 0.5, as opacity_cells.py does (the block average itself was 1, kept as block_factor)
    python - "$BASE/P1280.tmp/opacity_$R3.hdf5" <<'PY'
import sys, h5py
with h5py.File(sys.argv[1], "a") as f:
    if f["n_HI"].shape[0] != 1280 or float(f.attrs["factor"]) != 1.0:
        sys.exit(f"STOP: {sys.argv[1]}: shape {f['n_HI'].shape}, factor {f.attrs['factor']}")
    f.attrs["block_factor"] = 1.0
    f.attrs["factor"] = 0.5
    print(f"{sys.argv[1]}: factor set to 0.5 (render 640 / grid 1280), block_factor 1")
PY
    mkdir -p "$BASE/P1280" && mv "$BASE/P1280.tmp/opacity_$R3.hdf5" "$F" && rmdir "$BASE/P1280.tmp"
    fi
    if [ ! -f "$P320F" ]; then                   # production had no file at this render: the same recipe, here
        echo "no $P320DIR/opacity_$R3.hdf5: making $P320F (make_opacity_fields.py --factor 2 --sf-mask on ren_640)"
        python -u make_opacity_fields.py --out "$BASE/P320" --snaps $RENDER $RENDER --every 1 --factor 2 --sf-mask \
            --dirs "$TREE_A/ren_640" "$TREE_B/ren_640"
    else
        echo "P320: $P320F"
    fi
    ;;
cells)
    [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "MODE=cells needs --array"; exit 1; }
    python -u opacity_cells.py task --snap $SNAP --render $RENDER --snapdir "$SNAPDIR" --out "$BASE" \
        --task $SLURM_ARRAY_TASK_ID --ntask $NTASK ${MAXROWS:+--max-rows $MAXROWS}
    ;;
merge)
    python -u opacity_cells.py merge --snap $SNAP --render $RENDER --snapdir "$SNAPDIR" --out "$BASE" \
        --p1280 "$BASE/P1280/opacity_$R3.hdf5" --p320 "$P320F"
    ;;
trans)
    [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "MODE=trans needs --array=0-3"; exit 1; }
    [ -x bin/transmission_He_frozen ] || { echo "run 'bash $0 compile' first"; exit 1; }
    V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
    OPA=$BASE/$V; [ "$V" = P320 ] && OPA=$(dirname "$P320F")
    [ -f "$OPA/opacity_$R3.hdf5" ] || { echo "no $OPA/opacity_$R3.hdf5"; exit 1; }
    OUTF=$BASE/trans_$V/transmission_He_$R3.hdf5
    mkdir -p "$BASE/trans_$V"
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
    echo "variant $V: absorbers $OPA/opacity_$R3.hdf5"
    if [ -f "$OUTF" ]; then echo "$OUTF exists, skipped"
    else bin/transmission_He_frozen $RENDER "$OPA" "$OUTF.part" && mv "$OUTF.part" "$OUTF"; fi
    bin/transmission_He_frozen $RENDER "$OPA" mfp912
    bin/transmission_He_frozen $RENDER "$OPA" mfpE
    ;;
*)  echo "MODE=$MODE: p1280, cells, merge or trans"; exit 1 ;;
esac
echo "done $(date)"
