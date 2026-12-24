#!/bin/bash
#SBATCH --job-name=srcTr
#SBATCH --output=logs/srcTr_%j.out
#SBATCH --error=logs/srcTr_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=140G
#SBATCH --time=2-00:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Light left of every source voxel after the distance R through the gas around it, absorbed by Lumina's rule (B1280: only
# star-forming cells are transparent), for the He-band J codes (compute_source_transmission.c, JALPHA_NOTES 4.5).
#   RENDER=501 LINE=n2 sbatch run_source_transmission.sh      # the n = 2 line:     45 radii to 576 cMpc, ~190 GB
#   RENDER=501 LINE=n4 sbatch run_source_transmission.sh      # the lines n >= 4:   26 radii to  ~80 cMpc, ~110 GB
# -> $ROOT/srctrans_evo/srctrans_{n2,n4}_NNN.hdf5: the gas evolves along the path (user, 2026-12-22), at every distance the full
#    snapshot nearest in redshift, as in the paper. All the absorber files it needs must exist (checked below).
#   RENDER=501 LINE=recv sbatch --mem=180G run_source_transmission.sh      # the same from the receivers' side, for the check in
#    the J codes: compute_transmission_He.c (the paper's code, unchanged) -> $ROOT/trans_evo/transmission_He_NNN.hdf5, ~2 GB
#   GAS=frozen: the gas of the render itself along the whole path -> $ROOT/srctrans/ (render 501, 2026-12-20)
#   CHECK=2: compute 2 blocks of 64 planes again and compare every value with the existing file; writes nothing
# Compiled in the job, for its node. The modules come from ~/.bashrc.

ROOT=${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}
case ${RENDER:-} in [0-9]*) ;; *) echo "ERROR: set RENDER (e.g. 501)"; exit 1 ;; esac
case ${LINE:-} in n2) NEED=250 ;; n4) NEED=150 ;; recv) NEED=10 ;; *) echo "ERROR: set LINE=n2, n4 or recv"; exit 1 ;; esac
RENDER=$(printf %03d "$((10#$RENDER))")
B1280=$ROOT/opacity/B1280
OPA=$B1280/opacity_$RENDER.hdf5
case ${GAS:=evolving} in evolving) DIR=$ROOT/srctrans_evo ;; frozen) DIR=$ROOT/srctrans ;; *) echo "ERROR: GAS=evolving or frozen"; exit 1 ;; esac
OUT=$DIR/srctrans_${LINE}_$RENDER.hdf5
CHECK=${CHECK:-0}
if [ $LINE = recv ]; then
    [ $GAS = evolving ] && [ "$CHECK" = 0 ] || { echo "ERROR: LINE=recv is for the evolving gas, without CHECK"; exit 1; }
    DIR=$ROOT/trans_evo; OUT=$DIR/transmission_He_$RENDER.hdf5
fi
# render:redshift of the full snapshots, late to early; the last one (full snapshot 24, no render at its redshift) only marks
# where the gas of render 114 ends on the path of 156
FULL="705:2.998 672:3.126 641:3.250 614:3.365 582:3.50 552:3.63 528:3.75 516:3.86 501:4.004 476:4.25 452:4.50 428:4.75 406:5.00
 386:5.23 364:5.50 346:5.73 326:5.99 304:6.29 280:6.63 256:6.99 226:7.46 209:8.00 184:8.90 156:10.01 114:11.93 snap24:15.02"

source ~/.bashrc
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "submit with sbatch (see the header)"; exit 1; }
[ -s "$OPA" ] || { echo "ERROR: missing $OPA"; exit 1; }
EARLIER=()
if [ $GAS = evolving ]; then                     # the snapshots up to the farthest redshift of the line, and the next one
    while read -r R USED; do
        F=$B1280/opacity_$R.hdf5
        if [ -s "$F" ]; then EARLIER+=("$F")
        elif [ $USED = no ]; then EARLIER+=("z=$(tr ' ' '\n' <<< "$FULL" | awk -F: -v r=$R '$1 == r {print $2}')")
        else echo "ERROR: missing $F (gas on the path)"; exit 1; fi
    done < <(tr ' ' '\n' <<< "$FULL" | awk -F: -v r=$((10#$RENDER)) -v l=$LINE '
        NF < 2 {next}
        $1 == r {zp = $2; f = l != "n4" ? (8/9) / (3/4) : (24/25) / (15/16); zm = (1 + $2) * f - 1; on = 1; next}
        on {print $1, ((zp + $2) / 2 < zm + 0.01 ? "yes" : "no"); if ($2 > zm + 0.01) exit; zp = $2}')
    [ ${#EARLIER[@]} -gt 0 ] || { echo "ERROR: render $RENDER is not a full snapshot with earlier gas"; exit 1; }
fi
if [ "$CHECK" -gt 0 ]; then [ -s "$OUT" ] || { echo "ERROR: CHECK: no $OUT"; exit 1; }; NEED=0
else [ ! -e "$OUT" ] || { echo "ERROR: $OUT exists"; exit 1; }; fi
mkdir -p bin "$DIR"
FREE=$(df -BG --output=avail "$DIR" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge $NEED ] || { echo "ERROR: only $FREE GB free, $NEED GB needed"; exit 1; }
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=spread OMP_PLACES=cores
echo "render $RENDER, $LINE, $GAS gas, CHECK=$CHECK, host $(hostname), $(date), commit $(git rev-parse --short HEAD), $FREE GB free"

H=$(dirname "$(dirname "$(command -v h5pcc || command -v h5cc)")")
[ -f "$H/include/hdf5.h" ] || { echo "ERROR: hdf5.h not found (module hdf5 not loaded?)"; exit 1; }
L=""; for l in "$H/lib" "$H/lib64"; do [ -d "$l" ] && L="$L -L$l -Wl,-rpath,$l"; done
B=bin/source_transmission_$SLURM_JOB_ID
if [ $LINE = recv ]; then                        # it finds the absorber files itself, all those it needs were checked above
    mpicc -O3 -march=native -fopenmp -I"$H/include" -DLLS_A=0 compute_transmission_He.c -o $B $L -lhdf5 -lm
    $B $((10#$RENDER)) "$B1280" "$OUT.part"
    mv "$OUT.part" "$OUT"; ls -l "$OUT"; echo "done $(date)"; exit 0
fi
mpicc -O3 -march=native -fopenmp -I"$H/include" compute_source_transmission.c -o $B $L -lhdf5 -lm
CHECK=$CHECK $B "$OPA" $LINE "$OUT" "${EARLIER[@]}"
ls -l "$OUT"
echo "done $(date)"
