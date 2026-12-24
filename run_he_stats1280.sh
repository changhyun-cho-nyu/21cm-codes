#!/bin/bash
#SBATCH --job-name=heStat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Every 3.46 cm statistic from the 1280^3 gas-cell maps (user, 2026-12-24): the programs, estimators, bins and file names of
# the 640^3 statistics, one directory per 640^3 one under $ROOT, so that the notebooks only change the path. Submitted by
# submit_he_stats1280.sh. A finished output is skipped, so a job can be submitted again.
#   STEP=stats SNAP=   (one full snapshot; needs cells_SNAP/ of run_cells_merge.sh)
#       cell_ps/PS_{cell,prod}_He_NNN.out            power spectra                         (run_ps_cell.sh)
#       cells_SNAP/cellrho_NNN.hdf5, cell_ps/PS_cell_delta_NNN.out   gas-cell density      (run_cell_density.sh)
#       cross_he/cross_{cell,prod}_He_NNN.npz        x (x_HeIII, x_HeII, render density)   (run_cross_he.sh)
#       cross_he_rho/cross_{cellHe_rho,rho_render}_NNN.npz                                 (run_cross_he_rho.sh)
#       cross_he_igm/cross_x_rho_NNN.npz, cross_igm_<map>_NNN.npz                          (run_cross_he_igm.sh)
#       VID/He_cell/VID_He_NNN{,_stats}.csv; snapshot 116 also VID/subbox/He_116_1280/     (run_vid.sh, run_subbox_vid.sh)
#       summary/cells_summary_NNN.csv                whole-box means                       (cell_test_summary.csv)
#   STEP=null_scan SNAP=  (array 0-1)  null_igm/null_NNN_TTT.hdf5, 50 GB each              (run_null_igm.sh)
#   STEP=null_cross SNAP=  null_igm/nullmap_NNN.hdf5, cross_he_igm/cross_igm_null_*_NNN.npz    (run_null_igm_cross.sh)
#   STEP=dens SNAP=  (array 0-3, 8 of the 32 row blocks each)  dens_He/dens_He_NNN_TTT.npz (run_dens_cells.sh)
#   STEP=bispec SNAP=  (array 0-4; tasks 0-3 k1 = k2, task 4 k2 = 2 k1)  bispec/He/        (run_bispec.sh FIELD=He)
#   STEP=table   VID/He_cell/stats_He.csv, the tables of the cross-spectra and the null test, the merge of dens_He, summary
# Every map must be 1280^3; the table step compares the whole-box mean of dens_He with that of the maps (same J, same cells).
ROOT=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
R=${REN_BASE:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL}
LUM=${LUM_BASE:-/orcd/data/mvogelsb/005/Lumina}
JDIR=${JDIR:-$ROOT/Jalpha_1280}
TR_TAG=${TR_TAG:-tr_cell1280_evo_src}
N=${GRID:-1280}
BOX=338300
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
CHUNK=${CHUNK:-20000000}
IGM="dTb_cell dTb_cell_igm_lt100 dTb_cell_igm_lt30 dTb_cell_igm_lt10 dTb_cell_igm_lt3"
NULLS="null_all null_lt100 null_lt30 null_lt10 null_lt3"
PAIRS="36:114 48:156 57:184 66:209 74:226 80:256 86:280 92:304 97:326 102:346 106:364 111:386 116:406 121:428 126:452 131:476
    136:501 139:516 141:528 144:552 146:582 150:614 152:641 155:672 158:705"      # full snapshot : render

[ -n "${SKIP_ENV:-}" ] || { source ~/.bashrc; conda activate jupyter_env; }
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f cross_spectrum.py ] && [ -f cells1280_summary.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
: "${STEP:?set STEP}"
T=${SLURM_ARRAY_TASK_ID:-0}
echo "$STEP ${SNAP:-} task $T, $(date), host $(hostname), commit $(git rev-parse --short HEAD 2>/dev/null)"
if [ "$STEP" != table ]; then
    RS=""; for x in $PAIRS; do [ "${x%:*}" != "${SNAP:?set SNAP}" ] || RS=${x#*:}; done; [ -n "$RS" ] || { echo "ERROR: SNAP=$SNAP is not one of the 25 full snapshots"; exit 1; }
    S=$(printf %03d "$SNAP"); C=$ROOT/cells_$SNAP
    if [ "$RS" -le 428 ]; then REN=$R/Flagship_new/postprocessing/ren_$N; SD=$LUM/Lumina_above_z_4p75/snapshots
    else REN=$R/Flagship_below_z_4p75_new/postprocessing/ren_$N; SD=$LUM/Lumina_below_z_4p75/snapshots; fi
fi
field() { local p="$REN/$1/$1_$RS.hdf5"; if [ -f "$p" ]; then echo "$p:$1"; else echo "$REN/All/All_$RS.hdf5:$1"; fi; }
run() { echo; echo "===== $*"; "$@"; }
ps() {      # output, then the arguments of ps_from_map.py
    local o=$1; shift; [ -s "$o" ] && { echo "$(basename "$o") exists"; return; }
    run python -u ps_from_map.py "$@" --out "$o.part"; mv "$o.part" "$o"
}
cross() {   # output, A, B ...
    local o=$1 a=$2 b=() x; shift 2; [ -s "$o" ] && { echo "$(basename "$o") exists"; return; }
    for x in "$@"; do b+=(--b "$x"); done
    run python -u cross_spectrum.py --a "$a" "${b[@]}" --box $BOX --out "$o.part.npz"; mv "$o.part.npz" "$o"
}
grid() {    # every dataset <file> <names> must be N^3
    python - "$N" "$@" <<'PY'
import sys, h5py
n, fn = int(sys.argv[1]), sys.argv[2]
with h5py.File(fn, "r") as f:
    bad = [k for k in sys.argv[3:] if k not in f or f[k].shape != (n,) * 3]
sys.exit(f"ERROR: {fn}: {bad} missing or not {n}^3" if bad else 0)
PY
}

case $STEP in
stats)
    MAP=$C/RIN_cell_He_$S.hdf5; CM=$C/cellmap_He_$S.hdf5; RHO=$C/cellrho_$S.hdf5
    grid "$MAP" rin; grid "$CM" $IGM dTb_production
    mkdir -p "$ROOT"/{cell_ps,cross_he,cross_he_rho,cross_he_igm,VID/He_cell,VID/subbox,summary}
    [ -s "$ROOT/summary/cells_summary_$S.csv" ] || \
        run python -u cells1280_summary.py row --dir "$C" --snap "$SNAP" --ntask "${NTASK_SCAN:-2}" --out "$ROOT/summary"
    ps "$ROOT/cell_ps/PS_cell_He_$S.out" --map "$MAP"
    ps "$ROOT/cell_ps/PS_prod_He_$S.out" --map "$CM" --dset dTb_production
    [ -s "$RHO" ] || run python -u cell_density_map.py --scandir "$C" --snap "$SNAP" --ntask "${NTASK_SCAN:-2}" --out "$RHO"
    grid "$RHO" rho
    ps "$ROOT/cell_ps/PS_cell_delta_$S.out" --map "$RHO" --dset rho --overdensity
    run python -u make_vid.py vid --line He --cell-root "$ROOT" --cell-glob "cells_$SNAP" --out "$ROOT/VID/He_cell" --grid "$N"
    if [ "$SNAP" = 116 ] && [ ! -s "$ROOT/VID/subbox/He_116_$N/stats.csv" ]; then
        run python -u make_subbox_vid.py --line He --snap 116 --cell-root "$ROOT" --cell-glob cells_116 --ref "$ROOT/VID/He_cell" \
            --out "$ROOT/VID/subbox"
    fi
    X3=$(field HeIII_VolumeFraction); X2=$(field HeII_VolumeFraction); DEN=$(field Density)
    cross "$ROOT/cross_he/cross_cell_He_$S.npz" "$MAP:rin" "$X3" "$X2" "$DEN"
    cross "$ROOT/cross_he/cross_prod_He_$S.npz" "$CM:dTb_production" "$X3" "$X2" "$DEN"
    cross "$ROOT/cross_he_rho/cross_cellHe_rho_$S.npz" "$MAP:rin" "$RHO:rho" "$DEN"
    cross "$ROOT/cross_he_rho/cross_rho_render_$S.npz" "$RHO:rho" "$DEN"
    cross "$ROOT/cross_he_igm/cross_x_rho_$S.npz" "$X3" "$RHO:rho"
    for m in $IGM; do cross "$ROOT/cross_he_igm/cross_igm_${m}_$S.npz" "$CM:$m" "$X3" "$RHO:rho"; done ;;
null_scan)
    NT=${SLURM_ARRAY_TASK_COUNT:-1}; [ "$NT" = "${NTASK_NULL:-2}" ] || { echo "ERROR: array of $NT, need ${NTASK_NULL:-2}"; exit 1; }
    run python -u null_igm_map.py scan --snapdir "$SD" --snap "$SNAP" --render "$REN" --render-snap "$RS" --out "$ROOT/null_igm" \
        --task "$T" --ntask "$NT" --workers "$WORKERS" --chunk "$CHUNK" ;;
null_cross)
    RHO=$C/cellrho_$S.hdf5; NM=$ROOT/null_igm/nullmap_$S.hdf5
    [ -s "$NM" ] || run python -u null_igm_map.py merge --snap "$SNAP" --out "$ROOT/null_igm" --ntask "${NTASK_NULL:-2}" --cellrho "$RHO"
    grid "$NM" $NULLS; grid "$RHO" rho
    for m in $NULLS; do cross "$ROOT/cross_he_igm/cross_igm_${m}_$S.npz" "$NM:$m" "$(field HeIII_VolumeFraction)" "$RHO:rho"; done ;;
dens)
    NB=32; NT=${SLURM_ARRAY_TASK_COUNT:-1}; [ $((NB % NT)) = 0 ] || { echo "ERROR: $NB row blocks in an array of $NT"; exit 1; }
    J1=$JDIR/Jalpha_He_${RS}_$TR_TAG.hdf5; J2=$JDIR/Jalpha_AGN_He_${RS}_$TR_TAG.hdf5
    for f in "$J1" "$J2"; do [ -s "$f" ] || { echo "ERROR: missing $f"; exit 1; }; done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    pids=(); mkdir -p "$ROOT/dens_He"
    for b in $(seq $((T * NB / NT)) $(((T + 1) * NB / NT - 1))); do
        python -u dens_cells_He.py scan --snapdir "$SD" --snap "$SNAP" --J "$J1" --J "$J2" --render "$REN" --render-snap "$RS" \
            --max-dz 1e-4 --out "$ROOT/dens_He" --task "$b" --ntask $NB > "logs/heStat_dens_${SNAP}_$b.out" 2>&1 & pids+=($!)
    done
    bad=0; for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
    [ $bad = 0 ] || { echo "ERROR: $bad of ${#pids[@]} row blocks failed, see logs/heStat_dens_${SNAP}_*.out"; exit 1; } ;;
bispec)
    grid "$C/RIN_cell_He_$S.hdf5" rin
    ARG=(--field He --snaps "$SNAP" --cell-root "$ROOT" --cell-glob "cells_$SNAP" --grid "$N" --out "$ROOT/bispec" --num-th 1)
    if [ "$T" -lt 4 ]; then      # the k1 of the figure first
        run python -u bispec_maps.py run --config iso --k1 0.1 0.2 0.4 1.2 0.07 0.1035 0.2956 0.5912 1.5 1.774 --task "$T" --ntask 4 "${ARG[@]}"
    else run python -u bispec_maps.py run --config gen --k1 0.3 0.4434 --k2 0.6 0.8868 "${ARG[@]}"; fi ;;
table)
    rm -f "$ROOT/summary/tables_done"
    run python -u cells1280_summary.py table --out "$ROOT/summary"
    run python -u make_vid.py table --line He --out "$ROOT/VID/He_cell"
    run python -u igm_cross_summary.py --dir "$ROOT/cross_he_igm"
    run python -u igm_cross_summary.py --dir "$ROOT/cross_he_igm" --null
    for s in ${DENS_SNAPS:-116 136 158}; do run python -u dens_cells_He.py merge --snap "$s" --out "$ROOT/dens_He" --ntask 32; done
    run python - "$ROOT" ${DENS_SNAPS:-116 136 158} <<'PY'
import csv, sys
root, snaps = sys.argv[1], [int(s) for s in sys.argv[2:]]
m = {int(r["snap"]): float(r["cell_uK"]) for r in csv.DictReader(open(f"{root}/summary/cells1280_summary.csv"))}
bad = 0
for s in snaps:
    d = float(next(csv.reader(open(f"{root}/dens_He/dens_He_{s:03d}.csv")))[3])
    ok = abs(d / m[s] - 1) < 1e-5
    bad += not ok
    print(f"snapshot {s}: <dT_b> by density {d:.6e}, maps {m[s]:.6e} uK: {'same' if ok else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
PY
    date > "$ROOT/summary/tables_done" ;;          # last: every table is written and checked
*) echo "ERROR: STEP=$STEP"; exit 1 ;;
esac
echo "done $(date)"
