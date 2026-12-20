#!/bin/bash
#SBATCH --job-name=Jalpha
#SBATCH --output=logs/Jprod_%A_%a.out
#SBATCH --error=logs/Jprod_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --partition=orcd_ug_pi_mki_mvogelsb_all
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=FAIL
#
# Production J_alpha for the T_b snapshot lists, two codes per snapshot:
#   BAND=H : H stars + AGN-H   for the SNAPS of run_21cm.sh -> $J/Jalpha_H_NNN.hdf5, Jalpha_AGN_H_NNN.hdf5
#   BAND=He: He stars + AGN-He for the SNAPS of run_3cm.sh  -> $J/Jalpha_He_NNN[_TR_TAG].hdf5, Jalpha_AGN_He_...
# Uses the binaries of 'bash run_Jalpha_test.sh compile' (for He with absorption, compile there with
# TRANS_DIR/TR_TAG set). Outputs that exist are skipped; each is written as .part and renamed when the
# code succeeds, so a killed task never leaves a file that looks finished. From the repository directory:
#   1. bash run_Jalpha_prod.sh count                       # prints the sbatch line for the current BAND
#   2. mkdir -p logs && sbatch --array=0-<N-1>%10 run_Jalpha_prod.sh
#      (%10: at most 10 tasks at once; resubmitting the same line later redoes only the missing outputs)
#   3. bash run_Jalpha_prod.sh status                      # which outputs exist / are missing
#   ONLY="280" bash run_Jalpha_prod.sh count               # other snapshots than the list (export ONLY to sbatch too)
#   BAND, TR_TAG and J_OUT (output directory) can also be set in the environment (run_J_interp_test.sh does)
# Then set J_DIR=$J in run_21cm.sh (and run_3cm.sh, with its TR_TAG = the TR_TAG here).

#BAND=H                     # H or He
#TR_TAG=                    # BAND=He only: e.g. tr_sfmask (bin/Jalpha_He_<TR_TAG>); empty = no IGM absorption
BAND=${BAND:-He}
TR_TAG=${TR_TAG-tr_sfmask}

# RES (2026-12-16): grid of the J maps. 640 = production (defaults below). 1280 = the ren_1280 renders and the 1280^3
# SFR_eff of run_SFR_eff.sh; outputs go to their own directory (a 1280^3 file is 8.4 GB; 305 H snapshots x 2 codes = 5.1 TB,
# so scratch, not /orcd/data/mvogelsb/004). SFR_OUT, J_OUT, REN_A, REN_B, MIN_FREE_GB still override.
# BAND=He at 1280 (2026-12-17, the per-cell 1280 production of run_he1280.sh): the binaries of
# 'RES=1280 bash run_Jalpha_test.sh compile' (TR_TAG tr_cell1280: the 1280^3 He SFR_eff and the per-cell transmission
# compiled in), only at the renders of the He full snapshots, given in ONLY:
#   RES=1280 BAND=He TR_TAG=tr_cell1280 ONLY="501" bash run_Jalpha_prod.sh count
# CODES_ONLY (any RES): run only these codes of the band, e.g. CODES_ONLY=AGN_H (AGN J needs no SFR_eff). The task
# numbering follows the list, so use the same CODES_ONLY for count, status and sbatch (sbatch passes the environment).
#   RES=1280 BAND=H bash run_Jalpha_prod.sh count
#   RES=1280 BAND=H sbatch -p ou_mki --array=0-<N-1>%<k> --ntasks=5 --cpus-per-task=4 --mem=360G --time=48:00:00 run_Jalpha_prod.sh
#   (the layout of the 1280 test, job 32704730: 297-300 GB, 4.4-5.3 h per stellar H map)
# Source dimming of the He band (jalpha_dimming.h, 2026-12-20; JALPHA_NOTES 4.5): DIM_R0=<r0 in cMpc> with DIM_DIR=<directory
# of dimming_n2_NNN.hdf5 and dimming_n4_NNN.hdf5> (run_dimming.sh); the J files then end in _d<r0>. RES=1280 BAND=He needs
# DIM_R0 = a radius or none; RES=640 also needs DIM_DIR. One or two more boxes per rank: 'count' prints 4 ranks (1280^3,
# 360G) or 8 ranks (640^3). The gas-cell scripts read the dimmed files with TR_TAG=<tag>_d<r0>, e.g. tr_cell1280_d5.
GIVEN=""; for v in SFR_OUT J_OUT REN_A REN_B DIM_DIR HE1280_ROOT; do [ -z "${!v:-}" ] || GIVEN="$GIVEN $v"; done
RES=${RES:-640}
PROD_J=/orcd/data/mvogelsb/004/chcho/Jalpha
case $RES in
    640) ;;
    1280)
        if [ "$BAND" = He ]; then
            case ${TR_TAG:-} in tr_cell1280*) ;; *) echo "RES=1280 BAND=He: TR_TAG must be the 1280 one (tr_cell1280), got '${TR_TAG:-}'"; exit 1 ;; esac
            [ -n "${ONLY:-}" ] || { echo "RES=1280 BAND=He: give the renders of the He full snapshots in ONLY"; exit 1; }
            SFR_OUT=${SFR_OUT:-/orcd/data/mvogelsb/004/chcho/SFR_eff_1280}      # He only, finished there (2026-12-20)
            J_OUT=${J_OUT:-/orcd/data/mvogelsb/004/chcho/Jalpha_1280}
        fi
        R1280=/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL
        SFR_OUT=${SFR_OUT:-/orcd/scratch/orcd/003/chcho/SFR_eff_1280}
        J_OUT=${J_OUT:-/orcd/scratch/orcd/003/chcho/Jalpha_1280}
        REN_A=${REN_A:-$R1280/Flagship_new/postprocessing/ren_1280}
        REN_B=${REN_B:-$R1280/Flagship_below_z_4p75_new/postprocessing/ren_1280}
        MIN_FREE_GB=${MIN_FREE_GB:-20}
        [ "$(realpath -m "$J_OUT")" != "$(realpath -m "$PROD_J")" ] || { echo "RES=1280: J_OUT must not be the production $PROD_J"; exit 1; }
        ;;
    *) echo "RES must be 640 or 1280"; exit 1 ;;
esac

# SFR_OUT, REN_A, REN_B override the inputs (2026-12-11, 1280^3 J test: SFR_eff_1280 and ren_1280; the codes read the
# grid size from the input headers). Defaults = production. SFR_OUT reaches only the H stars code: bin/Jalpha_He reads
# its SFR directories fixed at compile time (compute_Jalpha_He.c), so BAND=He still uses the production SFR_eff.
# MIN_FREE_GB can be raised from the environment (a 1280^3 J file is ~8.4 GB).
OUT=${SFR_OUT:-/orcd/data/mvogelsb/004/chcho/SFR_eff}          # make_SFR_eff.py output
J=${J_OUT:-/orcd/data/mvogelsb/004/chcho/Jalpha}               # production output directory
R=${REN_A:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_640}
RB=${REN_B:-/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_below_z_4p75_new/postprocessing/ren_640}
SED=agn_sed_full.hdf5                                           # in the repository
MIN_FREE_GB=${MIN_FREE_GB:-5}                                   # each output is ~1.1 GB (640^3 float32)
CONDA_ENV=jupyter_env      # has hdf5plugin: its filter plugins let the C codes read the compressed renders

source ~/.bashrc
# module load ...        # <- the same modules as your usual J_alpha jobs (MPI, FFTW, HDF5)
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

case $BAND in
    H)  LIST=run_21cm.sh; CODES=(H AGN_H);   TR="" ;;
    He) LIST=run_3cm.sh;  CODES=(He AGN_He); TR=${TR_TAG:+_$TR_TAG} ;;
    *)  echo "BAND must be H or He"; exit 1 ;;
esac
DTAG=""; DR=${DIM_R0:-}
if [ "$BAND" = He ]; then
    [ "$RES" != 1280 ] || [ -n "${DIM_R0:-}" ] || { echo "RES=1280 BAND=He: set DIM_R0 (the dimming radius in cMpc, or none)"; exit 1; }
    if [ -n "${DIM_R0:-}" ] && [ "$DIM_R0" != none ]; then
        [[ $DIM_R0 =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "DIM_R0 must be a radius in cMpc or none (got $DIM_R0)"; exit 1; }
        DIM_R0=$(printf %g "$DIM_R0"); DR=$DIM_R0          # 5.0 -> 5: one file name per radius
        [ "$RES" = 1280 ] || [ -n "${DIM_DIR:-}" ] || { echo "RES=$RES with DIM_R0: set DIM_DIR (maps of the absorbers of TR_TAG=$TR_TAG)"; exit 1; }
        [ -n "$TR" ] || { echo "DIM_R0 needs the transmission (TR_TAG)"; exit 1; }
        export DIM_DIR=${DIM_DIR:-${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}/dimming} DIM_R0
        DTAG=_d$DIM_R0
    else unset DIM_DIR DIM_R0; fi
else unset DIM_DIR DIM_R0; fi
if [ -n "${CODES_ONLY:-}" ]; then
    seen=" "
    for c in $CODES_ONLY; do
        case " ${CODES[*]} " in *" $c "*) ;; *) echo "CODES_ONLY: $c is not a code of BAND=$BAND (${CODES[*]})"; exit 1 ;; esac
        case "$seen" in *" $c "*) echo "CODES_ONLY: $c given twice"; exit 1 ;; esac
        seen="$seen$c "
    done
    CODES=($CODES_ONLY)
fi
# the uncommented SNAPS=( ... ) block of the T_b script
SNAPS=($(sed -n '/^SNAPS=(/,/)/p' $LIST | sed 's/#.*//' | tr -d 'SNAPS=()'))
[ -n "${ONLY:-}" ] && SNAPS=($ONLY)   # ONLY="280": these snapshots instead of the list (e.g. a full-snapshot match)
NT=$(( ${#SNAPS[@]} * ${#CODES[@]} ))
outfile() {   # $1 snap, $2 code
    case $2 in
        H)      echo "$J/Jalpha_H_$1.hdf5" ;;
        AGN_H)  echo "$J/Jalpha_AGN_H_$1.hdf5" ;;
        He)     echo "$J/Jalpha_He_$1$TR$DTAG.hdf5" ;;
        AGN_He) echo "$J/Jalpha_AGN_He_$1$TR$DTAG.hdf5" ;;
    esac
}

if [ "$1" = "count" ] || [ "$1" = "status" ]; then
    echo "RES=$RES, BAND=$BAND${TR:+ ($TR_TAG)}, codes ${CODES[*]}${DTAG:+, source dimming r0 = $DR cMpc from $DIM_DIR}, -> $J: ${#SNAPS[@]} snapshots of $LIST (${SNAPS[0]} .. ${SNAPS[${#SNAPS[@]}-1]}) x ${#CODES[@]} codes = $NT tasks"
    if [ "$1" = "count" ]; then
        V="RES=$RES BAND=$BAND${TR:+ TR_TAG=$TR_TAG}${ONLY:+ ONLY=\"$ONLY\"}${CODES_ONLY:+ CODES_ONLY=\"$CODES_ONLY\"}${DR:+ DIM_R0=$DR}"
        for v in $GIVEN; do V="$V $v=${!v}"; done       # the paths that were set by hand: the job needs them too
        if [ "$RES" = 1280 ]; then
            echo "submit:  mkdir -p logs && $V sbatch -p ou_mki --array=0-$((NT - 1))%10 --ntasks=$([ -n "$DTAG" ] && echo 4 || echo 5) --cpus-per-task=4 --mem=360G --time=48:00:00 run_Jalpha_prod.sh"
        else
            echo "submit:  mkdir -p logs && $V sbatch --array=0-$((NT - 1))%10${DTAG:+ --ntasks=8} run_Jalpha_prod.sh"
        fi
        echo "disk:    ~$(( NT * (RES == 1280 ? 84 : 11) / 10 )) GB in $J;  $(df -h --output=avail "$(dirname "$J")" | tail -1 | tr -d ' ') free"
    else
        miss=0
        for ((i = 0; i < NT; i++)); do
            f=$(outfile ${SNAPS[$((i / ${#CODES[@]}))]} ${CODES[$((i % ${#CODES[@]}))]})
            [ -f "$f" ] || { echo "missing (task $i): $f"; miss=$((miss + 1)); }
        done
        echo "$((NT - miss)) of $NT outputs exist"
    fi
    exit 0
fi

[ -n "$SLURM_ARRAY_TASK_ID" ] || { echo "submit with sbatch --array (see 'bash $0 count')"; exit 1; }
i=$SLURM_ARRAY_TASK_ID
[ "$i" -lt "$NT" ] || { echo "task $i >= $NT tasks: nothing to do"; exit 0; }
SNAP=${SNAPS[$((i / ${#CODES[@]}))]}
CODE=${CODES[$((i % ${#CODES[@]}))]}
F=$(outfile $SNAP $CODE)
echo "task $i (RES=$RES): snap $SNAP, code $CODE -> $F, host $(hostname), $(date), commit $(git rev-parse --short HEAD)"
[ -f "$F" ] && { echo "exists, skipped"; exit 0; }

if [ -z "${HDF5_PLUGIN_PATH:-}" ]; then
    conda activate "$CONDA_ENV" 2>/dev/null || true
    HDF5_PLUGIN_PATH=$(python -c 'import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)' 2>/dev/null) || HDF5_PLUGIN_PATH=
fi
[ -n "$HDF5_PLUGIN_PATH" ] || { echo "HDF5_PLUGIN_PATH not set and hdf5plugin not found in $CONDA_ENV"; exit 1; }
export HDF5_PLUGIN_PATH
case $CODE in
    H) B=bin/Jalpha_H ;;  AGN_H) B=bin/Jalpha_AGN ;;  He) B=bin/Jalpha_He$TR ;;  AGN_He) B=bin/Jalpha_AGN$TR ;;
esac
[ -x "$B" ] || { echo "missing $B: run 'bash run_Jalpha_test.sh compile' first${TR:+ (with TRANS_DIR set and TR_TAG=$TR_TAG)}"; exit 1; }
if [ "$RES" = 1280 ] && [ "$CODE" = He ]; then   # the stars binary must read the 1280^3 He SFR_eff (compiled in)
    grep -qa "$OUT/He" "$B" || { echo "$B was not built with $OUT/He: RES=1280 bash run_Jalpha_test.sh compile"; exit 1; }
fi
if [ -n "$DTAG" ]; then                          # the dimming maps of this snapshot, and a binary that knows them
    for g in n2 n4; do
        [ -s "$DIM_DIR/dimming_${g}_$(printf %03d $SNAP).hdf5" ] || { echo "missing $DIM_DIR/dimming_${g}_$(printf %03d $SNAP).hdf5 (run_dimming.sh)"; exit 1; }
    done
    grep -qa DIM_R0 "$B" || { echo "$B was built before the source dimming: compile it again"; exit 1; }
fi
case $BAND in H) SFR_SUB="$OUT/H/All" ;; *) SFR_SUB="$OUT/He/StarFormationRate" ;; esac   # only the band's own SFR_eff
[ -f "$SED" ] || { echo "missing $SED"; exit 1; }
case $CODE in H|He) [ -d "$SFR_SUB" ] || { echo "check SED and OUT paths ($SFR_SUB)"; exit 1; } ;; esac   # the AGN codes read no SFR_eff
echo "inputs: SFR_eff $OUT, renders $R | $RB"
mkdir -p "$J"
FREE_GB=$(df --output=avail -BG "$J" | tail -1 | tr -dc '0-9')
[ "$FREE_GB" -ge "$MIN_FREE_GB" ] || { echo "only ${FREE_GB} GB free on $J"; exit 1; }

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
P="$F.part"; rm -f "$P"
case $CODE in
    H)      mpirun -np $SLURM_NTASKS -x HDF5_PLUGIN_PATH $B $SNAP "$OUT/H" "$OUT/H" "$P" ;;
    He)     mpirun -np $SLURM_NTASKS -x HDF5_PLUGIN_PATH $B $SNAP "$P" ;;
    AGN_H)  mpirun -np $SLURM_NTASKS -x HDF5_PLUGIN_PATH $B $SNAP "$R/LuminosityAGN" "$P" "$SED" "$RB/LuminosityAGN" LuminosityAGN H ;;
    AGN_He) mpirun -np $SLURM_NTASKS -x HDF5_PLUGIN_PATH $B $SNAP "$R/LuminosityAGN" "$P" "$SED" "$RB/LuminosityAGN" LuminosityAGN He ;;
esac
mv "$P" "$F"
echo "done $(date)"
