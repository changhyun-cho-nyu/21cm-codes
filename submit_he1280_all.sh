#!/bin/bash
# Submit every job that is still missing for the 1280^3 He J with evolving gas (user, 2026-12-24), each held by Slurm until
# the files it reads exist:
#   absorbers (run_he1280.sh: cells, merge) -> light paths (run_source_transmission.sh: n2, n4, recv) -> J, stars and AGN
#   (run_Jalpha_prod.sh), at the 24 full snapshots 48 .. 158, and the absorbers of 36 for the light path of 48.
# The job lines are the ones used so far. The cell jobs run two snapshots at a time, as before (they read the full snapshots).
#   bash submit_he1280_all.sh          # only shows what it would submit
#   bash submit_he1280_all.sh go       # submits
# It can be run again at any time: finished files and jobs still in the queue are skipped, so after a failed job (Slurm then
# cancels the jobs that wait for it) the same line submits what is missing. The job numbers are kept in $LOG.
# While jobs wait: no 'git pull' and no new compile of bin/*_tr_cell1280_evo, they use the code of the moment they start.
set -euo pipefail
cd "$(dirname "$0")"
GO=${1:-}; [ -z "$GO" ] || [ "$GO" = go ] || { echo "usage: bash $0 [go]"; exit 1; }
unset GAS CHECK REDO SNAP MODE RENDER LINE ONLY CODES_ONLY SFR_OUT REN_A REN_B MIN_FREE_GB SRC_TRANS_DIR J_OUT
ROOT=${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}
JDIR=${JDIR_1280:-/orcd/data/mvogelsb/005/Users/chcho/He1280/Jalpha_1280}
TAG=tr_cell1280_evo
LOG=logs/he1280_all_jobs.txt
MAXJOBS=500                                       # MaxSubmitJobs of the account, array tasks counted
SNAPS=(158 155 152 150 146 144 141 139 136 131 126 121 116 111 106 102 97 92 86 80 74 66 57 48 36)      # late to early
RENDS=(705 672 641 614 582 552 528 516 501 476 452 428 406 386 364 346 326 304 280 256 226 209 184 156 114)
die() { echo "ERROR: $*" >&2; exit 1; }

for f in run_he1280.sh run_source_transmission.sh run_Jalpha_prod.sh; do [ -f $f ] || die "missing $f"; done
for d in opacity/cells opacity/B1280 srctrans_evo trans_evo; do [ -d "$ROOT/$d/" ] || die "missing $ROOT/$d"; done
for b in He AGN; do [ -x bin/Jalpha_${b}_$TAG ] || die "missing bin/Jalpha_${b}_$TAG"; done
FULL=$(sed -n '/^FULL="/,/"$/p' run_source_transmission.sh | tr -d '"' | sed 's/^FULL=//')
[ "$(wc -w <<< "$FULL")" -eq 26 ] || die "FULL of run_source_transmission.sh not read"
mkdir -p logs; touch "$LOG"
if [ "$GO" = go ]; then                           # one submission at a time
    mkdir "$LOG.lock" 2>/dev/null || die "$LOG.lock exists: is this script already running? if not, rmdir it"
    trap 'rmdir "$LOG.lock"' EXIT
fi
QUEUE=$(squeue -h -u "$(id -un)" -o %F) || die "squeue failed"          # the numbers of the jobs in the queue
NQUEUE=$(squeue -h -r -u "$(id -un)" -o %i | wc -l | tr -d " ") || die "squeue failed"
# submitted by hand on 2026-12-24, before this script
JOBS="recv_641 34456818
J_705 34456789
$(cat "$LOG")"
NNEW=0; NTASKS=0; NEED=0                          # NEED: disk in GB

job_of() {                                        # number of the last job of key $1, if it is still in the queue
    local id; id=$(awk -v k="$1" '$1 == k {i = $2} END {print i}' <<< "$JOBS")
    if [ -n "$id" ] && grep -qxF -- "$id" <<< "$QUEUE"; then echo "$id"; fi
}
DEP=""
wait_for() {                                      # file $1 made by the job of key $2: nothing to wait for if it exists
    local id
    [ ! -s "$1" ] || return 0
    id=$(job_of "$2"); [ -n "$id" ] || die "$1 does not exist and no job makes it ($2)"
    case ":$DEP:" in *":$id:"*) ;; *) DEP=$DEP:$id ;; esac
}
submit() {                                        # key, tasks, GB, dependency type, VAR=value ... sbatch arguments
    local key=$1 n=$2 gb=$3 type=$4 id; shift 4
    local v=(); while [[ "$1" == [A-Z]*=* ]]; do v+=("$1"); shift; done
    local a=(--parsable --kill-on-invalid-dep=yes); [ -z "$DEP" ] || a+=("--dependency=$type$DEP")
    if [ "$GO" = go ]; then
        id=$(env "${v[@]}" sbatch "${a[@]}" "$@") || die "sbatch failed at $key; run the same line again later for the rest"
        id=${id%%;*}; [[ "$id" =~ ^[0-9]+$ ]] || die "no job number for $key: '$id'"
        echo "$key $id" >> "$LOG"
    else id="<$key>"; fi
    printf '%-10s %s  %s sbatch %s\n' "$key" "$id" "${v[*]}" "${a[*]:1} $*"
    JOBS="$JOBS
$key $id"; QUEUE="$QUEUE
$id"; NNEW=$((NNEW + 1)); NTASKS=$((NTASKS + n)); NEED=$((NEED + gb)); DEP=""
}

plan() {
local i S R S3 R3 T miss n lane=0 LANE1="" LANE2="" key need prev
# 1. absorbers
for i in "${!SNAPS[@]}"; do
    S=${SNAPS[$i]}; R=${RENDS[$i]}; S3=$(printf %03d $S); DEP=""
    if [ -s "$ROOT/opacity/B1280/opacity_$R.hdf5" ] || [ -n "$(job_of merge_$S)" ]; then continue; fi
    [ $S != 136 ] || die "the absorbers of 136 are missing (run_he1280.sh link136)"
    if [ -z "$(job_of cells_$S)" ]; then
        miss=""; n=0
        for T in $(seq 0 15); do
            [ -s "$ROOT/opacity/cells/opgrid_${S3}_$(printf %04d $T).hdf5" ] || { miss=$miss,$T; n=$((n + 1)); }
        done
        if [ $n -gt 0 ]; then
            if [ $((lane % 2)) = 0 ]; then prev=$LANE1; else prev=$LANE2; fi
            [ -z "$prev" ] || DEP=:$prev
            if [ $n = 16 ]; then submit cells_$S 16 290 afterany SNAP=$S MODE=cells --mem=64G --time=12:00:00 --array=0-15 run_he1280.sh
            else submit cells_$S $n $((n * 18)) afterany REDO=1 SNAP=$S MODE=cells --mem=64G --time=12:00:00 --array=${miss#,} run_he1280.sh; fi
        fi
    fi
    DEP=$(job_of cells_$S); [ -z "$DEP" ] || { if [ $((lane % 2)) = 0 ]; then LANE1=$DEP; else LANE2=$DEP; fi; lane=$((lane + 1)); DEP=:$DEP; }
    submit merge_$S 1 16 afterok SNAP=$S MODE=merge --mem=128G --time=6:00:00 run_he1280.sh
done
# 2. light paths and 3. J
for i in "${!SNAPS[@]}"; do
    S=${SNAPS[$i]}; R=${RENDS[$i]}; [ $S != 36 ] || continue
    if [ -s "$JDIR/Jalpha_He_${R}_${TAG}_src.hdf5" ] && [ -s "$JDIR/Jalpha_AGN_He_${R}_${TAG}_src.hdf5" ]; then continue; fi
    for key in n2 n4 recv; do
        DEP=""
        case $key in
            n2) T=$ROOT/srctrans_evo/srctrans_n2_$R.hdf5; n=202 ;;
            n4) T=$ROOT/srctrans_evo/srctrans_n4_$R.hdf5; n=114 ;;
            recv) T=$ROOT/trans_evo/transmission_He_$R.hdf5; n=2 ;;
        esac
        if [ -s "$T" ] || [ -n "$(job_of ${key}_$R)" ]; then continue; fi
        # its own gas and the gas on the path: the rule of run_source_transmission.sh, which checks the files again. recv also
        # waits for the first snapshot beyond: compute_transmission_He.c ends its path at the earliest gas it finds
        need=$(tr ' ' '\n' <<< "$FULL" | awk -F: -v r=$R -v l=$key '
            NF < 2 {next}
            $1 == r {zp = $2; f = l != "n4" ? (8/9) / (3/4) : (24/25) / (15/16); zm = (1 + $2) * f - 1; on = 1; print $1; next}
            on {if (l == "recv" || (zp + $2) / 2 < zm + 0.01) print $1; if ($2 > zm + 0.01) exit; zp = $2}')
        [ -n "$need" ] || die "render $R not in FULL"
        for R3 in $need; do
            for n2 in "${!RENDS[@]}"; do [ "${RENDS[$n2]}" != "$R3" ] || wait_for "$ROOT/opacity/B1280/opacity_$R3.hdf5" merge_${SNAPS[$n2]}; done
        done
        if [ $key = recv ]; then submit recv_$R 1 $n afterok RENDER=$R LINE=recv --mem=180G run_source_transmission.sh
        else submit ${key}_$R 1 $n afterok RENDER=$R LINE=$key run_source_transmission.sh; fi
    done
    [ -z "$(job_of J_$R)" ] || continue
    DEP=""
    wait_for "$ROOT/srctrans_evo/srctrans_n2_$R.hdf5" n2_$R
    wait_for "$ROOT/srctrans_evo/srctrans_n4_$R.hdf5" n4_$R
    wait_for "$ROOT/trans_evo/transmission_He_$R.hdf5" recv_$R
    submit J_$R 2 16 afterok RES=1280 BAND=He TR_TAG=$TAG ONLY=$R SRC_TRANS_DIR=$ROOT/srctrans_evo J_OUT=$JDIR \
        -p ou_mki --array=0-1 --ntasks=4 --cpus-per-task=4 --mem=360G --time=48:00:00 run_Jalpha_prod.sh
done
}

if [ "$GO" = go ]; then                           # the plan first: job limit and disk
    P=$(bash "./$(basename "$0")") || die "the plan failed: bash $0"
    read -r n gb free <<< "$(sed -n 's/^TOTAL .* \([0-9]*\) tasks .* \([0-9]*\) GB .* \([0-9]*\) GB free.*/\1 \2 \3/p' <<< "$P")"
    [ -n "$free" ] || die "the plan was not read"
    [ $((n + NQUEUE)) -le $MAXJOBS ] || die "$n new tasks and $NQUEUE in the queue: over the limit of $MAXJOBS"
    [ "$gb" -lt "$free" ] || die "$gb GB needed, $free GB free"
fi
plan
FREE=$(df -Pk "$ROOT/srctrans_evo/" | awk 'NR == 2 {print int($4 / 1048576)}')
echo "TOTAL $NNEW jobs, $NTASKS tasks ($NQUEUE already in the queue), at most $NEED GB of files, $FREE GB free"
[ "$GO" = go ] && echo "submitted; the job numbers are in $LOG" || echo "nothing submitted; to submit: bash $0 go"
