#!/bin/bash
# Submit the 1280^3 gas-cell 3.46 cm maps of all 25 full snapshots (user, 2026-12-24), each held by Slurm until its J exists:
#   scan (run_cells_Tb.sh: 2 tasks, every gas cell once) -> merge (run_cells_merge.sh: all-gas map and the 1+delta < 3, 10,
#   30, 100 maps). J: the 1280^3 He J with evolving gas (submit_he1280_all.sh), stars + AGN; J = 0 at snapshot 36.
# Snapshot 158 comes first. The merge has not been run at 1280^3 before, so the other merges wait for the merge of 158; the
# other scans do not wait for it.
#   bash submit_cells1280_all.sh          # only shows what it would submit
#   bash submit_cells1280_all.sh go       # submits
# It can be run again at any time: finished files and jobs still in the queue are skipped, so after a failed job (Slurm then
# cancels the jobs that wait for it) the same line submits what is missing. The job numbers are kept in $LOG.
# While jobs wait: no 'git pull' that changes test_cells_Tb.py or the files it imports, they use the code of the moment they start.
# Per snapshot: scan 2 tasks of 32 cores, 2-3 h (136 was killed at 250 GB and ran at 360 GB), 185 GB of files; merge 95 GB.
set -euo pipefail
cd "$(dirname "$0")"
GO=${1:-}; [ -z "$GO" ] || [ "$GO" = go ] || { echo "usage: bash $0 [go]"; exit 1; }
# settings of the job scripts that must not come from the shell
unset RES LINE RUN SNAP RSNAP JSNAP JDIR TR_TAG OUT_DIR NTASK WORKERS CHUNK GRIDS NCUBE IGM_CUTS J_RES MAX_DZ RSNAP_B JSNAP_B HE1280_ROOT
ROOT=${CELLS_ROOT:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
JD=$ROOT/Jalpha_1280
TAG=tr_cell1280_evo_src
LOG=logs/cells1280_all_jobs.txt
JLOG=logs/he1280_all_jobs.txt                     # the J jobs: lines "J_<render> <job>"
MAXJOBS=500                                       # MaxSubmitJobs of the account, array tasks counted
SNAPS=(158 155 152 150 146 144 141 139 136 131 126 121 116 111 106 102 97 92 86 80 74 66 57 48 36)      # late to early
RENDS=(705 672 641 614 582 552 528 516 501 476 452 428 406 386 364 346 326 304 280 256 226 209 184 156 114)
die() { echo "ERROR: $*" >&2; exit 1; }

for f in run_cells_Tb.sh run_cells_merge.sh test_cells_Tb.py "$JLOG"; do [ -f "$f" ] || die "missing $f"; done
[ -d "$JD/" ] || die "missing $JD"
touch "$LOG"
if [ "$GO" = go ]; then                           # one submission at a time
    mkdir "$LOG.lock" 2>/dev/null || die "$LOG.lock exists: is this script already running? if not, rmdir it"
    trap 'rmdir "$LOG.lock"' EXIT
fi
QUEUE=$(squeue -h -u "$(id -un)" -o %F) || die "squeue failed"          # the numbers of the jobs in the queue
NQUEUE=$(squeue -h -r -u "$(id -un)" -o %i | wc -l | tr -d " ") || die "squeue failed"
# J_705 was submitted by hand; only the J lines of $JLOG: its merge_<SNAP> are the merges of the absorbers
JOBS="J_705 34456789
$(grep '^J_' "$JLOG"; cat "$LOG")"
NNEW=0; NTASKS=0; NEED=0; WAITJ=""                # NEED: disk in GB

job_of() {                                        # number of the last job of key $1, if it is still in the queue
    local id; id=$(awk -v k="$1" '$1 == k {i = $2} END {print i}' <<< "$JOBS")
    if [ -n "$id" ] && grep -qxF -- "$id" <<< "$QUEUE"; then echo "$id"; fi
}
DEP=""
submit() {                                        # key, tasks, GB, VAR=value ... sbatch arguments (waits for the jobs in DEP)
    local key=$1 n=$2 gb=$3 id; shift 3
    local v=(); while [[ "$1" == [A-Z]*=* ]]; do v+=("$1"); shift; done
    local a=(--parsable --kill-on-invalid-dep=yes); [ -z "$DEP" ] || a+=("--dependency=afterok$DEP")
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
local i S R S3 O V T id n first
for i in "${!SNAPS[@]}"; do
    S=${SNAPS[$i]}; R=${RENDS[$i]}; S3=$(printf %03d "$S"); O=$ROOT/cells_$S; DEP=""
    V=(RES=1280 RUN=below SNAP=$S RSNAP=$R TR_TAG=$TAG JDIR=$JD OUT_DIR=$O NTASK=2)
    [ "$S" -gt 121 ] || V[1]=RUN=above
    [ "$S" != 36 ] || V+=(JSNAP=none)
    [ -z "$(job_of merge_$S)" ] || continue
    # the merge writes RIN_cell_igm100 last; a file that is there without a merge in the queue may still be cut off: h5py
    # writes it in place, so the log of the merge decides (its last line is "done")
    if merged "$S"; then continue; fi
    # scan
    if [ -z "$(job_of scan_$S)" ]; then
        n=0
        for T in 000 001; do [ -s "$O/scan_He_${S3}_$T.hdf5" ] || n=$((n + 1)); done
        if [ $n -gt 0 ]; then
            if [ "$S" != 36 ]; then
                id=$(job_of J_$R)
                if [ -n "$id" ]; then DEP=:$id       # also when the J files are there: the job may still write them
                elif [ ! -s "$JD/Jalpha_He_${R}_$TAG.hdf5" ] || [ ! -s "$JD/Jalpha_AGN_He_${R}_$TAG.hdf5" ]; then
                    WAITJ="$WAITJ $S"; continue      # no J and no job that makes it: the rest is still submitted
                fi
            fi
            submit scan_$S 2 $((n * 93)) "${V[@]}" -p ou_mki --array=0-1 --cpus-per-task=32 --mem=360G --time=24:00:00 run_cells_Tb.sh
        fi
    fi
    # merge
    id=$(job_of scan_$S); DEP=${id:+:$id}
    if [ "$S" != 158 ]; then
        first=$(job_of merge_158)
        if [ -n "$first" ]; then DEP=$DEP:$first
        elif ! merged 158; then echo "merge_$S: not now, the merge of 158 is neither done nor in the queue"; DEP=""; continue; fi
    fi
    submit merge_$S 1 95 "${V[@]}" -p ou_mki --mem=360G --time=24:00:00 run_cells_merge.sh
done
}
merged() {                                        # snapshot $1: the merge finished ("done" in the log of its last job) and its 6 maps exist
    local s id f
    s=$(printf %03d "$1"); id=$(awk -v k="merge_$1" '$1 == k {i = $2} END {print i}' <<< "$JOBS")
    [ -n "$id" ] && [ -f "logs/cellMerge_$id.out" ] && tail -n 1 "logs/cellMerge_$id.out" | grep -q '^done ' || return 1
    for f in cellmap RIN_cell RIN_cell_igm3 RIN_cell_igm10 RIN_cell_igm30 RIN_cell_igm100; do
        [ -s "$ROOT/cells_$1/${f}_He_$s.hdf5" ] || return 1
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
FREE=$(df -Pk "$ROOT/" | awk 'NR == 2 {print int($4 / 1048576)}')
[ -z "$WAITJ" ] || echo "NOT submitted, no J and no J job in the queue:$WAITJ (first: bash submit_he1280_all.sh go)"
echo "TOTAL $NNEW jobs, $NTASKS tasks ($NQUEUE already in the queue), at most $NEED GB of files, $FREE GB free"
[ "$GO" = go ] && echo "submitted; the job numbers are in $LOG" || echo "nothing submitted; to submit: bash $0 go"
