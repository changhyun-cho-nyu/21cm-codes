#!/bin/bash
# Submit the last two pieces of the 1280^3 He production (run_he_last1280.sh; user, 2026-12-24), each held by Slurm until the
# files it reads exist:
#   cone     final 3.46 cm light cone with the 1280^3 J                       after the J of all 24 snapshots
#   R        J of the 13 metallicities relative to the production mix         after the J of all 24 snapshots
#   box_S    24 snapshots 48 ... 158 (2 tasks of 32 cores)                    after R and the gas-cell scan of S
#   table    metallicity table                                                after every box_S
#   bash submit_he_last1280.sh          # only shows what it would submit
#   bash submit_he_last1280.sh go       # submits (51 tasks; the account may have 500 in the queue)
# It can be run at any time: finished files and jobs still in the queue (found by their name, hl_<key>) are skipped.
# While jobs wait: no 'git pull' that changes metallicity_global.py, make_lightcone_tb.py or the files they import.
set -euo pipefail
cd "$(dirname "$0")"
GO=${1:-}; [ -z "$GO" ] || [ "$GO" = go ] || { echo "usage: bash $0 [go]"; exit 1; }
unset STEP SNAP WORKERS CHUNK TABLE_SNAPS BPASS JLOGS DATA LUM_BASE SKIP_ENV
export HE1280_NEW=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
ROOT=$HE1280_NEW
O=$ROOT/metallicity
TAG=tr_cell1280_evo_src
LOG=logs/he_last1280_jobs.txt
CLOG=logs/cells1280_all_jobs.txt                  # the maps: lines "scan_<snapshot> <job>", "merge_<snapshot> <job>"
JLOG=logs/he1280_all_jobs.txt                     # the J: lines "J_<render> <job>"
MAXJOBS=${MAXJOBS:-500}
SNAPS=(158 155 152 150 146 144 141 139 136 131 126 121 116 111 106 102 97 92 86 80 74 66 57 48)
RENDS=(705 672 641 614 582 552 528 516 501 476 452 428 406 386 364 346 326 304 280 256 226 209 184 156)
die() { echo "ERROR: $*" >&2; exit 1; }
for f in run_he_last1280.sh metallicity_global.py make_lightcone_tb.py "$CLOG" "$JLOG"; do [ -f "$f" ] || die "missing $f"; done
grep -q light_left_near metallicity_global.py || die "metallicity_global.py is an old version"
[ -d "$ROOT/Jalpha_1280" ] || die "missing $ROOT/Jalpha_1280"
if [ "$GO" = go ]; then                           # one submission at a time
    mkdir "$LOG.lock" 2>/dev/null || die "$LOG.lock exists: is this script already running? if not, rmdir it"
    trap 'rmdir "$LOG.lock"' EXIT
    touch "$LOG"
fi
QUEUE=$(squeue -h -u "$(id -un)" -o "%F %j" | sort -u) || die "squeue failed"      # number and name of the jobs in the queue
NQUEUE=$(squeue -h -r -u "$(id -un)" -o %i | wc -l | tr -d " ") || die "squeue failed"
JOBS="J_705 34456789
$(cat "$JLOG" "$CLOG")"                           # J_705 was submitted by hand
NNEW=0; NTASKS=0; LEFT=""; DEP=""

in_queue() { awk -v k="hl_$1" '$2 == k {i = $1} END {print i}' <<< "$QUEUE"; }              # number of our job <key>, or nothing
other() {                                         # number of the last job of key $1 of the two lists, if it is still in the queue
    local id; id=$(awk -v k="$1" '$1 == k {i = $2} END {print i}' <<< "$JOBS")
    [ -z "$id" ] || awk -v i="$id" '$1 == i {print i; exit}' <<< "$QUEUE"
}
have() { local f; for f in "$@"; do [ -s "$f" ] || return 1; done; }                        # all these files exist
submit() {                                        # key, tasks, VAR=value ... sbatch arguments (waits for the jobs in DEP)
    local key=$1 n=$2 id t; shift 2
    if [ $((NQUEUE + NTASKS + n)) -gt "$MAXJOBS" ]; then LEFT="$LEFT $key"; DEP=""; return 1; fi
    local v=(); while [[ "${1:-}" == [A-Z]*=* ]]; do v+=("$1"); shift; done
    local a=(--parsable --kill-on-invalid-dep=yes "--job-name=hl_$key" -p ou_mki); [ -z "$DEP" ] || a+=("--dependency=afterok$DEP")
    if [ "$GO" = go ]; then
        if ! id=$(env "${v[@]}" sbatch "${a[@]}" "$@" run_he_last1280.sh); then
            # Slurm may have taken the job although the answer did not come back: look for its name
            id=""; for t in 1 2 3; do sleep "${WAIT_S:-20}"; id=$(squeue -h -u "$(id -un)" -n "hl_$key" -o %F | sort -u | tail -n 1) || id=""
                [ -z "$id" ] || break; done
            [ -n "$id" ] || die "sbatch failed at $key and no such job is in the queue; run the same line again"
            echo "  (no answer from Slurm, but $key is in the queue: $id)"
        fi
        id=${id%%;*}; [[ "$id" =~ ^[0-9]+$ ]] || die "no job number for $key: '$id'"
        echo "$key $id" >> "$LOG"
    else id="<$key>"; fi
    printf '%-8s %-9s %s %s\n' "$key" "$id" "${v[*]}" "${a[*]:3} $*"
    QUEUE="$QUEUE
$id hl_$key"; NNEW=$((NNEW + 1)); NTASKS=$((NTASKS + n)); DEP=""
}

# the J of the 24 snapshots: each one finished or in the queue
JDEP=""; MISS=""
for r in "${RENDS[@]}"; do
    id=$(other "J_$r")
    if [ -n "$id" ]; then JDEP=$JDEP:$id
    elif ! have "$ROOT/Jalpha_1280/Jalpha_He_${r}_$TAG.hdf5" "$ROOT/Jalpha_1280/Jalpha_AGN_He_${r}_$TAG.hdf5"; then MISS="$MISS $r"; fi
done
[ -z "$MISS" ] || die "no J and no J job in the queue for render$MISS (first: bash submit_he1280_all.sh go)"

# the cone: "done" in the log of its last job
id=$(awk '$1 == "cone" {i = $2} END {print i}' "$LOG" 2>/dev/null) || id=""
if [ -z "$(in_queue cone)" ] && ! { [ -n "$id" ] && tail -n 1 "logs/hl_cone_$id.out" 2>/dev/null | grep -q '^done '; }; then
    DEP=$JDEP; submit cone 1 STEP=cone --cpus-per-task=2 --mem=120G --time=24:00:00 || true
fi
if [ -z "$(in_queue R)" ] && ! have "$O/R_Z_He.csv"; then DEP=$JDEP; submit R 1 STEP=R --mem=64G || true; fi
ALL=""; OKTAB=1; NEW=0
for S in "${SNAPS[@]}"; do
    s=$(printf %03d "$S")
    if [ -z "$(in_queue box_$S)" ] && ! have "$O/box_He/box_${s}_0000.npz" "$O/box_He/box_${s}_0001.npz"; then
        rid=$(in_queue R); [ -n "$rid" ] || have "$O/R_Z_He.csv" || { LEFT="$LEFT box_$S(no-R)"; OKTAB=0; continue; }
        sid=$(other "scan_$S")
        [ -n "$sid" ] || have "$ROOT/cells_$S/scan_He_${s}_000.hdf5" "$ROOT/cells_$S/scan_He_${s}_001.hdf5" || { LEFT="$LEFT box_$S(no-scan)"; OKTAB=0; continue; }
        DEP=${rid:+:$rid}${sid:+:$sid}
        submit box_$S 2 STEP=box SNAP=$S --array=0-1 --cpus-per-task=32 --mem=150G --time=2-00:00:00 || { OKTAB=0; continue; }
        NEW=1
    fi
    id=$(in_queue box_$S); ALL=$ALL${id:+:$id}
done
if [ -z "$(in_queue table)" ] && { [ $NEW = 1 ] || [ -n "$ALL" ] || ! have "$O/metallicity_global.csv"; }; then
    if [ $OKTAB = 1 ]; then DEP=$ALL; submit table 1 STEP=table --time=2:00:00 || true; else LEFT="$LEFT table"; fi
fi
echo "TOTAL $NNEW jobs, $NTASKS tasks ($NQUEUE already in the queue, limit $MAXJOBS)"
[ -z "$LEFT" ] || echo "NOT submitted (no room in the queue, or the reason given):$LEFT
  run the same line again later"
[ "$GO" = go ] && echo "submitted; the job numbers are in $LOG" || echo "nothing submitted; to submit: bash $0 go"
