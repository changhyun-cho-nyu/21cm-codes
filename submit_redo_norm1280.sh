#!/bin/bash
# Redo the 1280^3 gas-cell maps that were divided by the gas volume in the pixel, now divided by the pixel volume
# (test_cells_Tb.py merge --map-norm pixel, the default from 2026-12-25), and their statistics. For every snapshot whose merge
# ran, or is running, with the old code (its log has no line "map normalisation: pixel"):
#   merge_S    run_redo_norm1280.sh: moves the old maps and statistics to $ROOT/old_gas_norm/S, writes the maps again;
#              waits for the old merge and for statistics of S that are running
#   stats_S, bispec_S (S = 116 ... 150), ncross_S (S = 116 139 146 158):  all tasks still waiting in the queue: they now wait
#              for the new merge; otherwise (running, partly or completely finished): submitted again
#   table      waits also for the new statistics
# Merges that have not started use the new code by themselves. Nothing is deleted. Run it after 'git pull'.
#   bash submit_redo_norm1280.sh         # only shows what it would do
#   bash submit_redo_norm1280.sh go
# If it stops half way, the same line finishes the rest ($RLOG: "ok_S" = every job of snapshot S is in place).
set -euo pipefail
cd "$(dirname "$0")"
GO=${1:-}; [ -z "$GO" ] || [ "$GO" = go ] || { echo "usage: bash $0 [go]"; exit 1; }
unset STEP SNAP RSNAP JDIR JSNAP J_RES TR_TAG GRID WORKERS CHUNK NTASK NTASK_SCAN NTASK_NULL DENS_SNAPS REN_BASE LUM_BASE SKIP_ENV \
    LINE RSNAP_B JSNAP_B NCUBE GRIDS IGM_CUTS MAX_DZ OUT_DIR HE1280_ROOT
export HE1280_NEW=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
ROOT=$HE1280_NEW
CLOG=logs/cells1280_all_jobs.txt; SLOG=logs/he_stats1280_jobs.txt; RLOG=logs/redo_norm1280_jobs.txt
PAIRS="158:705 155:672 152:641 150:614 146:582 144:552 141:528 139:516 136:501 131:476 126:452 121:428 116:406 111:386 106:364
    102:346 97:326 92:304 86:280 80:256 74:226 66:209 57:184 48:156 36:114"
MAXJOBS=${MAXJOBS:-500}
die() { echo "ERROR: $*" >&2; exit 1; }
for f in run_redo_norm1280.sh run_cells_merge.sh run_he_stats1280.sh "$CLOG" "$SLOG"; do [ -f "$f" ] || die "missing $f"; done
for f in test_cells_Tb.py null_igm_map.py; do grep -q -- '"--map-norm", choices=\["pixel", "gas"\], default="pixel"' $f || die "$f is the old version: git pull first"; done
[ -d "$ROOT/" ] || die "missing $ROOT"
if [ "$GO" = go ]; then
    mkdir "$RLOG.lock" 2>/dev/null || die "$RLOG.lock exists: is this script already running? if not, rmdir it"
    trap 'rmdir "$RLOG.lock"' EXIT
fi
touch "$RLOG"
ME=$(id -un); NNEW=0; NTASKS=0; NMOD=0; NOK=0; TAB=""
readq() { QUEUE=$(squeue -h -r -u "$ME" -o "%F %j %T") || die "squeue failed"; }         # job, name, state of every task
readq; NQUEUE=$(grep -c . <<< "$QUEUE" || true)
last() { awk -v k="$2" '$1 == k {i = $2} END {print i}' "$1"; }                           # last job of key $2 in file $1
job() { awk -v k="he_$1" '$2 == k {i = $1} END {print i}' <<< "$QUEUE"; }                 # statistics job <key> in the queue
state() {                                         # job $1 of $2 tasks: PENDING (all of them wait), RUNNING (anything else), or nothing
    awk -v i="$1" -v n="$2" '$1 == i {if ($3 == "PENDING") p++; else r++}
        END {print (p + r == 0) ? "" : (r == 0 && p == n) ? "PENDING" : "RUNNING"}' <<< "$QUEUE"; }
finished() { [ -f "logs/cellMerge_$1.out" ] && tail -n 1 "logs/cellMerge_$1.out" | grep -q '^done '; }
submit() {                                        # key, tasks, dependency, log file, VAR=value ... sbatch arguments; sets ID
    local key=$1 n=$2 dep=$3 log=$4; shift 4
    local v=(); while [[ "${1:-}" == [A-Z]*=* ]]; do v+=("$1"); shift; done
    local a=(--parsable --kill-on-invalid-dep=yes -p ou_mki); [ -z "$dep" ] || a+=("--dependency=$dep")
    if [ "$GO" = go ]; then
        local name="" x t old; for x in "$@"; do case $x in --job-name=*) name=${x#*=} ;; esac; done
        old=$(awk -v k="$name" '$2 == k {print $1}' <<< "$QUEUE" | sort -u)
        if ! ID=$(env "${v[@]}" sbatch "${a[@]}" "$@"); then
            # Slurm may have taken the job although the answer did not come back: look for a new job of this name
            ID=""; for t in 1 2 3; do
                sleep "${WAIT_S:-20}"; readq
                ID=$(awk -v k="$name" '$2 == k {print $1}' <<< "$QUEUE" | sort -u | { grep -vxF -- "${old:-none}" || true; } | tail -n 1)
                [ -z "$ID" ] || break; done
            [ -n "$ID" ] || die "sbatch failed at $key and no such job is in the queue; run the same line again"
            echo "  (no answer from Slurm, but $key is in the queue: $ID)"
        fi
        ID=${ID%%;*}; [[ "$ID" =~ ^[0-9]+$ ]] || die "no job number for $key: '$ID'"
        echo "$key $ID" >> "$log"; echo "$key $ID" >> "$RLOG"
    else ID="<$key>"; fi
    printf '  %-10s %-9s new job, waits for: %s\n' "$key" "$ID" "${dep:-nothing}"
    NNEW=$((NNEW + 1)); NTASKS=$((NTASKS + n))
}
hold() {                                          # stop job $1 ($2 tasks) from starting; fails if a task has started or ended
    [ "$GO" = go ] || return 0
    if scontrol hold "$1" && readq && [ "$(state "$1" "$2")" = PENDING ]; then return 0; fi
    scontrol release "$1" 2>/dev/null || true; readq; return 1
}
rewire() {                                        # the held job $1 (key $2) waits for $3 from now on, and is released
    if [ "$GO" = go ]; then
        scontrol update JobId="$1" Dependency="$3" || die "scontrol update failed for $2 ($1), which is on hold: show this to Claude"
        scontrol release "$1" || die "scontrol release failed for $2 ($1): show this to Claude"
    fi
    printf '  %-10s %-9s already in the queue, now waits for: %s\n' "$2" "$1" "$3"; NMOD=$((NMOD + 1))
}
ntask() { case $1 in bispec) echo 5 ;; *) echo 1 ;; esac; }
for SR in $PAIRS; do
    S=${SR%:*}; R=${SR#*:}; MERGE=""
    id=$(last "$CLOG" "merge_$S"); [ -n "$id" ] || { echo "snapshot $S: no merge submitted yet"; continue; }
    readq; st=$(state "$id" 1); L=logs/cellMerge_$id.out; red=$(last "$RLOG" "merge_$S")
    DEP=""
    if [ "$red" = "$id" ]; then                   # the last merge is a redo
        if [ -n "$st" ] || finished "$id"; then
            if [ "$(last "$RLOG" "ok_$S")" = "$id" ]; then echo "snapshot $S: already redone or being redone (merge $id)"; continue; fi
            MERGE=$id; echo "snapshot $S: new merge $id is there, its statistics are not complete"
        else echo "snapshot $S: the new merge $id did not finish: look at $L"; echo "  submitted again"; fi
    elif [ -n "$red" ] && [ ! -e "$ROOT/old_gas_norm/$S/moved" ]; then
        echo "snapshot $S: merge $id came after a redo ($red) that moved nothing: show this to Claude"; continue
    elif [ "$st" = PENDING ] || { [ -f "$L" ] && grep -q '^map normalisation: pixel' "$L"; }; then NOK=$((NOK + 1)); continue
    elif [ -z "$st" ] && ! finished "$id"; then echo "snapshot $S: merge $id is neither running nor finished: skipped"; continue
    else echo "snapshot $S: maps of merge $id (${st:-finished}) are divided by the gas volume"; [ -z "$st" ] || DEP=afterok:$id; fi
    if [ $((NQUEUE + NTASKS + 8)) -gt "$MAXJOBS" ]; then echo "  no room in the queue, run this line again later"; continue; fi
    KINDS=stats
    case $S in 116|139|146|158) KINDS="$KINDS ncross" ;; esac
    case $S in 116|121|126|131|136|139|141|144|146|150) KINDS="$KINDS bispec" ;; esac
    # 1. the statistics in the queue: hold those that wait; the new merge waits for those that read the old maps now
    HELD=" "; NEWS=" "
    for k in $KINDS; do
        j=$(job "${k}_$S"); [ -n "$j" ] || continue
        if [ "$(last "$RLOG" "${k}_$S")" = "$j" ]; then NEWS="$NEWS$k:$j "; continue; fi                  # submitted here before
        if [ "$(state "$j" "$(ntask $k)")" = PENDING ] && hold "$j" "$(ntask $k)"; then HELD="$HELD$k:$j "
        elif [ -n "$(state "$j" "$(ntask $k)")" ]; then
            [ -z "$MERGE" ] || die "$k of snapshot $S ($j) runs although the new merge $MERGE is in the queue: show this to Claude"
            DEP=$DEP${DEP:+,}afterany:$j; fi
    done
    # 2. the new merge
    if [ -z "$MERGE" ]; then
        RUN=below; [ "$S" -gt 121 ] || RUN=above
        V=(RES=1280 RUN=$RUN SNAP=$S RSNAP=$R TR_TAG=tr_cell1280_evo_src JDIR=$ROOT/Jalpha_1280 OUT_DIR=$ROOT/cells_$S NTASK=2)
        [ "$S" != 36 ] || V+=(JSNAP=none)
        NEWS=" "                                  # jobs submitted here before waited for a merge that is gone
        submit "merge_$S" 1 "$DEP" "$CLOG" "${V[@]}" --job-name=redoNorm_$S run_redo_norm1280.sh
        MERGE=$ID
    fi
    # 3. the statistics wait for it
    STATS=""
    for k in $KINDS; do
        j=""; for x in $HELD; do [ "${x%:*}" != $k ] || j=${x#*:}; done
        n=""; for x in $NEWS; do [ "${x%:*}" != $k ] || n=${x#*:}; done
        [ $k != stats ] || STATS=$n
        [ -z "$n" ] || continue
        D=afterok:$MERGE
        if [ $k = ncross ]; then D=afterok:$STATS; n=$(job "nscan_$S"); [ -z "$n" ] || D=$D,afterok:$n; fi
        if [ -n "$j" ]; then rewire "$j" "${k}_$S" "$D"; ID=$j
        else
            case $k in
            stats) submit "stats_$S" 1 "$D" "$SLOG" STEP=stats SNAP=$S --job-name=he_stats_$S run_he_stats1280.sh ;;
            ncross) submit "ncross_$S" 1 "$D" "$SLOG" STEP=null_cross SNAP=$S --job-name=he_ncross_$S run_he_stats1280.sh ;;
            bispec) submit "bispec_$S" 5 "$D" "$SLOG" STEP=bispec SNAP=$S --job-name=he_bispec_$S --nice=50000 --array=0-4 \
                --cpus-per-task=2 --mem=360G --time=2-00:00:00 run_he_stats1280.sh ;;
            esac
            [ $k = bispec ] || TAB="$TAB,afterok:$ID"
        fi
        [ $k != stats ] || STATS=$ID
    done
    [ "$GO" != go ] || echo "ok_$S $MERGE" >> "$RLOG"
done
# the table must also wait for the statistics submitted here that are still in the queue
readq; j=$(job table); E=""
if [ "$GO" = go ]; then
    TAB=""; for x in $(awk '$1 ~ /^(stats|ncross)_/ {print $2}' "$RLOG"); do [ -z "$(state "$x" 1)" ] || TAB="$TAB,afterok:$x"; done
fi
if [ -n "$TAB" ]; then
    if [ -z "$j" ] || [ "$(state "$j" 1)" != PENDING ]; then echo "  the table job is not waiting in the queue: show this to Claude"
    else
        E0=$(squeue -h -j "$j" -o %E) || die "squeue failed"            # keep every dependency it has: afterok:<job>[_*](unfulfilled),...
        E=$(tr ',' '\n' <<< "$E0" | sed 's/(.*//; s/_\*$//' | grep '^after' | paste -sd, - || true)
        [ "$(tr ',' '\n' <<< "$E" | grep -cE '^after[a-z]+:[0-9]+$' || true)" = "$(tr ',' '\n' <<< "$E0" | grep -c '[0-9]' || true)" ] ||
            die "the dependencies of the table job $j were not read ($E0): show this to Claude"
        ADD=""; for x in ${TAB//,/ }; do case ",$E," in *",$x,"*) ;; *) ADD="$ADD,$x" ;; esac; done
        if [ -z "$ADD" ]; then                    # nothing to add; still on hold if an earlier run stopped at its release
            [ "$GO" != go ] || [ "$(squeue -h -j "$j" -o %r)" != JobHeldUser ] || scontrol release "$j" || die "scontrol release failed for table ($j)"
        elif hold "$j" 1; then D=$E$ADD; rewire "$j" table "${D#,}"
        else echo "  the table job $j started: show this to Claude"; fi
    fi
fi
echo "$NOK snapshots use the new normalisation by themselves (merge waiting, or its log says pixel)"
echo "TOTAL $NNEW new jobs, $NTASKS tasks, $NMOD waiting jobs changed ($NQUEUE tasks were in the queue, limit $MAXJOBS)"
[ "$GO" = go ] && echo "submitted; the job numbers are in $RLOG" || echo "nothing submitted or changed; to do it: bash $0 go"
