#!/bin/bash
# Submit every 3.46 cm statistic of the 1280^3 gas-cell maps (run_he_stats1280.sh; user, 2026-12-24), each held by Slurm until
# the files it reads exist:
#   stats_S   25 snapshots   spectra, gas-cell density, cross-spectra, VID     after the merge of S (submit_cells1280_all.sh)
#   nscan_S   116 139 146 158   null test, all gas cells (2 tasks)             waits for nothing
#   ncross_S                 its cross-spectra                                 after nscan_S and stats_S (gas-cell density)
#   dens_S    116 136 158    state and signal by gas density (4 tasks)         after the J of S (submit_he1280_all.sh)
#   table                    all tables                                        after all of the above
#   bispec_S  116 ... 150    the 12 k configurations of the 640^3 run (5 tasks), after the merge of S
#   bash submit_he_stats1280.sh          # only shows what it would submit
#   bash submit_he_stats1280.sh go       # submits
# The account may have 500 tasks in the queue. What does not fit is listed at the end: run the same line again later. It can
# be run at any time: finished files and jobs still in the queue (found by their name, he_<key>) are skipped.
# nscan, dens and bispec have a lower priority (--nice), so that they do not hold up the J and the maps of the other snapshots.
# While jobs wait: no 'git pull' that changes the programs they call, they use the code of the moment they start.
set -euo pipefail
cd "$(dirname "$0")"
GO=${1:-}; [ -z "$GO" ] || [ "$GO" = go ] || { echo "usage: bash $0 [go]"; exit 1; }
unset STEP SNAP JDIR TR_TAG GRID WORKERS CHUNK NTASK_SCAN NTASK_NULL DENS_SNAPS REN_BASE LUM_BASE SKIP_ENV
export HE1280_NEW=${HE1280_NEW:-/orcd/data/mvogelsb/005/Users/chcho/He1280}
ROOT=$HE1280_NEW
TAG=tr_cell1280_evo_src
LOG=logs/he_stats1280_jobs.txt
CLOG=logs/cells1280_all_jobs.txt                  # the maps: lines "merge_<snapshot> <job>"
JLOG=logs/he1280_all_jobs.txt                     # the J: lines "J_<render> <job>"
MAXJOBS=${MAXJOBS:-500}
NICE=50000
SNAPS=(158 155 152 150 146 144 141 139 136 131 126 121 116 111 106 102 97 92 86 80 74 66 57 48 36)
die() { echo "ERROR: $*" >&2; exit 1; }
for f in run_he_stats1280.sh cells1280_summary.py ps_from_map.py cell_density_map.py cross_spectrum.py make_vid.py make_subbox_vid.py \
    null_igm_map.py igm_cross_summary.py dens_cells_He.py bispec_maps.py "$CLOG" "$JLOG"; do [ -f "$f" ] || die "missing $f"; done
grep -q -- --cell-glob bispec_maps.py || die "bispec_maps.py is an old version"
[ -d "$ROOT/" ] || die "missing $ROOT"
if [ "$GO" = go ]; then                           # one submission at a time
    mkdir "$LOG.lock" 2>/dev/null || die "$LOG.lock exists: is this script already running? if not, rmdir it"
    trap 'rmdir "$LOG.lock"' EXIT
    touch "$LOG"
fi
QUEUE=$(squeue -h -u "$(id -un)" -o "%F %j" | sort -u) || die "squeue failed"      # number and name of the jobs in the queue
NQUEUE=$(squeue -h -r -u "$(id -un)" -o %i | wc -l | tr -d " ") || die "squeue failed"
NNEW=0; NTASKS=0; LEFT=""; DEP=""; NTAB=0

in_queue() { awk -v k="he_$1" '$2 == k {i = $1} END {print i}' <<< "$QUEUE"; }              # number of our job <key>, or nothing
other() {                                         # number of the job of line <key> of file $1, if it is still in the queue
    local id; id=$(awk -v k="$2" '$1 == k {i = $2} END {print i}' "$1")
    [ -z "$id" ] || awk -v i="$id" '$1 == i {print i; exit}' <<< "$QUEUE"
}
submit() {                                        # key, tasks, VAR=value ... sbatch arguments (waits for the jobs in DEP)
    local key=$1 n=$2 id t; shift 2
    if [ $((NQUEUE + NTASKS + n)) -gt "$MAXJOBS" ]; then LEFT="$LEFT $key"; DEP=""; return 1; fi
    local v=(); while [[ "${1:-}" == [A-Z]*=* ]]; do v+=("$1"); shift; done
    local a=(--parsable --kill-on-invalid-dep=yes "--job-name=he_$key" -p ou_mki); [ -z "$DEP" ] || a+=("--dependency=afterok$DEP")
    if [ "$GO" = go ]; then
        if ! id=$(env "${v[@]}" sbatch "${a[@]}" "$@" run_he_stats1280.sh); then
            # Slurm may have taken the job although the answer did not come back: look for its name
            id=""; for t in 1 2 3; do sleep "${WAIT_S:-20}"; id=$(squeue -h -u "$(id -un)" -n "he_$key" -o %F | sort -u | tail -n 1) || id=""
                [ -z "$id" ] || break; done
            [ -n "$id" ] || die "sbatch failed at $key and no such job is in the queue; run the same line again"
            echo "  (no answer from Slurm, but $key is in the queue: $id)"
        fi
        id=${id%%;*}; [[ "$id" =~ ^[0-9]+$ ]] || die "no job number for $key: '$id'"
        echo "$key $id" >> "$LOG"
    else id="<$key>"; fi
    printf '%-10s %-9s %s %s\n' "$key" "$id" "${v[*]}" "${a[*]:3} $*"
    QUEUE="$QUEUE
$id he_$key"; NNEW=$((NNEW + 1)); NTASKS=$((NTASKS + n)); DEP=""
}
have() { local f; for f in "$@"; do [ -s "$f" ] || return 1; done; }                        # all these files exist
after_merge() {                                   # DEP = the merge of snapshot $1; fails if the maps are not made and not coming
    local id f s; s=$(printf %03d "$1"); id=$(other "$CLOG" "merge_$1")
    if [ -n "$id" ]; then DEP=":$id"; return 0; fi
    DEP=""; id=$(awk -v k="merge_$1" '$1 == k {i = $2} END {print i}' "$CLOG")
    f=logs/cellMerge_$id.out                      # its last line is "done": the maps are complete
    [ -n "$id" ] && [ -f "$f" ] && tail -n 1 "$f" | grep -q '^done ' && have "$ROOT/cells_$1/RIN_cell_igm100_He_$s.hdf5"
}
stats_files() {
    local s=$1 m; echo "$ROOT/summary/cells_summary_$s.csv" "$ROOT/cell_ps"/PS_{cell_He,prod_He,cell_delta}_"$s.out" \
        "$ROOT/VID/He_cell/VID_He_$s.csv" "$ROOT/VID/He_cell/VID_He_${s}_stats.csv" "$ROOT/cross_he"/cross_{cell,prod}_He_"$s.npz" \
        "$ROOT/cross_he_rho"/cross_{cellHe_rho,rho_render}_"$s.npz" "$ROOT/cross_he_igm/cross_x_rho_$s.npz"
    for m in "" _igm_lt100 _igm_lt30 _igm_lt10 _igm_lt3; do echo "$ROOT/cross_he_igm/cross_igm_dTb_cell${m}_$s.npz"; done
    [ "$1" != 116 ] || echo "$ROOT/VID/subbox/He_116_1280/stats.csv"
}

ALL=""                                            # jobs the table waits for
OKTAB=1
for S in "${SNAPS[@]}"; do
    s=$(printf %03d "$S")
    if [ -z "$(in_queue stats_$S)" ] && ! have $(stats_files "$s"); then
        after_merge "$S" || { LEFT="$LEFT stats_$S(no-maps)"; OKTAB=0; continue; }
        submit stats_$S 1 STEP=stats SNAP=$S || { OKTAB=0; continue; }
        NTAB=1
    fi
    id=$(in_queue stats_$S); ALL=$ALL${id:+:$id}
done
for S in 158 146 139 116; do
    s=$(printf %03d "$S"); F=(); for m in all lt100 lt30 lt10 lt3; do F+=("$ROOT/cross_he_igm/cross_igm_null_${m}_$s.npz"); done
    if [ -z "$(in_queue ncross_$S)" ] && ! have "${F[@]}"; then
        if [ -z "$(in_queue nscan_$S)" ] && ! have "$ROOT/null_igm/nullmap_$s.hdf5" && ! have "$ROOT/null_igm"/null_"$s"_00{0,1}.hdf5; then
            submit nscan_$S 2 STEP=null_scan SNAP=$S --nice=$NICE --array=0-1 --cpus-per-task=32 --mem=360G || { OKTAB=0; continue; }
        fi
        if [ -z "$(in_queue stats_$S)" ] && ! have "$ROOT/cells_$S/cellrho_$s.hdf5"; then LEFT="$LEFT ncross_$S(no-density)"; OKTAB=0; continue; fi
        DEP=""; for k in nscan_$S stats_$S; do id=$(in_queue $k); DEP=$DEP${id:+:$id}; done
        submit ncross_$S 1 STEP=null_cross SNAP=$S || { OKTAB=0; continue; }
        NTAB=1
    fi
    id=$(in_queue ncross_$S); ALL=$ALL${id:+:$id}
done
for SR in 158:705 136:501 116:406; do
    S=${SR%:*}; R=${SR#*:}; s=$(printf %03d "$S"); F=(); for b in $(seq 0 31); do F+=("$ROOT/dens_He/dens_He_${s}_$(printf %03d "$b").npz"); done
    if [ -z "$(in_queue dens_$S)" ] && ! have "${F[@]}"; then
        DEP=""; id=$(other "$JLOG" "J_$R"); [ -n "$id" ] || [ "$R" != 705 ] || id=$(awk '$1 == 34456789 {print $1; exit}' <<< "$QUEUE")   # submitted by hand
        if [ -n "$id" ]; then DEP=":$id"
        elif ! have "$ROOT/Jalpha_1280/Jalpha_He_${R}_$TAG.hdf5" "$ROOT/Jalpha_1280/Jalpha_AGN_He_${R}_$TAG.hdf5"; then
            LEFT="$LEFT dens_$S(no-J)"; OKTAB=0; continue; fi
        submit dens_$S 4 STEP=dens SNAP=$S --nice=$NICE --array=0-3 --cpus-per-task=8 --mem=360G || { OKTAB=0; continue; }
        NTAB=1
    fi
    id=$(in_queue dens_$S); ALL=$ALL${id:+:$id}
done
if [ -z "$(in_queue table)" ] && { [ $NTAB = 1 ] || [ -n "$ALL" ] || ! have "$ROOT/summary/tables_done"; }; then
    if [ $OKTAB = 1 ]; then DEP=$ALL; submit table 1 STEP=table --mem=16G --time=2:00:00 || true; else LEFT="$LEFT table"; fi
fi
for S in 150 146 144 141 139 136 131 126 121 116; do
    s=$(printf %03d "$S"); F=()
    for k in 0.1 0.2 0.4 1.2 0.07 0.1035 0.2956 0.5912 1.5 1.774; do F+=("$ROOT/bispec/He/BS_iso_He_${s}_k$k.txt"); done
    F+=("$ROOT/bispec/He/BS_gen_He_${s}_k0.3_0.6.txt" "$ROOT/bispec/He/BS_gen_He_${s}_k0.4434_0.8868.txt")
    if [ -n "$(in_queue bispec_$S)" ] || have "${F[@]}"; then continue; fi
    after_merge "$S" || { LEFT="$LEFT bispec_$S(no-maps)"; continue; }
    submit bispec_$S 5 STEP=bispec SNAP=$S --nice=$NICE --array=0-4 --cpus-per-task=2 --mem=360G --time=2-00:00:00 || true
done
FREE=$(df -Pk "$ROOT/" | awk 'NR == 2 {print int($4 / 1048576)}')
echo "disk: about 0.8 TB for these files and up to 5.1 TB for the maps still to come; free in $ROOT: $((FREE / 1024)) TB"
echo "TOTAL $NNEW jobs, $NTASKS tasks ($NQUEUE already in the queue, limit $MAXJOBS)"
[ -z "$LEFT" ] || echo "NOT submitted (no room in the queue, or the reason given):$LEFT
  run the same line again later"
[ "$GO" = go ] && echo "submitted; the job numbers are in $LOG" || echo "nothing submitted; to submit: bash $0 go"
