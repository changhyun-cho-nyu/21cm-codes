#!/bin/bash
#SBATCH --job-name=mvscan
#SBATCH --output=logs/mvscan_%j.out
#SBATCH --error=logs/mvscan_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#
# Move the gas-cell scan task files (scan_*.hdf5) of some cell_test*/ directories to another filesystem (ORCD pool
# or scratch) to free space on /orcd/data/mvogelsb/004, in two separate steps (2026-12-11):
#
#   MODE=copy : copy every scan_*.hdf5 of each directory in DIRS to DEST/<dir>/ (rsync, temp file + rename), then
#               compare each copy with its original byte by byte (cmp). Each file that matches is listed in
#               DEST/<dir>/VERIFIED.txt (name, size in bytes, mtime). Nothing is removed. A rerun skips the files
#               already listed. Prints, per directory, the file sizes and the destination's du / df, so one can see
#               how the destination's quota counts the files (004 compresses them ~2x: 488 GB of data, ~240 GiB on disk).
#   MODE=link : only after the copy log has been checked: for each file listed in VERIFIED.txt whose original still
#               has the listed size and mtime, whose copy has the same size and mtime, and which cmp finds identical
#               again (read fresh, in this job), replace the original by a symlink to the copy (atomic rename of a new
#               link over the file). The merged maps and everything else in the directories stay. The scripts find
#               scan files by glob in the directory, so they follow links. Run it while no job reads these scan files.
#               Refused for a DEST on ORCD scratch (/orcd/scratch/...) unless ALLOW_SCRATCH_LINK=1: a purge of scratch
#               would delete the only copy once the original is a link.
#   Both modes refuse a file whose source and destination paths are the same file (directory symlinks).
#
#   cd /orcd/data/mvogelsb/004/chcho        # the directory that holds the cell_test*/ directories (SRC)
#   MODE=copy DEST=/orcd/pool/003/chcho DIRS="cell_test_158" sbatch -p ou_mki 21cm-codes/move_scans.sh
#   MODE=link DEST=/orcd/pool/003/chcho DIRS="cell_test_158" sbatch -p ou_mki 21cm-codes/move_scans.sh
#   (SRC defaults to the submit directory; logs/ must exist there)

MODE=${MODE:?set MODE=copy or MODE=link}
DEST=${DEST:?set DEST (e.g. /orcd/pool/003/chcho)}
DEST=${DEST%/}
DIRS=${DIRS:?set DIRS (e.g. \"cell_test_158 cell_test_155\")}
SRC=${SRC:-${SLURM_SUBMIT_DIR:-$PWD}}
set -uo pipefail

size_of() { wc -c < "$1" | tr -d ' '; }
mtime_of() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }      # GNU (cluster) or BSD (mock test)
report() {   # $1 = directory on DEST
    echo "  sizes: source $(du -sh "$SRC/$1" 2>/dev/null | cut -f1) on disk; destination $(du -sh "$DEST/$1" 2>/dev/null | cut -f1) on disk, $(du -sh --apparent-size "$DEST/$1" 2>/dev/null | cut -f1) apparent"
    df -h "$DEST" | tail -1 | awk '{print "  df " $NF ": size " $2 ", used " $3 ", available " $4 " (" $5 ")"}'
    df -h "$SRC" | tail -1 | awk '{print "  df " $NF ": size " $2 ", used " $3 ", available " $4 " (" $5 ")"}'
}

echo "move_scans: MODE=$MODE SRC=$SRC DEST=$DEST DIRS=\"$DIRS\" host $(hostname) $(date)"
[ "$MODE" = copy ] || [ "$MODE" = link ] || { echo "ERROR: MODE must be copy or link"; exit 1; }
case "$DEST" in /*) ;; *) echo "ERROR: DEST must be an absolute path (the links point to it)"; exit 1 ;; esac
[ -d "$DEST" ] && [ -w "$DEST" ] || { echo "ERROR: $DEST is not a writable directory"; exit 1; }
[ "$(cd "$SRC" && pwd -P)" != "$(cd "$DEST" && pwd -P)" ] || { echo "ERROR: SRC and DEST are the same"; exit 1; }
if [ "$MODE" = link ] && [ "${ALLOW_SCRATCH_LINK:-0}" != 1 ]; then
    case "$(cd "$DEST" && pwd -P)" in /orcd/scratch/*) echo "ERROR: DEST is on ORCD scratch: linking would leave the only copy where a purge can delete it (ALLOW_SCRATCH_LINK=1 to override)"; exit 1 ;; esac
fi
fail=0

for d in $DIRS; do
    case "$d" in */*|.|..|"") echo "ERROR: '$d': give directory names in SRC, not paths"; fail=1; continue ;; esac
    s="$SRC/$d"
    [ -d "$s" ] || { echo "ERROR: $s does not exist"; fail=1; continue; }
    mkdir -p "$DEST/$d" || { echo "ERROR: cannot create $DEST/$d"; fail=1; continue; }
    if [ "$(cd "$s" && pwd -P)" = "$(cd "$DEST/$d" && pwd -P)" ]; then
        echo "ERROR: $s and $DEST/$d are the same directory (a symlink): skipped"; fail=1; continue
    fi
    V="$DEST/$d/VERIFIED.txt"
    touch "$V" || { echo "ERROR: cannot write $V"; fail=1; continue; }
    shopt -s nullglob
    files=("$s"/scan_*.hdf5)
    shopt -u nullglob
    echo "== $d: ${#files[@]} scan_*.hdf5 entries"
    if [ "$MODE" = copy ]; then
        n_ok=0; n_skip=0
        for f in "${files[@]}"; do
            b=$(basename "$f")
            if [ -L "$f" ]; then echo "  $b is already a symlink ($(readlink "$f")): skipped"; n_skip=$((n_skip + 1)); continue; fi
            if awk -v b="$b" '$1 == b {f = 1} END {exit !f}' "$V"; then n_skip=$((n_skip + 1)); continue; fi
            if [ -e "$DEST/$d/$b" ] && [ "$f" -ef "$DEST/$d/$b" ]; then echo "  ERROR: $b: source and destination are the same file"; fail=1; continue; fi
            t0=$(date +%s)
            # -I: always transfer a file not yet listed (a stale copy with the same size and mtime is replaced);
            # --no-o --no-g: the destination's owner and group, so a group the pool does not accept cannot fail it
            if ! rsync -a -I --no-o --no-g "$f" "$DEST/$d/"; then echo "  ERROR: rsync $b failed"; fail=1; continue; fi
            if [ "$f" -ef "$DEST/$d/$b" ]; then echo "  ERROR: $b: source and destination are the same file"; fail=1; continue; fi
            if cmp -s "$f" "$DEST/$d/$b"; then
                if ! echo "$b $(size_of "$f") $(mtime_of "$f")" >> "$V"; then
                    echo "  ERROR: $b identical but could not be listed in $V (quota?)"; fail=1; continue
                fi
                n_ok=$((n_ok + 1))
                echo "  $b: copied and identical ($(size_of "$f") bytes, $(( $(date +%s) - t0 )) s)"
            else
                echo "  ERROR: $b: the copy differs from the original (not listed; copy left in place for inspection)"
                fail=1
            fi
        done
        echo "  $d: $n_ok copied and verified now, $n_skip skipped (already verified or links); $(wc -l < "$V" | tr -d ' ') listed in VERIFIED.txt"
        report "$d"
    else
        n_link=0
        while read -r b sz mt; do
            [ -n "$b" ] || continue
            f="$s/$b"; c="$DEST/$d/$b"
            if [ -L "$f" ]; then
                [ "$(readlink "$f")" = "$c" ] && continue
                echo "  ERROR: $b is a symlink to $(readlink "$f"), not to $c"; fail=1; continue
            fi
            [ -f "$f" ] || { echo "  ERROR: $f missing"; fail=1; continue; }
            [ -f "$c" ] && [ ! -L "$c" ] || { echo "  ERROR: copy $c missing or not a regular file"; fail=1; continue; }
            if [ "$f" -ef "$c" ]; then echo "  ERROR: $b: original and copy are the same file: not linked"; fail=1; continue; fi
            if [ "$(size_of "$f")" != "$sz" ] || [ "$(mtime_of "$f")" != "$mt" ] \
                    || [ "$(size_of "$c")" != "$sz" ] || [ "$(mtime_of "$c")" != "$mt" ]; then
                echo "  ERROR: $b changed since it was verified (original or copy size/mtime differ): not linked"; fail=1; continue
            fi
            if ! cmp -s "$f" "$c"; then echo "  ERROR: $b: the copy no longer matches the original: not linked"; fail=1; continue; fi
            ln -s "$c" "$f.mvlink" && mv -f "$f.mvlink" "$f" && n_link=$((n_link + 1)) \
                || { echo "  ERROR: could not replace $b by a link"; rm -f "$f.mvlink"; fail=1; }
        done < "$V"
        n_files=$(find "$s/" -maxdepth 1 -name 'scan_*.hdf5' -type f | wc -l | tr -d ' ')
        n_links=$(find "$s/" -maxdepth 1 -name 'scan_*.hdf5' -type l | wc -l | tr -d ' ')
        echo "  $d: $n_link replaced by links now; scan files in $d: $n_files regular, $n_links links"
        report "$d"
    fi
done
echo "move_scans: done $(date), $([ $fail = 0 ] && echo 'no errors' || echo 'ERRORS above')"
exit $fail
