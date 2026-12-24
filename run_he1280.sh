#!/bin/bash
#SBATCH --job-name=he1280
#SBATCH --output=logs/he1280_%A_%a.out
#SBATCH --error=logs/he1280_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# 1280^3 production of the 3.46 cm gas-cell maps with Lumina's absorber rule (user, 2026-12-17; JALPHA_NOTES 4.5):
# the He II Lyman-band absorbers from the gas cells, only the star-forming cells transparent (B1280 of the snapshot-136
# test, run_opacity_1280.sh), at the full snapshots with He J (48 .. 158; 36 has J = 0, its gas is only on the light path of 48). Everything in $ROOT.
# This script makes the absorbers; the other steps use the existing scripts with RES=1280:
#   1. absorbers   SNAP=... MODE=cells sbatch --mem=64G  --time=12:00:00 --array=0-15 run_he1280.sh
#                  SNAP=... MODE=merge sbatch --mem=128G --time=6:00:00  run_he1280.sh   (after the cells job)
#                  -> $ROOT/opacity/B1280/opacity_RRR.hdf5 (one directory for every render, as the light cone needs)
#   2. transmission  (not written yet: the light cone of the per-cell absorbers is still to be decided)
#   3. J^He        RES=1280 bash run_Jalpha_test.sh compile   (bin/Jalpha_He_tr_cell1280, bin/Jalpha_AGN_tr_cell1280:
#                  SFR_eff_1280, transmission from $ROOT/trans), then
#                  RES=1280 BAND=He ONLY="<renders>" bash run_Jalpha_prod.sh count   (prints the sbatch line)
#   4. gas cells   RES=1280 RUN=... SNAP=... RSNAP=... sbatch ... run_cells_Tb.sh, then run_cells_merge.sh (their headers)
#   bash run_he1280.sh link136        # snapshot 136: B1280 exists already (the test, same code and rule): linked into
#                                     # $ROOT/opacity/B1280, not recomputed (keep opacity_1280/snap_136/B1280)
#   bash run_he1280.sh table          # the snapshot -> render pairs, and which steps have their outputs
# Scratch has a personal quota (about 1 TB, reached 2026-12-19; df does not show it). New output goes to
# $ROOT on /orcd/data/mvogelsb/004 (user, 2026-12-19); the files written before stay in He1280_scratch on scratch and
# are linked one by one from $ROOT.
# Some tasks again: REDO=1 SNAP=... MODE=cells sbatch ... --array=0-2,7 run_he1280.sh (finished tasks refuse to run)
# Disk: the cell task files are 16 x 18 GB = 290 GB per snapshot (kept until the merge output is checked); one B1280
# file is 15.6 GB. Load nothing extra: the python environment as for the other gas-cell jobs.

ROOT=${HE1280_ROOT:-/orcd/data/mvogelsb/004/chcho/He1280}
NTASK=16
CONDA_ENV=jupyter_env
# full snapshot -> render at the same z: the render_snap of the production scans (cell_test_SSS/scan_*, checked
# 2026-12-17; 136 -> 501 from cell_test). 36 (z = 11.93, render 114) has no He J (J = 0); its absorbers are on the n = 2
# light path of 48, which reaches z = 12.05 (2026-12-24).
SNAPS=(36 48 57 66 74 80 86 92 97 102 106 111 116 121 126 131 136 139 141 144 146 150 152 155 158)
RENDS=(114 156 184 209 226 256 280 304 326 346 364 386 406 428 452 476 501 516 528 552 582 614 641 672 705)

source ~/.bashrc
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ "$1" = "link136" ]; then
    SRC=/orcd/data/mvogelsb/004/chcho/opacity_1280/snap_136/B1280/opacity_501.hdf5
    DST=$ROOT/opacity/B1280/opacity_501.hdf5
    [ -s "$SRC" ] || { echo "missing $SRC"; exit 1; }
    [ -e "$DST" ] && { echo "$DST exists: $(ls -l "$DST")"; exit 0; }
    mkdir -p "$(dirname "$DST")" && ln -s "$SRC" "$DST" && echo "linked $DST -> $SRC"
    exit 0
fi
if [ "$1" = "table" ]; then
    for i in "${!SNAPS[@]}"; do
        S3=$(printf %03d ${SNAPS[$i]}); R3=$(printf %03d ${RENDS[$i]})
        nc=$( (ls "$ROOT"/opacity/cells/opgrid_${S3}_*.hdf5 2>/dev/null || true) | wc -l)
        printf "snap %3d  render %3d  cell task files %2d/%d  B1280 %s\n" ${SNAPS[$i]} ${RENDS[$i]} $nc $NTASK \
            "$([ -f "$ROOT/opacity/B1280/opacity_$R3.hdf5" ] && echo yes || echo no)"
    done
    exit 0
fi

[ -n "${SNAP:-}" ] && [ -n "${MODE:-}" ] || { echo "set SNAP and MODE (see the header)"; exit 1; }
RENDER=
for i in "${!SNAPS[@]}"; do [ "${SNAPS[$i]}" = "$SNAP" ] && RENDER=${RENDS[$i]}; done
[ -n "$RENDER" ] || { echo "SNAP=$SNAP is not a He full snapshot of this production (${SNAPS[*]})"; exit 1; }
[ "$SNAP" != 136 ] || { echo "SNAP=136: B1280 exists already, use 'bash run_he1280.sh link136'"; exit 1; }
if [ "$SNAP" -le 121 ]; then SNAPDIR=/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots
else SNAPDIR=/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75/snapshots; fi
OUT=$ROOT/opacity
mkdir -p "$OUT" logs
conda activate $CONDA_ENV
export HDF5_PLUGIN_PATH=${HDF5_PLUGIN_PATH:-$(python -c 'import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)')}
echo "MODE=$MODE  snapshot $SNAP = render $RENDER  host $(hostname)  $(date)  commit $(git rev-parse --short HEAD)"
df -h "$ROOT" | tail -1

case $MODE in
cells)
    [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "MODE=cells needs --array=0-$((NTASK - 1))"; exit 1; }
    [ -z "$SLURM_ARRAY_TASK_COUNT" ] || [ "$SLURM_ARRAY_TASK_COUNT" = "$NTASK" ] || [ "${REDO:-0}" = 1 ] || \
        { echo "ERROR: the array has $SLURM_ARRAY_TASK_COUNT tasks, NTASK is $NTASK (--array=0-$((NTASK - 1));" \
               "REDO=1 to run only some of the $NTASK tasks again, e.g. --array=0-2,7)"; exit 1; }
    python -u opacity_cells.py task --snap $SNAP --render $RENDER --snapdir "$SNAPDIR" --out "$OUT" \
        --task $SLURM_ARRAY_TASK_ID --ntask $NTASK
    ;;
merge)
    python -u opacity_cells.py merge --snap $SNAP --render $RENDER --snapdir "$SNAPDIR" --out "$OUT" --variants B
    ;;
*)  echo "MODE=$MODE: cells or merge"; exit 1 ;;
esac
echo "done $(date)"
