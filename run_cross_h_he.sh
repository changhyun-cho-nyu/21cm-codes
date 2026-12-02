#!/bin/bash
#SBATCH --job-name=crossHHe
#SBATCH --output=logs/crossHHe_%j.out
#SBATCH --error=logs/crossHHe_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Are the 21 cm and 3.46 cm maps anti-correlated during hydrogen reionization (Bagla & Loeb 2009; paper Section 4.1)?
# cross_spectrum.py (unchanged; layout of run_cross_he.sh) at the full snapshots whose render has a production 21 cm
# map: A = the gas-cell 3.46 cm map (cell_test*/RIN_cell_He_NNN.hdf5:rin, else cellmap_He_NNN.hdf5:dTb_cell), and for
# comparison A = the 640^3 production 3.46 cm map stored with it (cellmap:dTb_production); B = the 21 cm map at the
# matched render (Tb_maps_prod/H_real_wf/RIN_<render>.hdf5:rin, SPIN_MODEL=1, real space; file names not zero-padded).
# Index order: the 21 cm map is filled from input(local_0_start+i, j, k) (PS_21cm_mpi.c), i.e. render [i, j, k]; the
# He maps come from test_cells_Tb.py, which computes dTb_production from the render slices in render order
# (test_cells_Tb.py:596-602) and deposits the cells at render_index(pos, box, N, order) (466-470, order checked against
# the render density). r < 0: 3.46 cm emission where the 21 cm signal is low. Units: A (He) in muK, B (21 cm) in mK, so
# the printed b = P_AB/P_BB is in muK/mK (regression slope of He on H, = r sqrt(P_AA/P_BB)); r is unit-free.
# Output: logs/crossHHe_<job>.out (tables) and $OUT/cross_{cell,prod}_HHe_NNN.npz.
#   mkdir -p logs && sbatch run_cross_h_he.sh
# Default pairs: the six full snapshots at z = 8.90-5.00 whose exact render has a 21 cm map (no map at renders 226,
# 256, 280, 326, 386: snapshots 74, 80, 86, 97, 111 need new 21 cm maps first).

U=${U:-/orcd/data/mvogelsb/004/chcho}
H=${H:-$U/Tb_maps_prod/H_real_wf}
OUT=${OUT:-$U/cross_h_he}
PAIRS=${PAIRS:-"57:184 66:209 92:304 102:346 106:364 116:406"}   # full snapshot : render

source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f cross_spectrum.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
mkdir -p "$OUT"
echo "host $(hostname), $(date), commit $(git rev-parse --short HEAD)"
one() { local m=( $1 ); [ ${#m[@]} -eq 1 ] && [ -f "${m[0]}" ] || { echo "need exactly one file for $1: ${m[*]}" >&2; exit 1; }; echo "${m[0]}"; }
for pr in $PAIRS; do
    s=${pr%%:*}; r=${pr##*:}; S=$(printf %03d $s)
    cm=$(one "$U/cell_test*/cellmap_He_$S.hdf5")
    rin=$(dirname "$cm")/RIN_cell_He_$S.hdf5; [ -f "$rin" ] || rin=   # from the same cell_test directory as cm
    A_cell=${rin:+$rin:rin}; A_cell=${A_cell:-$cm:dTb_cell}
    Hmap=$(one "$H/RIN_$r.hdf5")
    # the two maps must be at the same redshift (Redshift attributes where present, else the file headers)
    python - "$r" "$Hmap" "${A_cell%%:*}" "$cm" <<'EOF'
import sys, h5py
render = int(sys.argv.pop(1))
for p in sys.argv[2:]:                  # the gas-cell files record their render (RIN_cell_He: render_snap)
    with h5py.File(p, "r") as f:
        if "render_snap" in f.attrs and int(f.attrs["render_snap"]) != render:
            sys.exit("  %s is for render %d, not %d" % (p, int(f.attrs["render_snap"]), render))
        if int(f.attrs.get("J_interp", 0)) != 0:               # J at the matching render only (interpolated J: comparison)
            sys.exit("  %s uses interpolated J" % p)
        if "n_empty_pixels_production" in f.attrs:
            print("  %s: n_empty_pixels_production = %d" % (p.split("/")[-1], int(f.attrs["n_empty_pixels_production"])))
def z_of(p):
    with h5py.File(p, "r") as f:
        for o in [f[k] for k in f if isinstance(f[k], h5py.Dataset)] + [f] + ([f["Header"]] if "Header" in f else []):
            for key in ("Redshift", "redshift", "z"):
                if key in o.attrs:
                    return float(o.attrs[key])
    return None
zs = [z_of(p) for p in sys.argv[1:]]
print("  redshift: 21 cm map %s, 3.46 cm map %s, cellmap %s" % tuple(zs))
known = [z for z in zs if z is not None]
if not known or zs[0] is None:
    sys.exit("  cannot read the 21 cm map redshift")
if max(known) - min(known) > 2e-3:
    sys.exit("  redshifts differ: wrong pair")
EOF
    echo; echo "===== full snapshot $s, render $r: gas-cell 3.46 cm map x 21 cm map"
    python -u cross_spectrum.py --a "$A_cell" --b "$Hmap:rin" --out "$OUT/cross_cell_HHe_$S.npz"
    echo; echo "===== full snapshot $s, render $r: 640^3 production 3.46 cm map x 21 cm map (for comparison)"
    python -u cross_spectrum.py --a "$cm:dTb_production" --b "$Hmap:rin" --out "$OUT/cross_prod_HHe_$S.npz"
done
echo "done $(date)"
