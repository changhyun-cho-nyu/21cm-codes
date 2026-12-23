#!/bin/bash
#SBATCH --job-name=subVID
#SBATCH --output=logs/subVID_%j.out
#SBATCH --error=logs/subVID_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --partition=ou_mki
#SBATCH --mail-user=chcho@mit.edu
#SBATCH --mail-type=END,FAIL
#
# Sub-box VIDs of the hydrogen panel of fig:subbox from the 1280^3 21 cm map (user, 2026-12-23): make_subbox_vid.py, render
# 177 (<x_HII>_V = 0.1, z = 9.17), 125 sub-boxes of 256^3 (100 cMpc). The full-box VID must equal the VID figure's
# (VID/H_wf_1280/VID_H_177.csv), or the job stops. Output: VID/subbox/H_177_1280/ (H_177/, the 640^3 one, is not touched).
#   sbatch run_subbox_vid.sh
U=/orcd/data/mvogelsb/004/chcho
source ~/.bashrc
conda activate jupyter_env
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f make_subbox_vid.py ] || { echo "submit from the 21cm-codes directory"; exit 1; }
[ -f "$U/VID/H_wf_1280/VID_H_177.csv" ] || { echo "no $U/VID/H_wf_1280/VID_H_177.csv to check against"; exit 1; }
echo "$(date), commit $(git rev-parse --short HEAD), host $(hostname)"
python -u make_subbox_vid.py --line H --snap 177 --maps "$U/Tb_maps_1280/H_real_wf" --ref "$U/VID/H_wf_1280" --out "$U/VID/subbox"
echo "done $(date)"
