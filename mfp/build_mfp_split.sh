#!/bin/bash
# Build the two programs that split one MFP render over several nodes (mfp/lumina-mfp-split.cc), on the login node:
#   bash mfp/build_mfp_split.sh
#   -> mfp/lumina-mfp-split-H, mfp/lumina-mfp-split-He
# Does not touch mfp/lumina-mfp-{H,He}, which the single-node jobs use.
set -eo pipefail
cd "$(dirname "$0")"
module load gcc openmpi/4.1.4 hdf5 >/dev/null 2>&1 || true
CXX=${MPICXX:-mpicxx}
command -v $CXX >/dev/null || { echo "no $CXX: run 'module load gcc openmpi/4.1.4 hdf5' first"; exit 1; }
HDF5=${HDF5:-/orcd/software/community/001/spack/pkg/hdf5/1.14.3/suffu3v}
# the sha1 of the included single-node source: the same value as in its programs and checkpoints
SHA=$(sha1sum lumina-mfp-hist-grid.cc | cut -c1-40)
for L in H He; do
    D=; [ $L = H ] || D=-DLINE_HE
    $CXX -fopenmp -std=c++14 -O3 $D -DMFP_SRC_SHA="\"$SHA\"" -I$HDF5/include lumina-mfp-split.cc -o lumina-mfp-split-$L \
        -L$HDF5/lib -Wl,-rpath,$HDF5/lib -lhdf5 -lz
done
echo "built $(pwd)/lumina-mfp-split-H and lumina-mfp-split-He, single-node source sha1 $SHA"
