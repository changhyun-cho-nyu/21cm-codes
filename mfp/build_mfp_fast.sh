#!/bin/bash
# Build the fast version of the slabs step (mfp/lumina-mfp-fast.cc), on the login node:
#   bash mfp/build_mfp_fast.sh
#   -> mfp/lumina-mfp-fast-{H,He}-{v3,v4}   (v3 = AVX2, v4 = AVX-512; run_mfp_split.sh picks what the node has)
# Does not touch the other MFP programs, which running and waiting jobs use.
# -ffp-contract=off is required: with fused multiply-adds the last digit would differ from the original program.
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
    for V in v3 v4; do
        W=; [ $V = v3 ] || W=-mprefer-vector-width=512
        $CXX -fopenmp -std=c++14 -O3 -march=x86-64-$V $W -ffp-contract=off $D -DMFP_SRC_SHA="\"$SHA\"" -I$HDF5/include \
            lumina-mfp-fast.cc -o lumina-mfp-fast-$L-$V -L$HDF5/lib -Wl,-rpath,$HDF5/lib -lhdf5 -lz
    done
done
# the compiler must be the one of the other MFP programs (12.2.0): the standard library decides some float/double calls
echo "compiler: $($CXX --version | head -1)"
echo "built $(pwd)/lumina-mfp-fast-{H,He}-{v3,v4}, single-node source sha1 $SHA"
