"""Read the production MFP histograms and recover the plotted summary without loading maps.

On Engaging: OPENBLAS_NUM_THREADS=1 python mfp.py > mfp.tsv
The last native bin contains both rays at the cap and endpoints within one bin of it.
"""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np


def measure(path):
    before = path.stat()
    with h5py.File(path, "r") as f:
        header = f["Header"].attrs
        z = float(header["Redshift"])
        cell = float(header["BoxSize"]) / (1000 * header["HubbleParam"] * header["NumPixels"])
        samples = int(header["NumBinsPerCell"])
        directions = int(header["NumDirections"])
        data = f["mfp_hist"][:]
    digest = hashlib.sha256(data.tobytes()).hexdigest()
    counts = data.astype(np.int64)
    if counts.min() < 0:
        if data.dtype.itemsize != 4:
            raise ValueError(f"Unexpected negative 64-bit count in {path}")
        counts[counts < 0] += 2**32
    total = int(sum(counts))
    if total % directions or directions != 192:
        raise ValueError(f"Incomplete direction sets in {path}")
    edges = np.arange(counts.size + 1) * (cell / samples)
    if not np.isclose(edges[-1], 1000) or path.stat().st_mtime_ns != before.st_mtime_ns:
        raise ValueError(f"Unexpected histogram extent or changing input in {path}")
    # A linear native-bin cumulative sum integrates BSD.ipynb's overlap weighting.
    cdf = np.r_[0, counts.cumsum()]
    plot = np.r_[0.1, np.geomspace(cell, 1000, 1_000_001)]
    w = np.diff(np.interp(plot, edges, cdf))
    centres = np.sqrt(plot[1:] * plot[:-1])
    centres[0] = cell
    if total and w.sum():
        keep = w > 0
        q = np.interp([0.16, 0.5, 0.84], w[keep].cumsum() / w.sum(), centres[keep])
        native = (np.searchsorted(cdf[1:], 0.5 * total) + 0.5) * cell / samples
        stats = [w @ centres / w.sum(), *q, native, cdf[samples]/total, counts[-1]/total]
    else:
        stats = [np.nan] * 7
    return [path.parent.name, path.stem.split("_")[-1], f"{z:.6f}", total,
            *(f"{x:.8g}" for x in stats), before.st_size, before.st_mtime_ns, digest]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/orcd/data/mvogelsb/004/chcho/mfp-bubbles-thesan/output"))
    args = parser.parse_args()
    print("series\tsnapshot\tz\trays\tmean_cMpc\tp16_cMpc\tmedian_cMpc\tp84_cMpc\tnative_median_bin_cMpc\tfraction_subcell\tfraction_last_bin\tfile_bytes\tmtime_ns\thistogram_sha256")
    for species in ("hydrogen", "helium"):
        directory = args.output_root / f"LUMINA_{species}_Vol"
        paths = sorted(directory.glob("mfp_*.hdf5"))
        if not paths:
            raise FileNotFoundError(directory)
        for path in paths:
            print(*measure(path), sep="\t")


if __name__ == "__main__":
    main()
