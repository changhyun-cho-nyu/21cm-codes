"""
coarsen_opacity.py
==================
Absorber densities of the gas cells (B1280, opacity_cells.py: only star-forming cells transparent) averaged onto 640^3, for
the He-band J at 640^3 (run_He640.sh). Every 640^3 voxel gets the mean comoving density of its 2x2x2 voxels: the same atoms.

  python coarsen_opacity.py <B1280/opacity_NNN.hdf5> <B640/opacity_NNN.hdf5>
"""
import os
import sys

import h5py
import numpy as np

src, dst = sys.argv[1:3]
F = 2
if os.path.exists(dst):
    sys.exit(f"STOP: {dst} exists")
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
with h5py.File(src, "r") as fi, h5py.File(dst + ".part", "w") as fo:
    if int(fi.attrs["sf_mask"]) != 1:
        sys.exit(f"STOP: star-forming gas is not transparent in {src}")
    for name in ("n_HI", "n_HeI"):
        d = fi[name]
        N = d.shape[0]
        if d.shape != (N, N, N) or N % F:
            sys.exit(f"STOP: shape {d.shape} of {name} in {src}")
        n = N // F
        o = fo.create_dataset(name, shape=(n, n, n), dtype=np.float32, chunks=(min(16, n), n, n),
                              compression="gzip", compression_opts=4)
        o.attrs["units"] = "comoving cm^-3"
        step = min(16, n)
        s_in = s_out = 0.0
        for i in range(0, n, step):
            a = d[i * F:(i + step) * F].astype(np.float64)
            if not np.isfinite(a).all() or a.min() < 0:
                sys.exit(f"STOP: negative or not finite values in {name} of {src}")
            b = a.reshape(a.shape[0] // F, F, n, F, n, F).mean(axis=(1, 3, 5)).astype(np.float32)
            o[i:i + step] = b
            s_in += a.sum() / F ** 3
            s_out += b.sum(dtype=np.float64)
        print(f"{name}: {N}^3 -> {n}^3, mean {s_in / n ** 3:.6e} comoving cm^-3, sum after / before {s_out / s_in:.9f}", flush=True)
        if not abs(s_out / s_in - 1) < 1e-6:
            sys.exit(f"STOP: {name} is not conserved")
    for k, v in fi.attrs.items():
        fo.attrs[k] = v
    fo.attrs["factor"] = float(fi.attrs["factor"]) * F
    fo.attrs["variant"] = f"mean of {F}x{F}x{F} voxels of {src}"
os.replace(dst + ".part", dst)
print(f"wrote {dst}", flush=True)
