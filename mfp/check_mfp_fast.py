"""Compare one x-slab of the fast MFP program with what the original programs wrote for the same render, bit for bit.

    python mfp/check_mfp_fast.py FAST_SLAB_FILE REF_DIR

REF_DIR is the LUMINA_{hydrogen,helium}_Vol directory of the production run. References used, whatever exists:
  .slabs_NNN/slab_NNN_IIII.hdf5   (original ray loop, lumina-mfp-split): all datasets and attributes
  .ckpt_NNN/ckpt_NNN.hdf5         (single-node program): mfp_avgs of the slab, the mean of 192 rays for every cell
Exit code 0 only if there is at least one reference and nothing differs.
"""
import os
import re
import sys

import h5py
import numpy as np

fast, ref_dir = sys.argv[1:3]
snap, ix = re.fullmatch(r'slab_(\d{3})_(\d{4})\.hdf5', os.path.basename(fast)).groups()
i = int(ix)
n_ref = n_bad = 0


def compare(name, a, b):
    """Bits, not values: -0 and 0, or two NaNs, would count as different."""
    global n_bad
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        n_bad += 1
        print(f'  {name}: DIFFERENT type or shape: {a.dtype} {a.shape}, {b.dtype} {b.shape}')
        return
    if a.tobytes() == b.tobytes():
        print(f'  {name}: identical ({a.size} values)')
        return
    n_bad += 1
    d = a != b
    print(f'  {name}: DIFFERENT in {np.count_nonzero(d)} of {a.size} values')


with h5py.File(fast, 'r') as f:
    N = int(f.attrs['Ngrid'])
    print(f'{fast}: render {snap}, slab {i}, {np.count_nonzero(f["mfp_avgs"][()])} ionized cells, '
          f'{int(f["mfp_hist"][()].sum())} rays')

    p = f'{ref_dir}/.slabs_{snap}/slab_{snap}_{ix}.hdf5'
    if os.path.exists(p):
        n_ref += 1
        print('reference', p)
        with h5py.File(p, 'r') as g:
            if set(f) != set(g) or set(f.attrs) != set(g.attrs):
                n_bad += 1
                print('  DIFFERENT lists of datasets or attributes')
            else:
                for k in sorted(f):
                    compare(k, f[k][()], g[k][()])
                for k in sorted(f.attrs):
                    if np.asarray(f.attrs[k]).tobytes() != np.asarray(g.attrs[k]).tobytes():
                        n_bad += 1
                        print(f'  attribute {k}: DIFFERENT: {f.attrs[k]!r}, {g.attrs[k]!r}')
                print(f'  {len(f.attrs)} attributes compared')

    p = f'{ref_dir}/.ckpt_{snap}/ckpt_{snap}.hdf5'
    if os.path.exists(p):
        with h5py.File(p, 'r') as g:
            if i < int(g.attrs['next_slab']):
                n_ref += 1
                print('reference', p)
                compare('mfp_avgs', f['mfp_avgs'][()], g['mfp_avgs'][i * N * N:(i + 1) * N * N])
                for k in sorted(set(f.attrs) & set(g.attrs)):
                    if np.asarray(f.attrs[k]).tobytes() != np.asarray(g.attrs[k]).tobytes():
                        n_bad += 1
                        print(f'  attribute {k}: DIFFERENT: {f.attrs[k]!r}, {g.attrs[k]!r}')

if n_ref == 0:
    sys.exit('RESULT: NO REFERENCE for this slab')
print(f'RESULT: {"IDENTICAL" if n_bad == 0 else "DIFFERENT"} ({n_ref} reference files)')
sys.exit(1 if n_bad else 0)
