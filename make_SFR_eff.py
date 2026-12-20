"""
make_SFR_eff.py
===============
Effective star formation rate boxes for compute_Jalpha.c (H band) and
compute_Jalpha_He.c (He II band), so that each voxel emits according to its
OWN recent star formation history instead of "lifetime yield x current SFR".

The emissivity of a voxel at time t_k is the sum over the stars formed in it
at earlier times t, each emitting at its current age t_k - t:
    eps(x, t_k) = (1/m_p) Int SFR(x, t) sum_j w_j(t) l_j(t_k - t) dt,
with l_j(tau) the BPASS band photon rate per unit mass at age tau and
metallicity Z_j, and w_j(t) the young-star metallicity weights of the stars
formed at t (Z_weights.txt). The J_alpha codes use eps = SFR x eps_mix(nu, z),
eps_mix = sum_j w_j(z) N_j(nu) the lifetime yield, so they give the right
emissivity if they read
    SFR_eff(x, t_k) = Int SFR(x, t) sum_j w_j(t) l_j(t_k - t) dt / sum_j w_j(t_k) N_j
                    = sum_m W_km SFR(x, t_m)
instead of SFR. For an SFR constant over the window, SFR_eff = SFR times the
fraction of the lifetime yield emitted within the window.

How it is computed
------------------
* Times: each render file's Header/Redshift (the attribute the C codes read)
  is converted to cosmic time with the LUMINA cosmology. No regular spacing
  is assumed anywhere.
* SFR(x, t) is linear in t between consecutive render snapshots and zero
  before the first snapshot. (The C codes interpolate the boxes they read
  linearly in z; for the 2-5 Myr snapshot spacing the interpolation weights
  differ by <= 1.2e-3 at z <= 10, 8e-3 at z = 25: negligible.)
* Only stars younger than TAU_MAX contribute: 300 Myr for the H band, 100 Myr
  for the He II band (>= 94% and >= 96% of the lifetime yield). Older stars
  are dropped, so SFR_eff is slightly low for an old, steady population.
* W_km is built once per band by integrating the BPASS age profile (constant
  within each BPASS age bin, as in load_spectrum) against the linear-in-time
  SFR, on an age grid of D_AGE_MYR, with the metallicity weights at each
  cohort's formation time.
* The boxes are then processed a slab of planes at a time, stepping forward
  in time and keeping in memory only the past slabs still inside a window;
  every input box is read once per slab and in total once.

Outputs (same Header attributes as the inputs, dataset name StarFormationRate
so the C codes need no change; attributes 'content', 'band', 'tau_max_Myr', 'stride',
'plane_range' and 'complete' (0 until every slab is written)):
  <out>/H/All/All_NNN.hdf5                              -> compute_Jalpha.c   (sfr_dir argument)
  <out>/He/StarFormationRate/StarFormationRate_NNN.hdf5 -> compute_Jalpha_He.c (-DSFR_DIR_OLD=...)
  <out>/SFR_eff_summary.csv: per snapshot z, t, window size and box means.

Usage
-----
  python make_SFR_eff.py --out /path/to/SFR_eff --weights Z_weights.txt [--planes 32]

Convergence test of the linear-in-time interpolation (compare_SFR_eff.py):
  --stride S            keep every S-th snapshot (in time order), starting from the first
  --plane-range I0 I1   process only planes I0 <= i < I1 (the rest of each box stays zero)
e.g. on the same 64 planes:
  python make_SFR_eff.py --out test/s1 --weights W --plane-range 0 64
  python make_SFR_eff.py --out test/s2 --weights W --plane-range 0 64 --stride 2
  python compare_SFR_eff.py test/s1 test/s2

Finishing an interrupted run (2026-12-19):
  --resume-from OLD     take the planes already written in OLD/{H,He}/... and compute only the missing ones.
OLD is only read. Each finished file appears in --out under its final name when every plane is in it
(complete = 1); until then it is <name>.part. Files already finished in --out are kept, so the same command
can be repeated. Without --resume-from every output is created anew (an existing run in --out is overwritten).
"""
import argparse
import os
import shutil
import sys
import time

import h5py
import numpy as np

try:                                       # registers extra HDF5 filters if needed
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

from make_Z_snapshots import BPASS_FILE, H0_S, MYR_S, OL, OM, bpass_band_rates, logZ_split

RENDER_DIRS = [
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_640",
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_below_z_4p75_new/postprocessing/ren_640",
]
IN_PATTERN = "All/All_{:03d}.hdf5"         # as read by compute_Jalpha.c
DSET = "StarFormationRate"
N_SNAPS = 709
TAU_MAX_MYR = {"H": 300.0, "He": 100.0}
OUT_PATTERN = {"H": "H/All/All_{:03d}.hdf5",
               "He": "He/StarFormationRate/StarFormationRate_{:03d}.hdf5"}
D_AGE_MYR = 0.02                           # age-integration step (first BPASS bin is 1.12 Myr wide)

_PREF = 2.0 / (3.0 * H0_S * np.sqrt(OL)) / MYR_S   # Myr
_A = np.sqrt(OL / OM)

def t_of_z(z):
    """Cosmic time [Myr] at redshift z (flat LCDM, as in the C codes' H(z))."""
    return _PREF * np.arcsinh(_A * (1.0 + np.asarray(z, float))**-1.5)

def z_of_t(t):
    return (np.sinh(np.asarray(t, float) / _PREF) / _A)**(-2.0 / 3.0) - 1.0

# ---------------------------------------------------------------- inputs
def find_snapshots(dirs, n_snaps):
    """(snap, path, z) for every render snapshot found (first directory first),
    ordered in time; the redshift is read from each file's header."""
    out = []
    for s in range(n_snaps):
        path = next((p for p in (os.path.join(d, IN_PATTERN.format(s)) for d in dirs) if os.path.exists(p)), None)
        if path is None:
            print(f"  WARNING: snapshot {s:03d} not found in any directory, skipped")
            continue
        with h5py.File(path, "r") as f:
            out.append((s, path, float(f["Header"].attrs["Redshift"])))
    out.sort(key=lambda r: -r[2])                                       # high z (early) first
    z = np.array([r[2] for r in out])
    if np.any(np.diff(z) >= 0):
        sys.exit("ERROR: two snapshots have the same redshift")
    if [r[0] for r in out] != sorted(r[0] for r in out):
        print("  WARNING: snapshot numbers are not in time order; using the header redshifts")
    return out

def read_weights(path, Zg):
    """Young-star metallicity weights, same rules as load_Z_weights() in the C codes."""
    zs, rows, grid_ok = [], [], False
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "Z_grid =" in line:
                    g = np.array(line.split("Z_grid =")[1].split(), float)
                    if g.size != Zg.size or np.any(np.abs(np.log10(g) - np.log10(Zg)) > 1e-3 * (np.abs(np.log10(Zg)) + 1)):
                        sys.exit(f"ERROR: Z_grid in {path} does not match the BPASS metallicities")
                    grid_ok = True
                continue
            v = line.split()
            if len(v) < 1 + Zg.size:
                continue
            w = np.array(v[1:1 + Zg.size], float)
            if w.sum() > 0:
                zs.append(float(v[0])); rows.append(w / w.sum())
    if not zs:
        sys.exit(f"ERROR: no usable rows in {path}")
    if not grid_ok:
        print(f"  WARNING: {path} has no Z_grid line to check")
    o = np.argsort(zs)
    return np.array(zs)[o], np.array(rows)[o]

def weights_at(zs, W, z):
    """(len(z), N_Z) weights: linear in z between rows, end rows held."""
    z = np.atleast_1d(np.asarray(z, float))
    return np.stack([np.interp(z, zs, W[:, j]) for j in range(W.shape[1])], axis=1)

# ---------------------------------------------------------------- weights
def build_W(t, z_snap, rates, tau_lo, tau_hi, wz, ww, tau_max):
    """W[k, m]: contribution of SFR at snapshot m to SFR_eff at snapshot k.
    rates: (N_Z, N_age) band photon rate per baryon, constant within age bins."""
    n = t.size
    N_life = (rates * ((tau_hi - tau_lo) * MYR_S)[None, :]).sum(axis=1)  # (N_Z,) lifetime yield
    tau = np.arange(0.5 * D_AGE_MYR, tau_max, D_AGE_MYR)                  # age-grid midpoints [Myr]
    ib = np.clip(np.searchsorted(tau_hi, tau, side="right"), 0, tau_hi.size - 1)
    W = np.zeros((n, n))
    for k in range(n):
        tf = t[k] - tau                                                   # formation times
        ok = tf >= t[0]                                                   # no stars before snapshot 0
        if not ok.any():
            continue
        tf, a = tf[ok], ib[ok]
        lam = np.einsum("vj,jv->v", weights_at(wz, ww, z_of_t(tf)), rates[:, a])   # photons/s/baryon
        m = np.clip(np.searchsorted(t, tf, side="right") - 1, 0, n - 2)    # t[m] <= tf < t[m+1]
        u = (tf - t[m]) / (t[m + 1] - t[m])                                # linear SFR between snapshots
        c = lam * (D_AGE_MYR * MYR_S)
        W[k] = (np.bincount(m, weights=c * (1 - u), minlength=n)
                + np.bincount(m + 1, weights=c * u, minlength=n))
        W[k] /= float(weights_at(wz, ww, z_snap[k])[0] @ N_life)
    return W

# ---------------------------------------------------------------- boxes
def create_file(path, band, N, attrs, stride, plane_range):
    with h5py.File(path, "w") as f:
        g = f.create_group("Header")
        for k, v in attrs.items():
            g.attrs[k] = v
        c = (min(16, N), min(128, N), min(128, N))
        d = f.create_dataset(DSET, shape=(N, N, N), dtype="f4", chunks=c,
                             compression="gzip", compression_opts=4, fillvalue=0.0)
        d.attrs["content"] = ("effective SFR [Msun/yr per voxel]: SFR history weighted by the "
                              "BPASS band photon rate at each age, normalised by the lifetime yield")
        d.attrs["band"] = band
        d.attrs["tau_max_Myr"] = TAU_MAX_MYR[band]
        d.attrs["stride"] = stride
        d.attrs["plane_range"] = plane_range
        d.attrs["complete"] = 0             # set to 1 only after every slab is written

def create_outputs(snaps, out_root, bands, N, in_attrs, stride, plane_range):
    for band in bands:
        for (s, path, z) in snaps:
            p = os.path.join(out_root, OUT_PATTERN[band].format(s))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            create_file(p, band, N, in_attrs[s], stride, plane_range)

# ---------------------------------------------------------------- finishing an interrupted run
MAX_REBUILD = 3                            # more unusable files than this: not the directory of an interrupted run

def planes_written(path, band, N, zk, planes):
    """(planes 0 .. n-1 stored in an output of this code, reason if it cannot be used). The slabs are written in
    order and only written chunks are allocated in the file; n is rounded down to whole slabs."""
    try:
        with h5py.File(path, "r") as f:
            d = f[DSET]
            b = d.attrs["band"]
            if ((b.decode() if isinstance(b, bytes) else b) != band or d.shape != (N, N, N) or int(d.attrs["stride"]) != 1
                    or list(d.attrs["plane_range"]) != [0, N] or float(d.attrs["tau_max_Myr"]) != TAU_MAX_MYR[band]
                    or float(f["Header"].attrs["Redshift"]) != zk):
                sys.exit(f"ERROR: {path} was made with other settings (band, tau_max, stride, planes or redshift)")
            c = d.chunks
            per_row = -(-N // c[1]) * -(-N // c[2])
            rows = [d.id.get_chunk_info_by_coord((i, 0, 0)).byte_offset is not None for i in range(0, N, c[0])]
            n = rows.index(False) if False in rows else len(rows)
            if any(rows[n:]) or d.id.get_num_chunks() != n * per_row:
                return 0, "its chunks are not a whole number of planes"
            n = min(N, n * c[0])
            return (n if n == N else n - n % planes), ""
    except (OSError, KeyError, RuntimeError, ValueError) as e:
        return 0, f"cannot be read ({type(e).__name__}: {str(e)[:120]})"

def slab_eff(i0, i1, need, snaps, Wb, first_m):
    """Yield (k, {band: SFR_eff planes i0..i1-1}, sum of SFR) for need = {k: bands}; same arithmetic as the loop in main()."""
    last = {}                                                              # input m -> last k that uses it
    for k in sorted(need):
        last[k] = max(last.get(k, k), k)                                   # its own SFR: for the summary
        for m in range(first_m[k], k + 1):
            if any(Wb[b][k, m] != 0.0 for b in need[k]):
                last[m] = k
    buf = {}
    for k in sorted(last):
        with h5py.File(snaps[k][1], "r") as f:
            sl = f[DSET][i0:i1].astype(np.float32)
        np.maximum(sl, 0.0, out=sl)
        flat = sl.ravel()
        nzi = np.flatnonzero(flat)
        buf[k] = (nzi, flat[nzi].astype(np.float64)) if nzi.size else None
        if k in need:
            out = {}
            for band in need[k]:
                W = Wb[band]; idx, val = [], []
                for m in range(first_m[k], k + 1):
                    if W[k, m] != 0.0 and buf.get(m) is not None:
                        idx.append(buf[m][0]); val.append(W[k, m] * buf[m][1])
                if idx:
                    out[band] = np.bincount(np.concatenate(idx), weights=np.concatenate(val),
                                            minlength=flat.size).astype(np.float32).reshape(sl.shape)
                else:
                    out[band] = np.zeros_like(sl)
            yield k, out, sl.sum(dtype=np.float64)
        for m in [m for m in buf if last[m] <= k]:
            del buf[m]

def resume(args, snaps, z, Wb, first_m, N, in_attrs):
    old, new, n = args.resume_from, args.out, len(snaps)
    if os.path.realpath(old) == os.path.realpath(new):
        sys.exit("ERROR: --out must not be the --resume-from directory")
    if args.stride != 1 or args.plane_range:
        sys.exit("ERROR: --resume-from works on the full cadence and the whole box only")
    if N % args.planes or args.planes % min(16, N):
        sys.exit(f"ERROR: --resume-from needs --planes to be a multiple of {min(16, N)} and to divide {N}")
    fold = lambda b, k: os.path.join(old, OUT_PATTERN[b].format(snaps[k][0]))
    fnew = lambda b, k: os.path.join(new, OUT_PATTERN[b].format(snaps[k][0]))
    if not os.path.isdir(old):
        sys.exit(f"ERROR: --resume-from {old} is not a directory")
    print(f"resuming {old} -> {new}")
    have, kept, bad = {}, 0, []
    for b in args.bands:
        for k in range(n):
            if os.path.exists(fnew(b, k)):
                m, why = planes_written(fnew(b, k), b, N, z[k], args.planes)
                if m == N:
                    with h5py.File(fnew(b, k), "r") as f:
                        m = N if int(f[DSET].attrs["complete"]) == 1 else 0
                if m != N:
                    sys.exit(f"ERROR: {fnew(b, k)} exists but is not a finished file ({why or 'planes missing or complete = 0'}): "
                             "move it away first")
                kept += 1
                continue
            have[b, k], why = planes_written(fold(b, k), b, N, z[k], args.planes)
            if have[b, k] == 0:
                bad.append((b, k)); print(f"  {fold(b, k)}: nothing usable{', ' + why if why else ''}")
    # the files written in the last hour of the old run: read their planes back (a write may have been lost at the end)
    mt = {key: os.path.getmtime(fold(*key)) for key, v in have.items() if v}
    recent = sorted(key for key in mt if mt[key] > max(mt.values()) - 3600)
    for b, k in recent:
        try:
            with h5py.File(fold(b, k), "r") as f:
                for i in range(0, have[b, k], args.planes):
                    f[DSET][i:i + args.planes]
        except (OSError, RuntimeError) as e:
            have[b, k] = 0; bad.append((b, k)); print(f"  {fold(b, k)}: its planes cannot be read ({str(e)[:120]})")
    print(f"  {len(recent)} files of the old run's last hour read back", flush=True)
    if len(bad) > MAX_REBUILD:
        sys.exit(f"ERROR: {len(bad)} files of {old} are missing or unusable (more than {MAX_REBUILD}): wrong directory?")
    for b, k in bad:
        print(f"  {b} snapshot {snaps[k][0]}: all its planes are computed")
    for b in args.bands:
        h = [have[b, k] for k in range(n) if (b, k) in have]
        print(f"  {b}: " + (", ".join(f"{h.count(v)} files with planes 0-{v - 1}" if v else f"{h.count(0)} files with none"
                                      for v in sorted(set(h), reverse=True)) or "nothing left"))
    print(f"  {kept} files already finished in {new}")
    if not have:
        return

    # the missing planes must come from the same inputs as the stored ones: recompute one stored slab for snapshots whose
    # age windows together reach back to the first snapshot, and compare
    stored = sorted({v for v in have.values() if 0 < v < N}) or [v for v in have.values() if v]
    if stored:
        v = stored[-1]
        ks = [k for k in range(n) if any(have.get((b, k), 0) >= v for b in args.bands)]
        k, need = ks[-1], {}
        while True:
            need[k] = [b for b in args.bands if have.get((b, k), 0) >= v]
            lower = [q for q in ks if q < k]
            if not lower or first_m[k] == 0:
                break
            k = max([q for q in lower if q <= first_m[k]] or lower[:1])
        t0 = time.time()
        for k, E, _ in slab_eff(v - args.planes, v, need, snaps, Wb, first_m):
            for b in E:
                with h5py.File(fold(b, k), "r") as f:
                    S = f[DSET][v - args.planes:v]
                off = int(np.count_nonzero(~(np.abs(S - E[b]) <= 1e-6 * np.maximum(np.abs(S), np.abs(E[b])))))
                print(f"  check, snapshot {snaps[k][0]} {b}, planes {v - args.planes}-{v - 1}: {np.count_nonzero(S)} cells > 0, "
                      f"{np.count_nonzero(S != E[b])} differ from the stored ones, {off} by more than 1e-6", flush=True)
                if off:
                    sys.exit("ERROR: the stored planes are not reproduced: different inputs or code; nothing written")
        print(f"  check passed, {(time.time() - t0) / 60:.1f} min", flush=True)

    todo = {key: set(range(v, N, args.planes)) for key, v in have.items()}
    s_sfr, s_eff, started = {}, {}, set()

    def finish(b, k):
        part = fnew(b, k) + ".part"
        with h5py.File(part, "r+") as f:
            d = f[DSET]
            if d.id.get_num_chunks() != int(np.prod([-(-N // c) for c in d.chunks])):
                sys.exit(f"ERROR: {part} does not hold every plane")
            d.attrs["complete"] = 1
        fd = os.open(part, os.O_RDWR); os.fsync(fd); os.close(fd)           # on disk before it gets its final name
        os.replace(part, fnew(b, k))

    def start(b, k):
        """<name>.part = a copy of the old file, or an empty file if nothing in the old one is usable."""
        part = fnew(b, k) + ".part"
        os.makedirs(os.path.dirname(part), exist_ok=True)
        if have[b, k]:
            shutil.copyfile(fold(b, k), part)
            if os.path.getsize(part) != os.path.getsize(fold(b, k)):
                sys.exit(f"ERROR: incomplete copy {part}")
        else:
            create_file(part, b, N, in_attrs[snaps[k][0]], 1, np.array([0, N], np.int32))
        started.add((b, k))

    for (b, k) in [key for key, t in todo.items() if not t]:               # every plane was already in the old file
        start(b, k); finish(b, k); del todo[b, k]
    t_start = time.time()
    # last slab first: with slabs written in order, that one completes most files
    for i0 in sorted({i for t in todo.values() for i in t}, reverse=True):
        i1 = i0 + args.planes
        need = {}
        for (b, k), t in todo.items():
            if i0 in t:
                need.setdefault(k, []).append(b)
        print(f"  planes {i0}-{i1 - 1}: snapshots {snaps[min(need)][0]}-{snaps[max(need)][0]} ({len(need)})", flush=True)
        for j, (k, E, tot) in enumerate(slab_eff(i0, i1, need, snaps, Wb, first_m)):
            for b in E:
                if (b, k) not in started:
                    start(b, k)
                with h5py.File(fnew(b, k) + ".part", "r+") as f:
                    f[DSET][i0:i1] = E[b]
                s_sfr[b, k] = s_sfr.get((b, k), 0.0) + tot
                s_eff[b, k] = s_eff.get((b, k), 0.0) + E[b].sum(dtype=np.float64)
                todo[b, k].discard(i0)
                if not todo[b, k]:
                    finish(b, k); del todo[b, k]
            if j % 25 == 24:
                print(f"    snapshot {snaps[k][0]} written, {(time.time() - t_start) / 60:.1f} min elapsed", flush=True)
        left = sorted({snaps[k][0] for (_, k) in todo})
        print(f"  planes {i0}-{i1 - 1} done, {(time.time() - t_start) / 60:.1f} min elapsed; "
              f"{len(todo)} files unfinished" + (f" (first snapshot {left[0]})" if left else ""), flush=True)
    csv = os.path.join(new, "SFR_eff_resume_summary.csv")                  # sums over the computed planes only
    with open(csv, "w") as f:
        f.write("band,snap,redshift,planes_taken,planes_computed,ratio_computed_planes\n")
        for (b, k) in sorted(have):
            r = s_eff[b, k] / s_sfr[b, k] if s_sfr.get((b, k), 0.0) > 0 else float("nan")
            f.write(f"{b},{snaps[k][0]},{z[k]:.6f},{have[b, k]},{N - have[b, k]},{r:.6g}\n")
    print(f"every file finished; wrote {csv}")

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dirs", nargs="+", default=RENDER_DIRS, help="render directories, searched in order")
    p.add_argument("--out", required=True, help="output root directory")
    p.add_argument("--weights", required=True, help="Z_weights.txt from make_Z_snapshots.py")
    p.add_argument("--bpass", default=BPASS_FILE)
    p.add_argument("--bands", nargs="+", default=["H", "He"], choices=["H", "He"])
    p.add_argument("--planes", type=int, default=32, help="planes per slab (memory ~ window x planes x N^2 x 4 B)")
    p.add_argument("--n-snaps", type=int, default=N_SNAPS)
    p.add_argument("--tau-max-H", type=float, default=TAU_MAX_MYR["H"])
    p.add_argument("--tau-max-He", type=float, default=TAU_MAX_MYR["He"])
    p.add_argument("--stride", type=int, default=1, help="keep every S-th snapshot (convergence test)")
    p.add_argument("--plane-range", type=int, nargs=2, metavar=("I0", "I1"), help="process planes I0..I1-1 only")
    p.add_argument("--resume-from", metavar="OLD", help="interrupted run whose written planes are kept (see above)")
    args = p.parse_args()
    TAU_MAX_MYR.update({"H": args.tau_max_H, "He": args.tau_max_He})
    if args.stride < 1:
        sys.exit("ERROR: --stride must be >= 1")

    print("finding snapshots ...")
    snaps = find_snapshots(args.dirs, args.n_snaps)
    if args.stride > 1:
        snaps = snaps[::args.stride]
        print(f"  --stride {args.stride}: keeping every {args.stride}th snapshot, {len(snaps)} left")
    z = np.array([r[2] for r in snaps]); t = t_of_z(z)
    dt = np.diff(t)
    print(f"  {len(snaps)} snapshots, z = {z[0]:.3f} .. {z[-1]:.3f}, t = {t[0]:.1f} .. {t[-1]:.1f} Myr, "
          f"spacing {dt.min():.2f} .. {dt.max():.2f} Myr (median {np.median(dt):.2f})")

    Zg, tau_lo, tau_hi, rates = bpass_band_rates(args.bpass)
    wz, ww = read_weights(args.weights, Zg)
    print(f"  BPASS: {Zg.size} metallicities, {tau_lo.size} age bins up to {tau_hi[-1]:.0f} Myr; "
          f"weights: {wz.size} rows, z = {wz[0]:.2f} .. {wz[-1]:.2f}")

    Wb = {}
    for band in args.bands:
        t0 = time.time()
        Wb[band] = build_W(t, z, rates[band], tau_lo, tau_hi, wz, ww, TAU_MAX_MYR[band])
        win = (Wb[band] != 0).sum(axis=1)
        print(f"  W[{band}]: tau_max = {TAU_MAX_MYR[band]:g} Myr, window {win.min()} .. {win.max()} snapshots "
              f"(median {int(np.median(win))}), built in {time.time() - t0:.1f} s")

    n = len(snaps)
    nz_any = np.zeros((n, n), bool)
    for W in Wb.values():
        nz_any |= W != 0
    first_m = np.array([np.flatnonzero(nz_any[k])[0] if nz_any[k].any() else k for k in range(n)])
    last_use = np.array([np.flatnonzero(nz_any[:, m]).max() if nz_any[:, m].any() else m for m in range(n)])

    in_attrs = {}
    for (s, path, _) in snaps:
        with h5py.File(path, "r") as f:
            in_attrs[s] = dict(f["Header"].attrs)
            N = f[DSET].shape[0]
            chunks = f[DSET].chunks
    print(f"  boxes: {N}^3, input chunks {chunks}, slab = {args.planes} planes; "
          f"peak window {int((last_use - np.arange(n)).max()) + 1} slabs "
          f"~ {((last_use - np.arange(n)).max() + 1) * args.planes * N * N * 4 / 1e9:.1f} GB")
    if args.resume_from:
        resume(args, snaps, z, Wb, first_m, N, in_attrs)
        return
    p0, p1 = args.plane_range if args.plane_range else (0, N)
    if not 0 <= p0 < p1 <= N:
        sys.exit(f"ERROR: --plane-range must satisfy 0 <= I0 < I1 <= {N}")
    if (p0, p1) != (0, N):
        print(f"  --plane-range: planes {p0}..{p1 - 1} only")
    create_outputs(snaps, args.out, args.bands, N, in_attrs, args.stride, np.array([p0, p1], np.int32))

    sum_sfr = np.zeros(n); sum_eff = {b: np.zeros(n) for b in args.bands}
    t_start = time.time()
    for i0 in range(p0, p1, args.planes):
        i1 = min(p1, i0 + args.planes)
        buf = {}
        for k, (s, path, _) in enumerate(snaps):
            with h5py.File(path, "r") as f:
                sl = f[DSET][i0:i1].astype(np.float32)
            np.maximum(sl, 0.0, out=sl)                                    # as the C codes do
            sum_sfr[k] += sl.sum(dtype=np.float64)
            flat = sl.ravel()
            nzi = np.flatnonzero(flat)                                     # SFR is sparse: keep non-zeros only
            buf[k] = (nzi, flat[nzi].astype(np.float64)) if nzi.size else None
            for band, W in Wb.items():
                idx, val = [], []
                for m in range(first_m[k], k + 1):
                    if W[k, m] != 0.0 and buf.get(m) is not None:
                        idx.append(buf[m][0]); val.append(W[k, m] * buf[m][1])
                if idx:
                    E = np.bincount(np.concatenate(idx), weights=np.concatenate(val),
                                    minlength=flat.size).astype(np.float32).reshape(sl.shape)
                else:
                    E = np.zeros_like(sl)
                sum_eff[band][k] += E.sum(dtype=np.float64)
                with h5py.File(os.path.join(args.out, OUT_PATTERN[band].format(s)), "r+") as f:
                    f[DSET][i0:i1] = E
            for m in [m for m in buf if last_use[m] <= k]:
                del buf[m]
        el = time.time() - t_start
        print(f"  planes {i0:4d}-{i1 - 1:4d} done, {el / 60:.1f} min elapsed, "
              f"~{el / (i1 - p0) * (p1 - i1) / 60:.1f} min left", flush=True)

    # every slab is written: mark the files complete (the J_alpha codes refuse complete = 0)
    for band in args.bands:
        for (s, _, _) in snaps:
            with h5py.File(os.path.join(args.out, OUT_PATTERN[band].format(s)), "r+") as f:
                f[DSET].attrs["complete"] = 1

    csv = os.path.join(args.out, "SFR_eff_summary.csv")
    with open(csv, "w") as f:
        f.write("snap,redshift,t_Myr," + ",".join(f"window_{b},ratio_{b}" for b in args.bands) + ",mean_SFR\n")
        for k, (s, _, zk) in enumerate(snaps):
            cols = []
            for b in args.bands:
                r = sum_eff[b][k] / sum_sfr[k] if sum_sfr[k] > 0 else float("nan")
                cols += [str(int((Wb[b][k] != 0).sum())), f"{r:.6g}"]
            f.write(f"{s},{zk:.6f},{t[k]:.4f}," + ",".join(cols) + f",{sum_sfr[k] / ((p1 - p0) * N * N):.6e}\n")
    print(f"wrote {csv}")
    print("box-mean SFR_eff / SFR (compare with the R(z) of the global age test):")
    for zc in (20, 15, 12, 10, 8, 6, 5, 4, 3):
        k = int(np.argmin(np.abs(z - zc)))
        print(f"  z = {z[k]:6.3f}: " + "  ".join(
            f"{b}: {sum_eff[b][k] / sum_sfr[k]:.3f}" if sum_sfr[k] > 0 else f"{b}: n/a" for b in args.bands))

if __name__ == "__main__":
    main()
