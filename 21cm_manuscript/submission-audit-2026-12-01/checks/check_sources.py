"""Rebuild the effective SFR in one 8³ region at z=6.29 from the BPASS spectra.

Only the Lyman-band frequencies and one small region in each SFR render are
read. Integrate the age-dependent band rate against each voxel's own history
with a 0.01 Myr midpoint step. The production integrator uses 0.02 Myr.
"""
import argparse
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np


def cosmic_time(z):
    # The production cosmology uses a flat matter + Lambda age relation.
    prefactor = 2 / (3 * .6766 * 100 * 3.241e-20 * np.sqrt(.6902672) * 3.15576e13)
    return prefactor * np.arcsinh(np.sqrt(.6902672/.30964144) / (1+z)**1.5)


def band_kernel(sed, edge, cutoff):
    freq = sed["freq"][:]
    use = np.where((freq >= .75*edge) & (freq <= edge))[0]
    assert len(use) > 1 and np.all(np.diff(use) == 1)
    ages = 1000 * np.maximum(sed["age"][:], 1.e-6)
    log_step = np.log(ages[len(ages)//2] / ages[len(ages)//2-1])
    lower, upper = ages*np.exp(-log_step/2), ages*np.exp(log_step/2)
    lower[0] = 0
    # Photon rate is proportional to the integral of L_nu/nu. Planck's
    # constant and the units per baryon cancel in the normalized SFR.
    n_metal = len(sed["metallicity"])
    selection = h5py.MultiBlockSlice(start=int(use[0]), count=n_metal*len(ages),
                                     stride=len(freq), block=len(use))
    lum = sed["Lnu"][selection].reshape(n_metal, len(ages), len(use))
    rates = np.trapezoid(lum/freq[use], freq[use], axis=-1)
    life = rates @ (upper-lower)
    covered = (rates @ np.clip(cutoff-lower, 0, upper-lower)) / life
    return upper, rates, life, covered


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/orcd/data/mvogelsb/004/chcho"))
    ap.add_argument("--renders", type=Path, default=Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_640"))
    ap.add_argument("--sed", type=Path, default=Path("/orcd/data/mvogelsb/004/ozier/ZOOM_XL/sharedData/bpass_spectra_bin_chab100_v2.2.1.hdf5"))
    args = ap.parse_args()
    region = np.s_[41:49, 109:117, 213:221]
    redshift, history = [], []
    for snap in range(190, 305):
        with h5py.File(args.renders / f"StarFormationRate/StarFormationRate_{snap:03d}.hdf5") as f:
            redshift.append(float(f["Header"].attrs["Redshift"]))
            history.append(np.maximum(0, f["StarFormationRate"][region]).ravel())
    redshift = np.array(redshift)
    time = cosmic_time(redshift)
    history = np.array(history)
    assert np.all(np.diff(time) > 0) and time[-1]-time[0] > 300
    rows = np.loadtxt(args.root / "cell_by_cell/hydrogen/Z_weights.txt")
    rows = rows[rows[:,1:].sum(axis=1)>0]
    rows = rows[np.argsort(rows[:,0])]
    weights = rows[:,1:]/rows[:,1:].sum(axis=1, keepdims=True)
    def mix(z):
        return np.stack([np.interp(z, rows[:,0], w) for w in weights.T], axis=-1)
    with h5py.File(args.sed) as sed:
        for band, edge, cutoff, directory in (("H",3.289e15,300,"All"), ("He",1.31583e16,100,"StarFormationRate")):
            edges, rates, life, covered = band_kernel(sed, edge, cutoff)
            mix_fraction = (weights @ (life*covered)) / (weights @ life)
            age = np.arange(.005, cutoff, .01)
            birth = time[-1]-age
            prefactor = cosmic_time(0)/np.arcsinh(np.sqrt(.6902672/.30964144))
            z_birth = (np.sqrt(.6902672/.30964144)/np.sinh(birth/prefactor))**(2/3)-1
            age_index = np.searchsorted(edges, age)
            kernel = np.sum(mix(z_birth)*rates[:,age_index].T, axis=1) * .01 / (mix(redshift[-1]) @ life)
            predicted = np.array([np.dot(kernel, np.interp(birth, time, y)) for y in history.T])
            fname = args.root / f"SFR_eff/{band}/{directory}/{directory}_304.hdf5"
            with h5py.File(fname) as f:
                actual = f["StarFormationRate"][region].ravel()
            rel = np.linalg.norm(predicted-actual)/np.linalg.norm(actual)
            assert np.any(actual > 0) and rel < 2.e-3
            print(f"BPASS {band}: window {cutoff} Myr, fraction of lifetime photons by metallicity "
                  f"{covered.min():.5f}..{covered.max():.5f}, by young-star mixture "
                  f"{mix_fraction.min():.5f}..{mix_fraction.max():.5f}; render 304, {len(actual)} voxels, "
                  f"{np.count_nonzero(actual)} emitting, rms deviation / rms archived SFR={rel:.5g}, "
                  f"sum ratio={sum(predicted)/sum(actual):.7f}")


if __name__ == "__main__":
    main()
