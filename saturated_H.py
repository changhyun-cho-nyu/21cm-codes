"""
saturated_H.py
==============
How much does the 21 cm signal change if the spin temperature is not computed (user, 2026-12-02)?
For one render, from the same 640^3 render fields as the production map (real space, mass-weighted inputs:
Density, HII_Fraction, Temperature; the box-mean Density as <rho>, as PS_21cm_mpi.c), two variants of delta T_b:
  sat : T_S >> T_gamma (saturated; the THESAN-1 convention): dT_b = P x_HI (1+delta)
  tk  : T_S = T_K (full coupling, gas temperature kept):    dT_b = P x_HI (1+delta) (1 - T_g/T_K) x_CMB,
        x_CMB = (1 - e^-tau)/tau with tau_21 = tauTs_c n_HI / T_K (the production code's optical-depth factor)
with P, T_g, tauTs_c of tb_physics.Line('H', ..., spin_model=1), the constants of the production maps. These need no
J_alpha. The production map itself is read from its RIN file (SPIN_MODEL 1, real space; checked from its content
attribute). Each of the three maps gets the power spectrum of ps_from_map.spectrum (the C estimator and bins; for
the production map the result is compared with the C PS file next to the RIN file, as ps_from_map --check).
Nothing existing is modified: the variant maps are not written, only small outputs:
  <out>/PS_sat_<snap>.out, <out>/PS_tk_<snap>.out (C PS-file format, for the notebooks' load_ps)
  <out>/saturated_H_<snap>.npz (k [h/ckpc], counts, Delta^2 of prod/sat/tk, means, z)
and a printed summary (means, and Delta^2 averaged over |log10(k/k0)| < 0.05 at k0 = 0.1, 0.5, 1 h/cMpc).

  python -u saturated_H.py --dir <ren_640> --snap 220 --rin Tb_maps_prod/H_real_wf/RIN_220.hdf5 --out saturated_H
"""
import argparse
import os
import sys

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

from tb_physics import X_H, M_H, OMEGA_L_DEFAULT, Line
from ps_from_map import spectrum, BINS_PS
from check_Tb_maps import field_path, find_3d

K0 = (0.1, 0.5, 1.0)          # h/cMpc


def band(kc, D2, cnt, k0):
    """mode-weighted Delta^2 over |log10(k / k0)| < 0.05, k0 in h/cMpc (kc in h/ckpc)"""
    k = kc * 1e3
    sel = (np.abs(np.log10(k / k0)) < 0.05) & (cnt > 0)
    return np.sum(D2[sel] * cnt[sel]) / np.sum(cnt[sel]) if sel.any() else np.nan     # nan: no modes (small test grids)


def write_ps(path, z, N, kc, D2, Pb, cnt):
    with open(path + ".part", "w") as fo:
        fo.write(f"{z:g}\n{BINS_PS}\n1\n1\n{N**3:15d}\n")
        for i in range(BINS_PS):
            fo.write(f"{kc[i]:g} {D2[i]:g} {Pb[i]:g} {cnt[i]:g} 0\n")
    os.replace(path + ".part", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="render directory (<field>/<field>_NNN.hdf5 or All/All_NNN.hdf5)")
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--rin", required=True, help="production 21 cm map RIN_<snap>.hdf5 (SPIN_MODEL 1, real space)")
    p.add_argument("--out", required=True)
    p.add_argument("--planes", type=int, default=32, help="x planes per slab (memory)")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    with h5py.File(os.path.join(a.dir, "All", f"All_{a.snap:03d}.hdf5"), "r") as f:
        hd = dict(f["Header"].attrs)
    z = float(hd["Redshift"]) if "Redshift" in hd else 1.0 / float(hd["Time"]) - 1.0
    h = float(hd["HubbleParam"])
    om, ob = float(hd.get("Omega0", 0.30964144)), float(hd.get("OmegaBaryon", 0.048975))
    ol = float(hd.get("OmegaLambda", OMEGA_L_DEFAULT))
    box = float(hd["BoxSize"])                                        # ckpc/h
    rho_unit = float(hd["UnitMass_in_g"]) * h**2 / float(hd["UnitLength_in_cm"])**3

    files = {}
    def fld(name):
        if name not in files:
            files[name] = h5py.File(field_path(a.dir, name, a.snap), "r")
        return files[name][name]

    with h5py.File(a.rin, "r") as rf:
        dset = rf[find_3d(rf, "rin")]
        content = dset.attrs.get("content", b"")
        content = content.decode() if isinstance(content, bytes) else str(content)
        zr = dset.attrs.get("Redshift")
        if "SPIN_MODEL 1" not in content or "real space" not in content:
            sys.exit(f"STOP: {a.rin} is not a SPIN_MODEL 1 real-space map (content {content!r})")
        if zr is not None and abs(float(zr) - z) > 1e-4:
            sys.exit(f"STOP: {a.rin} is at z = {float(zr)}, the render at z = {z}")
        prod = dset[()].astype(np.float64)
    N = prod.shape[0]
    if fld("Density").shape != (N, N, N):
        sys.exit(f"STOP: render {fld('Density').shape} vs map {prod.shape}")

    rho_mean = 0.0                                                    # box mean of the render Density (global_gas)
    for i0 in range(0, N, a.planes):
        rho_mean += fld("Density")[i0:i0 + a.planes].astype(np.float64).sum()
    rho_mean /= float(N)**3

    L = Line("H", z, h, om, ob, ol, spin_model=1)
    print(f"snap {a.snap}: z = {z:.5f}, N = {N}, box {box:g} ckpc/h, P = {L.P:.6e} mK, T_g = {L.Tg:.4f} K; map {a.rin}: "
          f"{content!r}")
    sat = np.empty((N, N, N))
    tk = np.empty((N, N, N))
    for i0 in range(0, N, a.planes):
        sl = slice(i0, min(N, i0 + a.planes))
        rho = fld("Density")[sl].astype(np.float64)
        xHII = fld("HII_Fraction")[sl].astype(np.float64)
        T = fld("Temperature")[sl].astype(np.float64)
        if not (np.all(np.isfinite(rho)) and np.all(np.isfinite(xHII)) and np.all(np.isfinite(T)) and np.all(T > 0)):
            sys.exit(f"STOP: non-finite input or T <= 0 in planes {sl.start}-{sl.stop - 1}")
        sig = rho * (1.0 - xHII) / rho_mean                           # x_HI (1+delta), as the production map
        nHI = (1.0 - xHII) * X_H * rho * rho_unit * (1.0 + z)**3 / M_H   # proper cm^-3
        tau = L.tauTs_c * nHI / T                                     # tau_21 with T_S = T_K
        xcmb = np.where(tau > 1e-6, -np.expm1(-tau) / np.where(tau > 1e-6, tau, 1.0), 1.0 - 0.5 * tau)
        sat[sl] = L.P * sig
        tk[sl] = L.P * sig * (1.0 - L.Tg / T) * xcmb
    for nm, m in (("prod", prod), ("sat", sat), ("tk", tk)):
        if not np.all(np.isfinite(m)):
            sys.exit(f"STOP: {nm} map has {np.count_nonzero(~np.isfinite(m))} non-finite values")

    res = {"z": z, "snap": a.snap, "box_ckpc_h": box}
    for nm, m in (("prod", prod), ("sat", sat), ("tk", tk)):
        kc, D2, Pb, cnt = spectrum(m, box)
        res.update({f"mean_{nm}": m.mean(), f"D2_{nm}": D2})
        if nm != "prod":
            write_ps(os.path.join(a.out, f"PS_{nm}_{a.snap}.out"), z, N, kc, D2, Pb, cnt)
    res.update({"k_h_ckpc": kc, "count": cnt})

    cfile = os.path.join(os.path.dirname(a.rin), f"PS_{a.snap}.out")    # the C spectrum of the production map
    if os.path.exists(cfile):
        with open(cfile) as f:
            head = [next(f) for _ in range(5)]
        t = np.loadtxt(cfile, skiprows=5)
        D2C = t[:, 1] * (float(head[2]) / float(head[3]))**2
        use = (t[:, 3] > 0) & (cnt > 0)
        r = D2C[use] / res["D2_prod"][use]
        cntC = np.array([float(f"{c:g}") for c in cnt])               # the C file prints the counts with %g (6 digits)
        same = np.array_equal(t[:, 3], cntC)
        print(f"  production spectrum vs {cfile}: mode counts {'identical' if same else 'DIFFER'}, "
              f"Delta^2_C / here {np.median(r):.6f} (range {r.min():.6f}-{r.max():.6f})")
        if not same or np.max(np.abs(r - 1)) > 1e-3:
            sys.exit("STOP: the production spectrum does not reproduce the C file")
    else:
        print(f"  (no C spectrum {cfile} to compare with)")

    mp = res["mean_prod"]
    print(f"  <dT_b> [mK]: prod {mp:.5f}, sat {res['mean_sat']:.5f} (x{res['mean_sat'] / mp:.4f}), "
          f"tk {res['mean_tk']:.5f} (x{res['mean_tk'] / mp:.4f})")
    for k0 in K0:
        dp, ds, dt = (band(kc, res[f"D2_{n}"], cnt, k0) for n in ("prod", "sat", "tk"))
        print(f"  Delta^2(k = {k0:g} h/cMpc) [mK^2]: prod {dp:.4g}, sat {ds:.4g} (x{ds / dp:.4f}), tk {dt:.4g} (x{dt / dp:.4f})")
        res.update({f"band_{k0:g}_prod": dp, f"band_{k0:g}_sat": ds, f"band_{k0:g}_tk": dt})
    out = os.path.join(a.out, f"saturated_H_{a.snap}.npz")
    np.savez(out + ".part.npz", **res)
    os.replace(out + ".part.npz", out)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
