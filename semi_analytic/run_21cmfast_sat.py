"""
run_21cmfast_sat.py
===================
Semi-analytic counterpart of saturated_H.py (user, 2026-12-03): how far is the 21 cm signal from saturation in
21cmFAST (v4.3.2) models, measured exactly as for Lumina? One model per call:
  park19_lx39.5, park19_lx40.5, park19_lx41.5 : Park+19 defaults (UVLF-calibrated; options A and C), L_X/SFR varied
  lumina                                      : Lumina-matched (option B; fit_lumina_params.py, JALPHA_NOTES 10.9)
Every model uses Lumina's cosmology (Planck 2018, sigma_8 = 0.8102, n_s = 0.9665), a 500 cMpc box (= 338.3 cMpc/h,
Lumina's), the same random seed, real space (21cmFAST's brightness_temp has no velocity term), and Lumina's 13 satH
redshifts added to the evolution nodes (log-spaced, z_max 35, factor 1.02), so the boxes are at those exact z.

For each redshift, from the coeval fields (density delta, x_HI, T_S, T_K = kinetic_temp_neutral):
  prod : 21cmFAST's brightness_temp, (1 - e^-tau)(T_S - T_gamma)/(1+z) x 1000, tau = C x_HI (1+delta)(1+z)/(1000 T_S);
         recomputed from the fields and checked (stops if the relative difference exceeds 1e-4)
  sat  : T_S >> T_gamma: C x_HI (1+delta)                          (the same definition as saturated_H.py)
  tk   : T_S = T_K:      the prod formula with T_K in place of T_S
with C the 21cmFAST prefactor. Spectra from ps_from_map.spectrum (the estimator and bins of the Lumina maps), band
averages as saturated_H.band (|log10(k/k0)| < 0.05, mode-weighted; k0 = 0.1, 0.5, 1 h/cMpc).
Output: <out>/sat21cmfast_<model>.npz (per z: means, bands, spectra, x_HII_V, signal-weighted <T_gamma/T_S>) and
<out>/sat21cmfast_<model>.csv (ratios, as saturated_H_ratios.csv). Nothing else is written; the 21cmFAST cache is off.

  python semi_analytic/run_21cmfast_sat.py --model lumina --out /orcd/data/mvogelsb/004/chcho/sat21cmfast
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ps_from_map import spectrum                         # noqa: E402

# Lumina's satH renders (run_saturated_H.sh): 156 177 184 203 209 220 242 264 283 300 318 338 364
SNAPS = (156, 177, 184, 203, 209, 220, 242, 264, 283, 300, 318, 338, 364)
ZL = (10.014, 9.165, 8.897, 8.204, 7.995, 7.625, 7.207, 6.869, 6.589, 6.346, 6.098, 5.832, 5.501)
K0 = (0.1, 0.5, 1.0)
H = 0.6766
SIGMA_8 = 0.8102                                          # Lumina ICs (Lumina_IC param file); n_s = 0.9665 is the default

# Option B, Lumina-matched (fit_lumina_params.py, 2026-12-03):
#   SFRD fit to Lumina sfr.txt over z = 20-5 (t_STAR = 0.5 fixed): residuals within 0.06 dex
#   f_esc tuned on 3D boxes (tune_fesc_box.py, 128^3, 500 cMpc): <x_HII>_V = 0.117 / 0.491 / 0.904 at z = 9.165 /
#   6.869 / 5.832 (Lumina 0.1 / 0.5 / 0.9)
#   X-rays: photons above E_0 = 500 eV escape (Lumina's softer injection, 25 % of the HMXB and 92 % of the ISM energy,
#   is left out); L_X(0.5-2 keV)/SFR = 10^40.55 (Lumina's HMXB plus the ISM's 0.5-2 keV share, from the injected
#   energies in photons_{hmxb,ism}.txt: 40.58 / 40.55 / 40.45 at z = 10 / 8 / 6); alpha_X = 0.92 (Fragos+13/16 nu L_nu
#   table, 0.5-2 keV). NU_X_MAX = 2000 eV caps the absorbed photon energy at 2 keV (Lumina has no photons above
#   2 keV); 21cmFAST's emitted power law itself has no upper cut, so photons emitted above 2 keV that redshift below
#   it still heat (small). Lyman-alpha: 21cmFAST's Pop II spectrum (not BPASS); reduced speed of light (Lumina
#   c_hat = 0.2 c) not mimicked.
LUMINA = dict(F_STAR10_ACG=-1.401, ALPHA_STAR_ACG=0.255, M_TURN_STELLAR_FEEDBACK=8.926, t_STAR=0.5,
              F_ESC10_ACG=-1.016, ALPHA_ESC=0.095,
              LX_OVER_SFR_ACG=40.55, NU_X_THRESH=500.0, X_RAY_SPEC_INDEX=0.92, NU_X_MAX=2000.0)
MODELS = {"park19_lx39.5": dict(LX_OVER_SFR_ACG=39.5), "park19_lx40.5": dict(LX_OVER_SFR_ACG=40.5),
          "park19_lx41.5": dict(LX_OVER_SFR_ACG=41.5), "lumina": LUMINA}


def band(kc, D2, cnt, k0):
    """as saturated_H.band: mode-weighted Delta^2 over |log10(k / k0)| < 0.05, k0 in h/cMpc (kc in h/ckpc)"""
    k = kc * 1e3
    sel = (np.abs(np.log10(k / k0)) < 0.05) & (cnt > 0)
    return np.sum(D2[sel] * cnt[sel]) / np.sum(cnt[sel]) if sel.any() else np.nan


def make_inputs(p21c, model, box, hii_dim, dim, seed, threads, zl):
    base = p21c.InputParameters.from_template(["park19"], random_seed=seed)
    base = base.evolve_input_structs(BOX_LEN=box, HII_DIM=hii_dim, DIM=dim, N_THREADS=threads, SIGMA_8=SIGMA_8,
                                     **MODELS[model])
    base = base.with_logspaced_redshifts(zmax=35.0, zstep_factor=1.02)
    nodes = tuple(sorted(set(float(round(z, 6)) for z in base.node_redshifts) | set(zl), reverse=True))
    inp = p21c.InputParameters.from_template(["park19"], random_seed=seed, node_redshifts=nodes)
    inp = inp.evolve_input_structs(BOX_LEN=box, HII_DIM=hii_dim, DIM=dim, N_THREADS=threads, SIGMA_8=SIGMA_8,
                                   **MODELS[model])
    return inp


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--model", required=True, choices=sorted(MODELS))
    pa.add_argument("--out", required=True)
    pa.add_argument("--box", type=float, default=500.0, help="box [cMpc] (500 = Lumina's 338.3 cMpc/h)")
    pa.add_argument("--hii-dim", type=int, default=256)
    pa.add_argument("--dim", type=int, default=768)
    pa.add_argument("--seed", type=int, default=12345)
    pa.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    pa.add_argument("--zlist", type=float, nargs="+", help="output redshifts (default: Lumina's 13 satH redshifts)")
    a = pa.parse_args()
    warnings.filterwarnings("ignore")
    import py21cmfast as p21c

    zl = tuple(sorted(set(a.zlist), reverse=True)) if a.zlist else ZL      # descending, unique (spectra indices)
    os.makedirs(a.out, exist_ok=True)
    inp = make_inputs(p21c, a.model, a.box, a.hii_dim, a.dim, a.seed, a.threads, zl)
    ap, cp = inp.astro_params, inp.cosmo_params
    if abs(cp.hlittle - H) > 1e-6 or abs(cp.SIGMA_8 - SIGMA_8) > 1e-6 or not inp.astro_options.USE_TS_FLUCT:
        sys.exit("STOP: cosmology or USE_TS_FLUCT not as intended")
    for k, v in MODELS[a.model].items():
        if abs(getattr(ap, k) - v) > 1e-9:
            sys.exit(f"STOP: {k} = {getattr(ap, k)}, wanted {v}")
    print(f"21cmFAST {p21c.__version__}, model {a.model}: box {a.box} cMpc, HII_DIM {a.hii_dim}, DIM {a.dim}, "
          f"seed {a.seed}, {len(inp.node_redshifts)} nodes ({inp.node_redshifts[0]:.2f}-{inp.node_redshifts[-1]:.3f})")
    print("  astro:", {k: getattr(ap, k) for k in ("F_STAR10_ACG", "ALPHA_STAR_ACG", "M_TURN_STELLAR_FEEDBACK",
          "t_STAR", "F_ESC10_ACG", "ALPHA_ESC", "LX_OVER_SFR_ACG", "NU_X_THRESH", "X_RAY_SPEC_INDEX", "NU_X_MAX")})
    missing = [z for z in zl if not np.any(np.isclose(inp.node_redshifts, z, atol=1e-9, rtol=0))]
    if missing:
        sys.exit(f"STOP: output redshifts {missing} are not evolution nodes")

    L = a.box * H * 1e3                                   # ckpc/h, for ps_from_map.spectrum
    Tcmb = 2.7255
    res = {"model": a.model, "z": np.array(zl), "box_cMpc": a.box, "hii_dim": a.hii_dim, "dim": a.dim, "seed": a.seed,
           "version": p21c.__version__}
    rows = []
    t0 = time.time()
    for c, in_out in p21c.generate_coeval(inputs=inp, out_redshifts=list(zl), write=False):   # one at a time (memory)
        if not in_out:
            continue
        z = float(c.redshift)
        iz = int(np.argmin(np.abs(np.array(zl) - z)))
        if abs(zl[iz] - z) > 1e-6:
            sys.exit(f"STOP: coeval at z = {z}, not in {zl}")
        d = np.asarray(c.perturbed_field.density, dtype=np.float64)
        xHI = np.asarray(c.ionized_box.neutral_fraction, dtype=np.float64)
        Ts = np.asarray(c.ts_box.spin_temperature, dtype=np.float64)
        Tk = np.asarray(c.ts_box.kinetic_temp_neutral, dtype=np.float64)
        Tb = np.asarray(c.brightness_temperature.brightness_temp, dtype=np.float64)
        if not all(m.shape == (a.hii_dim,) * 3 for m in (d, xHI, Ts, Tk, Tb)):
            sys.exit(f"STOP: box shapes {[m.shape for m in (d, xHI, Ts, Tk, Tb)]}")
        if not (np.all(np.isfinite(Ts)) and np.all(Ts > 0) and np.all(np.isfinite(Tk)) and np.all(Tk > 0)):
            sys.exit(f"STOP: z = {z}: non-finite or non-positive T_S / T_K")
        Tg = Tcmb * (1 + z)
        C = 27 * (cp.OMb * cp.hlittle**2 / 0.023) * np.sqrt(0.15 / cp.OMm / cp.hlittle**2 * (1 + z) / 10.0)
        sig = xHI * (1 + d)
        def tb(T):
            tau = C * sig * (1 + z) / (1000.0 * T)
            return -np.expm1(-tau) * 1000.0 * (T - Tg) / (1 + z)
        prod = tb(Ts)
        rel = np.max(np.abs(prod - Tb)) / max(np.max(np.abs(Tb)), 1e-30)
        if rel > 1e-4:
            sys.exit(f"STOP: z = {z}: recomputed brightness_temp differs by {rel:.2e} (relative to max |T_b|)")
        maps = {"prod": Tb, "sat": C * sig, "tk": tb(Tk)}
        if not np.any(sig > 0):
            print(f"  z = {z:.3f}: fully ionized (x_HI = 0 everywhere): no signal, ratios written as nan", flush=True)
        r = {"z": z, "snap": SNAPS[iz] if zl == ZL else -1, "xHII_V": 1 - xHI.mean(), "check_rel": rel,
             "TgTs_w": np.sum(sig * Tg / Ts) / np.sum(sig), "TgTk_w": np.sum(sig * Tg / Tk) / np.sum(sig)}
        for nm, m in maps.items():
            kc, D2, Pb, cnt = spectrum(m, L)
            r[f"mean_{nm}"] = m.mean()
            for k0 in K0:
                r[f"band_{k0:g}_{nm}"] = band(kc, D2, cnt, k0)
            res[f"D2_{nm}_{iz:02d}"] = D2
        res["k_h_ckpc"], res["count"] = kc, cnt
        rows.append(r)
        print(f"  z = {z:.3f}: x_HII_V {r['xHII_V']:.3f}, <dT_b> prod {r['mean_prod']:.4f} mK, sat x"
              f"{r['mean_sat'] / r['mean_prod']:.4f}, tk x{r['mean_tk'] / r['mean_prod']:.4f}; <T_g/T_S>_w "
              f"{r['TgTs_w']:.4f}; Delta^2 sat/prod k = 0.1/0.5/1: " + " ".join(
                  f"{r[f'band_{k0:g}_sat'] / r[f'band_{k0:g}_prod']:.4f}" for k0 in K0)
              + f"; check {rel:.1e}; {time.time() - t0:.0f} s", flush=True)
    if len(rows) != len(zl):
        sys.exit(f"STOP: {len(rows)} coevals for {len(zl)} redshifts")
    rows.sort(key=lambda r: -r["z"])
    for key in rows[0]:
        res[key] = np.array([r[key] for r in rows])
    out = os.path.join(a.out, f"sat21cmfast_{a.model}")
    np.savez(out + ".part.npz", **res)
    os.replace(out + ".part.npz", out + ".npz")
    cols = ["snap", "z", "xHII_V", "mean_prod_mK", "TgTs_w", "TgTk_w"] + [
        f"ratio_{q}_{v}" for v in ("sat", "tk") for q in ["mean"] + [f"D2_k{k0:g}" for k0 in K0]]
    with open(out + ".csv.part", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            vals = [r["snap"], r["z"], r["xHII_V"], r["mean_prod"], r["TgTs_w"], r["TgTk_w"]]
            for v in ("sat", "tk"):
                vals += [r[f"mean_{v}"] / r["mean_prod"]] + [r[f"band_{k0:g}_{v}"] / r[f"band_{k0:g}_prod"] for k0 in K0]
            f.write(",".join(f"{x:d}" if isinstance(x, (int, np.integer)) else f"{x:.6g}" for x in vals) + "\n")
    os.replace(out + ".csv.part", out + ".csv")
    print(f"wrote {out}.npz, {out}.csv ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
