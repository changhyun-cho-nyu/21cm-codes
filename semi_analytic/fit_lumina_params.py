"""
fit_lumina_params.py
====================
Provenance of the Lumina-matched 21cmFAST model (option B of run_21cmfast_sat.py; user, 2026-12-03). Prints:
  1. alpha_X of Lumina's HMXB SED over 0.5-2 keV. The table (RT_xray.cc, Fragos+13 with the Fragos+16 erratum,
     identical in every Lumina source tree) is nu L_nu: read that way it reproduces Lumina's injected bin fractions
     (photons_hmxb.txt: 0.748 in 500-2000 eV, 0.993 above 100 eV); read as L_E it gives 0.898.
  2. The SFRD fit (F_STAR10, ALPHA_STAR, M_TURN; t_STAR = 0.5) to Lumina's sfr.txt (column 3 = total SFR in M_sun/yr,
     AREPO starformation.cc; Lumina_simulation_codes/above_z4p75/txt_files/sfr.txt) / (500 cMpc)^3, z = 20-5.
  3. A first guess of the escape fraction (F_ESC10, ALPHA_ESC) from 21cmFAST's global evolution, on the 'size-tiny'
     template's coarse node grid (8 nodes). NOT the final values: on the production grid these give 0.08 / 0.50 / 1.00,
     and the 3D box reionizes later still (review 2026-12-03); the values used are tuned on 3D boxes in
     tune_fesc_box.py.
  4. L_X(0.5-2 keV)/SFR of Lumina from the HMXB/ISM injected-energy ratio (photons_*.txt, unit-free) and RT_xray.cc
     (ISM 3.3e40 erg/s per M_sun/yr over 13.6 eV-2 keV).
Runs in seconds (python fit_lumina_params.py, needs py21cmfast 4.3.2).
"""
import warnings

import numpy as np
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")

# 1. HMXB SED (RT_xray.cc PhotEnergy_hmxb / LumPhotons_hmxb, up to 2486 eV)
E = np.array([14.22, 15.54, 16.99, 18.57, 20.3, 22.19, 24.26, 26.52, 28.99, 31.68, 34.64, 37.86, 41.39,
    45.24, 49.45, 54.06, 59.09, 64.59, 70.6, 77.18, 84.37, 92.22, 100.8, 110.2, 120.5, 131.7, 143.9, 157.3, 172.0,
    188.0, 205.5, 224.6, 245.5, 268.4, 293.4, 320.7, 350.6, 383.2, 418.9, 457.9, 500.6, 547.2, 598.1, 653.8, 714.7,
    781.2, 854.0, 933.5, 1020.0, 1115.0, 1219.0, 1333.0, 1457.0, 1593.0, 1741.0, 1903.0, 2080.0, 2274.0, 2486.0])
T = np.array([0.03719, 0.03844, 0.03961, 0.04072, 0.05592, 0.05767, 0.05932, 0.07634, 0.07863, 0.0972,
    0.1001, 0.1029, 0.1412, 0.1456, 0.1687, 0.1736, 0.2184, 0.2248, 0.2735, 0.3035, 0.3348, 0.3675, 0.4256, 0.4879,
    0.5295, 0.6274, 0.6791, 0.7911, 0.9116, 1.015, 1.235, 1.63, 2.58, 4.407, 5.865, 8.839, 12.39, 16.34, 18.31,
    21.33, 23.24, 18.65, 18.94, 20.58, 20.84, 21.28, 21.62, 21.75, 21.89, 22.22, 22.29, 22.35, 22.26, 22.33, 22.25,
    22.12, 21.98, 21.7, 21.3])
edges = [13.6, 24.59, 54.42, 100, 200, 500, 2000]
Ef = np.logspace(np.log10(13.6), np.log10(2000), 20000)
for name, conv in (("nu L_nu", 1 / Ef), ("L_E", np.ones_like(Ef))):
    f = np.exp(np.interp(np.log(Ef), np.log(E), np.log(T))) * conv          # -> L_E; constant below 14.22 eV
    tot = np.trapezoid(f, Ef)
    fr = [np.trapezoid(f[(Ef >= a) & (Ef <= b)], Ef[(Ef >= a) & (Ef <= b)]) / tot for a, b in zip(edges[:-1], edges[1:])]
    print(f"1. table as {name:7s}: bin energy fractions " + " ".join(f"{x:.3f}" for x in fr) + " (Lumina log: 0.748 in the last)")
s = (E >= 500) & (E <= 2000)
print(f"   alpha_X (L_E ~ E^-alpha) over 0.5-2 keV, table = nu L_nu: {-np.polyfit(np.log(E[s]), np.log(T[s] / E[s]), 1)[0]:.3f}")

# 2. SFRD
import py21cmfast as p                                          # noqa: E402
from py21cmfast.wrapper import cfuncs as cf                      # noqa: E402
YR = 3.15576e7
VBOX = (338.3 / 0.6766) ** 3
zL = np.array([20, 18, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5.])
SFR = np.array([1.2273e+02, 7.8109e+02, 4.6671e+03, 1.0905e+04, 2.4448e+04, 5.2272e+04, 1.0540e+05, 1.9852e+05,
                3.4657e+05, 5.6858e+05, 9.0064e+05, 1.4738e+06, 2.5604e+06, 4.4131e+06])     # sfr.txt col 3 (2026-12-03)
yL = np.log10(SFR / VBOX)
base = p.InputParameters.from_template(["park19", "size-tiny"], random_seed=1).evolve_input_structs(SIGMA_8=0.8102)


def lsfrd(th, z=zL):
    i = base.evolve_input_structs(F_STAR10_ACG=th[0], ALPHA_STAR_ACG=th[1], M_TURN_STELLAR_FEEDBACK=th[2])
    return np.log10(cf.evaluate_SFRD_z(inputs=i, redshifts=z)[0] * YR)


print("2. Park19 - Lumina log SFRD [dex]: " + " ".join(f"z{z:g}:{d:+.2f}" for z, d in zip(zL, lsfrd([-1.3, 0.5, 8.7]) - yL)))
r = least_squares(lambda th: lsfrd(th) - yL, [-1.3, 0.5, 8.7], bounds=([-3, -0.5, 7.0], [0, 2.0, 10.5]), diff_step=1e-3)
d = lsfrd(r.x) - yL
print(f"   fit: F_STAR10 {r.x[0]:.3f}, ALPHA_STAR {r.x[1]:.3f}, log M_TURN {r.x[2]:.3f}; residuals [dex] "
      + " ".join(f"z{z:g}:{v:+.3f}" for z, v in zip(zL, d)) + f"; rms {np.sqrt(np.mean(d**2)):.3f}")
th_sf = np.round(r.x, 3)

# 3. escape fraction
b2 = base.evolve_input_structs(F_STAR10_ACG=th_sf[0], ALPHA_STAR_ACG=th_sf[1], M_TURN_STELLAR_FEEDBACK=th_sf[2])
zt, xt = np.array([9.17, 6.87, 5.83]), np.array([0.1, 0.5, 0.9])


def xhii(th, zz=zt):
    g = p.run_global_evolution(inputs=b2.evolve_input_structs(F_ESC10_ACG=th[0], ALPHA_ESC=th[1]))
    z = np.array(g.node_redshifts)[::-1]
    return np.interp(zz, z, 1 - np.array(g.quantities["neutral_fraction"])[::-1])


r = least_squares(lambda th: xhii(th) - xt, [-1.3, -0.5], bounds=([-3, -2], [0, 1]), diff_step=1e-3)
zz = np.array([10.014, 9.165, 8.897, 8.204, 7.995, 7.625, 7.207, 6.869, 6.589, 6.346, 6.098, 5.832, 5.501])
print(f"3. F_ESC10 {r.x[0]:.3f}, ALPHA_ESC {r.x[1]:.3f}; global x_HII at the satH redshifts: "
      + " ".join(f"z{a:.2f}:{v:.3f}" for a, v in zip(zz, xhii(r.x, zz))))

# 4. L_X(0.5-2 keV)/SFR (photons_hmxb.txt / photons_ism.txt sums over 1 % in a, 2026-12-03)
for z, hm, ism in ((10, 1.3030e7, 9.0468e6), (8, 5.6727e7, 4.2140e7), (6, 1.3649e8, 1.3152e8)):
    lx = 0.748 * hm / ism * 3.3e40 + 0.075 * 3.3e40
    print(f"4. z = {z}: HMXB/ISM {hm / ism:.3f}, L_X(0.5-2 keV)/SFR = 10^{np.log10(lx):.2f} erg/s per M_sun/yr")
