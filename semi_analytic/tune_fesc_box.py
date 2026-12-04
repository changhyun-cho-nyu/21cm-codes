"""
tune_fesc_box.py
================
Escape fraction of the Lumina-matched 21cmFAST model (option B), tuned on 3D boxes (user, 2026-12-03). The one-cell
global evolution reionizes earlier than the 3D box (no photon-conservation correction, inhomogeneous recombinations),
so F_ESC10 and ALPHA_ESC are fitted to the box's volume-weighted <x_HII>_V = 0.1 / 0.5 / 0.9 at z = 9.165 / 6.869 /
5.832 (Lumina's renders 177 / 264 / 338), with every other parameter as in run_21cmfast_sat.LUMINA, the production node
grid, the 500 cMpc box and the production seed, at HII_DIM 128 / DIM 384 (about 3.5 min per evaluation on 8 threads;
the 256^3 production run reports its own x_HII_V, to be checked against Lumina's). Start: the global-evolution fit of
fit_lumina_params.py. Nothing is written.

  python semi_analytic/tune_fesc_box.py
"""
import os
import sys
import time
import warnings

import numpy as np
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import py21cmfast as p21c                                  # noqa: E402
import run_21cmfast_sat as R                               # noqa: E402

ZT, XT = (9.165, 6.869, 5.832), np.array([0.1, 0.5, 0.9])


def xbox(th):
    R.MODELS["lumina"] = dict(R.LUMINA, F_ESC10_ACG=float(th[0]), ALPHA_ESC=float(th[1]))
    inp = R.make_inputs(p21c, "lumina", 500.0, 128, 384, 12345, 8, ZT)
    x = {}
    for c, ok in p21c.generate_coeval(inputs=inp, out_redshifts=list(ZT), write=False):
        if ok:
            x[round(float(c.redshift), 3)] = 1 - float(np.mean(c.ionized_box.neutral_fraction))
    v = np.array([x[round(z, 3)] for z in ZT])
    print(f"F_ESC10 {th[0]:.4f} ALPHA_ESC {th[1]:.4f} -> x_HII_V {np.round(v, 4)}", flush=True)
    return v


if __name__ == "__main__":
    t = time.time()
    r = least_squares(lambda th: xbox(th) - XT, [-1.194, 0.283], bounds=([-3, -2], [0, 1]), diff_step=0.02,
                      max_nfev=15, xtol=1e-3, ftol=1e-3)
    print(f"BEST F_ESC10 {r.x[0]:.3f} ALPHA_ESC {r.x[1]:.3f}; x_HII_V - target {np.round(r.fun, 4)}; "
          f"{time.time() - t:.0f} s")
