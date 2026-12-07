"""
T_cells_H.py
============
Gas temperature of Lumina's H I from EVERY gas cell of a full snapshot (whole box; user, 2026-12-07: "just getting the
temperature" at z < 8, where no gas-cell temperature exists; snapshot 66 at z = 8.00 as the overlap check).

Conventions of the gas-cell scans (test_cells_Tb.py prep_cells): T from InternalEnergy and the electron abundance
(Ne = HII + HeII + 2 HeIII, the snapshots have no ElectronAbundance), star-forming cells (SFR > 0) neutral (x_HII = 0).
Weight: H I mass w = m (1 - x_HII) (X is constant). 1 + delta = rho / (Omega_b rho_crit) (Phys.rho_mean).
Classes (each cell can be in several):
  all          every cell (star-forming included: the H I that makes the 21 cm signal)
  nonSF        non-star-forming
  SF           star-forming
  nIGM         non-star-forming, x_HII < 1e-3 (the "neutral IGM" of xray/compare_TX_lumina.py, z >= 8 cube results)
  d<1, d1-2, d2-10, d>10   non-star-forming, by 1 + delta
Per class: n, sum w, sum w T, sum w / T, and the w-weighted histogram of log10 T (0.01 dex, 0 ... 9; values outside are
counted in the end bins and reported). The harmonic mean <1/T>_w^-1 of class 'all' is the temperature that sets how far
the mean 21 cm signal is from saturation: <dT_b(T_S = T_K)> / <dT_b,sat> = 1 - T_gamma <1/T>_w in the optically thin
limit (saturated_cells_H.py includes x_CMB; at snapshot 66 its T_gamma / (1 - tk/sat) = 531.6 K is the check).

  python T_cells_H.py task  --snap 74 --snapdir <snapshots> --out <dir> --task 0 --ntask 64 [--max-rows N]
  python T_cells_H.py merge --snap 74 --out <dir>
Writes <out>/Tcells_NNN_TTTT.npz (task sums; nothing with --max-rows) and <out>/Tcells_NNN.csv (merge).
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

LOGT_EDGES = np.linspace(0.0, 9.0, 901)                  # 0.01 dex
CLASSES = ("all", "nonSF", "SF", "nIGM", "d<1", "d1-2", "d2-10", "d>10")
FIELDS = ("Masses", "Density", "InternalEnergy", "HII_Fraction", "HeII_Fraction", "HeIII_Fraction", "StarFormationRate",
          "ElectronAbundance")
QS = (10, 25, 50, 75, 90)


def cells(S, i0, i1):
    """rows i0:i1: m, rho, T, x_HII, sf with the conventions of test_cells_Tb.prep_cells (no coordinates read)"""
    from test_cells_Tb import GAMMA_MINUS1, BOLTZMANN, PROTONMASS, HYDROGEN_MASSFRAC
    F = {k: S.read(k, i0, i1) for k in FIELDS}
    sf = F["StarFormationRate"] > 0
    mu = 4.0 / (1.0 + 3.0 * HYDROGEN_MASSFRAC + 4.0 * HYDROGEN_MASSFRAC * F["ElectronAbundance"]) * PROTONMASS
    T = GAMMA_MINUS1 * F["InternalEnergy"] * S.unit("UnitVelocity_in_cm_per_s", 1e5)**2 / BOLTZMANN * mu
    return {"m": F["Masses"], "rho": F["Density"], "T": T, "xHII": np.where(sf, 0.0, F["HII_Fraction"]), "sf": sf}


def masks(c, rho_mean):
    d = c["rho"] / rho_mean
    ns = ~c["sf"]
    return {"all": np.ones_like(ns), "nonSF": ns, "SF": c["sf"], "nIGM": ns & (c["xHII"] < 1e-3),
            "d<1": ns & (d < 1), "d1-2": ns & (d >= 1) & (d < 2), "d2-10": ns & (d >= 2) & (d < 10), "d>10": ns & (d >= 10)}


def accumulate(acc, c, rho_mean):
    w = c["m"] * (1.0 - c["xHII"])
    T = c["T"]
    if not (np.all(np.isfinite(T)) and np.all(T > 0) and np.all(np.isfinite(w)) and np.all(w >= 0)):
        raise ValueError("non-finite or non-positive T, or bad H I weight")
    lt = np.log10(T)
    acc["below"] += np.sum(w[lt < LOGT_EDGES[0]]); acc["above"] += np.sum(w[lt >= LOGT_EDGES[-1]])
    ib = np.clip(np.searchsorted(LOGT_EDGES, lt, side="right") - 1, 0, len(LOGT_EDGES) - 2)
    for k, mk in masks(c, rho_mean).items():
        ww = w[mk]
        acc[k + "_n"] += int(mk.sum())
        acc[k + "_w"] += ww.sum()
        acc[k + "_wT"] += np.sum(ww * T[mk])
        acc[k + "_winvT"] += np.sum(ww / T[mk])
        acc[k + "_hist"] += np.bincount(ib[mk], weights=ww, minlength=len(LOGT_EDGES) - 1)


def new_acc():
    acc = {"below": 0.0, "above": 0.0}
    for k in CLASSES:
        acc.update({k + "_n": 0, k + "_w": 0.0, k + "_wT": 0.0, k + "_winvT": 0.0,
                    k + "_hist": np.zeros(len(LOGT_EDGES) - 1)})
    return acc


def cmd_task(a):
    from test_cells_Tb import Snapshot, Phys
    S = Snapshot(a.snapdir, a.snap)
    P = Phys(S, "H", 1)
    e = np.linspace(0, S.n, a.ntask + 1).astype(np.int64)
    if not 0 <= a.task < a.ntask:
        sys.exit(f"ERROR: --task {a.task} outside 0 .. {a.ntask - 1}")
    r0, r1 = int(e[a.task]), int(e[a.task + 1])
    if a.max_rows:
        r1 = min(r1, r0 + a.max_rows)
    print(f"snapshot {a.snap}: z = {S.z:.5f}, T_gamma = {P.L.Tg:.4f} K, {S.n:,} cells; task {a.task}/{a.ntask}: rows "
          f"{r0:,}-{r1:,} ({r1 - r0:,}){'  [TIMING RUN: --max-rows, no output written]' if a.max_rows else ''}", flush=True)
    acc = new_acc()
    SV = 0.0
    t0 = time.time()
    for i0 in range(r0, r1, a.rows):
        i1 = min(r1, i0 + a.rows)
        c = cells(S, i0, i1)
        SV += np.sum(c["m"] / c["rho"])
        accumulate(acc, c, P.rho_mean)
        el = time.time() - t0
        print(f"  rows {i1 - r0:,}/{r1 - r0:,}: {el / 60:.1f} min, {el / (i1 - r0) * 1e6:.2f} us per cell; "
              f"H I <1/T>^-1 so far {acc['all_w'] / acc['all_winvT']:.2f} K", flush=True)
    rate = (time.time() - t0) / max(r1 - r0, 1)
    if a.max_rows:
        print(f"TIMING: {rate * 1e6:.2f} us per cell -> {rate * (e[a.task + 1] - e[a.task]) / 3600:.2f} h per task "
              f"(--ntask {a.ntask}), {rate * S.n / 3600:.1f} task-hours for the snapshot")
        return
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"Tcells_{a.snap:03d}_{a.task:04d}.npz")
    np.savez(fn + ".part.npz", rows=np.array([r0, r1]), n_total=S.n, ntask=a.ntask, task=a.task, z=S.z, snap=a.snap,
             Tg=P.L.Tg, rho_mean=P.rho_mean, box=S.box, SV=SV, logT_edges=LOGT_EDGES, **acc)
    os.replace(fn + ".part.npz", fn)
    print(f"wrote {fn} ({(time.time() - t0) / 3600:.2f} h)")


def wpct(hist, q):
    """weighted percentile from the 0.01-dex histogram, linear in log T inside the bin"""
    cdf = np.cumsum(hist) / hist.sum()
    i = int(np.searchsorted(cdf, q / 100.0))
    lo = cdf[i - 1] if i > 0 else 0.0
    f = (q / 100.0 - lo) / (cdf[i] - lo) if cdf[i] > lo else 0.5
    return 10 ** (LOGT_EDGES[i] + f * (LOGT_EDGES[i + 1] - LOGT_EDGES[i]))


def cmd_merge(a):
    fs = sorted(f for f in glob.glob(os.path.join(a.out, f"Tcells_{a.snap:03d}_*.npz")) if not f.endswith(".part.npz"))
    if not fs:
        sys.exit(f"no task files for snapshot {a.snap} in {a.out}")
    D = [np.load(f) for f in fs]
    nt = {int(d["ntask"]) for d in D}
    ntot = {int(d["n_total"]) for d in D}
    if len(nt) != 1 or len(ntot) != 1:
        sys.exit(f"STOP: task files disagree on ntask {nt} or n_total {ntot}")
    nt, ntot = nt.pop(), ntot.pop()
    got = sorted(int(d["task"]) for d in D)
    if got != list(range(nt)):
        sys.exit(f"STOP: {len(D)} task files, need {nt}; missing {sorted(set(range(nt)) - set(got))[:20]}")
    rows = sorted(tuple(int(v) for v in d["rows"]) for d in D)
    if rows[0][0] != 0 or rows[-1][1] != ntot or any(rows[i][1] != rows[i + 1][0] for i in range(len(rows) - 1)):
        sys.exit("STOP: the task rows do not tile the snapshot exactly once")
    if not np.array_equal(D[0]["logT_edges"], LOGT_EDGES):
        sys.exit("STOP: histogram edges differ from this code's")
    z, Tg, box = float(D[0]["z"]), float(D[0]["Tg"]), float(D[0]["box"])
    S = lambda k: sum(d[k] for d in D)
    vol = float(S("SV")) / box**3
    n_all = int(S("all_n"))
    print(f"snapshot {a.snap}, z = {z:.4f}, T_gamma = {Tg:.4f} K: {len(D)} task files, {n_all:,} cells "
          f"(snapshot {ntot:,}); gas volume / box^3 = {vol:.6f}; H I weight outside log T = 0-9: "
          f"{float(S('below')) / float(S('all_w')):.2e} below, {float(S('above')) / float(S('all_w')):.2e} above")
    if n_all != ntot:
        sys.exit(f"STOP: {n_all} cells counted, the snapshot has {ntot}")
    if int(S("nonSF_n")) + int(S("SF_n")) != n_all:
        sys.exit("STOP: nonSF + SF cells != all cells")
    if sum(int(S(k + "_n")) for k in ("d<1", "d1-2", "d2-10", "d>10")) != int(S("nonSF_n")):
        sys.exit("STOP: the 1+delta bins do not hold every non-star-forming cell (non-finite or non-positive density?)")
    out = []
    Wall = float(S("all_w"))
    print(f"  {'class':>6s} {'H I share':>9s} {'<T>':>10s} {'<1/T>^-1':>10s} " + " ".join(f"{'p' + str(q):>9s}" for q in QS)
          + "  [K, H I-weighted]")
    for k in CLASSES:
        W, h = float(S(k + "_w")), S(k + "_hist")
        if W <= 0:
            print(f"  {k:>6s}  no H I")
            continue
        r = dict(snap=a.snap, z=z, T_gamma=Tg, cls=k, n=int(S(k + "_n")), HI_share=W / Wall, T_mean=float(S(k + "_wT")) / W,
                 T_harm=W / float(S(k + "_winvT")), **{f"T_p{q}": float(wpct(h, q)) for q in QS})
        out.append(r)
        print(f"  {k:>6s} {r['HI_share']:9.4f} {r['T_mean']:10.1f} {r['T_harm']:10.2f} "
              + " ".join(f"{r[f'T_p{q}']:9.1f}" for q in QS))
    fn = os.path.join(a.out, f"Tcells_{a.snap:03d}.csv")
    with open(fn, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(out[0]))
        w.writeheader()
        for r in out:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {fn}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nm in ("task", "merge"):
        c = sub.add_parser(nm)
        c.add_argument("--snap", type=int, required=True)
        c.add_argument("--out", required=True)
        if nm == "task":
            c.add_argument("--snapdir", required=True)
            c.add_argument("--task", type=int, required=True)
            c.add_argument("--ntask", type=int, required=True)
            c.add_argument("--rows", type=int, default=10_000_000, help="rows read at a time")
            c.add_argument("--max-rows", type=int, default=0, help="timing run: this many rows, nothing written")
    a = p.parse_args()
    cmd_task(a) if a.cmd == "task" else cmd_merge(a)


if __name__ == "__main__":
    main()
