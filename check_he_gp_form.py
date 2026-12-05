"""
check_he_gp_form.py
===================
How much the exact local tau_GP^He in S_alpha^He (tb_physics.py, 2026-11-29) changes the gas-cell 3.46 cm signal,
compared with the form the He gas-cell scans were made with (6e3 x_HeII ((1+z)/7)^1.5, October 2026). User,
2026-12-05: the metallicity box-merge of He snapshot 111 stopped because the box fiducial differs from the scan by
1.1e-6 per row block; measure the tau_GP effect before choosing the He tolerance.

  task  : one row block of the gas-cell scan (all its cells), J exactly as the scan (metallicity_global.resolve_J,
          the same J files and float32 operations as the box tasks), delta T_b^He with the current tb_physics (new)
          and with the old S_alpha^He (old; the pre-2026-11-29 tb_physics He branch, copied). Self-check on every chunk:
          the copied branch with the new S reproduces tb_physics.Line.tb bit for bit. Writes <out>/gpform_NNN_BBB.npz.
  merge : every block of the snapshot. Compares per block the old sum V dT_b with the scan's sum_V_tb (same physics:
          should agree to ~1e-15 like H), and the new one with the box task's fiducial (box_He/box_NNN_BBBB.npz,
          SPLIT = 1: same cells, same J, same physics). Prints the whole-box (new - old)/old.

  python check_he_gp_form.py task  --snap 111 --task 0 --out /orcd/data/mvogelsb/004/chcho/metallicity/gpform
  python check_he_gp_form.py merge --snap 111 --out /orcd/data/mvogelsb/004/chcho/metallicity/gpform
"""
import argparse
import glob
import os
import sys
import time
import types

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metallicity_global as MG                                       # noqa: E402
from tb_physics import X_H, Y_HE, M_H, EV, K_B, A0, M_E, C           # noqa: E402

D = "/orcd/data/mvogelsb/004/chcho"
SNAPDIR = {True: "/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/snapshots",
           False: "/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75/snapshots"}


def tb_he(L, sig, nH, T, xHII, fII, fIII, J, old):
    """the He branch of tb_physics.Line.tb, with S_alpha^He new (exact local tau_GP, current code) or old
    (6e3 x_HeII ((1+z)/7)^1.5, tb_physics before commit b7b1c80, 2026-11-29); everything else identical"""
    z = L.z
    ne = nH * (xHII + fII + 2.0 * fIII)
    if old:
        S = np.exp(-0.803 * T**(-2.0 / 3.0) * (1e-6 * 6.0e3 * (fII / Y_HE) * ((1.0 + z) / 7.0)**1.5)**(1.0 / 3.0))
    else:
        S = np.exp(-0.803 * T**(-2.0 / 3.0) * (1e-6 * L.gp_c * fII * nH)**(1.0 / 3.0))
    sigma = (14.3 * EV / (K_B * T)) * A0**2
    xc = L.Tst / (L.A * L.Tg) * ne * np.sqrt(8.0 * K_B * T / (np.pi * M_E * C**2)) * C * sigma
    xa = L.xa_c * S * J
    TS = (1.0 + xc + xa) / (1.0 / L.Tg + (xc + xa) / T)
    return L.P * sig * (1.0 - L.Tg / TS), S


def margs(a):
    return types.SimpleNamespace(scan_dir=a.scan_dir or f"{D}/cell_test_{a.snap}", line="He", snap=a.snap,
                                 jdir=a.jdir, tr_tag=a.tr_tag, jsnap=None, jsnap_b=None, tol_j=1e-6)


def cmd_task(a):
    from test_cells_Tb import Snapshot, Phys, prep_cells, render_index
    m = margs(a)
    _, Rtab = MG.read_R(a.rcsv)
    fs, A, A_all = MG.scan_files(m)
    S = Snapshot(a.snapdir or SNAPDIR[a.snap <= 121], a.snap)
    sm = int(A.get("spin_model", 1))
    P = Phys(S, "He", sm, solver="fast")
    L = P.L
    if L.line != "He":
        sys.exit("STOP: not the He line")
    if abs(S.z - float(A["z"])) > 1e-6 or abs(P.rho_mean / float(A["rho_mean"]) - 1) > 1e-9:
        sys.exit(f"STOP: snapshot z {S.z} / rho_mean {P.rho_mean} vs scan files {A['z']} / {A['rho_mean']}")
    order = tuple(int(x) for x in np.atleast_1d(A["order"]))
    b, _, r0, r1, blk = MG.task_rows(A_all, a.task, 1)
    if a.max_rows:
        r1 = min(r1, r0 + a.max_rows)
    J, interp = MG.resolve_J(m, A, fs, S, order, Rtab)
    N = J[0]["Js"].shape[0]
    print(f"He snapshot {a.snap}: z = {S.z:.5f}, render order {order}, J {'interpolated' if interp else 'at one render'}; "
          f"scan block {b}: rows {r0:,}-{r1:,} ({r1 - r0:,} cells){'  [TEST: --max-rows, nothing written]' if a.max_rows else ''}",
          flush=True)
    SV = Sn = So = Sabs = 0.0
    smin, smax = np.inf, -np.inf
    ncell = 0
    t0 = time.time()
    for i0 in range(r0, r1, a.rows):
        i1 = min(r1, i0 + a.rows)
        c = prep_cells(S, i0, i1)
        i, j, k = render_index(c["pos"], S.box, N, order)
        del c["pos"]
        tot = [np.float32(0) + s_["Js"][i, j, k] + s_["Ja"][i, j, k] for s_ in J]          # as metallicity_global box
        Jc = (tot[0] if not interp else ((1.0 - J[1]["w"]) * tot[0] + J[1]["w"] * tot[1]).astype(np.float32)).astype(np.float64)
        del i, j, k, tot
        V = c["V"]
        SV += V.sum()
        for c0 in range(0, len(V), a.chunk):
            sl = slice(c0, c0 + a.chunk)
            rho, T, xHII, fII, fIII, Jv = c["rho"][sl], c["T"][sl], c["xHII"][sl], c["fII"][sl], c["fIII"][sl], Jc[sl]
            ref = P.tb(rho, T, xHII, fII, fIII, Jv)                              # the box tasks' fiducial
            nH = X_H * rho * P.rho_unit * (1.0 + P.z)**3 / M_H                   # as test_cells_Tb.Phys.tb
            sig = (fII / Y_HE) * rho / P.rho_mean
            tn, Sn_ = tb_he(L, sig, nH, T, xHII, fII, fIII, Jv, old=False)
            if not np.array_equal(tn, ref):
                sys.exit(f"STOP: the copied He branch (new S) does not reproduce tb_physics bit for bit (rows {i0}-{i1}): "
                         f"max |diff| {np.max(np.abs(tn - ref)):.3g}")
            to, So_ = tb_he(L, sig, nH, T, xHII, fII, fIII, Jv, old=True)
            if not (np.all(np.isfinite(tn)) and np.all(np.isfinite(to))):
                sys.exit(f"STOP: non-finite dT_b in rows {i0}-{i1}")
            v = V[sl]
            Sn += np.sum(v * tn)
            So += np.sum(v * to)
            Sabs += np.sum(v * np.abs(tn - to))
            ok = (fII > 0) & (So_ > 0)
            if np.any(ok):
                r = Sn_[ok] / So_[ok]
                smin, smax = min(smin, float(r.min())), max(smax, float(r.max()))
        ncell += i1 - i0
        el = time.time() - t0
        print(f"  rows {ncell:,}/{r1 - r0:,}: {el / 60:.1f} min, {el / ncell * 1e6:.2f} us per cell; <dT_b> new {Sn / SV:+.9g}, "
              f"old {So / SV:+.9g}, (new - old)/old {(Sn - So) / So:+.3e}; S_new/S_old {smin:.5f}-{smax:.5f}", flush=True)
    if a.max_rows:
        print(f"TEST: {(time.time() - t0) / ncell * 1e6:.2f} us per cell -> {(time.time() - t0) / ncell * (blk[1] - blk[0]) / 3600:.1f} h "
              "for the whole block")
        return
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"gpform_{a.snap:03d}_{b:03d}.npz")
    np.savez(fn + ".part.npz", SV=SV, SVtb_new=Sn, SVtb_old=So, SVabs=Sabs, S_ratio=np.array([smin, smax]), ncell=ncell,
             rows=np.array([r0, r1]), block=b, z=S.z, snap=a.snap, J_files=";".join(f"{s_['ps']};{s_['pa']}" for s_ in J))
    os.replace(fn + ".part.npz", fn)
    print(f"wrote {fn} ({(time.time() - t0) / 3600:.2f} h)")


def cmd_merge(a):
    m = margs(a)
    _, _, A_all = MG.scan_files(m)
    blocks = sorted(tuple(int(v) for v in x["rows"]) for x in A_all)
    fs = sorted(f for f in glob.glob(os.path.join(a.out, f"gpform_{a.snap:03d}_*.npz")) if not f.endswith(".part.npz"))
    G = {int(np.load(f)["block"]): dict(np.load(f)) for f in fs}
    miss = [b for b in range(len(blocks)) if b not in G]
    if miss:
        sys.exit(f"STOP: {len(G)} of {len(blocks)} blocks; missing {miss}")
    print(f"He snapshot {a.snap}, z = {float(G[0]['z']):.4f}: {len(blocks)} blocks, {sum(int(g['ncell']) for g in G.values()):,} cells")
    print(" block  box/scan - 1 (merge)   old vs scan sum_V_tb   new vs box fiducial   (new - old)/old   S_new/S_old")
    wo = wn = 0.0
    tot = {"SV": 0.0, "new": 0.0, "old": 0.0, "abs": 0.0, "scan": 0.0, "scanV": 0.0, "box": 0.0}
    for x in A_all:
        b = blocks.index(tuple(int(v) for v in x["rows"]))
        g = G[b]
        if tuple(int(v) for v in g["rows"]) != blocks[b]:
            sys.exit(f"STOP: block {b} rows {g['rows']} vs scan {blocks[b]}")
        bf = os.path.join(a.box_dir or f"{D}/metallicity/box_He", f"box_{a.snap:03d}_{b:04d}.npz")
        bx = np.load(bf)
        if int(bx["split"]) != 1 or tuple(int(v) for v in bx["rows"]) != blocks[b]:
            sys.exit(f"STOP: {bf} is not block {b} with SPLIT = 1")
        if abs(float(g["SV"]) / float(x["sum_V"]) - 1) > 1e-12:
            sys.exit(f"STOP: block {b} sum V {g['SV']} vs scan {x['sum_V']}")
        so = float(g["SVtb_old"]) / float(x["sum_V_tb"]) - 1
        sn = float(g["SVtb_new"]) / float(bx["SVtb"][0]) - 1
        wo, wn = max(wo, abs(so)), max(wn, abs(sn))
        print(f"  {b:3d}   {float(bx['SVtb'][0]) / float(x['sum_V_tb']) - 1:+.3e}             {so:+.2e}             {sn:+.2e}             {float(g['SVtb_new']) / float(g['SVtb_old']) - 1:+.3e}"
              f"        {g['S_ratio'][0]:.5f}-{g['S_ratio'][1]:.5f}")
        tot["SV"] += float(g["SV"]); tot["new"] += float(g["SVtb_new"]); tot["old"] += float(g["SVtb_old"])
        tot["abs"] += float(g["SVabs"]); tot["scan"] += float(x["sum_V_tb"]); tot["scanV"] += float(x["sum_V"])
        tot["box"] += float(bx["SVtb"][0])
    print(f"max |old/scan - 1| per block {wo:.1e}; max |new/box fiducial - 1| per block {wn:.1e}")
    print(f"whole box: <dT_b^He> new {tot['new'] / tot['SV']:+.9g} uK (box fiducial {tot['box'] / tot['SV']:+.9g}), "
          f"old {tot['old'] / tot['SV']:+.9g} uK (scan {tot['scan'] / tot['scanV']:+.9g})")
    print(f"  (new - old)/old = {(tot['new'] - tot['old']) / tot['old']:+.3e}; sum V |new - old| / sum V old = "
          f"{tot['abs'] / tot['old']:.3e}")


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = pa.add_subparsers(dest="cmd", required=True)
    for nm in ("task", "merge"):
        c = sub.add_parser(nm)
        c.add_argument("--snap", type=int, required=True)
        c.add_argument("--out", required=True)
        c.add_argument("--scan-dir", help=f"default {D}/cell_test_<snap>")
        c.add_argument("--jdir", nargs="+", default=[f"{D}/Jalpha", f"{D}/Jalpha_fullsnap", f"{D}/Jalpha_test"])
        c.add_argument("--tr-tag", default="tr_sfmask")
        if nm == "task":
            c.add_argument("--task", type=int, required=True, help="scan row block, 0 .. 31")
            c.add_argument("--snapdir", help="default: the Lumina tree of the snapshot")
            c.add_argument("--rcsv", default=f"{D}/metallicity/R_Z.csv")
            c.add_argument("--rows", type=int, default=2_000_000)
            c.add_argument("--chunk", type=int, default=1_000_000)
            c.add_argument("--max-rows", type=int, help="test: only this many rows, nothing written")
        else:
            c.add_argument("--box-dir", help=f"default {D}/metallicity/box_He")
    a = pa.parse_args()
    cmd_task(a) if a.cmd == "task" else cmd_merge(a)


if __name__ == "__main__":
    main()
