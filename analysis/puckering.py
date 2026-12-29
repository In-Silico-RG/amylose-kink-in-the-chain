#!/usr/bin/env python3
"""Cremer-Pople puckering of every glucose ring in the thirty runs, t >= 2 ns (ring order O5, C1, C2, C3, C4, C5).

NEEDS THE TRAJECTORIES, which are not in this repository (available from the corresponding author on request).
Set TRAJ to the folder that holds them (default ../trajectories), laid out as
    rep_{N}SC/r{2,4,6,8,10}/md.xtc          CHARMM36; structure start_{t}ns.gro beside the r folders (N = 6, 12),
                                            r{t}/md.gro (N = 18)
    glycam_SC{N}/run/r{1..5}/md.xtc         GLYCAM06; structure glycam_SC{N}/sc{N}.gro (N = 6, 12)
    glycam_SC18/r{1..5}/md.xtc, md.gro      GLYCAM06, N = 18
Needs MDAnalysis. Output: printed and results/puckering.json (the file here was written from the full set).
    TRAJ=/path/to/trajectories python puckering.py
"""
import json, os, warnings, numpy as np, MDAnalysis as mda
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
MD = Path(os.environ.get("TRAJ", HERE.parent / "trajectories"))
OUT = HERE / "results"
ATOMS = ("O5", "C1", "C2", "C3", "C4", "C5")
def runs():
    for n in (6, 12, 18):
        for r in (2, 4, 6, 8, 10):
            d = f"rep_{n}SC"; yield "CHARMM36", n, r, MD / d / f"r{r}/md.xtc", MD / d / (f"r{r}/md.gro" if n == 18 else f"start_{r}ns.gro")
        for r in range(1, 6):
            d = f"glycam_SC{n}"; sub = f"r{r}" if n == 18 else f"run/r{r}"
            yield "GLYCAM06", n, r, MD / d / sub / "md.xtc", MD / d / (f"r{r}/md.gro" if n == 18 else f"sc{n}.gro")
def cp(X):                                            # X (rings, 6, 3)
    X = X - X.mean(1, keepdims=True); a = 2 * np.pi * np.arange(6) / 6
    R1 = np.einsum("nja,j->na", X, np.sin(a)); R2 = np.einsum("nja,j->na", X, np.cos(a))
    nv = np.cross(R1, R2); nv /= np.linalg.norm(nv, axis=1)[:, None]
    z = np.einsum("nja,na->nj", X, nv)
    qc = np.sqrt(1 / 3) * z @ np.cos(2 * a); qs = -np.sqrt(1 / 3) * z @ np.sin(2 * a); q3 = np.sqrt(1 / 6) * z @ (-1.0) ** np.arange(6)
    Q = np.sqrt(qc ** 2 + qs ** 2 + q3 ** 2)
    return Q, np.degrees(np.arccos(np.clip(q3 / Q, -1, 1)))
def one(top, trj):
    full = mda.Universe(str(top)); sel = full.select_atoms("resname AGLC 4GA 0GA ROH")
    u = mda.Merge(sel); u.load_new(str(trj))
    res = u.select_atoms("resname AGLC 4GA 0GA").residues
    ix = np.array([[r.atoms.select_atoms("name " + n).indices[0] for n in ATOMS] for r in res])
    Q, T = [], []
    for ts in u.trajectory:
        if ts.time < 2000 - 1e-6: continue
        X = ts.positions[ix].astype(float); box = ts.dimensions[:3].astype(float)
        d = X - X[:, :1]; X = X[:, :1] + d - box * np.round(d / box)
        if not Q:
            bl = np.linalg.norm(X - np.roll(X, -1, 1), axis=2); assert bl.max() < 1.75, bl.max()
        q, t = cp(X); Q.append(q); T.append(t)
    return np.array(Q, np.float32), np.array(T, np.float32)
def main():
    res = []
    for ff, n, r, trj, top in runs():
        Q, T = one(top, trj)
        chair, inv = T < 30, T > 150
        # transitions 4C1 -> 1C4: state changes only on reaching a chair window
        nt = []
        for k in range(T.shape[1]):
            s = np.where(chair[:, k], 1, np.where(inv[:, k], -1, 0)); s = s[s != 0]
            nt.append(int(((s[:-1] == 1) & (s[1:] == -1)).sum()) if len(s) > 1 else 0)
        hist = np.histogram(T, bins=36, range=(0, 180))[0]
        row = dict(ff=ff, n=n, run=r, frames=T.shape[0], rings=T.shape[1], f_4C1=float(chair.mean()), f_1C4=float(inv.mean()),
                   f_other=float(1 - chair.mean() - inv.mean()), Q_mean=float(Q.mean()), theta_mean_chair=float(T[chair].mean()),
                   n_4C1_to_1C4=int(sum(nt)), per_ring_1C4=inv.mean(0).tolist(), per_ring_other=(1 - chair.mean(0) - inv.mean(0)).tolist(), theta_hist=hist.tolist())
        res.append(row)
        print(f"{ff} {n:2d} r{r:<2d} 4C1 {100*row['f_4C1']:6.2f} 1C4 {100*row['f_1C4']:6.2f} other {100*row['f_other']:5.2f} Q {row['Q_mean']:.3f} trans {row['n_4C1_to_1C4']}", flush=True)
        json.dump(res, open(OUT / "puckering.json", "w"))
    print()
    for ff in ("CHARMM36", "GLYCAM06"):
        for n in (6, 12, 18):
            g = [x for x in res if x["ff"] == ff and x["n"] == n]
            ms = lambda k: (100 * np.mean([x[k] for x in g]), 100 * np.std([x[k] for x in g], ddof=1) / np.sqrt(len(g)))
            print(f"{ff} {n:2d}: " + "  ".join(f"{k} {ms(k)[0]:.3f} +- {ms(k)[1]:.3f} %" for k in ("f_4C1", "f_1C4", "f_other")) + f"  4C1->1C4 {sum(x['n_4C1_to_1C4'] for x in g)}")


if __name__ == "__main__":
    main()
