#!/usr/bin/env python3
"""Tests with the two 24-residue runs (SC24_long, CHARMM36; GLY24_r1, GLYCAM06; 100 ns, one run each), t >= 2 ns:
 1. linkage statistics at 6, 12, 18 and 24 residues;
 2. C_m of all internal segments of the 24-residue chain against eq 5 (independent linkages) trained on 6-18;
 3. eq 5 at N = 23 with the anti-psi fraction of the 24-residue run itself.
Uncertainties: 6-18 residues, standard error over 5 replicas; 24 residues, standard error of 10 consecutive blocks.
Input : ../data/linkages/*.npz. Output: results/chain24_tests.json and figures/chain24_segments.pdf.
    python chain24_tests.py
"""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RUNS, RT, OUT, FIG, load
FIG.mkdir(exist_ok=True)
LONG = {"CHARMM36": "SC24_long", "GLYCAM06": "GLY24_r1"}
wrap = lambda x: (x + 180) % 360 - 180
def cmean(a): return np.degrees(np.angle(np.exp(1j * np.radians(a)).mean()))
def link(d):
    pp, A = d["pp"], d["anti"]; phi, psi = pp[..., 0], pp[..., 1]; S = ~A; out = {"p": 100 * A.mean(), "p_interior": 100 * A[:, 1:-1].mean()}
    for name, x in (("phi", phi[S]), ("psi", psi[S])):
        mu = cmean(x); out[f"mean_{name}"] = mu; out[f"sd_{name}"] = np.sqrt(np.mean(wrap(x - mu) ** 2))
    out["chi1"] = (A[:, :-1] & A[:, 1:]).mean() / A.mean() ** 2
    m = S[:, :-1] & S[:, 1:]; a = np.sin(np.radians(psi[:, :-1][m] - out["mean_psi"])); b = np.sin(np.radians(psi[:, 1:][m] - out["mean_psi"]))
    out["r_psi"] = (a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()); return out
def cut(d, idx): return {k: d[k][idx] for k in ("pp", "anti", "R", "v")}
def moments(Rs, vs, mask):
    R, v = Rs[mask], vs[mask]
    return R.mean(0), v.mean(0), np.einsum("nab,nb->a", R, v) / len(v), np.sum(v * v) / len(v)
def cn(m, N):
    R, v, w, l2 = m; acc, P = 0.0, np.eye(3)
    for k in range(1, N): acc += (N - k) * v @ P @ w; P = P @ R
    return 1 + 2 * acc / (N * l2)
def segments(d):
    """sum over frames and positions of |O_{i+m} - O_i|^2 per frame, for every m; and mean bond length^2."""
    R, v = d["R"], d["v"]; M, n = v.shape[:2]; F = np.broadcast_to(np.eye(3), (M, 3, 3)).copy(); x = np.zeros((M, n + 1, 3))
    for j in range(n):
        F = F @ R[:, j]; x[:, j + 1] = x[:, j] + np.einsum("mab,mb->ma", F, v[:, j])
    l2 = np.sum(np.diff(x, axis=1) ** 2, -1).mean()
    return np.stack([np.sum((x[:, m:] - x[:, :-m]) ** 2, -1).mean(1) / (m * l2) for m in range(1, n + 1)], 1)   # (frames, m)
out = {}; fig, ax = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
for a, ff in zip(ax, ("CHARMM36", "GLYCAM06")):
    res = out[ff] = {"linkage": {}}
    train = []
    for n in (6, 12, 18):
        D = [load(t) for t in RUNS[f"{ff}_{n}"]]; train += D
        rows = [link(d) for d in D]
        res["linkage"][n] = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1) / np.sqrt(5))] for k in rows[0]}
    L = load(LONG[ff]); bl = np.array_split(np.arange(len(L["t"])), 10)
    whole = link(L); rows = [link(cut(L, b)) for b in bl]
    res["linkage"][24] = {k: [float(whole[k]), float(np.std([r[k] for r in rows], ddof=1) / np.sqrt(10))] for k in whole}
    Rs = np.concatenate([d["R"].reshape(-1, 3, 3) for d in train]); vs = np.concatenate([d["v"].reshape(-1, 3) for d in train])
    An = np.concatenate([d["anti"].ravel() for d in train])
    all_ = moments(Rs, vs, slice(None)); S = moments(Rs, vs, ~An); A = moments(Rs, vs, An)
    C = segments(L); sim = C.mean(0); se = np.std([C[b].mean(0) for b in bl], axis=0, ddof=1) / np.sqrt(10)
    pred = np.array([cn(all_, m) for m in range(1, len(sim) + 1)])
    res["segments"] = dict(m=list(range(1, len(sim) + 1)), simulated=sim.tolist(), se=se.tolist(), eq5=pred.tolist())
    mix = lambda p: [(1 - p) * s + p * t for s, t in zip(S, A)]
    p_tr, p_run = float(An.mean()), float(L["anti"].mean())
    res["own_p"] = dict(p_training=100 * p_tr, p_run=100 * p_run, C23_training_p=float(cn(mix(p_tr), 23)), C23_run_p=float(cn(mix(p_run), 23)),
                        C23_eq5=float(pred[-1]), C23_simulated=float(sim[-1]), C23_se=float(se[-1]))
    m = np.arange(1, len(sim) + 1)
    a.errorbar(m, sim, 2 * se, fmt="o", ms=3, lw=0.8, color="k", label="24-residue MD (2 s.e.)")
    a.plot(m, pred, color="tab:blue", label="eq 5, trained on 6-18")
    a.plot(m, [cn(mix(p_run), k) for k in m], "--", color="tab:red", label="eq 5, p of this run")
    a.set_title(ff, fontsize=9); a.set_xlabel("virtual bonds in segment, m", fontsize=8); a.tick_params(labelsize=7); a.legend(fontsize=6)
    print(f"\n{ff}")
    for n, r in res["linkage"].items(): print(f"  {n:2} " + " ".join(f"{k} {v[0]:.3f}({v[1]:.3f})" for k, v in r.items()))
    print("  C_m sim/se/eq5: " + "  ".join(f"m={k}: {sim[k-1]:.2f}/{se[k-1]:.2f}/{pred[k-1]:.2f}" for k in (2, 5, 8, 11, 14, 17, 23)))
    print("  own p:", {k: round(v, 3) for k, v in res["own_p"].items()})
ax[0].set_ylabel(r"$C_m$", fontsize=9)
fig.savefig(FIG / "chain24_segments.pdf")
json.dump(out, open(OUT / "chain24_tests.json", "w"), indent=1)
