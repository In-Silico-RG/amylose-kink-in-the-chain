#!/usr/bin/env python3
"""Convergence of the anti-psi population of the thirty runs: cumulative average, first and second half, block
standard error against block length, standard error over replicas and split R-hat.
Input : ../data/linkages/{SC,GLY}{6,12,18}_r*.npz. Output: printed table and results/convergence.json.
    python convergence.py
"""
import json, numpy as np
from common import RUNS, RT, OUT, load
out = {}
for name, tags in RUNS.items():
    x = [load(t)["anti"].mean(1) for t in tags]                 # anti-psi fraction per frame, per replica
    F = min(map(len, x)); X = np.array([a[:F] for a in x]); p = X.mean()
    cum = {f"{ns}": float(X[:, :int(F * ns / 98)].mean()) for ns in (10, 20, 30, 40, 50, 60, 70, 80, 90, 98)}
    h = F // 2
    blocks = {}
    for ns in (1, 2, 5, 10, 14, 24.5, 49):
        b = int(round(ns * 100)); m = F // b
        v = X[:, :m * b].reshape(-1, b).mean(1)
        blocks[f"{ns}"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    S = np.vstack([X[:, :h], X[:, h:2 * h]]); W = S.var(1, ddof=1).mean(); B = h * S.mean(1).var(ddof=1)
    rhat = float(np.sqrt(((h - 1) / h * W + B / h) / W))
    rep = X.mean(1)
    out[name] = dict(p=float(p), dG=float(RT * np.log((1 - p) / p)), p_first_half=float(X[:, :h].mean()),
                     p_second_half=float(X[:, h:].mean()), cumulative=cum, block_se=blocks,
                     replica_se=float(rep.std(ddof=1) / np.sqrt(len(rep))), per_replica=rep.tolist(), split_rhat=rhat)
    o = out[name]
    print(f"{name:12s} p={100*p:5.2f}% halves {100*o['p_first_half']:5.2f}/{100*o['p_second_half']:5.2f} "
          f"cum50={100*cum['50']:5.2f} se(5ns)={100*blocks['5']:4.2f} se(14)={100*blocks['14']:4.2f} "
          f"se(rep)={100*o['replica_se']:4.2f} Rhat={rhat:.3f}")
json.dump(out, open(OUT / "convergence.json", "w"), indent=1)
