#!/usr/bin/env python3
"""Correlations between linkages i and i+k (k = 1..4): joint anti-psi occurrence chi, bond-bond correlation computed
directly and under independent linkages, circular correlation of phi and psi in syn linkages, and the syn
distribution next to an anti-psi linkage. Uncertainties: leave-one-replica-out jackknife.
Input : ../data/linkages/{SC,GLY}{6,12,18}_r*.npz. Output: printed and results/neighbours.json.
    python neighbours.py
"""
import json, numpy as np
from common import RUNS, OUT, load
K = 4

def circ(a, b):
    a, b = np.radians(a), np.radians(b)
    a = a - np.angle(np.exp(1j * a).mean()); b = b - np.angle(np.exp(1j * b).mean())
    return float(np.sum(np.sin(a) * np.sin(b)) / np.sqrt(np.sum(np.sin(a) ** 2) * np.sum(np.sin(b) ** 2)))

def analyse(runs):
    cat = lambda key: np.concatenate([r[key] for r in runs])
    R, v, pp, anti = cat("R"), cat("v"), cat("pp"), cat("anti")
    p = anti.mean(); L = anti.shape[1]
    Rm = R.mean((0, 1)); vm = v.mean((0, 1)); Rv = np.einsum("fiab,fib->a", R, v) / (R.shape[0] * L)
    l2 = np.mean(np.sum(v * v, -1)); out = {}
    w = v.copy()                                     # w = R_{i+1}...R_{i+k} v_{i+k}
    prod = np.broadcast_to(np.eye(3), R.shape).copy()
    for k in range(1, K + 1):
        a, b = anti[:, :-k], anti[:, k:]
        prod = prod[:, :L - k] @ R[:, k:]            # prod[:, i] = R_{i+1} ... R_{i+k}
        ck = np.mean(np.einsum("fia,fiab,fib->fi", v[:, :-k], prod, v[:, k:])) / l2
        ind = vm @ np.linalg.matrix_power(Rm, k - 1) @ Rv / l2
        d = dict(chi=float((a & b).mean() / p ** 2) if p else None, c_direct=float(ck), c_independent=float(ind))
        for j, nm in ((0, "phi"), (1, "psi")):
            x, y = pp[:, :-k, j].ravel(), pp[:, k:, j].ravel()
            syn = (~a & ~b).ravel()
            d[f"r_{nm}_syn"] = circ(x[syn], y[syn])
        out[k] = d
    # does a kink at i change the syn fluctuations of its neighbours at i+-1 ?
    for j, nm in ((0, "phi"), (1, "psi")):
        for kink, lab in ((True, "next_to_kink"), (False, "next_to_syn")):
            vals = np.concatenate([pp[:, 1:, j][(anti[:, :-1] == kink) & ~anti[:, 1:]],
                                   pp[:, :-1, j][(anti[:, 1:] == kink) & ~anti[:, :-1]]])
            z = np.exp(1j * np.radians(vals)).mean()
            out[f"{nm}_{lab}"] = dict(mean=float(np.degrees(np.angle(z))), sd=float(np.degrees(np.sqrt(-2 * np.log(abs(z))))), n=int(len(vals)))
    return out

def flat(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from flat(v, f"{pre}{k}.")
        else: yield f"{pre}{k}", v

res = {}
for name, tags in RUNS.items():
    runs = [load(t) for t in tags]
    full = analyse(runs); jk = [dict(flat(analyse(runs[:i] + runs[i + 1:]))) for i in range(len(runs))]
    se = {k: float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((np.array([j[k] for j in jk], float) - np.mean([j[k] for j in jk])) ** 2)))
          for k, v in flat(full) if v is not None and not k.endswith(".n")}
    res[name] = dict(value=dict(flat(full)), jackknife_se=se)
    V = res[name]["value"]; f = lambda k: f"{V[k]:.3f}({se[k]:.3f})"
    print(name)
    for k in range(1, K + 1):
        print(f"  k={k} chi={f(f'{k}.chi')} c_direct={f(f'{k}.c_direct')} c_indep={f(f'{k}.c_independent')} r_phi={f(f'{k}.r_phi_syn')} r_psi={f(f'{k}.r_psi_syn')}")
    for nm in ("phi", "psi"):
        print(f"  {nm}: mean/sd next to kink {V[nm+'_next_to_kink.mean']:.1f}/{V[nm+'_next_to_kink.sd']:.1f}  next to syn {V[nm+'_next_to_syn.mean']:.1f}/{V[nm+'_next_to_syn.sd']:.1f}  se_mean {se[nm+'_next_to_kink.mean']:.1f} se_sd {se[nm+'_next_to_kink.sd']:.1f}")
    del runs
    json.dump(res, open(OUT / "neighbours.json", "w"), indent=1)
