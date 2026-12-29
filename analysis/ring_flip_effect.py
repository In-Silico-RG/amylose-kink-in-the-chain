#!/usr/bin/env python3
"""Effect of rings outside the 4C1 chair (theta >= 30 degrees) on the chain dimensions of GLYCAM06, CHARMM36 as
control. C_inf: eq 5 with all linkages, and only with linkages whose two rings are 4C1; jackknife over the 15 runs.
C_N: from the recorded end-to-end distance, all frames against frames with every ring 4C1. t >= 2 ns.

NEEDS THE TRAJECTORIES, which are not in this repository: see puckering.py (variable TRAJ). Needs MDAnalysis.
Output: printed and results/ring_flip_effect.json (the file here was written from the full set).
    TRAJ=/path/to/trajectories python ring_flip_effect.py
"""
import json, numpy as np
from pathlib import Path
from common import load, REP, OUT as RES
from puckering import runs, one
def moments(R, v, m):
    R, v = R[m], v[m]; return np.array([*R.sum(0).ravel(), *v.sum(0), *np.einsum("nab,nb->a", R, v), np.sum(v * v), len(v)])
def cinf(s):
    n = s[16]; R = (s[:9] / n).reshape(3, 3); v = s[9:12] / n; w = s[12:15] / n
    return 1 + 2 * v @ np.linalg.inv(np.eye(3) - R) @ w / (s[15] / n)
out = {}
data = {}
for ff, n, r, trj, top in runs():
    tag = f"{'SC' if ff == 'CHARMM36' else 'GLY'}{n}_r{r}"
    d = load(tag); _, T = one(top, trj); chair = T < 30
    assert chair.shape == (len(d["t"]), n), (tag, chair.shape, len(d["t"]))
    good = chair[:, :-1] & chair[:, 1:]
    R2 = np.load(REP / f"{tag}.npz"); R2 = R2["R2"][R2["t"] >= 2000 - 1e-6]
    l2 = np.mean(np.sum(d["v"] ** 2, -1)); allc = chair.all(1)
    data.setdefault(ff, []).append(dict(n=n, all=moments(d["R"], d["v"], np.ones_like(good)), good=moments(d["R"], d["v"], good),
        anti_good=int((d["anti"] & good).sum()), good_n=int(good.sum()), anti_bad=int((d["anti"] & ~good).sum()), bad_n=int((~good).sum()),
        CN=float(R2.mean() / ((n - 1) * l2)), CN_chair=float(R2[allc].mean() / ((n - 1) * l2)), frac_allchair=float(allc.mean())))
    print(tag, "done", flush=True)
for ff, D in data.items():
    o = out[ff] = {}
    for key in ("all", "good"):
        tot = sum(x[key] for x in D); jk = np.array([cinf(tot - x[key]) for x in D]); k = len(D)
        o[f"Cinf_{key}"] = [float(cinf(tot)), float(np.sqrt((k - 1) / k * np.sum((jk - jk.mean()) ** 2)))]
    diff = np.array([cinf(sum(y["all"] for y in D) - x["all"]) - cinf(sum(y["good"] for y in D) - x["good"]) for x in D]); k = len(D)
    o["Cinf_difference"] = [o["Cinf_all"][0] - o["Cinf_good"][0], float(np.sqrt((k - 1) / k * np.sum((diff - diff.mean()) ** 2)))]
    o["p_anti_chair_linkages"] = 100 * sum(x["anti_good"] for x in D) / sum(x["good_n"] for x in D)
    o["p_anti_flipped_linkages"] = 100 * sum(x["anti_bad"] for x in D) / max(1, sum(x["bad_n"] for x in D))
    o["fraction_linkages_with_nonchair_ring"] = 100 * sum(x["bad_n"] for x in D) / sum(x["bad_n"] + x["good_n"] for x in D)
    for n in (6, 12, 18):
        g = [x for x in D if x["n"] == n]; se = lambda a: [float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a)))]
        o[f"CN_{n}"] = dict(all=se([x["CN"] for x in g]), all_rings_4C1=se([x["CN_chair"] for x in g]), difference=se([x["CN"] - x["CN_chair"] for x in g]), frac_frames_all_4C1=float(np.mean([x["frac_allchair"] for x in g])))
    print(ff, json.dumps(o))
json.dump(out, open(RES / "ring_flip_effect.json", "w"), indent=1)
