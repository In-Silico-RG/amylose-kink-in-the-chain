#!/usr/bin/env python3
"""Helper module: loader of ../data/linkages/*.npz (frames with t >= 2 ns) with the anti-psi definition of the paper,
|psi + 117.8| > 90 degrees. Imported by the convergence, neighbour, map and 24-residue scripts.
"""
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REP = HERE.parent / "data" / "linkages"
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
FIG = HERE / "figures"
RUNS = {f"{ff}_{n}": [f"{p}{n}_r{k}" for k in ks]
        for ff, p, ks in (("CHARMM36", "SC", (2, 4, 6, 8, 10)), ("GLYCAM06", "GLY", (1, 2, 3, 4, 5))) for n in (6, 12, 18)}
RT = 2.520

def load(tag):
    z = np.load(REP / f"{tag}.npz"); m = z["t"] >= 2000 - 1e-6
    pp = z["phipsi"][m].astype(float)
    anti = np.abs((pp[..., 1] + 117.8 + 180) % 360 - 180) > 90
    return dict(t=z["t"][m], R=z["R"][m].astype(float), v=z["v"][m].astype(float), pp=pp, anti=anti)
