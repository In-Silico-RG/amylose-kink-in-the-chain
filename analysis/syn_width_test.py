#!/usr/bin/env python3
"""Anti-psi free energy required by each experimental C_inf when the widths of the syn distribution of the GFN2-xTB
map are scaled to the widths found in the molecular dynamics (method and constants of
antipsi_required_by_chain_size.py).
Input : ../xtb/scan_10deg.dat, rigid_RV_grid_1deg.npz. Output: printed and results/syn_width_test.json.
    python syn_width_test.py
"""
import json, numpy as np
from pathlib import Path
from xtb_map import load_map
HERE = Path(__file__).resolve().parent
wrap = lambda x: (x + 180) % 360 - 180
RT = 8.314462e-3 * 303.15; F = 0.7224
g = np.load(HERE / 'rigid_RV_grid_1deg.npz'); GR, GV = g['R'], g['V']
def stats(pp, w):
    i = (np.round(wrap(pp[:, 0])).astype(int) + 180) % 360; j = (np.round(wrap(pp[:, 1])).astype(int) + 180) % 360
    H = np.zeros((360, 360)); np.add.at(H, (i, j), w); H /= H.sum()
    return np.einsum('ab,abxy->xy', H, GR), np.einsum('ab,abx->x', H, GV), float(np.einsum('ab,ab->', H, np.sum(GV ** 2, -1)))
def cinf(R, v, l2): return 1 + 2 * (v @ R @ np.linalg.inv(np.eye(3) - R) @ v) / l2
def moments(pp, w):
    mu = np.degrees(np.angle(np.sum(w[:, None] * np.exp(1j * np.radians(pp)), 0))); d = wrap(pp - mu)
    return mu, d, np.sqrt(np.sum(w[:, None] * d ** 2, 0) / w.sum())
pp, w, E = load_map(HERE.parent / 'xtb' / 'scan_10deg.dat'); anti = np.abs(wrap(pp[:, 1] + 117.8)) > 90
mu, d, sd = moments(pp[~anti], w[~anti]); A = stats(pp[anti], w[anti])
C36, GLY = np.array([20.5, 17.9]), np.array([15.7, 15.0])
lc, lg = C36 / sd, GLY / sd
cases = {'published': (1, 1), 'CHARMM36 widths': tuple(lc), 'GLYCAM06 widths': tuple(lg),
         'phi only, CHARMM36': (lc[0], 1), 'psi only, CHARMM36': (1, lc[1]), 'phi only, GLYCAM06': (lg[0], 1), 'psi only, GLYCAM06': (1, lg[1])}
print(f'xtb syn centre {mu.round(1)}  sd {sd.round(1)}  anti weight {100*w[anti].sum()/w.sum():.2f} %')
out = {}
for name, lam in cases.items():
    q = pp[~anti].copy(); q = wrap(mu + np.array(lam) * d); S = stats(q, w[~anti])
    crossed = float(w[~anti][np.abs(wrap(q[:, 1] + 117.8)) > 90].sum() / w[~anti].sum()); wrapped = int((np.abs(np.array(lam) * d) > 180).any(1).sum())
    f = lambda p: F * cinf(*[(1 - p) * S[k] + p * A[k] for k in range(3)])
    row = dict(lambda_phi=float(lam[0]), lambda_psi=float(lam[1]), sd=moments(q, w[~anti])[2].tolist(), syn_weight_crossing=crossed, points_wrapped=wrapped, C_syn_only=float(f(0.0)), dG={})
    for target in (6.6, 5.3, 4.5):
        ps = np.linspace(0, 0.6, 6001); c = np.array([f(p) for p in ps]); hit = np.nonzero(c <= target)[0]
        if len(hit) == 0 or hit[0] == 0: row['dG'][str(target)] = None; row.setdefault('C_min', float(c.min())); continue
        lo, hi = ps[hit[0] - 1], ps[hit[0]]
        for _ in range(40):
            m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) > target else (lo, m)
        row['dG'][str(target)] = float(RT * np.log((1 - lo) / lo))
    out[name] = row
    fm = lambda x: 'not reached' if x is None else f'{x:.1f}'
    print(f"{name:20s} lam {lam[0]:.2f} {lam[1]:.2f} sd {row['sd'][0]:5.1f} {row['sd'][1]:5.1f}  C(no anti) {row['C_syn_only']:5.2f}  dG " + ' '.join(f"{fm(row['dG'][k]):>11s}" for k in ('6.6', '5.3', '4.5'))
          + (f"  C_min {row['C_min']:.2f}" if 'C_min' in row else '') + f"  crossed {100*crossed:.2f}% wrapped {wrapped}")
json.dump(out, open(HERE / 'results' / 'syn_width_test.json', 'w'), indent=1)
