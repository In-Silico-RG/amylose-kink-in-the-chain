#!/usr/bin/env python3
"""(phi, psi) free-energy maps from the molecular dynamics populations: all linkages, 5 replicas x 3 chain lengths,
t >= 2 ns; F = -RT ln(H/H_max) on 5-degree bins.
Input : ../data/linkages/{SC,GLY}{6,12,18}_r*.npz. Output: figures/fes_phi_psi_md.pdf.
    python fes_maps.py
"""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RUNS, RT, FIG, load
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True, layout="constrained")
for a, ff in zip(ax, ("CHARMM36", "GLYCAM06")):
    pp = np.concatenate([load(t)["pp"].reshape(-1, 2) for n in (6, 12, 18) for t in RUNS[f"{ff}_{n}"]])
    H, e, _ = np.histogram2d(pp[:, 0], pp[:, 1], bins=72, range=((-180, 180), (-180, 180)))
    F = np.full(H.shape, np.nan); F[H > 0] = -RT * np.log(H[H > 0] / H.max())
    im = a.pcolormesh(e, e, F.T, cmap="viridis", vmin=0, vmax=24, rasterized=True)
    a.contour(0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] + e[:-1]), np.nan_to_num(F, nan=99).T, levels=[4, 8, 12, 16], colors="white", linewidths=0.5)
    for y in (-27.8, 152.2): a.axhline(y, color="red", ls="--", lw=0.8)
    a.set_title(f"{ff}  ({len(pp):,} observations)", fontsize=9); a.set_xlabel(r"$\varphi$ = O5-C1-O4-C4 (deg)", fontsize=8)
    a.set_xticks(range(-180, 181, 90)); a.set_yticks(range(-180, 181, 90)); a.tick_params(labelsize=7); a.set_aspect("equal")
    print(ff, len(pp), "bins occupied", int((H > 0).sum()), "max F", round(float(np.nanmax(F)), 1))
ax[0].set_ylabel(r"$\psi$ = C1-O4-C4-C5 (deg)", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.85, label=r"free energy (kJ mol$^{-1}$)")
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "fes_phi_psi_md.pdf", dpi=300)
