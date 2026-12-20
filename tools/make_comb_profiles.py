#!/usr/bin/env python3
"""Transverse eigenmodes of a planar channel for comb lines with tabulated profiles (laser.comb_file, laser.comb_K).

    python3 tools/make_comb_profiles.py OUT "n(x)" X [--boundary wall|periodic] [--modes 0,1,2] [--w W] [--h 0.005]

Solves -u'' + n(x) u = K u on x in [-X, X] (QUARZ units: x in 1/k_p, n = n_e/n_0 at the laser, i.e. chi without the
relativistic and the ponderomotive corrections) by second-order finite differences with nodes of spacing h, walls (u = 0 at
+-X) or a periodic box of period 2X. Writes OUT with the columns x, u_0, u_1, ... for the modes given by --modes (index in the
order of increasing K: 0 = fundamental) and prints the deck lines laser.comb_file / laser.comb_K. n(x) is a numpy expression
in x (e.g. "1 + 0.3*(1 - exp(-(x-5)**2/36) - exp(-(x+5)**2/36))").
Normalization: with --w the profile carries the power per unit y of an HG_0 line of width w and unit peak (int u^2 dx =
w sqrt(pi/2)), so that laser.comb_a has the meaning it has for HG lines; without --w the peak |u| is 1. The sign is chosen
so that u > 0 at large positive x (the convention of H_n).
"""
import math
import sys

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

a = sys.argv[1:]
out, expr, X = a[0], a[1], float(a[2])
opt = {a[i].lstrip("-"): a[i + 1] for i in range(3, len(a), 2)}
bnd = opt.get("boundary", "wall")
modes = [int(v) for v in opt.get("modes", "0").split(",")]
h = float(opt.get("h", 0.005))
if bnd == "periodic":
    N = int(round(2 * X / h)); h = 2 * X / N
    x = -X + h * np.arange(N)
elif bnd == "wall":
    N = int(round(2 * X / h)) - 1; h = 2 * X / (N + 1)
    x = -X + h * (1 + np.arange(N))
else:
    raise SystemExit("--boundary wall or periodic")
n = eval(expr, {"np": np, "x": x, "exp": np.exp, "sin": np.sin, "cos": np.cos, "pi": np.pi, "sqrt": np.sqrt, "tanh": np.tanh}) * np.ones_like(x)
A = diags([2 / h ** 2 + n, -np.ones(N - 1) / h ** 2, -np.ones(N - 1) / h ** 2], [0, 1, -1]).tolil()
if bnd == "periodic":
    A[0, N - 1] = A[N - 1, 0] = -1 / h ** 2
k = max(modes) + 1
ev, V = eigsh(A.tocsc(), k=k, sigma=float(n.min()) - 1.0, which="LM")
o = np.argsort(ev); ev, V = ev[o], V[:, o]
cols = []
for m in modes:
    u = V[:, m].copy()
    big = np.nonzero(np.abs(u) > 1e-3 * np.abs(u).max())[0][-1]
    if u[big] < 0:   # positive at large x, as H_n
        u = -u
    if "w" in opt:
        w = float(opt["w"])
        u *= math.sqrt(w * math.sqrt(math.pi / 2) / (u * u).sum() / h)
    else:
        u /= np.abs(u).max()
    cols.append(u)
if bnd == "wall":   # include the walls (u = 0)
    x = np.concatenate([[-X], x, [X]])
    cols = [np.concatenate([[0.0], u, [0.0]]) for u in cols]
else:               # close the period (node at +X = node at -X)
    x = np.append(x, X)
    cols = [np.append(u, u[0]) for u in cols]
hdr = (f"eigenmodes of -u'' + n u = K u, n(x) = {expr}, x in [-{X}, {X}] ({bnd}), h = {h:.6g}; modes {modes}, "
       f"K = {' '.join(f'{ev[m]:.10f}' for m in modes)}\ncolumns: x " + " ".join(f"u_{m}" for m in modes))
np.savetxt(out, np.column_stack([x] + cols), header=hdr, fmt="%.10e")
print(f"laser.comb_file = {out}\nlaser.comb_K = " + " ".join(f"{ev[m]:.10f}" for m in modes))
print("# all K up to the largest mode asked for: " + " ".join(f"{e:.8f}" for e in ev))
