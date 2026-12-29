#!/usr/bin/env python3
"""Checks of the beam sub-steps and the diagnostics along the box (sections 42 to 45).
  diag_check.py orbit DIR GAMMA            envelope of a cold beam in an ion channel vs |cos(omega_beta t)|
  diag_check.py spectrum LABEL DIR REF     driver at the end of the run DIR against REF (short global steps)
  diag_check.py energy LABEL FILE          balance of energy_NNNNNN.txt
  diag_check.py same FILE FILE TOL         two tables agree to TOL (relative to the largest number of the column)
  diag_check.py twiss DIR                  the three beams of twiss.in vs the vacuum envelope
  diag_check.py traj DIR                   plasma trajectories: gamma - p_z = 1 + psi at the particle, dx/dxi
  diag_check.py lost DIR BEAM              lost_<beam>.txt vs the live particles of beams.txt
  diag_check.py extrema DIR                extrema.txt vs axis_000000.txt
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import read_fields, read_beamlog

cmd, a = sys.argv[1], sys.argv[2:]
log = lambda d, b: read_beamlog(d + "/beams.txt")[b]
if cmd == "orbit":
    b = log(a[0], "witness"); s = b["r_rms"] / b["r_rms"][0]
    print("  largest |r_rms / r_0 - |cos(omega_beta t)|| = %.2g" % abs(s - abs(np.cos(b["t"] / np.sqrt(2 * float(a[1]))))).max())
elif cmd == "spectrum":
    g = []
    for d in a[1:3]:
        n = sorted(f for f in os.listdir(d) if f.startswith("beam_driver"))[-1]
        p = np.fromfile(d + "/" + n, offset=24).reshape(-1, 7); u = p[:, 2:5]; g.append((np.sqrt(1 + (u * u).sum(1)), np.hypot(p[:, 0], p[:, 1]), p[:, 6]))
    (G, R, W), (G0, R0, W0) = g
    x = np.sort(G); y = np.sort(G0); q = np.linspace(.001, .999, 999)
    print("  %-34s mean gamma %.2f, smallest %.1f, spectrum: rms distance %.2f; mean radius of the slowest 10 %%: %.3f" % (
        a[0], G.mean(), G.min(), np.sqrt(((np.quantile(x, q) - np.quantile(y, q))**2).mean()), R[G < np.quantile(G, .1)].mean()))
elif cmd == "energy":
    h = open(a[1]).read().split("\n"); t = np.loadtxt(a[1])
    print("  %-34s %s\n  %34s largest |flux - work| / largest flux = %.1e" % (a[0], h[1].split(": ")[1], "", abs(t[:, 1] - t[0, 1] - t[:, 4]).max() / abs(t[:, 1]).max()))
elif cmd == "same":
    x, y = np.loadtxt(a[0], ndmin=2), np.loadtxt(a[1], ndmin=2)
    ok = x.shape == y.shape and (abs(x - y).max(0) <= float(a[2]) * np.maximum(abs(y).max(0), 1e-12)).all()
    print("  %-32s %s" % (os.path.basename(a[0]), "OK" if ok else "FAIL"))
elif cmd == "twiss":
    bg = np.sqrt(2000.**2 - 1); e = .05
    for n, s0, zf, beta in (("focus", .1, 602, None), ("twiss", None, None, None), ("waist", np.sqrt(400 * e / bg), 0, 400)):
        b = log(a[0], n); t = b["t"]
        if n == "twiss": gam = (1 + .7**2) / 500; beta = 1 / gam; zf = .7 / gam; s0 = np.sqrt(beta * e / bg)
        if n == "focus": beta = s0**2 * bg / e; zf = 602.   # plane z = 600: the beam centre is at xi = -2
        r = np.sqrt((b["sigma_x"]**2 + b["sigma_y"]**2) / 2) / (s0 * np.sqrt(1 + ((t - zf) / beta)**2)) - 1
        print("  %-6s sigma: at the start %.4f, smallest %.4f at t = %.0f; largest deviation from the vacuum envelope %.1f %%; emittance %.4f" % (
            n, b["sigma_x"][0], b["sigma_x"].min(), t[b["sigma_x"].argmin()], 100 * abs(r).max(), b["emit_nx"][-1]))
elif cmd == "traj":
    t = np.loadtxt(a[0] + "/traj_electrons_000000.txt"); f = read_fields(a[0] + "/fields_000000.bin")
    o = np.argsort(f["xi"]); xi, psi, r = f["xi"][o], f["psi"][o], f["r"]
    k = np.rint((t[:, 1] - xi[0]) / (xi[1] - xi[0])).astype(int); p2 = (t[:, 4:7]**2).sum(1); D = np.sqrt(1 + p2) - t[:, 6]
    ps = np.array([np.interp(abs(x), r, psi[i]) for x, i in zip(t[:, 2], k)])
    e = []
    for i in np.unique(t[:, 0]):
        m = t[:, 0] == i; x = t[m, 2]; v = t[m, 4] / D[m]; h = -(t[m, 1][1] - t[m, 1][0])
        if m.sum() > 9: e.append(abs(x[2:] - x[:-2] - 2 * h * v[1:-1]).max())
    print("  %d electrons, %d lines; largest |gamma - p_z - 1 - psi| = %.1e (largest psi %.2f); dx/dxi = p_x / (gamma - p_z) to %.1e" % (
        len(np.unique(t[:, 0])), len(t), abs(D - 1 - ps).max(), ps.max(), max(e)))
elif cmd == "lost":
    b = log(a[0], a[1]); t = np.loadtxt(a[0] + "/lost_%s.txt" % a[1], ndmin=2); n = b["npart"][0] - b["npart"][-1]
    print("  particles missing in beams.txt %d, listed %d; weight listed / missing - 1 = %.0e; reasons %s" % (
        b["alive"][0] - b["alive"][-1], len(t), abs(round(t[:, 9].sum() / n - 1, 6)), dict(zip(*[x.astype(int).tolist() for x in np.unique(t[:, 2], return_counts=True)]))))
elif cmd == "extrema":
    x = np.atleast_2d(np.loadtxt(a[0] + "/extrema.txt"))[0]; t = np.loadtxt(a[0] + "/axis_000000.txt")
    y = [f for c in (1, 2) for i in (t[:, c].argmin(), t[:, c].argmax()) for f in (t[i, c], t[i, 0])]
    print("  E_z %.4f at xi = %.2f to %.4f at %.2f, psi %.4f to %.4f; axis file: %s" % (*x[2:6], x[6], x[8], "OK" if np.allclose(x[2:], y, atol=1e-8) else "FAIL"))
