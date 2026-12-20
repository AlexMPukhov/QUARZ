#!/usr/bin/env python3
"""Checks of the planar laser inputs (validation section 38):

  planar_file_check.py vacuum DIR k0 w0 focus a0 n   HG_n (n = 0, 1) pulse from a cartesian LASY file (cut y = 0) in vacuum
                                                      through the focus vs the 1D Hermite-Gaussian beam: spot size
                                                      w(t) sqrt(2n + 1), peak a0 max|HG_n| (1 + s^2)^(-1/4), complex profile
                                                      x^n q^-(n + 1/2) exp(-x^2/(w0^2 q)), q = 1 + i s, at the last output
  planar_file_check.py same DIR1 DIR2                 the same envelope in all output files of two runs (max |a1 - a2| / max |a|)
  planar_file_check.py purity DIR M Lam q1 q2 ...     line i (wavenumber from DIR.log) in the eigenmode q_i of -u'' + n u
                                                      (n = 1 + M sin^2(pi x/Lam), one period, fine finite differences):
                                                      share of the line's transverse profile in that mode, first and last output
"""
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import head_first, read_fields  # noqa: E402


def files(d):
    return sorted(os.path.join(d, v) for v in os.listdir(d) if v.startswith("fields_"))


what = sys.argv[1]
if what == "vacuum":
    d = sys.argv[2]; k0, w0, zf, a0 = [float(v) for v in sys.argv[3:7]]; n = int(sys.argv[7])
    a = np.loadtxt(d + "/laser.txt"); t = a[:, 1]
    zR = k0 * w0 ** 2 / 2; s = (t - zf) / zR
    w_th = w0 * np.sqrt(1 + s ** 2) * math.sqrt(2 * n + 1)
    pk = a0 * (1.0 if n == 0 else 2 * math.exp(-0.5) / math.sqrt(2))   # max |HG_1| = max 2 x/w e^{-x^2/w^2} = sqrt(2/e)
    a_th = pk / (1 + s ** 2) ** 0.25
    f = head_first(read_fields(files(d)[-1])); x = f["r"]
    A = f["a_re"] + 1j * f["a_im"]
    k = np.argmax(np.abs(A).max(axis=1))
    q = 1 + 1j * (f["t"] - zf) / zR
    th = (x / w0) ** n * q ** (-(n + 0.5)) * np.exp(-x ** 2 / (w0 ** 2 * q))
    c = np.vdot(th, A[k]) / np.vdot(th, th)
    err = np.linalg.norm(A[k] - c * th) / np.linalg.norm(A[k])
    print(f"  HG_{n}: spot size w_rms/(w sqrt(2n+1)) {np.abs(a[:, 3] / w_th - 1).max():.1e}, peak amplitude "
          f"{np.abs(a[:, 2] / a_th - 1).max():.1e}, int |a|^2 conserved to {np.abs(a[:, 6] / a[0, 6] - 1).max():.1e}; "
          f"profile at t = {f['t']:g} (s = {(f['t'] - zf) / zR:+.2f}): rel. error {err:.1e}")
elif what == "same":
    e = 0.0
    for f1, f2 in zip(files(sys.argv[2]), files(sys.argv[3])):
        a1, a2 = read_fields(f1), read_fields(f2)
        A1, A2 = a1["a_re"] + 1j * a1["a_im"], a2["a_re"] + 1j * a2["a_im"]
        e = max(e, np.abs(A1 - A2).max() / np.abs(A1).max())
    print(f"  max |a(comb_file) - a(comb_p)| / max |a| over {len(files(sys.argv[2]))} outputs: {e:.1e}")
elif what == "purity":
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    d = sys.argv[2]; M, Lam = float(sys.argv[3]), float(sys.argv[4]); qs = [int(v) for v in sys.argv[5:]]
    Nf = 8000; h = Lam / Nf; xf = -Lam / 2 + h * np.arange(Nf)
    V = 1 + M * np.sin(np.pi * xf / Lam) ** 2
    Am = diags([2 / h ** 2 + V, -np.ones(Nf - 1) / h ** 2, -np.ones(Nf - 1) / h ** 2], [0, 1, -1]).tolil()
    Am[0, Nf - 1] = Am[Nf - 1, 0] = -1 / h ** 2
    ev, U = eigsh(Am.tocsc(), k=max(qs) + 1, sigma=0.0, which="LM")
    o = np.argsort(ev); ev, U = ev[o], U[:, o]
    kap = [float(v) for v in re.findall(r"wavenumber k0 ([-+.0-9e]+)", open(d + ".log").read())]
    fs = files(d)
    out = []
    for fn in (fs[0], fs[-1]):
        f = head_first(read_fields(fn)); x = f["r"]; s_ = f["s"]
        A = f["a_re"] + 1j * f["a_im"]
        dx = np.gradient(x).copy(); dx[-1] = 0.0; dx[0] = 0.5 * ((x[1] - x[0]) + (x[-1] - x[-2]))   # periodic: node N = node 0
        K = len(s_); k1, k2 = int(0.35 * K), int(0.65 * K); win = np.hanning(k2 - k1)
        row = []
        for q, kk in zip(qs, kap):
            c = (A[k1:k2] * (win * np.exp(1j * kk * s_[k1:k2]))[:, None]).sum(axis=0) / win.sum()   # profile of the line
            m = np.interp(x, np.append(xf, Lam / 2), np.append(U[:, q], U[0, q]))
            row.append(abs((np.conj(c) * m * dx).sum()) ** 2 / ((np.abs(c) ** 2 * dx).sum() * (m * m * dx).sum()))
        out.append(row)
    print("  share of each line in its eigenmode (first / last output): " +
          "  ".join(f"mode {q}: {a:.6f} / {b:.6f}" for q, a, b in zip(qs, out[0], out[1])))
