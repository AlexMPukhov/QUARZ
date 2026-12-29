#!/usr/bin/env python3
"""Checks of <beam>.optimal_loading (section 41).
  optload_check.py flat DIR REF                  mean and rms of E_z on the axis over the witness of REF/loading_<beam>.txt
  optload_check.py ref DIR                       charge of the slices against an independent program (deck with driver.analytic = 1)
  optload_check.py target DIR GROWTH             relative growth of E_z towards the tail
  optload_check.py n0 DIR N0                     density of the uniform bunch with the same charge
  optload_check.py same DIR1 DIR2                the two loading files agree
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import read_fields


def table(d): return np.loadtxt(glob.glob(d + "/loading_*.txt")[0], ndmin=2)
def axis(d): f = read_fields(sorted(glob.glob(d + "/fields_*.bin"))[0]); o = np.argsort(f["xi"]); return f["xi"][o], f["ez"][o]


if sys.argv[1] == "flat":
    d, ref = sys.argv[2], sys.argv[3]; t = table(ref); xi, ez = axis(d); e = np.interp(t[:, 0], xi, ez[:, 0]); q = abs(t[:, 2]); m = (e * q).sum() / q.sum()
    print("  E_z along the witness: mean %.4f, rms variation %.1e, wanted %.4f" % (m, (((e - m)**2 * q).sum() / q.sum())**.5 / abs(m), t[0, 4]))
elif sys.argv[1] == "ref":                   # independent quasi-static program (Python: uniform grid, rings, second-order Heun steps in xi, own field solver) for the driver n0 = 4, sigma_r 0.3, sigma_xi 1 at xi = -4; steps 0.0125, radial cells 0.016
    t = table(sys.argv[2]); x = -t[:, 0] - 8; q = abs(t[:, 2]) / 2 / np.pi; f = np.polyfit(x[3:], q[3:], 1); d = x[1] - x[0]
    for n, a, b in (("E_z at the head", -t[0, 4], .22772), ("charge per length / 2 pi at xi = -8", f[1], .3314), ("its decrease per unit length", -f[0], .1514), ("charge / 2 pi", q.sum() * d, .5345)): print("  %-38s %.4f, independent program %.4f (%+.1f %%)" % (n, a, b, 100 * (a / b - 1)))
elif sys.argv[1] == "n0":                    # density of a bunch with constant current and the same charge: the deck's times the mean factor
    t = table(sys.argv[2]); print("%.6g" % (float(sys.argv[3]) * t[:, 1].mean()))
elif sys.argv[1] == "target":
    t = table(sys.argv[2]); d = np.polyfit(t[0, 0] - t[:, 0], t[:, 3] / t[0, 4], 1); print("  growth of the field per unit length %.4f, wanted %.4f" % (d[0] / d[1], float(sys.argv[3])))
elif sys.argv[1] == "same":
    a, b = table(sys.argv[2]), table(sys.argv[3]); print("  same slices, factors and fields:", "OK" if a.shape == b.shape and abs(a - b).max() < 1e-9 * abs(a).max() else "FAIL")
