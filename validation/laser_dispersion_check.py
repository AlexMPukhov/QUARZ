"""Dispersion of the laser envelope in a uniform plasma (section 40): python laser_dispersion_check.py run_dir k0 model
model: 1 = second derivative dropped, 2 = laser.second_derivative = on.
The envelope is projected on the modes J0(j_0n r / R) of the wall and Fourier transformed along xi: a component of frequency w
must advance as exp(i d s) from step to step. Exact (wave equation in cold plasma, density 1): d = sqrt(w^2 - K^2) - w, K^2 = 1 + k_perp^2.
Model 1: d = -K^2 / (2 w).  Model 2: d = -(K^2 / 2 w) / (1 - K^2 / (4 w^2)), i.e. the index (4 + 3 chi)/(4 + chi) for k_perp = 0."""
import glob
import sys

import numpy as np
from scipy.special import j0, jn_zeros

sys.path.insert(0, "../tools")
from quarz_read import read_fields

d, k0, model = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
F = [read_fields(f) for f in sorted(glob.glob(d + "/fields_*.bin"))]
r = np.asarray(F[0]["r"]); x = -np.asarray(F[0]["xi"]); R = r[-1]          # x = t - z
w = np.arange(2.0, 5.01, 0.25)
# smooth cut over the last 6 / k_p: slow light (w close to K/2) reaches the end of the box; a sharp cut would spread it over the spectrum
W = np.where(x > x.max() - 6, np.cos(np.pi / 12 * (x - x.max() + 6)) ** 2, 1.0)
E = np.exp(1j * np.outer(w - k0, x)) * W
for n in (1, 4):
    kp = jn_zeros(0, n)[-1] / R; K2 = 1 + kp ** 2
    A = np.array([E @ ((f["a_re"] + 1j * f["a_im"]) @ (j0(kp * r) * r)) for f in F])
    s = np.array([f["t"] for f in F])
    ph = np.unwrap(np.angle(A), axis=0); dl = np.array([np.polyfit(s, ph[:, i], 1)[0] for i in range(len(w))])
    ex = np.sqrt(w ** 2 - K2) - w; mod = -K2 / (2 * w)
    if model == 2: mod = mod / (1 - K2 / (4 * w ** 2))
    e = np.abs(dl / ex - 1); m = np.abs(dl / mod - 1); g = np.abs(np.abs(A[-1] / A[0]) - 1)
    print("  k_perp = %.3f: phase rate vs exact, largest relative error %.1e (w = 2), %.1e (w = 3), %.1e (w = 5); vs the model %.1e; |amplitude ratio - 1| <= %.1e"
          % (kp, e[0], e[w == 3][0], e[-1], m.max(), g.max()))
