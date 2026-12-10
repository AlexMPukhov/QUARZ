"""Analytic reference for linear hosing: a thin, matched top-hat (KV) beam, for which the centroid equations close.

Linear plasma response, normalized units of QUARZ (omega_p, c/omega_p, n0), xi = z - t (head of the box at xi = 0).
For a beam of radius a with k_p a << 1, the transverse wake of the slice xi' acts on the slice xi < xi' (behind it)
through the 2D Laplace Green's function (screening corrections O((k_p a)^2 ln(1/k_p a))). Inside a uniform disk this
field is linear in the distance from the disk centre, so a beam electron at x in slice xi feels
    F_x = -1/2 Int_{xi}^{0} sin(xi' - xi) n_b(xi') [x - x_b(xi')] dxi'
to first order in the displacements (n_b = peak density of the disk, x_b = centroid of the slice). All particles of a
slice then see the same harmonic force: with a KV distribution matched to K(xi) = 1/2 Int sin(xi' - xi) n_b(xi') dxi'
the disk keeps its radius, the slice moves rigidly, and the centroid obeys exactly
    gamma x_b'' = -K(xi) x_b + S(xi, t),     S = 1/2 Int_{xi}^{0} sin(xi' - xi) n_b(xi') x_b(xi', t) dxi'
(gamma fixed: the energy change by E_z ~ n_b a^2 ln(1/a) is negligible over the run; xi of a particle is fixed).
This integro-differential system is solved to machine accuracy (S by cumulative sums of sin/cos moments on a fine
xi grid, time by DOP853); hose_theory.py checks its own convergence in the xi grid.

usage:
   python hose_theory.py gen  beam.bin  [n_b a sigma_xi xi0 xi_min slope gamma npart seed]
          (defaults 0.02 0.03 4 -12 -24 0.002 1000 1600000 7) -> matched KV beam, native QUARZ dump
   python hose_theory.py run  out.npz  t_every n_out  [n_b a sigma_xi xi0 xi_min slope gamma dxi]
          -> centroid x_c(xi bins) at t = 0, t_every, ... (same format as hose_linear.py run; compare with
             python hose_linear.py cmp out.npz quarz_dir label)
"""
import sys
import os
import numpy as np
from math import erf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

NBIN = 48
DEF = dict(nb=0.02, a=0.03, sx=4.0, xi0=-12.0, ximin=-24.0, slope=0.002, gamma=1000.0)


def profile(xi, nb, sx, xi0, ximin):
    return np.where((xi >= ximin) & (xi <= 0), nb * np.exp(-0.5 * ((xi - xi0) / sx) ** 2), 0.0)


def back_integral(xi, f):
    """I(xi_i) = 1/2 Int_{xi_i}^{0} sin(xi' - xi_i) f(xi') dxi' on the uniform grid xi (ascending, ends at 0),
    trapezoidal rule on the moments f sin, f cos (sin(xi' - xi) = sin xi' cos xi - cos xi' sin xi)"""
    h = xi[1] - xi[0]
    fs, fc = f * np.sin(xi), f * np.cos(xi)
    def cum_from_head(g):               # Int_{xi_i}^{0} g, trapezoid
        seg = 0.5 * h * (g[1:] + g[:-1])
        out = np.zeros_like(g)
        out[:-1] = np.cumsum(seg[::-1])[::-1]
        return out
    Is, Ic = cum_from_head(fs), cum_from_head(fc)
    return 0.5 * (Is * np.cos(xi) - Ic * np.sin(xi))


def kfunc(nb, sx, xi0, ximin, dxi=0.0025):
    xi = np.linspace(ximin, 0.0, int(round(-ximin / dxi)) + 1)
    return xi, back_integral(xi, profile(xi, nb, sx, xi0, ximin))


def gen(fn, nb=0.02, a=0.03, sx=4.0, xi0=-12.0, ximin=-24.0, slope=0.002, gamma=1000.0, n=1600000, seed=7):
    from quarz_read import write_dump
    from scipy.stats import qmc, truncnorm
    NR = 8                                       # rotated copies (quiet start in the modes m = 1 .. 7 about the axis)
    # quasi-random (scrambled Sobol) sampling of xi and of the KV sphere: the sampling noise of the radial and
    # longitudinal structure falls ~ 1/N instead of 1/sqrt(N). Needed: for an offset beam the rotated copies are
    # about the slice centre, so the radial noise of the disk enters the mode m = 1 about the axis.
    q = 1 << int(np.ceil(np.log2(max(n // NR, 2))))
    u = qmc.Sobol(d=4, scramble=True, seed=seed).random(q)
    xi = truncnorm.ppf(u[:, 0], (ximin - xi0) / sx, -xi0 / sx, loc=xi0, scale=sx)
    xg, Kg = kfunc(nb, sx, xi0, ximin)
    K = np.interp(xi, xg, Kg)
    if (Kg[xg > ximin + 0.5] < 0).any():
        print("WARNING: K(xi) < 0 somewhere: those slices are not focused (cold there)")
    kb = np.sqrt(np.maximum(K, 0.0) / gamma)     # betatron wavenumber of the slice
    # KV: uniform on the 3-sphere in (x/a, y/a, p_x/(gamma k_b a), p_y/(gamma k_b a)) -> uniform disk of radius a
    # uniform on S^3:  (x + i y)/a = sqrt(v) e^{i phi1},  (p_x + i p_y)/(gamma k_b a) = sqrt(1 - v) e^{i phi2}, v uniform
    v, f1, f2 = u[:, 1], 2 * np.pi * u[:, 2], 2 * np.pi * u[:, 3]
    dx, dy = a * np.sqrt(v) * np.cos(f1), a * np.sqrt(v) * np.sin(f1)
    ux, uy = gamma * kb * a * np.sqrt(1 - v) * np.cos(f2), gamma * kb * a * np.sqrt(1 - v) * np.sin(f2)
    xc = slope * (xi - xi0)
    ang = 2 * np.pi * np.arange(NR)[:, None] / NR
    c, s = np.cos(ang), np.sin(ang)
    X = (xc + c * dx - s * dy).ravel()
    Y = (s * dx + c * dy).ravel()
    PX = (c * ux - s * uy).ravel()
    PY = (s * ux + c * uy).ravel()
    XI = np.tile(xi, NR)
    PZ = np.full(NR * q, np.sqrt(gamma ** 2 - 1.0))
    tot = nb * np.pi * a ** 2 * sx * np.sqrt(np.pi / 2) * (erf(-xi0 / (np.sqrt(2) * sx)) - erf((ximin - xi0) / (np.sqrt(2) * sx)))
    W = np.full(NR * q, tot / (NR * q))
    write_dump(fn, np.column_stack([X, Y, PX, PY, PZ, XI, W]))
    print(f"wrote {fn}: {NR * q} particles, total weight {tot:.4e}, disk radius {a}, k_p a = {a}, "
          f"max K = {Kg.max():.4e}, betatron period at the peak {2 * np.pi / np.sqrt(Kg.max() / gamma):.0f}")


def solve(t_every, n_out, nb, a, sx, xi0, ximin, slope, gamma, dxi):
    from scipy.integrate import solve_ivp
    xi = np.linspace(ximin, 0.0, int(round(-ximin / dxi)) + 1)
    nbx = profile(xi, nb, sx, xi0, ximin)
    K = back_integral(xi, nbx)
    x0 = slope * (xi - xi0)
    N = xi.size
    def rhs(t, yv):
        x, v = yv[:N], yv[N:]
        return np.concatenate([v, (-K * x + back_integral(xi, nbx * x)) / gamma])
    ts = t_every * np.arange(n_out + 1)
    sol = solve_ivp(rhs, (0, ts[-1]), np.concatenate([x0, np.zeros(N)]), method="DOP853", t_eval=ts,
                    rtol=1e-11, atol=1e-14)
    return xi, nbx, ts, sol.y[:N].T


def binned(xi, nbx, X, ximin):
    """density-weighted slice centroids in NBIN equal bins on [ximin, 0] (as the particle diagnostics)"""
    lo, hi = ximin, 0.0
    b = np.clip(((xi - lo) / (hi - lo) * NBIN).astype(int), 0, NBIN - 1)
    w = nbx.copy(); w[0] *= 0.5; w[-1] *= 0.5     # trapezoid weights
    sw = np.bincount(b, w, NBIN)
    xc = np.array([np.bincount(b, w * x, NBIN) / np.where(sw > 0, sw, 1) for x in X])
    return xc, sw


def run(out, t_every, n_out, nb=0.02, a=0.03, sx=4.0, xi0=-12.0, ximin=-24.0, slope=0.002, gamma=1000.0, dxi=0.0025):
    args = (nb, a, sx, xi0, ximin, slope, gamma)
    xi, nbx, ts, X = solve(t_every, n_out, *args, dxi)
    xc, sw = binned(xi, nbx, X, ximin)
    xi2, nbx2, _, X2 = solve(t_every, n_out, *args, 2 * dxi)   # convergence in the xi grid
    xc2, _ = binned(xi2, nbx2, X2, ximin)
    good = sw > 0.02 * sw.max()
    for i, t in enumerate(ts):
        e = np.sqrt(((xc2[i] - xc[i])[good] ** 2).sum() / (xc[i][good] ** 2).sum())
        print(f"t = {t:7.0f}: max |x_c| = {np.abs(xc[i][good]).max():.6e}   xi grid 2 dxi vs dxi: {e:.1e}")
    sy = np.full_like(xc, a / 2)                 # rms of a uniform disk of radius a, constant for the matched beam
    np.savez(out, t=ts, xc=xc, w=np.tile(sw, (len(ts), 1)), sy=sy, lo=ximin, hi=0.0)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "gen":
        v = [float(x) for x in sys.argv[3:]]
        if len(v) >= 8: v[7] = int(v[7])
        if len(v) >= 9: v[8] = int(v[8])
        gen(sys.argv[2], *v)
    elif mode == "run":
        run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), *[float(x) for x in sys.argv[5:]])
