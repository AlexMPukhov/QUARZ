"""Checks of the planar geometry (grid.geometry = planar, fields of x and xi) against independent references.

usage: planar_check.py beam DIR box X [x0 q2]   linear wake of a weak Gaussian sheet beam (analytic driver: sigma_x 0.5,
                                                sigma_xi 1, xi0 = -4, n0 0.001, electrons); box = wall (or symmetric:
                                                the same field on x >= 0) or periodic with period 2X. Reference: the
                                                Green's function of (d^2/dx^2 - 1) psi = dn (wall: sinh, periodic: cosh)
                                                with dn = int sin(s - s') rho_b ds'. x0 q2: a second sheet of charge
                                                q2 at -x0 and the first one at +x0 (odd driver for q2 = +1).
       planar_check.py laser DIR [HG lines]     linear wake of a laser sheet: (d^2/dxi^2 + 1) psi = <a^2>/2 holds locally in
                                                x (linear cold fluid, any transverse profile); <a^2>/2 = |a^|^2 / 4 from
                                                the code's envelope; checked at several x (with an odd beat: on the
                                                mid-plane the odd part vanishes)
       planar_check.py onedim DIR a0 L          periodic box, uniform laser (1D limit): the nonlinear 1D wake
                                                psi'' = ((1 + |a^|^2/2) / (1 + psi)^2 - 1) / 2 (scipy ODE); tests the
                                                mean of E_z (Ampere's law averaged over the period)
       planar_check.py hginit DIR               comb lines in HG_n: the initial envelope vs an independent evaluation
       planar_check.py drift DIR k0 w dt dxi scheme dw0 n0 dw1 n1 [lattice M Lam]
                                                two weak lines: phase rates of their mode projections vs the discrete
                                                dispersion relation of the envelope scheme with the transverse
                                                eigenvalue K: parabolic slab 1 + 2 (2n + 1)/w^2; lattice (periodic box
                                                of one period, n = 1 + M sin^2(pi x / Lam)): the eigenvalues of
                                                -u'' + n u from a fine finite-difference solve (independent of the code)
"""
import cmath
import math
import os
import re
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh_tridiagonal
from scipy.special import eval_hermite

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import head_first, read_fields  # noqa: E402


def load(d, n=0):
    return head_first(read_fields(os.path.join(d, "fields_%06d.bin" % n)))


def wake_conv(s, f, g):
    """int_{-inf}^{s} sin(s - s') f(s') ds' and the cos version (f sampled on the fine grid g, head first):
    cumulative trapezoid of f cos g', f sin g', then the addition theorem"""
    from scipy.integrate import cumulative_trapezoid
    Ic = np.interp(s, g, cumulative_trapezoid(f * np.cos(g), g, initial=0), right=np.trapezoid(f * np.cos(g), g))
    Is = np.interp(s, g, cumulative_trapezoid(f * np.sin(g), g, initial=0), right=np.trapezoid(f * np.sin(g), g))
    return np.sin(s) * Ic - np.cos(s) * Is, np.cos(s) * Ic + np.sin(s) * Is


def hg(n, x, w):   # H_n(sqrt 2 x / w) e^{-x^2/w^2} / sqrt(2^n n!)
    return eval_hermite(n, math.sqrt(2) * x / w) * np.exp(-x ** 2 / w ** 2) / math.sqrt(2.0 ** n * math.factorial(n))


what = sys.argv[1]
if what == "beam":
    d, box, X = sys.argv[2], sys.argv[3], float(sys.argv[4])
    x0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    q2 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    f = load(d); x, s = f["r"], f["s"]
    nb, sx, sxi, s0 = float(os.environ.get("NB", 0.001)), 0.5, 1.0, 4.0
    xq = np.linspace(-X, X, 8001); wq = np.full_like(xq, xq[1] - xq[0]); wq[[0, -1]] *= 0.5
    rho = -nb * np.exp(-(xq - x0) ** 2 / (2 * sx ** 2))
    if q2 != 0: rho += q2 * nb * np.exp(-(xq + x0) ** 2 / (2 * sx ** 2))
    g = np.linspace(s0 - 8 * sxi, s0 + 8 * sxi, 20001)
    S, C = wake_conv(s, np.exp(-(g - s0) ** 2 / (2 * sxi ** 2)), g)
    a, b = x[:, None], xq[None, :]
    if box == "periodic":
        L = 2 * X; dd = np.abs(a - b)
        G = np.cosh(L / 2 - dd) / (2 * np.sinh(L / 2)); GN = G
    else:
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        G = np.sinh(X + lo) * np.sinh(X - hi) / np.sinh(2 * X)
        GN = np.cosh(X + lo) * np.cosh(X - hi) / np.sinh(2 * X)   # B_y: flux condition dB_y/dx = J_z = 0 at the walls
    prof = -(G * wq[None, :]) @ rho          # (d^2/dx^2 - 1) psi = dn,  psi = -int G dn
    psi_ref = np.outer(S, prof); ez_ref = np.outer(C, prof)
    Wx_ref = -np.outer(S, np.gradient(prof, x))
    # B_y: linear theory gives (d^2/dx^2 - 1) B_y = d rho_b / dx (the plasma terms cancel: S_x = W_x, J_z,plasma = psi)
    drho = np.gradient(rho, xq)
    By_ref = np.outer(np.exp(-(s - s0) ** 2 / (2 * sxi ** 2)), -(GN * wq[None, :]) @ drho)
    e4 = abs(f["bth"] - By_ref).max() / abs(By_ref).max()
    ez, psi, Wx = f["ez"], f["psi"], f["er"] - f["bth"]
    ia = np.argmin(abs(x - x0)); ib = np.argmin(abs(x - x0 - 0.5))
    e1 = abs(ez[:, ia] - ez_ref[:, ia]).max() / abs(ez_ref[:, ia]).max()
    e2 = abs(psi - psi_ref).max() / abs(psi_ref).max()
    e3 = abs(Wx[:, ib] - Wx_ref[:, ib]).max() / abs(Wx_ref[:, ib]).max()
    msg = f"max|Ez| {abs(ez_ref).max():.4e}: rel. error Ez(x={x[ia]:+.2f}) {e1:.2e}, psi (all x) {e2:.2e}, Ex-By(x={x[ib]:+.2f}) {e3:.2e}, By (all x) {e4:.2e}"
    if q2 > 0:   # odd driver: the wake vanishes on the mid-plane
        i0 = np.argmin(abs(x))
        msg += f"; |Ez(x=0)| / max|Ez| = {abs(ez[:, i0]).max() / abs(ez).max():.1e}"
    print("  " + msg)
elif what == "laser":
    d = sys.argv[2]
    f = load(d); x, s = f["r"], f["s"]
    A2 = f["a_re"] ** 2 + f["a_im"] ** 2
    ds = s[1] - s[0]
    # psi'' + psi = |a|^2/4 integrated exactly for piecewise-linear |a|^2 (column by column), from the head
    phi = A2 / 4
    psi = np.zeros_like(phi); dpsi = np.zeros_like(phi)
    c, sn = math.cos(ds), math.sin(ds)
    for k in range(1, len(s)):
        f0, f1 = phi[k - 1], phi[k]; sl = (f1 - f0) / ds
        # particular solution of y'' + y = f0 + sl t: y_p = f0 + sl t
        u0, v0 = psi[k - 1] - f0, dpsi[k - 1] - sl
        psi[k] = u0 * c + v0 * sn + f1
        dpsi[k] = -u0 * sn + v0 * c + sl
    ez_ref = dpsi   # E_z = d psi / d(internal xi) = d psi / ds
    xs = [float(v) for v in (sys.argv[3:] or ["0", "1", "2"])]
    out = []
    for xv in xs:
        i = np.argmin(abs(x - xv))
        out.append(f"x={x[i]:+.2f}: {abs(f['ez'][:, i] - ez_ref[:, i]).max() / abs(ez_ref).max():.2e}")
    print(f"  max|Ez| {abs(ez_ref).max():.4e}; |Ez - ref| / max|Ez|: " + ", ".join(out))
elif what == "onedim":
    d, a0, L0 = sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    f = load(d); s = f["s"]; x = f["r"]
    ez = f["ez"].mean(axis=1); spread = (f["ez"].max(axis=1) - f["ez"].min(axis=1)).max()
    A2 = (f["a_re"] ** 2 + f["a_im"] ** 2).mean(axis=1)
    sl = s

    def a2(t): return np.interp(t, sl, A2)

    sol = solve_ivp(lambda t, y: [y[1], 0.5 * ((1 + a2(t) / 2) / (1 + y[0]) ** 2 - 1)], (s[0], s[-1]), [0, 0],
                    t_eval=s, rtol=1e-10, atol=1e-12, max_step=(s[1] - s[0]))
    ez_ref = sol.y[1]
    err = abs(ez - ez_ref).max() / abs(ez_ref).max()
    print(f"  a0 = {a0}: max|Ez| {abs(ez_ref).max():.4f} (1D ODE), rel. error of the mean Ez {err:.2e}, "
          f"spread of Ez over x {spread / abs(ez_ref).max():.1e}")
elif what == "hginit":
    d = sys.argv[2]
    f = load(d); x, s = f["r"], f["s"]
    A = f["a_re"] + 1j * f["a_im"]
    # the deck planar_hg.in, evaluated independently: K = 1 + 2 (2n + 1)/w^2 (HG_n of the matched slab)
    k0, a, dw, n, w, fwhm, sg, xi0 = 13.23, [0.02, 0.04, 0.04], [-1, 0, 1], [0, 1, 2], 4.0, 25.0, 8.0, -30.0
    kap = [0.5 * (k0 + o + math.sqrt((k0 + o) ** 2 - 2 * (1 + 2 * (2 * q + 1) / w ** 2))) - k0 for o, q in zip(dw, n)]
    L = fwhm / 2 / (math.log(2) / 2) ** (1 / sg)
    env = np.exp(-np.abs((s + xi0) / L) ** sg)     # s = -xi_user; internal xi = s
    th = sum(ai * env[:, None] * hg(q, x, w)[None, :] * np.exp(-1j * kk * (s + xi0))[:, None] for ai, q, kk in zip(a, n, kap))
    err = np.abs(A - th).max() / np.abs(th).max()
    # power of each line per unit y: int |c_q|^2 dxi * w sqrt(pi/2) vs a_q^2 int env^2 dxi * w sqrt(pi/2)
    dx = np.gradient(x)
    pw = [(np.abs((A * (hg(q, x, w) * dx)[None, :]).sum(axis=1) / (hg(q, x, w) ** 2 * dx).sum()) ** 2).sum() /
          (ai ** 2 * (env ** 2).sum()) for ai, q in zip(a, n)]
    print(f"  HG comb: envelope vs analytic sum: max error {err:.1e}; line powers / a_q^2 HG_0 power: "
          + " ".join(f"{p:.6f}" for p in pw))
elif what == "drift":
    d = sys.argv[2]; k0, w, dt, dxi = [float(v) for v in sys.argv[3:7]]; scheme = sys.argv[7]
    lines = [(float(sys.argv[8]), int(sys.argv[9])), (float(sys.argv[10]), int(sys.argv[11]))]
    lat = len(sys.argv) > 12 and sys.argv[12] == "lattice"
    fs = sorted(v for v in os.listdir(d) if v.startswith("fields_"))
    f0 = load(d); x = f0["r"]
    if lat:   # eigenmodes of -u'' + n u over one period (fine periodic finite differences, sparse shift-invert)
        from scipy.sparse import diags
        from scipy.sparse.linalg import eigsh
        M, Lam = float(sys.argv[13]), float(sys.argv[14])
        Nf = 8000; h = Lam / Nf; xf = -Lam / 2 + h * np.arange(Nf)
        V = 1 + M * np.sin(np.pi * xf / Lam) ** 2
        A = diags([2 / h ** 2 + V, -np.ones(Nf - 1) / h ** 2, -np.ones(Nf - 1) / h ** 2], [0, 1, -1]).tolil()
        A[0, Nf - 1] = A[Nf - 1, 0] = -1 / h ** 2
        ev, evec = eigsh(A.tocsc(), k=6, sigma=0.0, which="LM")
        o = np.argsort(ev); ev, evec = ev[o], evec[:, o]
        xp = np.append(xf, Lam / 2)

        def mode_on(xv, i):
            return np.interp(xv, xp, np.append(evec[:, i], evec[0, i])), ev[i]
    log = open(d + ".log").read()
    kap = [float(v) for v in re.findall(r"wavenumber k0 ([-+.0-9e]+)", log)]
    t, C = [], []
    for fn in fs:
        f = head_first(read_fields(os.path.join(d, fn)))
        K = len(f["xi"]); s_ = f["s"]
        A = f["a_re"] + 1j * f["a_im"]
        dx = np.gradient(x)
        if x[0] == 0:   # symmetric box: half a hat at the symmetry plane, and at the wall
            dx = dx.copy(); dx[0] = 0.5 * (x[1] - x[0]); dx[-1] = 0.5 * (x[-1] - x[-2])
        if lat:   # periodic box: node N is node 0 (count it once)
            dx = dx.copy(); dx[-1] = 0.0; dx[0] = 0.5 * ((x[1] - x[0]) + (x[-1] - x[-2]))
        # the flat middle of the pulse, Hann window: separates the lines by their xi wavenumbers kappa_q
        k1, k2 = int(0.35 * K), int(0.65 * K)
        win = np.hanning(k2 - k1)
        row = []
        for (_, q), kk in zip(lines, kap):
            m = mode_on(x, q)[0] if lat else hg(q, x, w)
            pm = (A[k1:k2] * (m * dx)[None, :]).sum(axis=1) / (m * m * dx).sum()
            row.append((pm * win * np.exp(1j * kk * s_[k1:k2])).sum() / win.sum())
        t.append(f["t"]); C.append(row)
    t, C = np.array(t), np.array(C)
    nu = [np.polyfit(t, np.unwrap(np.angle(C[:, i])), 1)[0] for i in range(2)]
    pred = []
    for (dw, q), kk in zip(lines, kap):
        z = cmath.exp(1j * kk * dxi)
        D = {"bdf2": (3 - 4 * z + z * z) / (2 * dxi), "trapezoid": 2 / dxi * (1 - z) / (1 + z), "euler": (1 - z) / dxi}[scheme]
        Kq = mode_on(x, q)[1] if lat else 1 + 2 * (2 * q + 1) / w ** 2
        cc = Kq * dt / (4 * (1j * k0 - D)); g = (1 + cc) / (1 - cc)
        pred.append(cmath.phase(g) / dt)
    tag = "lattice" if lat else "slab"
    print(f"  {tag} {scheme}: phase rates " + " ".join(f"{a:+.6f}" for a in nu) + "  (theory " + " ".join(f"{b:+.6f}" for b in pred)
          + f"); beat slip {nu[1] - nu[0]:+.3e} vs {pred[1] - pred[0]:+.3e} per 1/omega_p "
          f"(difference {abs((nu[1] - nu[0]) - (pred[1] - pred[0])):.1e})")
