"""checks of the laser envelope with azimuthal modes (laser.m_max >= 1) against analytic results
usage:
  laser_modes_check.py vacuum  DIR k0 w0 focus a0 x0 y0 angle_x angle_y
      tilted, offset Gaussian in vacuum: centroid x0 + angle_x t, y0 + angle_y t (paraxial, exact);
      spot w(t) = w0 sqrt(1 + ((t - zf)/zR)^2) about the centroid; peak a0 / sqrt(1 + s^2)
  laser_modes_check.py channel DIR k0 w0 x0 [dt L0]
      parabolic channel n = 1 + 4 r^2 / w0^4 (matched spot w0), pulse offset by x0: the centroid oscillates about the
      axis, x(t) = x0 cos(Omega t), Omega = 2 / (k0 w0^2) (Ehrenfest theorem, exact for a quadratic chi); spot stays w0
  laser_modes_check.py comb DIR[,DIR...] k0 w0 x0 y0 angle_x angle_y fwhm dw:p:a ...
      offset, tilted comb of LG_p lines in the matched channel: centroid from the Hermite-Gauss eigenmodes of every
      line (mass k_q + kappa), exact in t and with the Crank-Nicolson phases of the run's dt
  laser_modes_check.py linear  DIR a0 w0 L0 xi0 x0 y0
      linear wake of an off-axis pulse: (d^2/dxi^2 + 1) psi = <a^2>/2 locally at every (x, y), compared on the
      half lines theta = 0, pi/2, pi, 3 pi/2 (all modes of psi)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import at_angle, read_fields  # noqa: E402


def ctrap(y, x):
    return np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])


what = sys.argv[1]
if what == "vacuum":
    d = sys.argv[2]; k0, w0, zf, a0, x0, y0, ax, ay = [float(v) for v in sys.argv[3:11]]
    a = np.loadtxt(d + "/laser.txt"); t = a[:, 1]
    zR = k0 * w0 ** 2 / 2; s = (t - zf) / zR
    w_th = w0 * np.sqrt(1 + s ** 2); a_th = a0 / np.sqrt(1 + s ** 2)
    xc, yc = a[:, 7], a[:, 8]
    w = np.sqrt(np.maximum(a[:, 3] ** 2 - 2 * (xc ** 2 + yc ** 2), 0))   # w_rms^2 = 2 <r^2> = w^2 + 2 |centroid|^2
    ex = np.abs(xc - (x0 + ax * t)).max() / w0; ey = np.abs(yc - (y0 + ay * t)).max() / w0
    print(f"  centroid x: {xc[0]:.4f} -> {xc[-1]:.4f} (theory {x0:.4f} -> {x0 + ax * t[-1]:.4f}), y: {yc[0]:.4f} -> "
          f"{yc[-1]:.4f} (theory {y0 + ay * t[-1]:.4f}); max error / w0: x {ex:.1e}, y {ey:.1e}; spot size about the "
          f"centroid {np.abs(w / w_th - 1).max():.1e}, peak amplitude {np.abs(a[:, 2] / a_th - 1).max():.1e}, "
          f"int |a|^2 conserved to {np.abs(a[:, 6] / a[0, 6] - 1).max():.1e}")
elif what == "channel":
    d = sys.argv[2]; k0, w0, x0 = [float(v) for v in sys.argv[3:6]]
    a = np.loadtxt(d + "/laser.txt"); t = a[:, 1]
    Om = 2 / (k0 * w0 ** 2)
    xc, yc = a[:, 7], a[:, 8]
    x_th = x0 * np.cos(Om * t)
    w = np.sqrt(np.maximum(a[:, 3] ** 2 - 2 * (xc ** 2 + yc ** 2), 0))
    print(f"  centroid over {Om * t[-1] / (2 * np.pi):.2f} periods 2 pi / Omega = {2 * np.pi / Om:.1f}: max |x - x0 cos(Omega t)|"
          f" / x0 = {np.abs(xc - x_th).max() / x0:.1e}, max |y| / x0 = {np.abs(yc).max() / x0:.1e}; x at t = {t[-1]:g}: "
          f"{xc[-1]:+.4f} (theory {x_th[-1]:+.4f}); spot about the centroid within {np.abs(w / w0 - 1).max():.1e} of w0")
    if len(sys.argv) > 7:
        # The envelope equation 2 (i k0 - d/dxi) d/dt a = -(grad^2 - chi) a separates in the xi-Fourier components
        # a_kappa ~ e^{-i kappa xi}: a 2D Schroedinger equation with the mass k0 + kappa, eigenfrequencies
        # w_n = K_n / (2 (k0 + kappa)), K_n = 1 + 4 (n + 1)/w0^2 (LG_00 and LG_0,+-1 of chi = 1 + 4 r^2/w0^4). By the
        # Ehrenfest theorem each component's centroid is x0 cos(Omega_kappa t), Omega_kappa = w_1 - w_0, exactly; the
        # |a|^2-weighted centroid is their average over the spectrum |a_kappa|^2 ~ exp(-kappa^2 L0^2 / 2) of the
        # Gaussian a ~ exp(-xi^2/L0^2). Crank-Nicolson in t: w -> (2/dt) atan(w dt/2).
        dt, L0 = float(sys.argv[6]), float(sys.argv[7])
        kap = np.linspace(-8 / L0, 8 / L0, 4001)
        wk = np.exp(-kap ** 2 * L0 ** 2 / 2); wk /= wk.sum()
        def cn(w):
            return 2 / dt * np.arctan(w * dt / 2) if dt > 0 else w
        x_ref = np.zeros_like(t)
        for n, tt in enumerate(t):
            K0, K1 = 1 + 4 / w0 ** 2, 1 + 8 / w0 ** 2
            Omk = cn(K1 / (2 * (k0 + kap))) - cn(K0 / (2 * (k0 + kap)))
            x_ref[n] = x0 * np.sum(wk * np.cos(Omk * tt))
        print(f"    vs the xi-spectrum average with Crank-Nicolson at dt = {dt:g}: max error / x0 "
              f"{np.abs(xc - x_ref).max() / x0:.1e}; x at t = {t[-1]:g}: theory {x_ref[-1]:+.4f}")
elif what == "comb":
    # Comb of lines (laser.comb_a) offset by (x0, y0) and tilted by (angle_x, angle_y) in the matched channel
    # chi = 1 + 4 r^2 / w0^4. The envelope equation separates in the xi-Fourier components: line q (wavenumber
    # k_q = k0 + kap_q of the code, as printed in the summary) with the spectral offset kappa is a 2D Schroedinger
    # problem with the mass m = k_q + kappa, whose eigenmodes are the Hermite-Gaussians HG_nx(x) HG_ny(y) of spot w0 with
    # the eigenvalues E_N = K_N / (2 m), K_N = 1 + 4 (N + 1) / w0^2, N = nx + ny. The initial field of the line,
    # LG_p(X, Y) exp(i k_q (angle_x X + angle_y Y)), X = x - x0, Y = y - y0, is projected onto HG_nx HG_ny (quadrature,
    # coded here independently of QUARZ) and every eigenmode is advanced by the Crank-Nicolson phase 2 atan(E_N dt / 2)
    # per step (dt from laser.txt; dt = 0: exact exp(-i E_N t), i.e. the Ehrenfest result x0 cos(Omega t) +
    # v sin(Omega t) / Omega, Omega = 2 / (m w0^2), for any mode shape). The |a|^2-weighted centroid of laser.txt is
    # the average over the spectrum exp(-kappa^2 L^2 / 2) of the envelope exp(-(xi - xi0)^2 / L^2) and over the
    # lines with the weights a_q^2 (int |LG_p|^2 is the same for every p; the cross terms of lines vanish for
    # (kap_q - kap_q') L >> 1).
    # usage: comb DIR[,DIR...] k0 w0 x0 y0 angle_x angle_y fwhm dw:p:a [dw:p:a ...]   (sg = 2)
    from numpy.polynomial import laguerre as npl
    dirs = sys.argv[2].split(","); k0, w0, x0, y0, ax, ay, fwhm = [float(v) for v in sys.argv[3:10]]
    lines = [[float(u) for u in s.split(":")] for s in sys.argv[10:]]
    L = fwhm / (2 * np.sqrt(0.5 * np.log(2.0)))
    kap = np.linspace(-6 / L, 6 / L, 121)
    wk = np.exp(-kap ** 2 * L ** 2 / 2); wk /= wk.sum()
    NM = 40
    g = np.linspace(-7 * w0, 7 * w0, 561); dg = g[1] - g[0]
    def hg(n, x):   # normalized HG_n of the oscillator with ground state exp(-x^2/w0^2): rows n = 0..n-1
        H = np.zeros((n, x.size)); u = np.sqrt(2.0) * x / w0
        H[0] = (2 / (np.pi * w0 ** 2)) ** 0.25 * np.exp(-x ** 2 / w0 ** 2)
        if n > 1: H[1] = np.sqrt(2.0) * u * H[0]
        for k in range(1, n - 1): H[k + 1] = np.sqrt(2.0 / (k + 1)) * u * H[k] - np.sqrt(k / (k + 1)) * H[k - 1]
        return H
    Hx = hg(NM, g)
    XX, YY = np.meshgrid(g, g, indexing="ij")
    NN = np.add.outer(np.arange(NM), np.arange(NM))
    xm = 0.5 * w0 * np.sqrt(np.arange(1, NM))        # <n+1| x |n>
    def line_coef(dw, p):
        om = k0 + dw; K = 1 + 4 * (2 * p + 1) / w0 ** 2
        kq = 0.5 * (om + np.sqrt(om * om - 2 * K))
        X, Y = XX - x0, YY - y0; rho = 2 * (X * X + Y * Y) / w0 ** 2
        c = np.zeros(int(p) + 1); c[-1] = 1
        u = npl.lagval(rho, c) * np.exp(-0.5 * rho) * np.exp(1j * kq * (ax * X + ay * Y))
        C = Hx @ u @ Hx.T * dg * dg                    # c[nx, ny]
        lost = 1 - (np.abs(C) ** 2).sum() / ((np.abs(u) ** 2).sum() * dg * dg)
        return kq, C, lost
    def centroid(C, E, t, dt):
        ph = 2 * np.arctan(E * dt / 2) / dt if dt > 0 else E
        Ct = C * np.exp(-1j * ph * t)
        n = (np.abs(Ct) ** 2).sum()
        cx = 2 * (np.conj(Ct[1:, :]) * Ct[:-1, :] * xm[:, None]).real.sum() / n
        cy = 2 * (np.conj(Ct[:, 1:]) * Ct[:, :-1] * xm[None, :]).real.sum() / n
        return cx, cy
    co = [(a * a,) + line_coef(dw, p) for dw, p, a in lines]
    print("  projection of the lines onto HG_nx HG_ny, nx, ny < %d: lost %s" % (NM, ", ".join("%.1e" % c[3] for c in co)))
    def ref(t, dt):
        X = np.zeros_like(t); Y = np.zeros_like(t); W = 0
        for wq, kq, C, _ in co:
            for kk, ww in zip(kap, wk):
                E = (1 + 4 * (NN + 1) / w0 ** 2) / (2 * (kq + kk))
                for i, tt in enumerate(t):
                    cx, cy = centroid(C, E, tt, dt)
                    X[i] += wq * ww * cx; Y[i] += wq * ww * cy
            W += wq
        return X / W, Y / W
    sc = np.hypot(x0, y0)
    for d in dirs:
        a = np.loadtxt(d + "/laser.txt"); t = a[:, 1]; dt = t[1] - t[0]
        sub = np.unique(np.r_[0:len(t):max(1, len(t) // 25), len(t) - 1])
        ts = t[sub]; xs, ys = a[sub, 7], a[sub, 8]
        for lab, h in (("exact in t (Ehrenfest)", 0.0), ("Crank-Nicolson at dt = %g" % dt, dt)):
            xr, yr = ref(ts, h)
            ex = np.abs(xs - xr).max() / sc; ey = np.abs(ys - yr).max() / sc
            print(f"  {d} vs {lab}: x {xs[0]:+.4f} -> {xs[-1]:+.4f} (theory {xr[-1]:+.4f}), y {ys[0]:+.4f} -> {ys[-1]:+.4f} "
                  f"(theory {yr[-1]:+.4f}); max error / |(x0, y0)|: x {ex:.1e}, y {ey:.1e}")
        print(f"  {d}: t = 0 .. {t[-1]:g}, int |a|^2 conserved to {np.abs(a[:, 6] / a[0, 6] - 1).max():.1e}")
elif what == "linear":
    d = sys.argv[2]; a0, w0, L0, xi0, x0, y0 = [float(v) for v in sys.argv[3:9]]
    fn = d + "/fields_000000.bin"
    f = read_fields(fn); r = f["r"]
    xi = -f["xi"][::-1]; s0 = -xi0   # from the head: s increasing
    out = []
    worst = 0.0
    for th in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        P = at_angle(f, "psi", th)[::-1]
        errs = []
        for rr in (0.0, 1.0, 2.0, 3.0, 4.5):
            j = np.argmin(abs(r - rr))
            X, Y = r[j] * np.cos(th) - x0, r[j] * np.sin(th) - y0
            src = 0.25 * (a0 * np.exp(-(X * X + Y * Y) / w0 ** 2 - (xi - s0) ** 2 / L0 ** 2)) ** 2
            C = ctrap(np.cos(xi) * src, xi); S = ctrap(np.sin(xi) * src, xi)
            psi = np.sin(xi) * C - np.cos(xi) * S
            errs.append(np.abs(P[:, j] - psi).max())
        ref = 0.25 * a0 ** 2 * np.sqrt(np.pi) * L0 / 2   # scale of psi on the pulse axis
        e = max(errs) / ref
        worst = max(worst, e)
        out.append(f"theta = {th / np.pi:.1f} pi: {e:.1e}")
    print("  psi vs the local linear theory, max error / psi_max(axis of the pulse): " + ";  ".join(out))
