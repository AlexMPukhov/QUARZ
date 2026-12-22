"""Checks of the geometry xyz (grid.geometry = xyz: planar grid in x, Fourier modes in y) against independent references.

usage: xyz_check.py uniform PLANAR_DIR XYZ_DIR [n]   a run uniform in y vs the planar run: largest difference of every field
       xyz_check.py linear DIR X key=value ...        linear wake of a weak analytic Gaussian bunch in a box |x| <= X (wall):
                                                      keys nb, sx, sxi, s0 (distance behind the head), sy, x0, y0. Reference:
                                                      Fourier series in y (period Ly, from a fine FFT) and for every harmonic k
                                                      the Green's function of d^2/dx^2 - (1 + k^2) with the wall conditions
       xyz_check.py limit XYZ_DIR PLANAR_DIR          sigma_y -> infinity: difference to the planar run in the plane y = 0
       xyz_check.py round XYZ_DIR RZ_DIR R S [n]      round driver: fields for r < R, up to S behind the head, vs the RZ run
       xyz_check.py particles DIR1 DIR2 n             the same test particles (beam w) in two runs
       xyz_check.py half WALL_DIR SYMMETRIC_DIR       x_boundary = symmetric vs wall
       xyz_check.py growth DIR1 DIR2 ...              growth of a ripple in y of a laser sheet for several numbers of modes
       xyz_check.py drift DIR gamma                   free drift of the beam w vs the envelope of a drifting beam
       xyz_check.py vacuum DIR n k0 w0 wy L0 xi0 a0 dt [phase]   vacuum diffraction of an elliptic Gaussian pulse vs the
                                                      exact solution (phase: up to a constant phase, for laser.file)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import head_first, read_fields  # noqa: E402

NAMES = {"ex": "er", "ey": "eth", "bx": "br", "by": "bth"}


def load(d, n=0):
    return head_first(read_fields(os.path.join(d, "fields_%06d.bin" % n)))


def wake_conv(s, f, g):
    """int_{-inf}^{s} sin(s - s') f(s') ds' and the cos version (as planar_check.py)"""
    from scipy.integrate import cumulative_trapezoid
    Ic = np.interp(s, g, cumulative_trapezoid(f * np.cos(g), g, initial=0), right=np.trapezoid(f * np.cos(g), g))
    Is = np.interp(s, g, cumulative_trapezoid(f * np.sin(g), g, initial=0), right=np.trapezoid(f * np.sin(g), g))
    return np.sin(s) * Ic - np.cos(s) * Is, np.cos(s) * Ic + np.sin(s) * Is


def linear_reference(x, y, s, Ly, X, p):
    """psi, ez, wx, wy, bx, by of the linear wake: separable in s, sums over harmonics in y"""
    nb, sx, sxi, s0, sy = p["nb"], p["sx"], p["sxi"], p["s0"], p["sy"]
    x0, y0 = p.get("x0", 0.0), p.get("y0", 0.0)
    nf = 8192
    yf = -Ly / 2 + np.arange(nf) * Ly / nf
    prof = sum(np.exp(-(yf - y0 - m * Ly) ** 2 / (2 * sy ** 2)) for m in (-1, 0, 1)) if sy > 0 else np.ones(nf)
    c = np.fft.fft(prof) / nf * np.exp(-1j * 2 * np.pi / Ly * np.fft.fftfreq(nf, 1 / nf) * yf[0])   # f = sum c_k e^{i K y}
    kmax = int(np.nonzero(np.abs(c[:nf // 2]) > 1e-13 * np.abs(c).max())[0].max())
    xq = np.unique(np.concatenate([np.linspace(-X, X, 2001), np.linspace(max(-X, x0 - 8 * sx), min(X, x0 + 8 * sx), 6001)]))
    wq = np.zeros_like(xq); h = np.diff(xq); wq[:-1] += h / 2; wq[1:] += h / 2
    rx = -nb * np.exp(-(xq - x0) ** 2 / (2 * sx ** 2)); drx = -(xq - x0) / sx ** 2 * rx
    a, b = x[:, None], xq[None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    out = {n: np.zeros((len(y), len(x))) for n in ("psi", "wx", "wy", "bx", "by")}
    sgn = np.where(a < b, 1.0, -1.0)
    for k in range(kmax + 1):
        K = 2 * np.pi * k / Ly; q = np.sqrt(1 + K * K)
        e = np.exp(-q * (hi - lo)) / (2 * q * (1 - np.exp(-4 * q * X)))
        A, B = np.exp(-2 * q * (X + lo)), np.exp(-2 * q * (X - hi))
        G, GN = e * (1 - A) * (1 - B), e * (1 + A) * (1 + B)            # Dirichlet and Neumann (B_y at the walls)
        # dG/dx: the factor that depends on x
        dG = q * e * np.where(a < b, (1 + A) * (1 - B), -(1 - A) * (1 + B))
        ph = c[k] * np.exp(1j * K * y) * (1 if k == 0 else 2)
        P = -(G * wq) @ rx; dP = -(dG * wq) @ rx
        out["psi"] += np.outer(ph.real, P)
        out["wx"] -= np.outer(ph.real, dP)
        out["wy"] -= np.outer((1j * K * ph).real, P)
        out["by"] += np.outer(ph.real, -(GN * wq) @ drx)                # (lap - 1) B_y = d rho_b / dx
        out["bx"] += np.outer((1j * K * ph).real, (G * wq) @ rx)        # (lap - 1) B_x = -d rho_b / dy
    g = np.linspace(s0 - 8 * sxi, s0 + 8 * sxi, 20001)
    S, C = wake_conv(s, np.exp(-(g - s0) ** 2 / (2 * sxi ** 2)), g)
    F = np.exp(-(s - s0) ** 2 / (2 * sxi ** 2))
    t = lambda f, w: f[:, None, None] * w[None]   # noqa: E731
    return {"psi": t(S, out["psi"]), "ez": t(C, out["psi"]), "wx": t(S, out["wx"]), "wy": t(S, out["wy"]),
            "bx": t(F, out["bx"]), "by": t(F, out["by"])}


what = sys.argv[1] if len(sys.argv) > 1 else ""
if what == "uniform":
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    P, F = load(sys.argv[2], n), load(sys.argv[3], n)
    out = []
    emax = max(abs(P[k]).max() for k in ("ez", "er", "bth"))
    for k, f in F.items():
        if not (isinstance(f, np.ndarray) and f.ndim == 3):
            continue
        r = P[NAMES.get(k, k)]
        scale = abs(P["a_re"] + 1j * P["a_im"]).max() if k.startswith("a_") else (abs(r).max() if k in ("psi", "ne", "ni", "rhob") else emax)
        d = abs(f - r[:, None, :]).max()
        if scale > 0 or d > 0:
            out.append("%s %.1e" % (k, d / scale if scale > 0 else d))
    print("  uniform in y vs planar (largest difference, relative to the field scale): " + ", ".join(out))
elif what == "linear":
    d, X = sys.argv[2], float(sys.argv[3])
    p = {k: float(v) for k, v in (t.split("=") for t in sys.argv[4:])}
    f = load(d); x, y, s = f["x"], f["y"], f["s"]
    Ly = (y[1] - y[0]) * len(y)
    R = linear_reference(x, y, s, Ly, X, p)
    f["wx"], f["wy"] = f["ex"] - f["by"], f["ey"] + f["bx"]
    print("  max|Ez| %.4e; largest error over the box / largest field: " % abs(R["ez"]).max() + ", ".join(
        "%s %.1e" % (k, abs(f[k] - R[k]).max() / abs(R[k]).max()) for k in ("psi", "ez", "wx", "wy", "bx", "by")))
elif what == "limit":
    F, P = load(sys.argv[2]), load(sys.argv[3])
    i = np.argmin(abs(F["y"]))
    print("  plane y = %g vs planar: " % F["y"][i] + ", ".join(
        "%s %.2e" % (k, abs(F[k][:, i] - P[NAMES.get(k, k)]).max() / abs(P[NAMES.get(k, k)]).max()) for k in ("psi", "ez", "ex", "by")))
elif what == "particles":   # test particles of two runs (the weights number them)
    from quarz_read import read_beam
    a, b = [read_beam(os.path.join(d, "beam_w_%06d.bin" % int(sys.argv[4]))) for d in sys.argv[2:4]]
    a0 = read_beam(os.path.join(sys.argv[2], "beam_w_000000.bin"))
    ia, ib, i0 = np.argsort(a["w"]), np.argsort(b["w"]), np.argsort(a0["w"])
    out = []
    for k in ("x", "y", "px", "py", "pz"):
        ch = np.sqrt(((a[k][ia] - a0[k][i0]) ** 2).mean())
        out.append("%s %.1e" % (k, np.sqrt(((a[k][ia] - b[k][ib]) ** 2).mean()) / ch))
    print("  %d test particles, rms difference / rms change since the start: %s" % (len(ia), ", ".join(out)))
elif what == "vacuum":   # vacuum propagation of the elliptic Gaussian beam: a^ = a0 prod (1 + i s_u)^(-1/2) exp(-u^2 / (w_u^2 (1 + i s_u)))
    d, n = sys.argv[2], int(sys.argv[3]); k0, w0, wy, L0, xi0, a0, dt = [float(v) for v in sys.argv[4:11]]
    f = load(d, n); x, y, xi, t = f["x"], f["y"], f["xi"], f["t"]
    A = f["a_re"] + 1j * f["a_im"]
    # exact solution of 2 (i k0 - d_xi) d_t a = -lap a: Fourier in xi (user xi = z - t: d/dxi_int = -d/dxi_user)
    dx = abs(xi[1] - xi[0]); nf = 16 * len(xi); q = 2 * np.pi * np.fft.fftfreq(nf, dx)
    u = xi[0] + np.arange(nf) * -dx; u = np.where(u < xi[0] - nf * dx / 2, u + nf * dx, u)
    e0 = np.fft.fft(a0 * np.exp(-(u - xi0) ** 2 / L0 ** 2))
    s = -u; K = -q     # a ~ e^{i q s}, s = -xi: d_xi_int = d_s = i q
    keep = abs(e0) > 1e-13 * abs(e0).max()
    R = np.zeros_like(A)
    for m in np.nonzero(keep)[0]:
        ke = k0 - (2 * np.pi * np.fft.fftfreq(nf, dx))[m]      # effective wavenumber of this component
        gx, gy = 1 + 2j * t / (ke * w0 ** 2), 1 + 2j * t / (ke * wy ** 2)
        T = np.exp(-y ** 2 / (wy ** 2 * gy))[:, None] * np.exp(-x ** 2 / (w0 ** 2 * gx))[None] / np.sqrt(gx * gy)
        ph = e0[m] / nf * np.exp(2j * np.pi * np.fft.fftfreq(nf, dx)[m] * dx * np.arange(len(xi)))
        R += ph[:, None, None] * T[None]
    if len(sys.argv) > 11:   # a pulse from a LASY file: its carrier phase counts from xi0, a constant factor
        R *= np.exp(1j * np.angle((A * np.conj(R)).sum()))
    rms = lambda B, c, ax: 2 * np.sqrt((abs(B) ** 2 * c).sum() / (abs(B) ** 2).sum())   # noqa: E731
    Y = (y ** 2)[None, :, None]
    print("  t = %g (Z_y = %g, Z_x = %g): |a^ - exact| %.1e of the peak; w_y %.4f (exact %.4f), peak %.5f (%.5f)" % (
        t, k0 * wy ** 2 / 2, k0 * w0 ** 2 / 2, abs(A - R).max() / abs(R).max(), rms(A, Y, 1), rms(R, Y, 1), abs(A).max(), abs(R).max()))
elif what == "round":   # round driver: xyz vs RZ on the lines y = 0 and x = 0
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    F, P = load(sys.argv[2], n), load(sys.argv[3], n)
    st = round((len(P["s"]) - 1) / (len(F["s"]) - 1))      # the RZ run may be finer in xi
    P = {k: (v[::st] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in P.items()}
    x, y, r = F["x"], F["y"], P["r"]
    R = float(sys.argv[4]); lim = float(sys.argv[5])
    iy, ix = np.argmin(abs(y)), np.argmin(abs(x)); s = F["s"]; ks = s <= lim
    out = []
    for name, cx, cy, ref, odd in (("Ez", "ez", "ez", P["ez"], 0), ("psi", "psi", "psi", P["psi"], 0), ("W", None, None, P["er"] - P["bth"], 1)):
        fx = F["ex"] - F["by"] if cx is None else F[cx]
        fy = F["ey"] + F["bx"] if cy is None else F[cy]
        gx = np.array([np.interp(abs(x), r, row) for row in ref]) * (np.sign(x) if odd else 1)
        gy = np.array([np.interp(abs(y), r, row) for row in ref]) * (np.sign(y) if odd else 1)
        sel = (abs(x) < R), (abs(y) < R)
        sc = np.sqrt((ref[ks][:, r < R] ** 2).mean())
        out.append("%s along x %.1e, along y %.1e" % (name, np.sqrt(((fx[:, iy] - gx)[ks][:, sel[0]] ** 2).mean()) / sc,
                                                      np.sqrt(((fy[:, :, ix] - gy)[ks][:, sel[1]] ** 2).mean()) / sc))
    if "a_re" in F:
        A, B = F["a_re"] + 1j * F["a_im"], P["a_re"] + 1j * P["a_im"]
        I = lambda q: np.array([np.interp(q, r, w.real) + 1j * np.interp(q, r, w.imag) for w in B])   # noqa: E731,E741
        out.append("a^ along x %.1e, along y %.1e (max)" % (abs(A[:, iy] - I(abs(x))).max() / abs(B).max(), abs(A[:, :, ix] - I(abs(y))).max() / abs(B).max()))
    print("  t = %g, round driver, xyz vs RZ (rms difference / rms field, s <= %g, r < %g): " % (F["t"], min(lim, s.max()), R) + "; ".join(out)
          + "; max|Ez| on the axis %.4f (RZ %.4f)" % (abs(F["ez"][ks][:, iy, ix]).max(), abs(P["ez"][ks][:, 0]).max()))
elif what == "growth":   # a small ripple in y of a laser sheet: first harmonic of the energy per plane, int |a^|^2 dx dxi
    dirs = sys.argv[2:]
    res = []
    for d in dirs:
        q = []
        for fn in sorted(os.listdir(d)):
            if fn.startswith("fields_"):
                f = read_fields(os.path.join(d, fn))
                e = ((f["a_re"] ** 2 + f["a_im"] ** 2) * np.gradient(f["x"])).sum(axis=(0, 2))
                c = np.fft.rfft(e)
                q.append((f["t"], 2 * abs(c[1]) / abs(c[0])))
        res.append((d, len(f["y"]), np.array(q)))
    for d, ny, q in res:
        print("  ny = %3d: ripple of the energy per plane %.3f %% at t = 0 -> %s" % (ny, 100 * q[0, 1], ", ".join("%.4f %% (t = %g)" % (100 * v, t) for t, v in q[1:])))
    a, b = res[-2][2], res[-1][2]
    print("  growth ln(q/q0) at the end: " + ", ".join("%.5f" % np.log(q[-1, 1] / q[0, 1]) for _, _, q in res))
elif what == "drift":   # free 3D bunch: sigma_u(t)^2 = sigma_u0^2 + (eps_u t / (gamma sigma_u0))^2
    from quarz_read import read_beamlog
    b = read_beamlog(os.path.join(sys.argv[2], "beams.txt"))["w"]; g = float(sys.argv[3])
    for u in "xy":
        s, e = b["sigma_" + u], b["emit_n" + u]
        th = np.sqrt(s[0] ** 2 + (e[0] * (b["t"] - b["t"][0]) / (g * s[0])) ** 2)
        print("  sigma_%s: %.4f -> %.4f (theory %.4f), largest relative error %.1e; emittance %.3f, constant to %.1e" % (
            u, s[0], s[-1], th[-1], abs(s / th - 1).max(), e[0], abs(e / e[0] - 1).max()))
elif what == "half":   # x_boundary = symmetric (x >= 0) vs wall (both halves)
    a, b = load(sys.argv[2]), load(sys.argv[3])
    n = len(b["x"])
    d = max(abs(a[k][:, :, -n:] - b[k]).max() / abs(a[k]).max() for k in ("psi", "ez", "ex", "ey", "bx", "by", "ne"))
    print("  largest difference of psi, E, B_perp, n_e over x >= 0: %s" % ("below 1e-11 of the maximum  OK" if d < 1e-11 else "%.1e  FAIL" % d))
