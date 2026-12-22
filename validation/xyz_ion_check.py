"""Checks of ionization and trapping in the geometry xyz (validation section 39) against independent references.

usage: xyz_ion_check.py adk DIR n0_cm3 ppc ELEMENT density
                                     field ionization: charge state of every particle from the stored fields (E at its
                                     position: trigonometric interpolation in y, linear in x) with an own ADK rate (SI)
       xyz_ion_check.py impact DIR n0_cm3 M2:C nb sx sy sxi xi0 gamma density [length_y edge_y]
                                     beam impact ionization: 1 - exp(-sigma n0 beta/k_p int n_b dxi) at every node (Bethe)
       xyz_ion_check.py laser DIR n0_cm3 k0 a0 L0 xi0 density angle
                                     laser ionization of N (to N5+), pulse uniform in y: cycle-resolved ADK in the true field,
                                     drift momentum of the born electrons and its direction (laser.pol_angle)
       xyz_ion_check.py loss DIR_ON DIR_OFF Ip_eV k0 dt tol
                                     laser energy vs the sum over the born electrons (as ion_loss_check.py)
       xyz_ion_check.py trap DIR step NAME
                                     trapped electrons: H = gamma - p_z - psi(x, y, xi) at the conversion and at the step
       xyz_ion_check.py charge RZ_DIR XYZ_DIR step NAME      trapped charge, energy and size in xyz and RZ
       xyz_ion_check.py uniform PLANAR_DIR XYZ_DIR step NAME Ly      trapped particles of a run uniform in y vs planar
       xyz_ion_check.py empty DIR n0 sx x0 sxi xi0 [sy Ly]   no plasma, two walls: y-averaged E_x of a bunch vs the exact field
       xyz_ion_check.py scatter PLANAR_DIR XYZ_DIR        Coulomb scattering: growth of <p_x^2> of the beam w in both runs
"""
import glob
import os
import sys
from math import erf, gamma as Gamma

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import head_first, read_beam, read_beamlog, read_fields  # noqa: E402

IP = {"H": [13.59844], "He": [24.58739, 54.41776], "N": [14.5341, 29.6013, 47.44924, 77.4735, 97.8902]}
EA, TA, HA, ME_EV = 5.14220674763e11, 2.4188843265857e-17, 27.211386245988, 510998.95


def units(n0):
    wp = 5.64146e4 * np.sqrt(n0)
    return wp, 9.1093837015e-31 * 2.99792458e8 * wp / 1.602176634e-19


def adk(E, ip_eV, Z):   # static rate (1/s), E in V/m
    Ip = ip_eV / HA
    ns = Z / np.sqrt(2 * Ip)
    C2 = 2 ** (2 * ns) / (ns * Gamma(2 * ns))
    F = np.maximum(np.abs(E), 1e6) / EA
    e32 = (2 * Ip) ** 1.5
    return Ip * C2 * (2 * e32 / F) ** (2 * ns - 1) * np.exp(np.maximum(-2 * e32 / (3 * F), -700)) / TA


def load(d, n=0):
    return head_first(read_fields(os.path.join(d, "fields_%06d.bin" % n)))


def volumes(x):   # int of the hat functions
    h = np.diff(x)
    V = np.zeros(len(x)); V[:-1] += h / 2; V[1:] += h / 2
    return V


what = sys.argv[1] if len(sys.argv) > 1 else ""
if what == "adk":
    d, n0, ppc, el, dens = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6])
    wp, E0 = units(n0)
    f = load(d); x, y, s = f["x"], f["y"], f["s"]
    dy, ds, h = y[1] - y[0], s[1] - s[0], np.diff(x)
    ky = 2 * np.pi * np.fft.rfftfreq(len(y), dy)
    xp = (x[:-1, None] + (np.arange(ppc) + 0.5) / ppc * h[:, None]).ravel()
    wt = dens * np.repeat(h / ppc, ppc) * dy
    L = len(IP[el])
    p = np.zeros((len(y), len(xp), L + 1)); p[..., 0] = 1
    for k in range(len(s)):
        E2 = 0
        for c in ("ex", "ey", "ez"):   # at the planes of the particles, y + dy/2
            g = np.fft.irfft(np.fft.rfft(f[c][k], axis=0) * np.exp(0.5j * ky * dy)[:, None], len(y), axis=0)
            i = np.minimum(np.searchsorted(x, xp) - 1, len(x) - 2); t = (xp - x[i]) / h[i]
            E2 = E2 + (g[:, i] * (1 - t) + g[:, i + 1] * t) ** 2
        P = np.stack([-np.expm1(-adk(np.sqrt(E2) * E0, IP[el][l], l + 1) / wp * ds) for l in range(L)], axis=-1)
        new = np.zeros_like(p)      # cascade within the slice, as the code
        for z in range(L + 1):
            acc = p[..., z].copy()
            for l in range(z, L + 1):
                if l == L: new[..., l] += acc; break
                new[..., l] += acc * (1 - P[..., l]); acc = acc * P[..., l]
        p = new
    z1 = (p * np.arange(L + 1)).sum(-1); var = (p * np.arange(L + 1) ** 2).sum(-1) - z1 ** 2
    Q = (f["nz_gas"][-1] * volumes(x)[None]).sum() * dy
    ref, sig = (z1 * wt).sum(), np.sqrt((var * wt ** 2).sum())
    print(f"  {el}: ionized charge code {Q:.5e}, expected {ref:.5e} +- {sig:.1e} (statistics of whole particles): {(Q - ref) / sig:+.2f} sigma ({Q / ref - 1:+.1e})")
    out = []
    yp = y + dy / 2
    for name, m, n in (("|x| < 0.5, |y| < 1", (abs(yp)[:, None] < 1) & (abs(xp)[None] < 0.5), None), ("|x| < 0.5, |y| > 1", (abs(yp)[:, None] > 1) & (abs(xp)[None] < 0.5), None),
                       ("|x| > 0.5, |y| < 1", (abs(yp)[:, None] < 1) & (abs(xp)[None] > 0.5), None)):
        out.append("%s: %.4f" % (name, (z1 * wt * m).sum() / (wt * m).sum()))
    print("    expected <z>: " + "; ".join(out))
elif what == "impact":
    d, n0 = sys.argv[2], float(sys.argv[3]); M2, C = [float(v) for v in sys.argv[4].split(":")]
    nb, sx, sy, sxi, xi0, gam, dens = [float(v) for v in sys.argv[5:12]]
    b2 = 1 - 1 / gam ** 2
    S = 1.87386e-20 / b2 * (M2 * (np.log(b2 * gam ** 2) - b2) + C) * n0 * 2.99792458e10 / units(n0)[0] * np.sqrt(b2)
    f = load(d); x, y, s = f["x"], f["y"], f["s"]; ds = s[1] - s[0]
    Fy = np.exp(-y ** 2 / (2 * sy ** 2))
    if len(sys.argv) > 13:
        ly, e = float(sys.argv[12]), float(sys.argv[13])
        Fy = np.array([0.5 * (erf((v + ly / 2) / e / 2 ** 0.5) - erf((v - ly / 2) / e / 2 ** 0.5)) for v in y])
    k = len(s) - 1
    I = nb * np.sqrt(np.pi / 2) * sxi * (1 + erf((s[k] + ds + xi0) / (np.sqrt(2) * sxi)))
    ref = dens * -np.expm1(-S * I * Fy[:, None] * np.exp(-x ** 2 / (2 * sx ** 2))[None])
    a, V = f["nz_gas"][k], volumes(x)[None] * (y[1] - y[0])
    print(f"  ionized fraction at the centre: code {a[len(y) // 2, len(x) // 2] / dens:.4e}, analytic {ref.max() / dens:.4e}; total charge {(a * V).sum() / (ref * V).sum() - 1:+.1e};"
          f" rms difference over the nodes {np.sqrt(((a - ref) ** 2 * V).sum() / (ref ** 2 * V).sum()):.1e}")
elif what == "laser":
    d, n0, k0, a0, L0, x0, dens, ang = sys.argv[2], *[float(v) for v in sys.argv[3:10]]
    wp, E0 = units(n0)
    f = load(d); xi, x0 = f["s"], -x0
    nz = f["nz_gas"][:, :, abs(f["x"]) < 1].mean(axis=(1, 2)) / dens
    h = 2 * np.pi / k0 / 400
    xf = np.arange(xi[0], xi[-1] + h, h); env = a0 * np.exp(-(xf - x0) ** 2 / L0 ** 2)
    W = np.stack([adk(k0 * env * np.abs(np.sin(k0 * xf)) * E0, IP["N"][l], l + 1) / wp for l in range(5)])
    fz = np.zeros(6); fz[0] = 1; zt = np.zeros(len(xf)); born = p2 = 0.0
    for n in range(len(xf)):
        fl = -np.expm1(-W[:, n] * h) * fz[:5]
        fz[:5] -= fl; fz[1:] += fl; born += fl.sum(); p2 += fl.sum() * (env[n] * np.cos(k0 * xf[n])) ** 2
        zt[n] = (fz * np.arange(6)).sum()
    zr = np.interp(xi + 0.5 * (xi[1] - xi[0]), xf, zt)
    a = np.loadtxt(d + "/ionization.txt")
    b = np.loadtxt(glob.glob(d + "/born_gas_*.txt")[0])
    w, px, py = b[:, 6], b[:, 3], b[:, 4]
    th = 0.5 * np.arctan2(2 * (w * px * py).sum(), (w * (px ** 2 - py ** 2)).sum())
    print(f"  <z>(xi): largest |code - cycle-resolved| {abs(nz - zr).max():.3f} (final {nz[-1]:.4f} vs {zr[-1]:.4f}); <p_perp^2> of the born electrons"
          f" / test particles {a[4] / (p2 / born):.3f}; direction of p_perp {th:.4f} rad (laser.pol_angle = {ang:g})")
elif what == "loss":
    d_on, d_off = sys.argv[2:4]; ip, k0, dt, tol = [float(v) for v in sys.argv[4:8]]

    def energy(f):
        A = f["a_re"] + 1j * f["a_im"]
        E = 1j * k0 * A + np.gradient(A, f["xi"], axis=0)
        V = volumes(f["x"])[None, None] * (f["y"][1] - f["y"][0]) * abs(f["xi"][1] - f["xi"][0])
        return (0.5 * abs(E) ** 2 * V).sum(), (abs(A[:, :, 0]).max() + abs(A[:, :, -1]).max()) / abs(A).max()

    def run(d):
        fs = sorted(glob.glob(d + "/fields_*.bin"))
        W0, W1 = energy(read_fields(fs[0]))[0], energy(read_fields(fs[-1]))[0]
        s = np.zeros(3); nb = 0
        for n in range(len(fs) - 1):
            b = np.loadtxt(d + "/born_gas_%06d.txt" % n, ndmin=2)
            if not b.size: continue
            f = read_fields(fs[n]); x, y, xi = f["x"], f["y"], f["xi"]; dy = y[1] - y[0]
            k = np.rint((xi.max() - b[:, 0] * abs(xi[1] - xi[0]) - xi[0]) / (xi[1] - xi[0])).astype(int)
            j = np.clip(np.searchsorted(x, b[:, 1]) - 1, 0, len(x) - 2); t = (b[:, 1] - x[j]) / (x[j + 1] - x[j])
            v = (b[:, 2] - y[0]) / dy; i0 = np.floor(v).astype(int); u = v - i0; i0 %= len(y); i1 = (i0 + 1) % len(y)
            A2 = 0.5 * (f["a_re"] ** 2 + f["a_im"] ** 2)
            aa = (1 - u) * ((1 - t) * A2[k, i0, j] + t * A2[k, i0, j + 1]) + u * ((1 - t) * A2[k, i1, j] + t * A2[k, i1, j + 1])
            w = b[:, 6]; nb += len(w)
            s += [w.sum() * ip / ME_EV, (w * 0.5 * aa).sum(), (w * 0.5 * (b[:, 3] ** 2 + b[:, 4] ** 2)).sum()]
        return (W1 - W0) / W0, dt * s / W0, nb
    don, son, nb = run(d_on); doff, soff, _ = run(d_off)
    p_on, p_off = -(son[0] + son[2]), soff[1]
    ok = abs(don / p_on - 1) < tol and abs(doff / p_off - 1) < tol
    print(f"  losses on: dW/W = {don:+.4e}, predicted {p_on:+.4e} ({nb} births): ratio - 1 = {don / p_on - 1:+.1e}; losses off: {doff:+.4e}, quiver energy gained {p_off:+.4e}: {doff / p_off - 1:+.1e}"
          + ("  OK" if ok else "  FAIL"))
    sys.exit(0 if ok else 1)
elif what == "trap":
    d, N, name = sys.argv[2], int(sys.argv[3]), sys.argv[4]

    def H(n):
        b = read_beam(f"{d}/beam_{name}_{n:06d}.bin"); f = read_fields(f"{d}/fields_{n:06d}.bin")
        x, y, xi, q = f["x"], f["y"], f["xi"], f["psi"]
        ny, dy = len(y), y[1] - y[0]
        # psi at the particles: the Fourier series in y (exact for the modes of the box), linear in x and xi
        c = np.fft.rfft(q, axis=1) / ny; ky = 2 * np.pi * np.fft.rfftfreq(ny, dy); w = np.full(len(ky), 2.0); w[0] = 1
        j = np.clip(np.searchsorted(x, b["x"]) - 1, 0, len(x) - 2); t = (b["x"] - x[j]) / (x[j + 1] - x[j])
        s = (b["xi"] - xi[0]) / (xi[1] - xi[0]); k = np.clip(s.astype(int), 0, len(xi) - 2); u = s - k
        cc = (1 - u)[:, None] * ((1 - t)[:, None] * c[k, :, j] + t[:, None] * c[k, :, j + 1]) + u[:, None] * ((1 - t)[:, None] * c[k + 1, :, j] + t[:, None] * c[k + 1, :, j + 1])
        psi = (w * cc * np.exp(1j * ky * (b["y"][:, None] - y[0]))).real.sum(1)
        g = np.sqrt(1 + b["px"] ** 2 + b["py"] ** 2 + b["pz"] ** 2)
        return g - b["pz"] - psi, g, f["psi"].max(), b
    h0, g0, pm, b0 = H(0); h1, g1, _, b1 = H(N); n = len(h0); dh = h1[:n] - h0
    print(f"  {n} electrons converted per step at gamma {np.median(g0):.2f}: smallest H = {h0.min():.5f}, 1 - max psi = {1 - pm:.5f}; after {N} steps gamma {np.median(g1[:n]):.2f},"
          f" H of these electrons changed by rms {np.sqrt((dh ** 2).mean()):.1e}, max {abs(dh).max():.1e}")
elif what == "charge":
    N, name = int(sys.argv[4]), sys.argv[5]
    v = []
    for d in sys.argv[2:4]:
        b = read_beam(f"{d}/beam_{name}_{N:06d}.bin"); w = b["w"]; m = lambda q: (w * q).sum() / w.sum()   # noqa: E731
        v.append([w.sum(), m(np.sqrt(1 + b["pz"] ** 2)), m(b["xi"]), np.sqrt(m(b["x"] ** 2)), np.sqrt(m(b["y"] ** 2)), len(w)])
    print("  RZ:  charge %.4e, <gamma> %.4f, <xi> %.4f, sigma_x %.4f, sigma_y %.4f (%d particles; random azimuths) [verdict]" % tuple(v[0]))
    print("  xyz: charge %.4e, <gamma> %.4f, <xi> %.4f, sigma_x %.4f, sigma_y %.4f (%d particles); charge ratio %.4f" % (*v[1], v[1][0] / v[0][0]))
elif what == "uniform":
    N, name, Ly = int(sys.argv[4]), sys.argv[5], float(sys.argv[6])
    a, b = [read_beam(f"{d}/beam_{name}_{N:06d}.bin") for d in sys.argv[2:4]]
    m = len(b["w"]) / max(len(a["w"]), 1)
    out = ["charge per unit y %.1e" % abs(b["w"].sum() / Ly / a["w"].sum() - 1)]
    for k in ("x", "xi", "px", "pz"):   # sorted values: every planar particle has one copy per row in y
        u, v = np.repeat(np.sort(a[k]), int(round(m))), np.sort(b[k])
        out.append("%s %.1e" % (k, abs(u - v).max() / abs(u).max()) if len(u) == len(v) else k + " different numbers FAIL")
    print("  %d particles in planar, %g times as many in xyz; largest difference: %s" % (len(a["w"]), m, ", ".join(out)))
elif what == "scatter":
    v = []
    for d in sys.argv[2:4]:
        L = read_beamlog(d + "/beams.txt")["w"]
        n = [int(sorted(glob.glob(d + "/beam_w_*.bin"))[i][-10:-4]) for i in (0, -1)]
        p = [read_beam(f"{d}/beam_w_{k:06d}.bin") for k in n]
        v += [(p[1][k] ** 2).mean() - (p[0][k] ** 2).mean() for k in ("px", "py")]
    print("  growth of <p_x^2>, <p_y^2>: planar %.4e, %.4e; xyz %.4e, %.4e (ratios %.3f, %.3f)  %s [verdict]"
          % (*v, v[2] / v[0], v[3] / v[1], "OK" if max(abs(v[2] / v[0] - 1), abs(v[3] / v[1] - 1)) < 0.03 else "FAIL"))
elif what == "empty":   # E_x' = n_b between two plates of one potential: int E_x dx = 0
    n0, sx, x0, sxi, xi0 = map(float, sys.argv[3:8])
    from scipy.special import erf
    f = read_fields(sys.argv[2] + "/fields_000000.bin"); x = f["x"] if "x" in f else f["r"]
    E = f["ex"].mean(axis=1) if "ex" in f else f["er"]
    av = 1.0
    if len(sys.argv) > 8:   # Gaussian in y, average over the period
        sy, Ly = map(float, sys.argv[8:10]); av = np.sqrt(2 * np.pi) * sy / Ly * erf(Ly / 2 / np.sqrt(2) / sy)
    xx = np.linspace(x[0], x[-1], 20001); g = np.sqrt(np.pi / 2) * sx * erf((xx - x0) / np.sqrt(2) / sx)
    g = np.interp(x, xx, g - (0.5 * (g[1:] + g[:-1])).mean())
    n = n0 * np.exp(-0.5 * ((f["xi"] - xi0) / sxi) ** 2) * av
    m = n > 1e-6 * n.max(); sg = np.sign((E[m] * g).sum())
    r = E[m] / n[m][:, None] * sg
    print("  largest |E_x - exact| over all slices %.1e of the peak field; largest change of E_x/n_b between slices %.1e" % (abs(r - g).max() / abs(g).max(), np.ptp(r, axis=0).max() / abs(g).max()))
