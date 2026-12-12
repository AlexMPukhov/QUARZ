#!/usr/bin/env python3
"""Checks of the beam transport outside the plasma (section 33): elements on the axis, z_start, lines.

  transport_check.py axis OUT KIND            rms sizes of the cold bunch behind one element against x'' = -K(z) x
  transport_check.py zstart OUT_A OUT_B Z1    a beam that enters at z_start against straight lines
  transport_check.py make DIR                 source particles of the line tests (text files)
  transport_check.py dogleg OUT DIR NAME      two-dipole dogleg against an integration of the Lorentz force in the
                                              laboratory frame (field slabs normal to z)
  transport_check.py slit OUT DIR             transmission of the momentum slit behind the dogleg
  transport_check.py triplet OUT DIR NAME     quadrupole triplet against the thick-lens matrices
  transport_check.py sext OUT DIR             sextupole against the Lorentz force integrated along the axis
  transport_check.py bend OUT DIR             rectangular dipole across the bend plane against the textbook matrix
  transport_check.py decay OUT DIR            decay in a drift: survivors, muons, their energies
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import read_beam, read_beamlog

N0 = 1e16                                             # cm^-3 (units.n0 of the decks)
WP = 5.64146e4 * np.sqrt(N0)
KP = WP / 2.99792458e8                                # 1/m
ME = 0.51099895                                       # MeV
SPEC = {"e": (-1.0, 1.0), "p": (+1.0, 1.0), "pim": (-1.0, 139.57039 / ME), "pip": (+1.0, 139.57039 / ME),
        "kam": (-1.0, 493.677 / ME)}
P0 = 5580.0                                           # MeV/c, reference momentum of the line tests
# dogleg: two dipoles of radius RHO and angle TH with faces normal to z, a leg LD between them, a drift L3 behind
RHO, TH, LD, L3 = 5.0, 0.1, 2.0, 1.0
CTAU_PI = 7.8045


def tesla(b):  # T -> e B / (m_e omega_p)
    return b * 1.75882001076e11 / WP


def brho(p_mev):  # T m
    return p_mev * 1e6 / 2.99792458e8


def rk4(f, y, h, n):
    for _ in range(n):
        k1 = f(y); k2 = f(y + 0.5 * h * k1); k3 = f(y + 0.5 * h * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def axis(out, kind, dz=0.25e-3, shift=0.0):
    # rms sizes from the particle dumps (the sizes of beams.txt are those of the rings with modes = 0)
    a = read_beam(os.path.join(out, "beam_b_000000.bin"))
    fb, n = last_dump(out, "b")
    e = read_beam(fb)
    zend = n * dz - shift          # (shift: the bunch enters at z_start = shift, the element is moved with it)
    b = {"sigma_x": [a["x"].std(), e["x"].std()], "sigma_y": [a["y"].std(), e["y"].std()]}
    Br = brho(ME * np.sqrt(1000.0**2 - 1))

    def K(zz, plane):
        if kind in ("quad", "lens"):
            k = 100 / Br if 0.01 <= zz < 0.06 else 0.0
            return k if (plane == "x" or kind == "lens") else -k
        f = 0.0
        if 0.01 <= zz < 0.11:
            f = 1.0
            if zz - 0.01 < 0.01: f = (zz - 0.01) / 0.01
            if 0.11 - zz < 0.01: f = (0.11 - zz) / 0.01
        return (f * 5 / (2 * Br))**2

    def ratio(plane):
        y = np.array([1.0, 0.0]); n = 100000; h = zend / n
        for i in range(n):
            zz = i * h
            def f(u, s): return np.array([u[1], -K(s, plane) * u[0]])
            k1 = f(y, zz); k2 = f(y + 0.5 * h * k1, zz + 0.5 * h); k3 = f(y + 0.5 * h * k2, zz + 0.5 * h); k4 = f(y + h * k3, zz + h - 1e-12)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return abs(y[0])

    if kind == "sol":
        r = np.hypot(b["sigma_x"], b["sigma_y"])
        print("  solenoid 5 T, 10 cm, 1 cm fringes: r(end) / r(0) = %.5f, linear optics %.5f" % (r[-1] / r[0], ratio("x")))
    else:
        name = "quadrupole 100 T/m, 5 cm" if kind == "quad" else "plasma lens 100 T/m, 5 cm"
        print("  %s: x(end) / x(0) = %.5f, y = %.5f; linear optics %.5f, %.5f"
              % (name, b["sigma_x"][-1] / b["sigma_x"][0], b["sigma_y"][-1] / b["sigma_y"][0], ratio("x"), ratio("y")))


def last_dump(out, name):
    fs = sorted(f for f in os.listdir(out) if f.startswith("beam_%s_" % name) and f.endswith(".bin"))
    return os.path.join(out, fs[-1]), int(fs[-1][-10:-4])


def zstart(outa, outb, z1, dt, nsteps):
    a = read_beam(os.path.join(outa, "beam_b_000000.bin"))     # the beam as generated (momenta at the start)
    fb, n = last_dump(outb, "b")
    b = read_beam(fb)
    d = n * dt - z1                                             # straight lines from z_start to the plane of the dump
    g = np.sqrt(1 + a["px"]**2 + a["py"]**2 + a["pz"]**2)
    ex = a["x"] + a["px"] / a["pz"] * d
    ey = a["y"] + a["py"] / a["pz"] * d
    exi = a["xi"] - (g / a["pz"] - 1) * d
    err = max(np.abs(b["x"] - ex).max(), np.abs(b["y"] - ey).max(), np.abs(b["xi"] - exi).max())
    print("  beam with z_start = %g (step %g): at z = %g against straight lines from z_start: max error %.1e c/omega_p (path %.4g)"
          % (z1, dt, n * dt, err, d))


# ---- line tests ------------------------------------------------------------------------------------------------
def write(path, rows):
    np.savetxt(path, rows, fmt="%.17g")


def make(d):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7)
    for name in ("pim", "pip", "kam"):
        q, m = SPEC[name]
        n = 400
        p = P0 * (1 + 0.1 * rng.uniform(-1, 1, n))
        ax = 2e-3 * rng.normal(size=n); ay = 2e-3 * rng.normal(size=n)
        u = p / (m * ME)
        uz = u / np.sqrt(1 + ax**2 + ay**2)
        rows = np.column_stack([3e-3 * KP * rng.normal(size=n), 3e-3 * KP * rng.normal(size=n), uz * ax, uz * ay, uz,
                                rng.uniform(-3, -1, n) + 300.0, np.full(n, 1e-6)])
        if name == "pim": rows[0, :6] = [0, 0, 0, 0, P0 / (m * ME), 299.0]        # the reference particle
        write(os.path.join(d, name + ".txt"), rows)
    # slit: mono-directional, momentum spread +-5 %
    q, m = SPEC["pim"]
    n = 20000
    p = P0 * (1 + 0.05 * rng.uniform(-1, 1, n))
    write(os.path.join(d, "slit.txt"), np.column_stack([np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), p / (m * ME),
                                                         np.full(n, 298.0), np.full(n, 1e-6)]))
    # triplet: electrons and positrons of 1 GeV/c +- 2 %, small offsets and angles
    for name in ("e", "p"):
        q, m = SPEC[name]
        n = 300
        p = 1000.0 * (1 + 0.02 * rng.uniform(-1, 1, n))
        ax = 1e-4 * rng.normal(size=n); ay = 1e-4 * rng.normal(size=n)
        uz = p / ME / np.sqrt(1 + ax**2 + ay**2)
        write(os.path.join(d, "tri_" + name + ".txt"),
              np.column_stack([2e-4 * KP * rng.normal(size=n), 2e-4 * KP * rng.normal(size=n), uz * ax, uz * ay, uz,
                               rng.uniform(-3, -1, n), np.full(n, 1e-6)]))
    # sextupole: electrons of 1 GeV/c +- 2 %, offsets of 2 mm, angles of 1 mrad
    q, m = SPEC["e"]
    n = 300
    r8 = np.random.default_rng(8)                       # (its own generator: the files below stay as they were)
    p = 1000.0 * (1 + 0.02 * r8.uniform(-1, 1, n))
    ax = 1e-3 * r8.normal(size=n); ay = 1e-3 * r8.normal(size=n)
    uz = p / ME / np.sqrt(1 + ax**2 + ay**2)
    write(os.path.join(d, "sx.txt"), np.column_stack([2e-3 * KP * r8.normal(size=n), 2e-3 * KP * r8.normal(size=n), uz * ax, uz * ay, uz,
                                                       r8.uniform(-3, -1, n), np.full(n, 1e-6)]))
    # bend: the reference pion with offsets and angles across the bend plane
    q, m = SPEC["pim"]
    y0 = np.array([0, 1e-3, -2e-3, 1e-3, 0]) * KP; yp0 = np.array([0, 0, 0, 1e-3, -1e-3])
    uz = P0 / (m * ME) / np.sqrt(1 + yp0**2)
    write(os.path.join(d, "bd.txt"), np.column_stack([np.zeros(5), y0, np.zeros(5), uz * yp0, uz, np.full(5, -2.0), np.full(5, 1e-6)]))
    # decay: mono-energetic pions on the axis
    q, m = SPEC["pim"]
    n = 200000
    write(os.path.join(d, "dec.txt"), np.column_stack([np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, P0 / (m * ME)),
                                                        rng.uniform(-3, -1, n) + 30.0, np.full(n, 1e-6)]))


def lab_dogleg(src, q, m, q0, m0):
    """Lorentz force in the laboratory frame, z the independent variable; fields in the slabs 0 < z < RHO sin TH
    (the reference particle turns to +x) and, reversed, in a second slab behind the leg; fringe fields as thin
    kicks across the bend plane (from div B = curl B = 0: the integral of B_z over the edge is +-y B)."""
    u0 = P0 / (m0 * ME)
    Bn = -u0 * m0 / (q0 * RHO * KP)                    # q0 B < 0: the reference particle turns to +x
    zs = RHO * np.sin(TH) * KP
    z2 = zs + LD * np.cos(TH) * KP
    zend = z2 + zs + L3 * KP
    xref = (2 * RHO * (1 - np.cos(TH)) + LD * np.sin(TH)) * KP
    x, y, ux, uy, uz, xi, w = src.T.copy()
    t = np.zeros_like(x)

    def drift(d):
        nonlocal x, y, t
        g = np.sqrt(1 + ux**2 + uy**2 + uz**2)
        x = x + ux / uz * d; y = y + uy / uz * d; t = t + g / uz * d

    def edge(B, sign):                                  # sign +1: entering the field, -1: leaving it
        nonlocal uy
        uy = uy - sign * (q * B / m) * (ux / uz) * y

    def slab(B, d):
        nonlocal x, y, ux, uz, t
        g = np.sqrt(1 + ux**2 + uy**2 + uz**2)
        Y = np.array([x, y, ux, uz, t])

        def f(Y):
            return np.array([Y[2] / Y[3], uy / Y[3], -(q / m) * B * np.ones_like(Y[2]), (q / m) * B * Y[2] / Y[3], g / Y[3]])
        Y = rk4(f, Y, d / 4000, 4000)
        x, y, ux, uz, t = Y

    edge(Bn, +1); slab(Bn, zs); edge(Bn, -1)
    drift(z2 - zs)
    edge(-Bn, +1); slab(-Bn, zs); edge(-Bn, -1)
    drift(L3 * KP)
    return x - xref, y, ux, uy, uz, xi - (t - zend), zend, xref


def dogleg(out, d, name):
    q, m = SPEC[name]
    q0, m0 = SPEC["pim" if name != "pip" else "pip"]
    src = np.loadtxt(os.path.join(d, name + ".txt"))
    b = read_beam(os.path.join(out, "beam_%s_000000.bin" % name))
    ex, ey, eux, euy, euz, exi, zend, xref = lab_dogleg(src, q, m, q0, m0)
    if len(b["x"]) != len(ex):
        print("  %s: %d of %d particles arrive: MISMATCH" % (name, len(b["x"]), len(ex))); return
    err = max(np.abs(b["x"] - ex).max(), np.abs(b["y"] - ey).max(), np.abs(b["xi"] - exi).max())
    eru = max(np.abs(b["px"] / eux - 1)[np.abs(eux) > 1e-3 * euz].max(), np.abs(b["pz"] / euz - 1).max(),
              np.abs(b["py"] - euy).max() / np.abs(euz).max())
    delay = (src[:, 5] - b["xi"]) / KP
    print("  %s through the dogleg (radius %g m, %g rad, leg %g m): %d particles, positions and delays against the lab-frame "
          "integration: max error %.1e c/omega_p, momenta %.1e (relative); delays %.5f ... %.5f m"
          % (name, RHO, TH, LD, len(ex), err, eru, delay.min(), delay.max()))
    if name == "pim":
        # the reference particle: delay = path - axis + velocity, path = 2 RHO TH + LD + L3
        g0 = np.hypot(1, src[0, 4])
        path = 2 * RHO * TH + LD + L3
        ana = path * g0 / src[0, 4] - zend / KP
        geo = 2 * RHO * (TH - np.sin(TH)) + LD * (1 - np.cos(TH))
        print("  reference pion: delay %.9f m, analytic %.9f m (geometry %.9f m = offset %.5f m x angle x %.5f, velocity %.9f m)"
              % (delay[0], ana, geo, xref / KP, geo / (xref / KP * TH), ana - geo))


def mono(out, d):
    """on-axis pions of 5.58 GeV/c +- 5 % through the dogleg: delay against the closed formula of the slab geometry"""
    src = np.loadtxt(os.path.join(d, "slit.txt"))
    q, m = SPEC["pim"]
    b = read_beam(os.path.join(out, "beam_mo_000000.bin"))
    u = src[:, 4]; r = u / (P0 / (m * ME))
    rho = RHO * r                                    # radius of each particle
    thp = np.arcsin(RHO * np.sin(TH) / rho)          # its angle behind the first slab
    path = 2 * rho * thp + LD * np.cos(TH) / np.cos(thp) + L3
    zend = 2 * RHO * np.sin(TH) + LD * np.cos(TH) + L3
    geo = path - zend
    ana = path * np.hypot(1, u) / u - zend
    delay = (src[:, 5] - b["xi"]) / KP
    s = np.argsort(r)
    ex = np.polyfit(np.log(r), np.log(geo), 1)[0]
    print("  delay against momentum (+-5 %%): max error against the closed formula %.1e m; geometric part %.5f m at -5 %%, %.5f m at "
          "+5 %% of momentum: ~ p^%.3f (1/p^2 for small bends)" % (np.abs(delay - ana).max(), geo[s[0]], geo[s[-1]], ex))


def slit(out, d):
    src = np.loadtxt(os.path.join(d, "slit.txt"))
    q, m = SPEC["pim"]
    ex = lab_dogleg(src, q, m, q, m)[0]
    lim = 6e-3 * KP
    exp = np.sum(np.abs(ex) < lim)
    b = read_beam(os.path.join(out, "beam_sl_000000.bin"))
    disp = np.polyfit(src[:, 4] / (P0 / (m * ME)) - 1, ex / KP, 1)[0]
    print("  slit of +-6 mm behind the dogleg: %d of %d pass, lab-frame integration %d; dispersion there %.4f m (momentum band "
          "passed +-%.3f %%)" % (len(b["x"]), len(ex), exp, disp, 100 * 6e-3 / abs(disp)))


def triplet(out, d, name):
    q, m = SPEC[name]
    src = np.loadtxt(os.path.join(d, "tri_%s.txt" % name))
    b = read_beam(os.path.join(out, "beam_%s_000000.bin" % name))
    # thick-lens matrices per particle (its own momentum): gradients +G, -G, +G (T/m), lengths, drifts (m)
    els = [("d", 0.3), ("q", 0.1, 60.0), ("d", 0.05), ("q", 0.2, -60.0), ("d", 0.05), ("q", 0.1, 60.0), ("d", 0.5)]
    x, y, ux, uy, uz = src[:, 0] / KP, src[:, 1] / KP, src[:, 2], src[:, 3], src[:, 4]
    xp, yp = ux / uz, uy / uz
    pz = uz * m * ME
    for e in els:
        if e[0] == "d":
            x = x + e[1] * xp; y = y + e[1] * yp
            continue
        L, G = e[1], e[2]
        # x'' = -k x with k = -q G / (B rho): G > 0 focuses negative particles in x
        k = -q * G / brho(pz)
        for plane in (0, 1):
            kk = k if plane == 0 else -k
            a, ap = (x, xp) if plane == 0 else (y, yp)
            s = np.sqrt(np.abs(kk))
            c = np.where(kk > 0, np.cos(s * L), np.cosh(s * L))
            sn = np.where(kk > 0, np.sin(s * L), np.sinh(s * L))
            a1 = c * a + sn / s * ap
            ap1 = np.where(kk > 0, -s * sn, s * sn) * a + c * ap
            if plane == 0: x, xp = a1, ap1
            else: y, yp = a1, ap1
    sc = max(np.abs(x).max(), np.abs(y).max()) * KP
    err = max(np.abs(b["x"] - x * KP).max(), np.abs(b["y"] - y * KP).max()) / sc
    era = max(np.abs(b["px"] / b["pz"] - xp).max(), np.abs(b["py"] / b["pz"] - yp).max()) / max(np.abs(xp).max(), np.abs(yp).max())
    print("  triplet (60 T/m, 1 GeV/c +- 2 %%), %s: positions against the thick-lens matrices %.1e, angles %.1e (relative to the largest)"
          % ("electrons" if name == "e" else "positrons (planes exchanged)", err, era))


def sext(out, d):
    """sextupole B = -s (x y, (x^2 - y^2) / 2, 0), 0.2 m, 3000 T/m^2, between drifts of 0.3 and 0.5 m: against the Lorentz
    force integrated along the axis (Runge-Kutta), and the thin-lens kick"""
    q, m = SPEC["e"]
    src = np.loadtxt(os.path.join(d, "sx.txt"))
    b = read_beam(os.path.join(out, "beam_sx_000000.bin"))
    S, L = 3000.0, 0.2
    sn = tesla(S) / KP**2                              # normalized field per (c/omega_p)^2
    x, y, ux, uy, uz = src[:, :5].T.copy()
    x = x + ux / uz * 0.3 * KP; y = y + uy / uz * 0.3 * KP
    x0, y0, a0, b0 = x.copy(), y.copy(), ux / uz, uy / uz

    def f(Y):
        Bx, By = -sn * Y[0] * Y[1], -0.5 * sn * (Y[0]**2 - Y[1]**2)
        return np.array([Y[2] / Y[4], Y[3] / Y[4], -(q / m) * By, (q / m) * Bx, (q / m) * (Y[2] * By - Y[3] * Bx) / Y[4]])
    x, y, ux, uy, uz = rk4(f, np.array([x, y, ux, uy, uz]), L * KP / 2000, 2000)
    x = x + ux / uz * 0.5 * KP; y = y + uy / uz * 0.5 * KP
    sc = max(np.abs(x).max(), np.abs(y).max())
    err = max(np.abs(b["x"] - x).max(), np.abs(b["y"] - y).max()) / sc
    era = max(np.abs(b["px"] / b["pz"] - ux / uz).max(), np.abs(b["py"] / b["pz"] - uy / uz).max()) / max(np.abs(ux / uz).max(), np.abs(uy / uz).max())
    # thin lens at the middle of the magnet: kicks -(K / 2) (x^2 - y^2) and K x y with K = -q s L / (B rho)
    K = -q * S * L / brho(np.hypot(np.hypot(src[:, 2], src[:, 3]), src[:, 4]) * m * ME)
    xm, ym = (x0 + a0 * 0.5 * L * KP) / KP, (y0 + b0 * 0.5 * L * KP) / KP
    ka, kb = b["px"] / b["pz"] - a0, b["py"] / b["pz"] - b0
    ta, tb = -0.5 * K * (xm**2 - ym**2), K * xm * ym
    print("  sextupole (3000 T/m^2, 0.2 m, electrons of 1 GeV/c +- 2 %%): positions against the integrated Lorentz force %.1e, "
          "angles %.1e (relative to the largest); kicks against the thin lens: %.1e of the largest kick (%.2f mrad)"
          % (err, era, max(np.abs(ka - ta).max(), np.abs(kb - tb).max()) / np.abs(ta).max(), np.abs(ta).max() * 1e3))


def bend(out, d):
    # rectangular magnet, radius 5 m, bend 0.2 rad: across the bend plane two thin lenses 1/f = tan(TH/2) / RHO around
    # a drift of the arc length
    y0 = np.array([0, 1e-3, -2e-3, 1e-3, 0]) * KP
    yp0 = np.array([0, 0, 0, 1e-3, -1e-3])
    b = read_beam(os.path.join(out, "beam_bd_000000.bin"))
    th, rho = 0.2, 5.0
    f = np.tan(th / 2) / rho
    arc = rho * th
    y, yp = y0 / KP, yp0
    yp = yp - f * y; y = y + arc * yp; yp = yp - f * y
    err = np.abs(b["y"] / KP - y).max() / np.abs(y).max()
    era = np.abs(b["py"] / b["pz"] - yp).max() / np.abs(yp).max()
    # in the bend plane a rectangular magnet is a drift of length RHO sin(TH) for the offset (parallel faces)
    print("  rectangular dipole (5 m, 0.2 rad) across the bend plane against edge lens - drift - edge lens: y %.1e, y' %.1e "
          "(relative; the drift taken along the arc, error of order y'^2)" % (err, era))
    print("    in the bend plane: x of the on-axis reference %.1e c/omega_p, x' %.1e" % (abs(b["x"][0]), abs(b["px"][0] / b["pz"][0])))


def decay(out, d):
    src = np.loadtxt(os.path.join(d, "dec.txt"))
    q, m = SPEC["pim"]
    L = 30.0
    u = src[0, 4]
    b = read_beam(os.path.join(out, "beam_pd_000000.bin"))
    mu = read_beam(os.path.join(out, "beam_pd_mu_000000.bin"))
    n = len(src)
    S = np.exp(-L / (u * CTAU_PI))
    print("  pions of %.2f GeV/c over a drift of %g m: %d of %d arrive (%.5f, exp(-L / (u c tau)) = %.5f, 3 sigma = %.5f), "
          "%d muons arrive (sum %d)" % (P0 * 1e-3, L, len(b["x"]), n, len(b["x"]) / n, S, 3 * np.sqrt(S * (1 - S) / n),
                                        len(mu["x"]), len(b["x"]) + len(mu["x"])))
    mmu = 105.6583755 / ME
    em = np.sqrt(1 + mu["px"]**2 + mu["py"]**2 + mu["pz"]**2) * mmu
    epi = np.hypot(1, u) * m
    r = (m**2 + mmu**2) / (2 * m**2)
    lo = (mmu / m)**2
    print("  muon energy / pion energy: mean %.4f (two-body: %.4f), range %.4f ... %.4f (%.4f ... 1)"
          % (em.mean() / epi, r, em.min() / epi, em.max() / epi, lo))
    # delay of the surviving pions: velocity only
    ana = L * KP * (np.hypot(1, u) / u - 1)
    print("  delay of the pions by their velocity: %.6f c/omega_p, L (1/beta - 1) = %.6f"
          % (np.median(src[:, 5]) - np.median(b["xi"]), ana))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "axis": axis(a[2], a[3], *(float(v) for v in a[4:]))
    elif a[1] == "zstart": zstart(a[2], a[3], float(a[4]), float(a[5]), int(a[6]))
    elif a[1] == "make": make(a[2])
    elif a[1] == "dogleg": dogleg(a[2], a[3], a[4])
    elif a[1] == "slit": slit(a[2], a[3])
    elif a[1] == "mono": mono(a[2], a[3])
    elif a[1] == "triplet": triplet(a[2], a[3], a[4])
    elif a[1] == "sext": sext(a[2], a[3])
    elif a[1] == "bend": bend(a[2], a[3])
    elif a[1] == "decay": decay(a[2], a[3])
