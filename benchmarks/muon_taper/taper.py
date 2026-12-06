"""Tapered plasma density for a slow, heavy witness (muon) behind a driver that moves at c.

All lengths in 1/k_p0 = c/omega_p0 of the reference density n0, nu(z) = n(z)/n0, kappa = q/M (e/m_e).
t = position of the driver (c = 1), zeta = distance of the witness behind the driver centre,
z_w = t + xi_d - zeta its lab position (xi_d: driver centre in the box, xi = z - t), z_h = t + xi_max
the lab position of the head of the box.

Witness on the axis:      d zeta / dt = 1 - beta,        d gamma / dt = kappa beta E_z(zeta; nu).

A cold plasma layer at z oscillates with its own omega_p(z) after the driver has passed, so the wake at the
witness is the wake of a uniform plasma of the density AT THE WITNESS, nu(z_w). QUARZ (quasi-static) gives the
whole box the density at its head, nu(z_h). Two decks are therefore written for one designed taper nu_d(z):
  *_shifted.in   plasma.z_table = nu_d as a function of the head position, z_h -> nu_d(z_w(z_h)):
                 the witness sees the wake of nu_d at its own position (what the real plasma does)
  *_naive.in     plasma.z_table = nu_d(z) as it is: the witness sees the wake of nu_d(z_h)
and *_uniform.in (nu = 1).

usage:
  taper.py linear OUTDIR            linear wake, witness many plasma periods behind the driver: decks + predictions
  taper.py design SCANDIR OUTDIR    2023 parameters (blowout, first bucket): design from the static scan
  taper.py plot-linear RUNDIR       figures of the linear case from the three runs
  taper.py check-linear RUNDIR [N]  the same numbers without the figure (axis files every N steps)
  taper.py plot-bubble RUNDIR       figures of the 2023 case
"""
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import i0e, k0e

M_MU = 105.6583755 / 0.51099895          # muon mass, m_e
KAPPA = -1.0 / M_MU                      # mu-
G0 = 1.0 + 500.0 / 105.6583755           # 500 MeV kinetic energy
KP0_INV_M = 2.99792458e8 / (5.64146e4 * np.sqrt(1e15))   # 1/k_p0 in m at 1e15 cm^-3
E0_GV = 0.51099895e-3 / KP0_INV_M        # m c omega_p0 / e in GV/m


def beta(g):
    return np.sqrt(1.0 - 1.0 / (g * g))


def one_minus_beta(g):
    return 1.0 / (g * (g + np.sqrt(g * g - 1.0)))


# ----------------------------------------------------------------------------------------------------------
# linear wake of a Gaussian electron driver (density nb, sigma_r, sigma_xi in 1/k_p0) in a tube of radius R:
#   psi(r = 0, zeta) = P(nu) sin(sqrt(nu) zeta),   E_z = d psi / d zeta        (behind the driver)
def lin_amp(nu, nb, sr, sx, R, cut=8.0):
    k = np.sqrt(nu)
    s_r, s_x, Rk = sr * k, sx * k, R * k
    rq = np.linspace(0, min(cut * s_r, Rk), 20001)
    wq = np.full_like(rq, rq[1] - rq[0]); wq[0] *= 0.5; wq[-1] *= 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        G = k0e(rq) * np.exp(-rq) - i0e(rq) * k0e(Rk) / i0e(Rk) * np.exp(rq - 2 * Rk)
    G[0] = 0.0
    Ir = np.sum(G * rq * wq * np.exp(-rq**2 / (2 * s_r**2)))
    u = np.linspace(-cut * s_x, cut * s_x, 20001)
    F = np.sum(np.cos(u) * np.exp(-u**2 / (2 * s_x**2))) * (u[1] - u[0])
    return (nb / nu) * Ir * F


class LinearWake:
    def __init__(self, nb, sr, sx, R):
        self.nug = np.geomspace(0.05, 2.0, 400)
        self.Pg = np.array([lin_amp(v, nb, sr, sx, R) for v in self.nug])

    def P(self, nu):
        return np.interp(nu, self.nug, self.Pg)

    def Ez(self, zeta, nu):
        k = np.sqrt(nu)
        return k * self.P(nu) * np.cos(k * zeta)


def table_line(z, nu):
    return " ".join(f"{a:.6f}:{b:.8f}" for a, b in zip(z, nu))


def orbit(Ez, nu_of_t, zeta0, g0, T, n=2001):
    """witness orbit in the quasi-static model: the box has the density nu_of_t(t)"""
    def rhs(t, y):
        zeta, g = y
        return [one_minus_beta(g), KAPPA * beta(g) * Ez(zeta, nu_of_t(t))]
    t = np.linspace(0, T, n)
    s = solve_ivp(rhs, (0, T), [zeta0, g0], t_eval=t, rtol=1e-10, atol=1e-12)
    return t, s.y[0], s.y[1]


# ----------------------------------------------------------------------------------------------------------
LIN = dict(nb=0.01, sr=1.0, sx=1.0, R=14.0, xi_d=-5.0, xi_max=0.0, xi_min=-112.0,
           Phi0=18 * np.pi + 0.75 * np.pi, T=2000.0, dt=4.0)

LIN_DECK = """xi.convention = z-t
# Tapered density for a 500 MeV mu- many plasma periods behind a weak driver ({tag}).
# Written by benchmarks/muon_taper/taper.py linear; see the README there.
units.n0 = 1e15 cm^-3                 # 1/k_p = 168.05 um, E0 = 3.04 GV/m
grid.type = uniform
grid.rmax = {R:g}
grid.dr   = 0.05
xi.min  = {xi_min:g}
xi.max  = {xi_max:g}
xi.step = 0.05
time.dt    = {dt:g}
time.steps = {steps:d}
pusher.ab_order = 4
plasma.species = electrons
electrons.ppc  = 4
plasma.z_table = {table}

beams = driver mu
# weak rigid driver at v = c, deposited on the grid without particles (linear wake)
driver.analytic = 1
driver.n0       = {nb:g}
driver.sigma_r  = {sr:g}
driver.sigma_xi = {sx:g}
driver.xi0      = {xi_d:g}
driver.gamma    = 20000
driver.rigid    = 1

# test muons: wake phase {Phi0:.4f} rad behind the driver centre (accelerating and focusing for mu-)
mu.species    = muon-                # charge -1, mass 206.768 m_e, lifetime 2.197 us (decay on)
mu.energy     = 500 MeV
mu.xi0        = {xi_w:.6f}
mu.sigma_r    = 0.05
mu.sigma_xi   = 0.05
mu.n0         = 1e-8
mu.nparticles = 2000
mu.passive    = 1
mu.scattering = 0

output.dir   = out_{name}
output.every = 25
output.field_files = 0
"""


def cmd_linear(outdir):
    os.makedirs(outdir, exist_ok=True)
    c = LIN
    wake = LinearWake(c["nb"], c["sr"], c["sx"], c["R"])
    zeta0 = c["Phi0"]                       # nu = 1 at the start
    Text = c["T"] + 200.0

    # designed taper: the density at the witness keeps sqrt(nu) zeta = Phi0
    def rhs(t, y):
        zeta, g = y
        nu = (c["Phi0"] / zeta)**2
        return [one_minus_beta(g), KAPPA * beta(g) * np.sqrt(nu) * wake.P(nu) * np.cos(c["Phi0"])]
    t = np.linspace(0, Text, 441)
    s = solve_ivp(rhs, (0, Text), [zeta0, G0], t_eval=t, rtol=1e-10, atol=1e-12)
    zeta_d, g_d = s.y
    nu_d = (c["Phi0"] / zeta_d)**2
    z_w = t + c["xi_d"] - zeta_d            # lab position of the witness
    z_h = t + c["xi_max"]                   # lab position of the head of the box
    L = z_h - z_w                           # head -> witness

    tables = {"shifted": (z_h, nu_d), "naive": (z_w, nu_d), "uniform": (np.array([0.0]), np.array([1.0]))}
    pred = {}
    for name, (zt, nt) in tables.items():
        def nu_of_t(tt, zt=zt, nt=nt):
            return np.interp(tt + c["xi_max"], zt, nt)
        tp, zp, gp = orbit(wake.Ez, nu_of_t, zeta0, G0, c["T"])
        nup = nu_of_t(tp)
        pred[name] = np.column_stack([tp, zp, gp, nup, np.sqrt(nup) * zp])
        np.savetxt(os.path.join(outdir, f"predict_{name}.txt"), pred[name],
                   header="t  zeta  gamma  nu(box)  wake phase at the witness sqrt(nu) zeta   [quasi-static model, linear wake]")
        tag = {"shifted": "taper given at the head position with the shift head -> witness",
               "naive": "designed taper n(z) used as it is at the head position", "uniform": "uniform density"}[name]
        open(os.path.join(outdir, f"lin_{name}.in"), "w").write(LIN_DECK.format(
            tag=tag, name="lin_" + name, table=table_line(zt, nt), steps=int(round(c["T"] / c["dt"])),
            xi_w=c["xi_d"] - zeta0, **{k: c[k] for k in ("R", "xi_min", "xi_max", "dt", "nb", "sr", "sx", "xi_d", "Phi0")}))
    # the same designed n(z), unshifted, in a run that steps along z (time.variable = z): the box is the plasma layer
    # at the plane z = s, which the witness crosses with zeta_d, gamma_d of the design. s starts at z_w(0).
    sz = z_w[0] + np.linspace(0, c["T"], 2001)
    pz = np.column_stack([sz - z_w[0], np.interp(sz, z_w, zeta_d), np.interp(sz, z_w, g_d), np.interp(sz, z_w, nu_d),
                          np.full_like(sz, c["Phi0"])])
    np.savetxt(os.path.join(outdir, "predict_zstep.txt"), pz,
               header="z - z_0  zeta  gamma  nu(plane)  wake phase at the witness   [design orbit at the plane z]")
    deck = LIN_DECK.format(tag="designed taper n(z) as it is, steps along z", name="lin_zstep", table=table_line(z_w, nu_d),
                           steps=int(round(c["T"] / c["dt"])), xi_w=c["xi_d"] - zeta0,
                           **{k: c[k] for k in ("R", "xi_min", "xi_max", "dt", "nb", "sr", "sx", "xi_d", "Phi0")})
    deck = deck.replace("time.dt ", "time.variable = z                     # a step is the plane z = s\n"
                        f"time.start = {z_w[0]:.6f}             # the plane where the witness is at the start\ntime.dt ", 1)
    open(os.path.join(outdir, "lin_zstep.in"), "w").write(deck)
    np.savetxt(os.path.join(outdir, "design_linear.txt"),
               np.column_stack([t, z_w, z_h, zeta_d, g_d, nu_d, c["Phi0"] * (L / zeta_d) * one_minus_beta(g_d) / beta(g_d)]),
               header="t  z_witness  z_head  zeta  gamma  nu_design(z_witness)  estimate Phi0 (L/zeta) (1-beta)/beta of the phase error")
    # numbers for the README
    i = np.searchsorted(t, c["T"])
    print(f"linear case: Phi0 = {c['Phi0']:.4f} rad, zeta0 = {zeta0:.3f} / k_p = {zeta0 * KP0_INV_M * 1e3:.2f} mm, "
          f"E_z at the witness {wake.Ez(zeta0, 1.0):+.5f} E0 = {wake.Ez(zeta0, 1.0) * E0_GV * 1e3:+.1f} MV/m")
    print(f"  design over t = {c['T']:g} / k_p = {c['T'] * KP0_INV_M:.3f} m: zeta {zeta0:.2f} -> {zeta_d[i]:.2f}, "
          f"nu 1 -> {nu_d[i]:.4f}, gamma {G0:.4f} -> {g_d[i]:.4f}")
    est0 = c["Phi0"] * (L[0] / zeta_d[0]) * one_minus_beta(G0) / beta(G0)
    ph_naive = pred["naive"][:, 4]
    print(f"  head-density phase error of the naive deck: estimate Phi0 (L/zeta)(1-beta)/beta = {est0:.3f} rad at t = 0; "
          f"model: {ph_naive[0] - c['Phi0']:+.3f} rad at t = 0, {ph_naive[-1] - c['Phi0']:+.3f} rad at the end")
    for name in tables:
        p = pred[name]
        print(f"  predicted {name:8s}: gamma {p[0, 2]:.4f} -> {p[-1, 2]:.4f}, phase {p[0, 4]:.3f} -> {p[-1, 4]:.3f} rad")


# ----------------------------------------------------------------------------------------------------------
def read_beam_log(fn, name):
    rows = [[float(x) for x in ln.split()[1:]] for ln in open(fn) if ln.split() and ln.split()[0] == name]
    a = np.array(rows)
    cols = ["step", "t", "alive", "npart", "charge", "gamma_mean", "gamma_rms", "xi_mean", "xi_rms", "r_rms"]
    return {k: a[:, i] for i, k in enumerate(cols)}


def axis_phase(run, steps, xi_w_of_step, nu_of_step):
    """wake phase at the witness from the axis files: psi = P sin(Phi), E_z = sqrt(nu) P cos(Phi)"""
    out = []
    for n in steps:
        fn = os.path.join(run, f"axis_{n:06d}.txt")
        if not os.path.exists(fn):
            continue
        a = np.loadtxt(fn)
        xw = xi_w_of_step(n)
        ez = np.interp(xw, a[:, 0], a[:, 1]); psi = np.interp(xw, a[:, 0], a[:, 2])
        out.append([n, np.arctan2(np.sqrt(nu_of_step(n)) * psi, ez), ez])
    return np.array(out)


class _NoPlot:
    """stands for figure and axes when only the numbers are wanted (check-linear: no matplotlib needed)"""
    def __getattr__(self, name):
        return self
    def __call__(self, *a, **k):
        return self
    def __getitem__(self, i):
        return self


def cmd_plot_linear(rundir, plot=True, every=25):
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    c = LIN
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)) if plot else (_NoPlot(), _NoPlot())
    col = {"shifted": "C2", "naive": "C3", "uniform": "C0", "zstep": "C1"}
    lab = {"shifted": "taper at the head position, shifted to the witness", "naive": "designed taper n(z) used as it is",
           "uniform": "uniform density", "zstep": "designed n(z) as it is, steps along z (time.variable = z)"}
    print("linear case, QUARZ vs the quasi-static model (ODE):")
    for name in ("shifted", "naive", "uniform", "zstep"):
        run = os.path.join(rundir, "out_lin_" + name)
        if not os.path.exists(os.path.join(run, "beams.txt")):
            continue
        p = np.loadtxt(os.path.join(rundir, f"predict_{name}.txt"))
        b = read_beam_log(os.path.join(run, "beams.txt"), "mu")
        live = b["alive"] > 0
        t, g, xi = b["t"][live], b["gamma_mean"][live], b["xi_mean"][live]
        t = t - t[0]                        # zstep: the log holds the plane position, starting at time.start
        zeta = c["xi_d"] - xi
        zm = t * KP0_INV_M
        dt = t[1] - t[0]
        nu_t = np.interp(t, p[:, 0], p[:, 3])
        ph = axis_phase(run, range(0, len(t), every), lambda n: xi[n], lambda n: nu_t[n])
        phase_kin = np.sqrt(nu_t) * zeta
        ax[0].plot(p[:, 0] * KP0_INV_M, p[:, 4] - c["Phi0"], "--", color=col[name], lw=1)
        # phase from the fields of the run, unwrapped next to the kinematic one
        phw = ph[:, 1] + 2 * np.pi * np.round((phase_kin[ph[:, 0].astype(int)] - ph[:, 1]) / (2 * np.pi))
        ax[0].plot(zm[ph[:, 0].astype(int)], phw - c["Phi0"], "o", ms=3, color=col[name], label=lab[name])
        ax[1].plot(p[:, 0] * KP0_INV_M, (p[:, 2] - G0) * 105.6583755, "--", color=col[name], lw=1)
        ax[1].plot(zm, (g - G0) * 105.6583755, "-", color=col[name], label=lab[name])
        ax[2].plot(zm, b["r_rms"][live] * KP0_INV_M * 1e6, "-", color=col[name], label=lab[name])
        gi = np.interp(t, p[:, 0], p[:, 2]); zi = np.interp(t, p[:, 0], p[:, 1])
        print(f"  {name:8s}: gamma end {g[-1]:.5f} (model {gi[-1]:.5f}), max |gamma - model| {np.abs(g - gi).max():.2e} "
              f"of a change {np.abs(gi - G0).max():.2e}; max |zeta - model| {np.abs(zeta - zi).max():.2e}; "
              f"wake phase at the witness - Phi0: start {phw[0] - c['Phi0']:+.3f}, end {phw[-1] - c['Phi0']:+.3f} rad "
              f"(model {p[0, 4] - c['Phi0']:+.3f}, {p[-1, 4] - c['Phi0']:+.3f}); alive {int(b['alive'][live][-1])} of {int(b['alive'][0])}")
        if name == "zstep":
            okz = np.abs(phw - c["Phi0"]).max() < 0.05 and np.abs(g - gi).max() < 0.1 * max(np.abs(gi - G0).max(), 1e-30)
            print(f"    steps along z, designed n(z) as it is: the muon stays at the designed phase (the unshifted table in a "
                  f"run that steps in time: {-c['Phi0'] * one_minus_beta(G0) / beta(G0):+.2f} rad or more)  {'OK' if okz else 'FAIL'}")
    ax[0].set_ylim(-3.5, 3.5)
    ax[0].axhspan(-np.pi / 4, np.pi / 4, color="0.9", zorder=0)
    ax[0].set_xlabel("z (m)"); ax[0].set_ylabel("wake phase at the muon $-\\ \\Phi_0$ (rad)")
    ax[0].set_title("phase (points: QUARZ fields; dashed: model)\ngrey: accelerating and focusing quarter", fontsize=9)
    ax[1].set_xlabel("z (m)"); ax[1].set_ylabel("energy gain (MeV)")
    ax[1].set_title("muon energy (solid: QUARZ; dashed: model)", fontsize=9)
    ax[2].set_xlabel("z (m)"); ax[2].set_ylabel("r.m.s. radius of the test bunch (um)"); ax[2].set_yscale("log")
    ax[2].set_title("transverse size (test particles)", fontsize=9)
    ax[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(rundir, "fig_linear.png"), dpi=140)
    if plot:
        print("wrote", os.path.join(rundir, "fig_linear.png"))


# ----------------------------------------------------------------------------------------------------------
# 2023 parameters: blowout of a 5 nC, 8.5 kA electron driver at 1e15 cm^-3, witness in the first bucket.
# The wake of the driver in a uniform plasma of density nu comes from static QUARZ runs (bubble_static.in,
# one per nu). Position in the bucket: u = (zeta - zeta_z) / (zeta_c - zeta_z), zeta_z = zero of E_z (middle of
# the bubble), zeta_c = its minimum at the closure; u in (0, 1) accelerates and focuses a mu-.
BUB = dict(xi_d=-2.0, xi_max=0.0, f=0.5, T=1250.0, dt=2.5)


def bucket(zeta, ez):
    """zero of E_z in the middle of the first bubble, position and value of its minimum at the closure"""
    i0 = int(np.argmax(np.where(zeta < 1.5, ez, -1e9)))    # decelerating maximum inside the driver
    iz = i0 + int(np.argmax(ez[i0:] < 0)) - 1              # last point with E_z >= 0
    zz = zeta[iz] + (zeta[iz + 1] - zeta[iz]) * ez[iz] / (ez[iz] - ez[iz + 1])
    back = ez[iz + 1:] > 0
    jend = iz + 1 + (int(np.argmax(back)) if back.any() else len(back) - 1)
    ic = iz + 1 + int(np.argmin(ez[iz + 1:jend + 1]))
    return zz, zeta[ic], ez[ic]


class BubbleMap:
    def __init__(self, scandir):
        self.ug = np.linspace(-0.9, 1.0, 381)
        rows = []
        for d in os.listdir(scandir):
            if not d.startswith("nu_"):
                continue
            a = np.loadtxt(os.path.join(scandir, d, "axis_000000.txt"))
            zeta, ez = BUB["xi_d"] - a[::-1, 0], a[::-1, 1]
            zz, zc, emin = bucket(zeta, ez)
            rows.append((float(d[3:]), zz, zc, np.interp(zz + self.ug * (zc - zz), zeta, ez), emin))
        rows.sort(key=lambda r: r[0])
        self.nu = np.array([r[0] for r in rows]); self.lnu = np.log(self.nu)
        self.zz = np.array([r[1] for r in rows]); self.zc = np.array([r[2] for r in rows])
        self.E = np.array([r[3] for r in rows]); self.Emin = np.array([r[4] for r in rows])

    def zeta_z(self, nu):
        return np.interp(np.log(nu), self.lnu, self.zz)

    def zeta_c(self, nu):
        return np.interp(np.log(nu), self.lnu, self.zc)

    def u(self, zeta, nu):
        zz = self.zeta_z(nu)
        return (zeta - zz) / (self.zeta_c(nu) - zz)

    def Ez(self, zeta, nu):
        """E_z on the axis at zeta behind the driver centre in a plasma of density nu (nan outside the bucket)"""
        u = self.u(zeta, nu)
        if u < self.ug[0] or u > self.ug[-1]:
            return np.nan
        x = np.log(nu)
        i = int(np.clip(np.searchsorted(self.lnu, x) - 1, 0, len(self.nu) - 2))
        w = (x - self.lnu[i]) / (self.lnu[i + 1] - self.lnu[i])
        return (1 - w) * np.interp(u, self.ug, self.E[i]) + w * np.interp(u, self.ug, self.E[i + 1])

    def nu_hold(self, zeta, f):
        """density that puts zeta at the position u = f of the bucket"""
        zw = self.zz + f * (self.zc - self.zz)             # falls with nu
        return float(np.exp(np.interp(-zeta, -zw, self.lnu)))


BUB_DECK = """xi.convention = z-t
# 500 MeV mu- in the first bucket of a 5 nC, 8.5 kA electron driver at 1e15 cm^-3 ({tag}).
# Written by benchmarks/muon_taper/taper.py design; see the README there.
units.n0 = 1e15 cm^-3                 # reference: 1/k_p = 168.05 um, E0 = 3.04 GV/m
grid.type      = regions
grid.rmax      = 40
grid.regions   = 3:0.02  12:0.05  40:0.2
grid.max_ratio = 1.05
xi.min  = {xi_min:.2f}
xi.max  = 0
xi.step = 0.02
time.dt    = {dt:g}
time.steps = {steps:d}
plasma.species = electrons
electrons.ppc  = 4
plasma.z_table = {table}

bunch driver {{
  species  = electron
  energy   = 1 GeV
  charge   = 5 nC
  sigma_z  = 70 um                  # peak current 8.5 kA
  sigma_r  = 50 um                  # assumed here
  xi0      = -2.0
  rigid    = 1                      # driver at v = c, not evolving
  analytic = 1                      # deposited on the grid without particles
}}

bunch mu {{                          # test muons (no beam loading)
  species  = muon-                  # charge -1, mass 206.768 m_e, lifetime 2.197 us (decay on)
  energy   = 500 MeV
  xi0      = {xi_w:.5f}
  sigma_r  = 0.1
  sigma_xi = 0.05
  emit_n   = 1.2e-3                 # matched to the ion column at 1e15 cm^-3
  n0       = 1e-8
  macroparticles = 5000
  passive  = 1
}}

output.dir   = out_{name}
output.every = 25
output.field_files = 0
"""


def cmd_design(scandir, outdir):
    os.makedirs(outdir, exist_ok=True)
    c = BUB
    bm = BubbleMap(scandir)
    print("static wakes (zeta from the driver centre, 1/k_p0; E_z in E0 = 3.04 GV/m):")
    for i in range(len(bm.nu) - 1, -1, -1):
        ef = np.interp(c["f"], bm.ug, bm.E[i])
        print(f"  nu = {bm.nu[i]:6.3f}: E_z = 0 at zeta = {bm.zz[i]:6.3f}, closure at {bm.zc[i]:6.3f} (E_z {bm.Emin[i]:+.3f}), "
              f"E_z at u = {c['f']}: {ef:+.4f} = {ef * E0_GV:+.3f} GV/m")
    zeta0 = float(bm.zeta_z(1.0) + c["f"] * (bm.zeta_c(1.0) - bm.zeta_z(1.0)))
    Text = c["T"] + 60.0

    def rhs(t, y):
        zeta, g = y
        nu = bm.nu_hold(zeta, c["f"])
        return [one_minus_beta(g), KAPPA * beta(g) * bm.Ez(zeta, nu)]
    t = np.linspace(0, Text, 781)
    s = solve_ivp(rhs, (0, Text), [zeta0, G0], t_eval=t, rtol=1e-9, atol=1e-11, max_step=2.0)
    zeta_d, g_d = s.y
    nu_d = np.array([bm.nu_hold(z, c["f"]) for z in zeta_d])
    z_w = t + c["xi_d"] - zeta_d
    z_h = t + c["xi_max"]
    L = z_h - z_w
    iT = int(np.searchsorted(t, c["T"]))
    xi_min = -(2.0 + 1.25 * float(bm.zeta_c(nu_d[iT])) + 1.0)

    tables = {"taper": (z_h, nu_d), "naive": (z_w, nu_d), "uniform": (np.array([0.0]), np.array([1.0]))}
    for name, (zt, nt) in tables.items():
        def nu_of_t(tt, zt=zt, nt=nt):
            return float(np.interp(tt + c["xi_max"], zt, nt))

        def rhs2(tt, y, nu_of_t=nu_of_t):
            return [one_minus_beta(y[1]), KAPPA * beta(y[1]) * bm.Ez(y[0], nu_of_t(tt))]

        def leaves(tt, y, nu_of_t=nu_of_t):
            u = bm.u(y[0], nu_of_t(tt))
            return min(u - bm.ug[0], bm.ug[-1] - u) - 2e-3
        leaves.terminal = True
        tp = np.linspace(0, c["T"], 1501)
        sp = solve_ivp(rhs2, (0, c["T"]), [zeta0, G0], t_eval=tp, rtol=1e-9, atol=1e-11, max_step=2.0, events=leaves)
        nup = np.array([nu_of_t(x) for x in sp.t])
        up = np.array([bm.u(z, v) for z, v in zip(sp.y[0], nup)])
        ezp = np.array([bm.Ez(z, v) for z, v in zip(sp.y[0], nup)])
        np.savetxt(os.path.join(outdir, f"predict_{name}.txt"), np.column_stack([sp.t, sp.y[0], sp.y[1], nup, up, ezp]),
                   header="t  zeta  gamma  nu(box)  u = position in the bucket  E_z at the witness (E0)   "
                          "[quasi-static model with the static wakes; ends where the witness leaves the bucket]")
        tag = {"taper": "tapered density, given at the head position with the shift head -> witness",
               "naive": "designed taper n(z) used as it is at the head position", "uniform": "uniform density"}[name]
        open(os.path.join(outdir, f"mu_{name}.in"), "w").write(BUB_DECK.format(
            tag=tag, name="mu_" + name, table=table_line(zt, nt), steps=int(round(c["T"] / c["dt"])), dt=c["dt"],
            xi_w=c["xi_d"] - zeta0, xi_min=xi_min))
        print(f"  model {name:8s}: to t = {sp.t[-1]:7.1f} ({sp.t[-1] * KP0_INV_M * 100:5.1f} cm): gamma {G0:.4f} -> {sp.y[1][-1]:.4f} "
              f"({(sp.y[1][-1] - G0) * 105.6583755:+.1f} MeV), u {up[0]:.3f} -> {up[-1]:.3f}, nu -> {nup[-1]:.4f}"
              + ("" if sp.t[-1] >= c["T"] - 1e-6 else "   (leaves the bucket)"))
    np.savetxt(os.path.join(outdir, "design_bubble.txt"), np.column_stack([t, z_w, z_h, zeta_d, g_d, nu_d]),
               header="t  z_witness  z_head  zeta  gamma  nu_design(z_witness)")
    print(f"design: witness at u = {c['f']} of the first bucket, zeta0 = {zeta0:.3f} / k_p = {zeta0 * KP0_INV_M * 1e3:.3f} mm; "
          f"over t = {c['T']:g} / k_p = {c['T'] * KP0_INV_M * 100:.1f} cm: zeta -> {zeta_d[iT]:.2f}, n/n0 -> {nu_d[iT]:.4f}, "
          f"gamma {G0:.4f} -> {g_d[iT]:.4f} ({(g_d[iT] - G0) * 105.6583755:+.1f} MeV); box xi.min = {xi_min:.2f}")
    half = int(np.argmax(nu_d < 0.5))
    print(f"  the density falls to n0/2 after {t[half] * KP0_INV_M * 100:.2f} cm; d ln(n) / dz at the start = "
          f"{(np.log(nu_d[1]) - np.log(nu_d[0])) / (z_w[1] - z_w[0]) / KP0_INV_M / 100:.3f} per cm")
    dnu = np.interp(z_w + L, z_w, nu_d) / nu_d - 1          # density at the head relative to the one at the witness
    print(f"  head-density rule: n(head)/n(witness) - 1 = {dnu[0]:+.4f} at the start, {dnu[iT]:+.4f} at the end "
          f"(L = head -> witness = {L[0]:.2f} ... {L[iT]:.2f} / k_p)")


def bucket_position(run, n, xi_w):
    """u of the witness and E_z there from the axis file of step n"""
    fn = os.path.join(run, f"axis_{n:06d}.txt")
    if not os.path.exists(fn):
        return None
    a = np.loadtxt(fn)
    zeta, ez = BUB["xi_d"] - a[::-1, 0], a[::-1, 1]
    zz, zc, _ = bucket(zeta, ez)
    zw = BUB["xi_d"] - xi_w
    return (zw - zz) / (zc - zz), float(np.interp(zw, zeta, ez))


def cmd_plot_bubble(rundir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = BUB
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8))
    ax = ax.ravel()
    col = {"taper": "C2", "naive": "C3", "uniform": "C0"}
    lab = {"taper": "taper (given at the head, shifted to the muon)", "naive": "designed n(z) used as it is",
           "uniform": "uniform density"}
    d = np.loadtxt(os.path.join(rundir, "design_bubble.txt"))
    ax[0].plot(d[:, 1] * KP0_INV_M * 100, d[:, 5], "k-", label="design: density at the muon, n(z)")
    ax[0].plot(d[:, 2] * KP0_INV_M * 100, d[:, 5], "C2--", label="deck: density of the box vs head position")
    ax[0].set_xlim(-1, c["T"] * KP0_INV_M * 100); ax[0].set_yscale("log")
    ax[0].set_xlabel("z (cm)"); ax[0].set_ylabel("n / 10$^{15}$ cm$^{-3}$"); ax[0].legend(fontsize=8)
    ax[0].set_title("density taper that holds the muon at mid-rear of the first bucket", fontsize=9)
    print("2023 case, QUARZ vs the quasi-static model with static wakes:")
    for name in ("taper", "naive", "uniform"):
        run = os.path.join(rundir, "out_mu_" + name)
        if not os.path.exists(os.path.join(run, "beams.txt")):
            continue
        p = np.loadtxt(os.path.join(rundir, f"predict_{name}.txt"))
        b = read_beam_log(os.path.join(run, "beams.txt"), "mu")
        live = b["alive"] > 0
        t, g, xi = b["t"][live], b["gamma_mean"][live], b["xi_mean"][live]
        zcm = t * KP0_INV_M * 100
        us = []
        for n in range(0, len(t), 25):
            r = bucket_position(run, n, xi[n])
            if r:
                us.append([zcm[n], r[0], r[1]])
        us = np.array(us)
        ax[1].plot(p[:, 0] * KP0_INV_M * 100, p[:, 4], "--", color=col[name], lw=1)
        ax[1].plot(us[:, 0], us[:, 1], "o", ms=3, color=col[name], label=lab[name])
        ax[2].plot(p[:, 0] * KP0_INV_M * 100, (p[:, 2] - G0) * 105.6583755, "--", color=col[name], lw=1)
        ax[2].plot(zcm, (g - G0) * 105.6583755, "-", color=col[name], label=lab[name])
        ax[3].plot(p[:, 0] * KP0_INV_M * 100, -p[:, 5] * E0_GV, "--", color=col[name], lw=1)
        ax[3].plot(us[:, 0], -us[:, 2] * E0_GV, "o", ms=3, color=col[name], label=lab[name])
        gi = np.interp(t, p[:, 0], p[:, 2])
        tm = t <= p[-1, 0]
        frac = b["npart"][live][-1] / b["npart"][0]
        print(f"  {name:8s}: z = {zcm[-1]:.1f} cm: energy gain {(g[-1] - G0) * 105.6583755:+.1f} MeV (gamma {g[-1]:.4f}), "
              f"model {(gi[tm][-1] - G0) * 105.6583755:+.1f} MeV at {t[tm][-1] * KP0_INV_M * 100:.1f} cm, "
              f"max |gamma - model| {np.abs(g[tm] - gi[tm]).max():.3f}; u {us[0, 1]:.3f} -> {us[-1, 1]:.3f}; "
              f"slip {xi[0] - xi[-1]:.2f} / k_p = {(xi[0] - xi[-1]) * KP0_INV_M * 1e3:.2f} mm; "
              f"muons left {int(b['alive'][live][-1])} of {int(b['alive'][0])} (charge fraction {frac:.4f}); "
              f"r_rms {b['r_rms'][live][0] * KP0_INV_M * 1e6:.1f} -> {b['r_rms'][live][-1] * KP0_INV_M * 1e6:.1f} um")
        if name == "taper":
            # the closed formula for a constant gradient a = d gamma / dz: slip = (1/(2a)) (1/gamma0 - 1/gamma)
            a = (g[-1] - G0) / t[-1]
            approx = (1 / G0 - 1 / g[-1]) / (2 * a)
            exact = ((g[-1] - G0) - (np.sqrt(g[-1]**2 - 1) - np.sqrt(G0**2 - 1)) + np.arccos(1 / g[-1]) - np.arccos(1 / G0)) / a
            print(f"    slip of the muon: QUARZ {xi[0] - xi[-1]:.3f}; constant-gradient formula with the mean gradient "
                  f"a = {a:.3e} k_p ({a * 105.6583755e-3 / KP0_INV_M:.3f} GV/m): (1/(2a))(1/gamma0 - 1/gamma) = {approx:.3f}, "
                  f"without the 1/(2 gamma^2) expansion {exact:.3f} (the gradient is not constant: it falls with the density)")
    ax[1].axhspan(0, 1, color="0.92", zorder=0)
    ax[1].set_ylim(-1, 2.5)
    ax[1].set_xlabel("z (cm)"); ax[1].set_ylabel("position in the bucket u")
    ax[1].set_title("muon phase: u = 0 middle of the bubble (E$_z$ = 0), u = 1 closure\n(points: QUARZ; dashed: model)", fontsize=9)
    ax[2].set_xlabel("z (cm)"); ax[2].set_ylabel("energy gain (MeV)")
    ax[2].set_title("muon energy (solid: QUARZ; dashed: model)", fontsize=9); ax[2].legend(fontsize=8)
    ax[3].set_xlabel("z (cm)"); ax[3].set_ylabel("accelerating field at the muon (GV/m)")
    ax[3].set_title("field at the muon", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(rundir, "fig_bubble.png"), dpi=140)
    print("wrote", os.path.join(rundir, "fig_bubble.png"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "linear":
        cmd_linear(sys.argv[2])
    elif cmd == "design":
        cmd_design(sys.argv[2], sys.argv[3])
    elif cmd == "plot-bubble":
        cmd_plot_bubble(sys.argv[2])
    elif cmd == "check-linear":            # numbers only; axis files every sys.argv[3] steps
        cmd_plot_linear(sys.argv[2], plot=False, every=int(sys.argv[3]) if len(sys.argv) > 3 else 25)
    elif cmd == "plot-linear":
        cmd_plot_linear(sys.argv[2])
    else:
        sys.exit(__doc__)
