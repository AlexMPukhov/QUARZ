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
LIN = dict(nb=0.05, sr=1.0, sx=1.0, R=14.0, xi_d=-5.0, xi_max=0.0, xi_min=-112.0,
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
# weak rigid driver at v = c, deposited on the grid without particles (linear wake, E_z ~ 0.02 E0)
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


def cmd_plot_linear(rundir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = LIN
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    col = {"shifted": "C2", "naive": "C3", "uniform": "C0"}
    lab = {"shifted": "taper at the head position, shifted to the witness", "naive": "designed taper n(z) used as it is",
           "uniform": "uniform density"}
    print("linear case, QUARZ vs the quasi-static model (ODE):")
    for name in ("shifted", "naive", "uniform"):
        run = os.path.join(rundir, "out_lin_" + name)
        p = np.loadtxt(os.path.join(rundir, f"predict_{name}.txt"))
        b = read_beam_log(os.path.join(run, "beams.txt"), "mu")
        live = b["alive"] > 0
        t, g, xi = b["t"][live], b["gamma_mean"][live], b["xi_mean"][live]
        zeta = c["xi_d"] - xi
        zm = t * KP0_INV_M
        dt = t[1] - t[0]
        nu_t = np.interp(t, p[:, 0], p[:, 3])
        ph = axis_phase(run, range(0, len(t), 25), lambda n: xi[n], lambda n: nu_t[n])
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
    print("wrote", os.path.join(rundir, "fig_linear.png"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "linear":
        cmd_linear(sys.argv[2])
    elif cmd == "plot-linear":
        cmd_plot_linear(sys.argv[2])
    else:
        sys.exit(__doc__)
