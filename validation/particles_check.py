"""Beam particles of any charge and mass far from v = c, and decay in flight (validation section 30).

On the axis of a stationary wake (rigid driver) a particle of charge q (e) and mass M (m_e) conserves
    D = gamma - u_z = D_0 - (q/M) [psi(s) - psi(s_0)],      s = -xi = distance behind the head of the box
(u = p / M c, psi = phi - A_z, E_z = d psi / d s). With no transverse momentum
    gamma = (1 + D^2) / (2 D),      ds/dt = 1 - v_z = 2 D^2 / (1 + D^2),      t(s) = Int (1 + D^2) / (2 D^2) ds.
The particle is caught by the wake (phase locked, gamma -> infinity) if D reaches 0 behind it, i.e. if
    D_0 <= max_{s > s_0} (q/M) [psi(s) - psi(s_0)]      (trapping threshold),
else it slips through all buckets and its energy oscillates.

usage:
  particles_check.py orbit  OUT BEAM Q M [linear NB SR SX X0 CUT]   gamma(xi), t(xi) vs the Hamiltonian orbit in
                                         the psi of the axis file; with 'linear': also in the psi of linear theory
                                         (Green's function, as check_linear.py) for the driver given
  particles_check.py exit   OUT BEAM Q M                            the same, and the time the particle leaves the box
  particles_check.py trap   OUT BEAM Q M                            threshold from psi, predicted and observed fate
  particles_check.py decay  OUT BEAM GAMMA N0_CM3 remove|weight TAU [T_MAX]   surviving fraction vs exp(-t / (gamma tau));
                                         TAU: seconds ('2.6033e-8s') or 1/omega_p (plain number)
"""
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import i0e, k0e

sys.path.insert(0, "../tools")
from quarz_read import read_beamlog  # noqa: E402

# QUARZ_ZSTEP=1: the run has time.variable = z; the log column t is then the plane position z, and
#   dz/ds = v_z / (1 - v_z) = (1 + D^2) / (2 D^2) - 1;   decay over the flight time z / v_z
ZM = os.environ.get("QUARZ_ZSTEP", "0") == "1"
TN = "z" if ZM else "t"
DL = "length" if ZM else "time"
mode, out, beam = sys.argv[1], sys.argv[2], sys.argv[3]
b = read_beamlog(out + "/beams.txt")[beam]


def axis_psi(out):
    a = np.loadtxt(out + "/axis_000000.txt")
    s, psi = -a[::-1, 0], a[::-1, 2]          # s increasing from the head
    return s, psi


def linear_psi(s, nb, sr, sx, x0, cut, R):
    """psi(r = 0, s) of a Gaussian electron driver (density nb, cut at `cut` sigma) in a conducting tube of radius R"""
    rq = np.linspace(0, R, 8001)
    wq = np.full_like(rq, rq[1] - rq[0]); wq[0] *= 0.5; wq[-1] *= 0.5
    radial = np.where(rq <= cut * sr, np.exp(-rq**2 / (2 * sr**2)), 0.0)
    xg = np.linspace(x0 - cut * sx, x0 + cut * sx, 8001)
    fg = np.exp(-(xg - x0)**2 / (2 * sx**2)); dxg = xg[1] - xg[0]
    S = np.array([np.sum(np.where(xg <= x, np.sin(x - xg), 0) * fg) * dxg for x in s])
    # G(0, r') = K0(r') - K0(R) I0(r') / I0(R)
    with np.errstate(divide="ignore", invalid="ignore"):
        G = k0e(rq) * np.exp(-rq) - i0e(rq) * k0e(R) / i0e(R) * np.exp(rq - 2 * R)
    G[0] = 0.0                                 # integrable (log) singularity times r' = 0
    psi_rad = np.sum(G * rq * wq * nb * radial)   # psi = -Int G dn, dn = rho_b S, rho_b = -nb radial
    return S * psi_rad


class Orbit:
    """Hamiltonian orbit of a particle (kappa = q/M) starting at s0 with gamma0 in psi(s) given on nodes"""

    def __init__(self, s, psi, kappa, s0, g0):
        self.sp = CubicSpline(s, psi)
        self.kappa, self.s0 = kappa, s0
        self.D0 = 1.0 / (g0 + np.sqrt(g0 * g0 - 1.0))     # gamma - u_z without cancellation
        self.s_end = s[-1]

    def D(self, s):
        return self.D0 - self.kappa * (self.sp(s) - self.sp(self.s0))

    def gamma(self, s):
        D = self.D(s)
        return (1 + D * D) / (2 * D)

    def time_table(self, s1, n=200001):
        """t(s) on a fine grid from s0 to s1 (trapezoid; D > 0 required)"""
        sg = np.linspace(self.s0, s1, n)
        D = self.D(sg)
        f = (1 + D * D) / (2 * D * D)
        if ZM:
            f = f - 1.0
        t = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(sg))])
        return sg, t

    def threshold(self):
        sg = np.linspace(self.s0, self.s_end, 200001)
        return np.max(self.kappa * (self.sp(sg) - self.sp(self.s0)))


def centred(b):
    """beams.txt of step n >= 1 holds gamma at t_n - dt/2 and xi at t_n: gamma at t_n = mean of rows n, n + 1"""
    live = b["alive"] > 0
    n = int(np.argmin(live)) if not live.all() else len(live)     # rows 0 .. n-1 alive
    t, g, s = b["t"][:n], b["gamma_mean"][:n], -b["xi_mean"][:n]
    gc = 0.5 * (g[1:-1] + g[2:])
    return t, g, s, t[1:-1], gc, s[1:-1], n


if mode in ("orbit", "exit", "trap"):
    q, M = float(sys.argv[4]), float(sys.argv[5])
    kappa = q / M
    t, g, s, tc, gc, sc, nlive = centred(b)
    sa, psia = axis_psi(out)
    o = Orbit(sa, psia, kappa, s[0], g[0])

if mode in ("orbit", "exit"):
    gref = o.gamma(sc)
    scale = np.abs(gref - g[0]).max()
    eg = np.abs(gc - gref).max() / scale
    sg, tg = o.time_table(sc[-1])
    et = np.abs(tc - np.interp(sc, sg, tg) - t[0]).max() / (tc[-1] - t[0])
    print(f"  {beam}: q = {q:g} e, M = {M:.4f} m_e, gamma_0 = {g[0]:.6f}: max change of gamma {scale:.3e}; "
          f"error of gamma(xi) {eg:.1e}, of {TN}(xi) {et:.1e} (Hamiltonian orbit in the psi of the axis file)")
    if mode == "orbit" and len(sys.argv) > 6 and sys.argv[6] == "linear":
        nb, sr, sx, x0, cut = [float(x) for x in sys.argv[7:12]]
        R = float(sys.argv[12])
        ol = Orbit(sa, linear_psi(sa, nb, sr, sx, x0, cut, R), kappa, s[0], g[0])
        gl = ol.gamma(sc)
        el = np.abs(gc - gl).max() / np.abs(gl - g[0]).max()
        i = int(np.argmax(np.abs(gl - g[0])))
        print(f"    linear theory (Green's function): largest energy gain {gl[i] - g[0]:+.4e} m c^2, QUARZ "
              f"{gc[i] - g[0]:+.4e}; error of gamma(xi) {el:.1e}")
        # dephasing: time between the first maximum and the following minimum of gamma (slip by half a period)
        def extrema(tt, gg):
            d = np.diff(gg)
            k = np.where(d[:-1] * d[1:] < 0)[0] + 1
            out_t = []
            for j in k:      # parabola through three points
                y0, y1, y2 = gg[j - 1], gg[j], gg[j + 1]
                out_t.append(tt[j] + 0.5 * (tt[j + 1] - tt[j]) * (y0 - y2) / (y0 - 2 * y1 + y2))
            return np.array(out_t)
        ex = extrema(tc, gc)
        sgl, tgl = ol.time_table(sc[-1])
        exl = extrema(tgl + t[0], ol.gamma(sgl))
        if len(ex) >= 2 and len(exl) >= 2:
            beta0 = np.sqrt(1 - 1 / g[0]**2)
            print(f"    dephasing {DL} (energy maximum -> minimum, slip by half a plasma period): QUARZ "
                  f"{ex[1] - ex[0]:.2f}, linear theory {exl[1] - exl[0]:.2f}, "
                  + (f"pi beta_0 / (1 - beta_0) = {np.pi * beta0 / (1 - beta0):.2f}" if ZM else
                     f"pi / (1 - beta_0) = {np.pi / (1 - beta0):.2f}"))
        else:
            print("    dephasing time: fewer than two extrema of gamma in the run  FAIL")
    if mode == "exit":
        sg, tg = o.time_table(o.s_end)
        t_exit = tg[-1] + t[0]
        dt = t[1] - t[0]
        last = t[nlive - 1]
        ok = last <= t_exit + 1e-9 and t_exit <= last + dt * 1.0000001 and nlive < len(b["t"])
        print(f"    leaves the box through its rear end between {TN} = {last:.2f} and {last + dt:.2f}; "
              f"predicted {t_exit:.3f}; the run goes on without it  {'OK' if ok else 'FAIL'}")

if mode == "trap":
    Dc = o.threshold()
    pred = o.D0 <= Dc
    if pred:
        # phase-locking point: first s behind s0 where D = 0. The particle approaches it as 1/t
        # (s_lock - s = D / |kappa E_z|, D = 1/(2 gamma)) while gamma grows at the rate kappa E_z.
        sg = np.linspace(s[0], o.s_end, 400001)
        Dg = o.D(sg)
        s_lock = sg[np.argmax(Dg <= 0)]
        gref = o.gamma(sc)
        eg = np.abs(gc / gref - 1).max()
        m = len(t) // 10
        rate = np.polyfit(t[-m:], g[-m:], 1)[0]
        rate_ref = kappa * float(o.sp(np.mean(s[-m:]), 1))        # d gamma / dt = kappa beta E_z, beta = 1
        obs = (g[-1] > 2.5 * g[0] and (np.diff(g[1:]) > 0).all() and (np.diff(s) > 0).all() and s[-1] < s_lock
               and abs(rate / rate_ref - 1) < 0.02 and eg < 0.01)
        print(f"  {beam}: gamma_0 = {g[0]:.3f}, D_0 = {o.D0:.3e} < threshold {Dc:.3e}: trapped. QUARZ: gamma grows "
              f"monotonically to {g[-1]:.1f} at the rate {rate:.4e} (kappa E_z = {rate_ref:.4e}), xi = {-s[-1]:.3f} "
              f"approaching the locking point {-s_lock:.3f}; error of gamma(xi) {eg:.1e}  {'OK' if obs else 'FAIL'}")
    else:
        gref = o.gamma(sc)
        eg = np.abs(gc / gref - 1).max()
        gmax_ref = o.gamma(np.linspace(s[0], sc[-1], 200001)).max()
        turned = (gc.max() > gc[-1] * 1.005 and gc.argmax() < len(gc) - 5 and abs(gc.max() / gmax_ref - 1) < 0.01
                  and eg < 0.01)             # past the maximum of psi the particle loses energy: it slips on
        print(f"  {beam}: gamma_0 = {g[0]:.3f}, D_0 = {o.D0:.3e} > threshold {Dc:.3e}: not trapped. QUARZ: gamma rises "
              f"to {gc.max():.2f} (predicted {gmax_ref:.2f}) and falls again to {gc[-1]:.2f} before the particle leaves "
              f"the box; error of gamma(xi) {eg:.1e}  {'OK' if turned else 'FAIL'}")

if mode == "decay":
    gam, n0, kind = float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    tau = sys.argv[7]
    wp = 5.64146e4 * np.sqrt(n0)
    tau = float(tau[:-1]) * wp if tau.endswith("s") else float(tau)
    tmax = float(sys.argv[8]) if len(sys.argv) > 8 else 1e300
    sel = b["t"] <= tmax
    t = b["t"][sel]
    if ZM:
        t = (t - t[0]) / np.sqrt(1 - 1 / gam**2)      # flight time over the distance z
    p = np.exp(-t / (gam * tau))
    if kind == "remove":
        N = b["alive"][0]
        f = b["alive"][sel] / N
        m = (p > 0) & (p < 1)
        z = np.abs(f[m] - p[m]) / np.sqrt(p[m] * (1 - p[m]) / N)
        fit = -t[-1] / (gam * np.log(f[-1])) / tau
        err = np.sqrt((1 - p[-1]) / (N * p[-1])) / abs(np.log(p[-1]))
        print(f"  {beam}: gamma = {gam:g}, gamma tau = {gam * tau:.2f} / omega_p; after t = {t[-1]:.1f}: {int(N * f[-1])} of "
              f"{int(N)} macro-particles survive, exp(-t / (gamma tau)) N = {N * p[-1]:.1f}; lifetime from the run / tau = "
              f"{fit:.4f} (statistical error {err:.4f}); largest deviation on the way {z.max():.2f} sigma  "
              f"{'OK' if z.max() < 4 else 'FAIL'} [verdict]")
    else:
        f = b["npart"][sel] / b["npart"][0]
        print(f"  {beam}: gamma = {gam:g}, gamma tau = {gam * tau:.2f} / omega_p; weights after t = {t[-1]:.1f}: "
              f"{f[-1]:.6f} of the initial charge, exp(-t / (gamma tau)) = {p[-1]:.6f}; max rel. error on the way "
              f"{np.abs(f / p - 1).max():.1e}")
