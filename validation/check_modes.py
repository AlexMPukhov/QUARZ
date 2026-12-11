"""Azimuthal modes m = 0 .. m_max: linear wake of a displaced Gaussian driver against the Green's function of
each mode in a conducting cylinder of radius R (Dirichlet psi(R) = 0).

The driver rho_b = -n_b exp(-|x_perp - c|^2 / 2 s_r^2) f(xi), centre c = d (cos phi, sin phi), has the modes
   rho_b = rho_0 + sum_m [rho_cm cos(m th) + rho_sm sin(m th)],
   rho_0 = -n_b f e^{-(r^2+d^2)/2s^2} I_0(z),  rho_cm + i rho_sm = -2 n_b f e^{-(r^2+d^2)/2s^2} I_m(z) e^{i m phi},
   z = r d / s^2.
Linear response, mode by mode (s = -xi = distance behind the head):
   dn_m(r, s) = Int_0^s sin(s - s') rho_m(r, s') ds',   (L_m - 1) psi_m = dn_m,  L_m = (1/r) d_r r d_r - m^2/r^2
   psi_m = -Int r' dr' G_m(r, r') dn_m(r'),  G_m = I_m(r<) [K_m(r>) - K_m(R) I_m(r>) / I_m(R)]
   E_z = -d psi/dxi,  W_r = E_r - B_th = -d psi/dr,  W_th = E_th + B_r = -(1/r) d psi/dth
usage: python check_modes.py out_dir label d phi_deg [m_max_check]
Prints the relative L2 error (r < 3 s_r + d, all xi) of psi, E_z, W_r, W_th per mode and per cos/sin part."""
import sys
import numpy as np
from scipy.special import ive, kve
sys.path.insert(0, "../tools")
from quarz_read import read_fields, mode_name

d_out, label = sys.argv[1], sys.argv[2]
dd, phi = float(sys.argv[3]), np.radians(float(sys.argv[4]))
F = read_fields(d_out + "/fields_000000.bin")
r, s = F["r"], -F["xi"]
M = F["m_max"] if len(sys.argv) < 6 else int(sys.argv[5])
nb, sr, sx, x0, R = 0.001, 0.5, 1.0, 4.0, r[-1]   # validation/modes.in: driver at xi = -4

rq = np.linspace(0, R, 8001)
wq = np.full_like(rq, rq[1] - rq[0]); wq[0] *= 0.5; wq[-1] *= 0.5
# longitudinal Green integrals over the beam inside the box (s >= 0), no cut
xg = np.linspace(0.0, x0 + 8 * sx, 6001); dxg = xg[1] - xg[0]
fg = np.exp(-(xg - x0) ** 2 / (2 * sx ** 2))
conv = lambda fun: np.array([np.sum(np.where(xg <= x, fun(x - xg), 0) * fg) * dxg for x in s])
S, C = conv(np.sin), conv(np.cos)          # dn ~ rho * S,  d dn / ds ~ rho * C


def green(m, ra, rb):
    rl, rg = np.minimum(ra, rb), np.maximum(ra, rb)
    with np.errstate(invalid="ignore", over="ignore"):   # r = 0: I_m(0) K_m(0) -> 0 * inf, set to 0 below
        t1 = ive(m, rl) * kve(m, rg) * np.exp(rl - rg)
        t2 = ive(m, rl) * ive(m, rg) * kve(m, R) / ive(m, R) * np.exp(rl + rg - 2 * R)
    return np.nan_to_num(t1 - t2, nan=0.0, posinf=0.0)


zq = rq * dd / sr ** 2
env = np.exp(-(rq - dd) ** 2 / (2 * sr ** 2))      # e^{-(r^2+d^2)/2s^2} e^{z} ; times ive = e^{-z} I_m
rmask = (r > 0.02) & (r < 3 * sr + dd)
orr = np.where(r > 0, 1 / np.where(r > 0, r, 1), 0)
l2 = lambda a, b: np.sqrt(((a - b)[:, rmask] ** 2).sum() / max((b[:, rmask] ** 2).sum(), 1e-300))
worst = 0.0
print(f"{label}: d = {dd}, phi = {np.degrees(phi):.0f} deg, m_max = {F['m_max']}")
for m in range(0, M + 1):
    rad = -nb * env * ive(m, zq) * (1 if m == 0 else 2)
    G = green(m, r[:, None], rq[None, :]) * (rq * wq)[None, :]
    P = -G @ rad                                   # psi_m(r) per unit S(s), amplitude of e^{i m (th - phi)}
    dP = np.gradient(P, r)
    parts = [("", 1.0)] if m == 0 else [("c", np.cos(m * phi)), ("s", np.sin(m * phi))]
    for sfx, w in parts:
        if abs(w) < 1e-12:
            continue
        nm = (lambda b: b) if m == 0 else (lambda b: mode_name(b, m, sfx == "s"))
        psi_ref = w * np.outer(S, P)
        ez_ref = w * np.outer(C, P)
        wr_ref = -w * np.outer(S, dP)
        # W_th = -(1/r) d/dth: cos part <- -m * psi_s / r, sin part <- m * psi_c / r
        wth_ref = None if m == 0 else \
            (-m * np.sin(m * phi) if sfx == "c" else m * np.cos(m * phi)) * np.outer(S, P * orr)
        e = [l2(F[nm("psi")], psi_ref), l2(F[nm("ez")], ez_ref), l2(F[nm("er")] - F[nm("bth")], wr_ref)]
        txt = f"psi {e[0]:.2e}  Ez {e[1]:.2e}  Wr {e[2]:.2e}"
        if wth_ref is not None:
            e.append(l2(F[nm("eth")] + F[nm("br")], wth_ref))
            txt += f"  Wth {e[3]:.2e}"
        amp = np.abs(psi_ref).max()
        print(f"  m = {m} {sfx or ' '}  max|psi| {amp:.2e}   L2 rel. err: {txt}")
        worst = max(worst, max(e))
print(f"  worst {worst:.2e}")
