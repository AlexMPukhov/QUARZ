"""Pion decay with products, pi -> mu nu (validation section 32): the muons of a mono-energetic, point-like pion
bunch in a field-free plasma against the kinematics of the two-body decay.

Pion rest frame: the muon has p* = (m_pi^2 - m_mu^2) / (2 m_pi) = 29.792 MeV/c, E* = (m_pi^2 + m_mu^2) / (2 m_pi),
direction isotropic. In the lab (pion gamma, beta):
    E = gamma (E* + beta p* cos th*)        flat between gamma (E* - beta p*) and gamma (E* + beta p*)
    p_perp = p* sin th* <= p*,              sin th_max = p* / (m_mu beta gamma)   (largest lab angle, beta > beta*)
A pion decays at the time t_b with the density exp(-t_b / T) / T, T = gamma tau_pi; the muon then flies straight:
    r = v_perp (t - t_b),     xi = xi_0 - (1 - beta) t_b - (1 - v_z) (t - t_b).
With steps along z (QUARZ_ZSTEP=1; the log column t is the plane position z) the same with z_b, T = beta gamma tau_pi,
    r = (p_perp / p_z) (z - z_b),     xi = xi_0 - (1/beta - 1) z_b - (1/v_z - 1) (z - z_b).

usage:
  decay_products_check.py spectrum OUT PION MUON GAMMA N0_CM3 XI0     spectrum, angles, birth points, numbers (stable muons)
  decay_products_check.py chain    OUT PION MUON GAMMA N0_CM3 TAU_MU  muons lost by their own decay (TAU_MU in 1/omega_p)
"""
import glob
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, "../tools")
from quarz_read import read_beam, read_beamlog  # noqa: E402

ZM = os.environ.get("QUARZ_ZSTEP", "0") == "1"
TN = "z" if ZM else "t"
M_PI, M_MU, TAU_PI = 139.57039, 105.6583755, 2.6033e-8      # MeV, MeV, s (PDG)
mode, out, pion, muon = sys.argv[1:5]
gam, n0 = float(sys.argv[5]), float(sys.argv[6])
bet = np.sqrt(1 - 1 / gam**2)
ps = (M_PI**2 - M_MU**2) / (2 * M_PI)
Es = (M_PI**2 + M_MU**2) / (2 * M_PI)
T = gam * TAU_PI * 5.64146e4 * np.sqrt(n0) * (bet if ZM else 1.0)     # decay time, or decay length with steps along z
log = read_beamlog(out + "/beams.txt")
P, D = log[pion], log[muon]
N0 = P["alive"][0]
t = P["t"] - P["t"][0]

if mode == "spectrum":
    xi0 = float(sys.argv[7])
    fn = sorted(glob.glob(f"{out}/beam_{muon}_*.bin"))[-1]
    step = int(fn[-10:-4])
    tt = t[P["step"] == step][0]
    b = read_beam(fn)
    n = len(b["w"])
    g = np.sqrt(1 + b["px"]**2 + b["py"]**2 + b["pz"]**2)
    E = g * M_MU
    E1, E2 = gam * (Es - bet * ps), gam * (Es + bet * ps)
    ks = stats.kstest((E - E1) / (E2 - E1), "uniform")
    ok = abs(E.min() - E1) < 2e-3 * (E2 - E1) and abs(E.max() - E2) < 2e-3 * (E2 - E1) and ks.pvalue > 1e-3
    print(f"  {n} muons at {TN} = {tt:.0f}: lab energy {E.min():.3f} ... {E.max():.3f} MeV, two-body kinematics "
          f"gamma (E* -+ beta p*) = {E1:.3f} ... {E2:.3f} MeV; flat spectrum: Kolmogorov-Smirnov D sqrt(N) = "
          f"{ks.statistic * np.sqrt(n):.2f}, mean {E.mean():.3f} (gamma E* = {gam * Es:.3f})  {'OK' if ok else 'FAIL'} [verdict]")
    pp = np.hypot(b["px"], b["py"]) * M_MU
    th = np.arctan2(pp, b["pz"] * M_MU)
    thm = np.arcsin(ps / (M_MU * bet * gam))
    # p_perp^2 = p*^2 (1 - cos^2 th*) with cos th* flat: <p_perp^2> = (2/3) p*^2
    ok = ps * (1 - 1e-6) < pp.max() <= ps * (1 + 1e-12) and thm * (1 - 1e-4) < th.max() <= thm * (1 + 1e-12) \
        and abs(np.mean(pp**2) / ps**2 - 2 / 3) < 4 * np.sqrt(4 / 45 / n)
    print(f"  largest p_perp {pp.max():.4f} MeV/c (p* = {ps:.4f}); largest lab angle {th.max() * 1e3:.4f} mrad "
          f"(asin(p* / (m_mu beta gamma)) = {thm * 1e3:.4f}); <p_perp^2> / p*^2 = {np.mean(pp**2) / ps**2:.4f} (2/3)  "
          f"{'OK' if ok else 'FAIL'} [verdict]")
    # birth points from the straight flight: only muons with a transverse velocity that resolves them
    s = pp > 0.3 * ps
    r = np.hypot(b["x"], b["y"])[s]
    if ZM:
        tb = tt - r * b["pz"][s] * M_MU / pp[s]
        vz = b["pz"][s] / g[s]
        pred = xi0 - (1 / bet - 1) * tb - (1 / vz - 1) * (tt - tb)
    else:
        tb = tt - r * E[s] / pp[s]
        pred = xi0 - (1 - bet) * tb - (1 - b["pz"][s] / g[s]) * (tt - tb)
    res = np.abs(b["xi"][s] - pred).max()
    kb = stats.kstest(np.clip(tb, 0, tt), lambda x: -np.expm1(-x / T) / -np.expm1(-tt / T))
    ok = res < 0.01 and kb.pvalue > 1e-3
    print(f"  birth points from r = v_perp ({TN} - {TN}_b) ({s.sum()} muons with p_perp > 0.3 p*): exponential law with "
          f"{'beta ' if ZM else ''}gamma tau_pi = {T:.2f}: Kolmogorov-Smirnov D sqrt(N) = {kb.statistic * np.sqrt(s.sum()):.2f}; "
          f"xi of the muons vs pion to {TN}_b, muon from there: max deviation {res:.1e} (bunch size 1e-3)  "
          f"{'OK' if ok else 'FAIL'} [verdict]")
    # numbers and charge
    p = -np.expm1(-t / T)
    m = (p > 0) & (p < 1)
    z = np.abs(D["alive"][m] - N0 * p[m]) / np.sqrt(N0 * p[m] * (1 - p[m]))
    tot = P["alive"] + D["alive"]
    q = P["charge"] + D["charge"]
    dq = np.abs(q / q[0] - 1).max()
    ok = z.max() < 4 and np.all(tot == N0) and dq < 2e-9
    print(f"  muons at {TN} = {t[-1]:.0f}: {int(D['alive'][-1])} of {int(N0)} pions, N (1 - exp(-{TN} / ({'beta ' if ZM else ''}"
          f"gamma tau_pi))) = {N0 * p[-1]:.1f}; largest deviation on the way {z.max():.2f} sigma; pions + muons = "
          f"{int(tot.min())} ... {int(tot.max())} macro-particles; charge of both beams constant to {dq:.0e} (print precision of the log)  "
          f"{'OK' if ok else 'FAIL'} [verdict]")

if mode == "chain":
    tau_mu = float(sys.argv[7])
    # expected number of muon decays up to t: births exp(-t_b / T) / T, cos th* flat
    c = (np.arange(4000) + 0.5) / 2000 - 1
    gm = gam * (Es + bet * ps * c) / M_MU
    uz = gam * (ps * c + bet * Es) / M_MU
    rate = 1 / (tau_mu * (uz if ZM else gm))              # per unit z or t
    exp_lost = []
    for te in t:
        tb = (np.arange(2000) + 0.5) * te / 2000
        wb = np.exp(-tb / T) / T * te / 2000
        exp_lost.append(N0 * np.sum(wb[:, None] * -np.expm1(-(te - tb)[:, None] * rate[None, :])) / len(c))
    exp_lost = np.array(exp_lost)
    lost = N0 - (P["alive"] + D["alive"])
    m = exp_lost > 20
    z = np.abs(lost[m] - exp_lost[m]) / np.sqrt(exp_lost[m])
    dq = (P["charge"][0] - P["charge"][-1] - D["charge"][-1]) / P["charge"][0]
    ok = z.max() < 4 and abs(dq - lost[-1] / N0) < 2e-9
    print(f"  muons with the proper lifetime {tau_mu:g} / omega_p: {int(lost[-1])} of {int(N0 - P['alive'][-1])} have decayed "
          f"at {TN} = {t[-1]:.0f}, expected {exp_lost[-1]:.1f}; largest deviation on the way {z.max():.2f} sigma; "
          f"charge lost {dq:.5f} of the initial charge = fraction of decayed muons {lost[-1] / N0:.5f}  {'OK' if ok else 'FAIL'} [verdict]")
