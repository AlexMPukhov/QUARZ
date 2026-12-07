"""Muon decay with products, mu -> e nu nu, and the chain pi -> mu -> e (validation section 32).

Muon rest frame: the electron has p* = x m_mu / 2, x in [0, 1] from the Michel spectrum
    dN/dx = 2 x^2 (3 - 2 x),      cumulative x^3 (2 - x),      <x> = 7/10  (<p*> = (7/20) m_mu = 36.98 MeV/c),
direction isotropic (unpolarized muons), E* = sqrt(p*^2 + m_e^2). In the lab (muon gamma, beta along z):
    E = gamma (E* + beta p* cos th*),      p_z = gamma (p* cos th* + beta E*).
Products with v_z = p_z / E < time.vz_min are removed at birth and counted in decays.txt; for massless electrons
their fraction is (1 - beta)(1 + vz_min) / (2 (1 - vz_min beta)), i.e. (1 - beta) / 2 for vz_min -> 0.
The reference distributions are computed here by quadrature over (x, cos th*), independently of the code.

usage:
  muon_decay_check.py michel  OUT MUON ELECTRON GAMMA TAU VZMIN       TAU: proper lifetime of the muons in 1/omega_p
  muon_decay_check.py bateman OUT PION MUON ELECTRON GAMMA_PI N0_CM3 TAU_MU VZMIN   populations of the chain
  muon_decay_check.py off     OUT_ON OUT_OFF BEAM [BEAM ...]          decay_products = off: the same parents decay
QUARZ_ZSTEP=1: the run has time.variable = z (the log column t is the plane position z).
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
M_E, M_MU, M_PI, TAU_PI = 0.51099895, 105.6583755, 139.57039, 2.6033e-8      # MeV, MeV, MeV, s (PDG)
mode = sys.argv[1]


def read_decays(fn):
    """decays.txt -> dict beam -> columns (per step); see the header of the file"""
    cols = ["step", "t", "n_made", "q_made", "n_slow", "q_slow", "n_box", "q_box", "n_gone", "q_gone"]
    data = {}
    if os.path.exists(fn):
        for line in open(fn):
            if not line.startswith("#"):
                p = line.split()
                data.setdefault(p[0], []).append([float(x) for x in p[1:]])
    return {k: dict(zip(cols, np.array(v).T)) for k, v in data.items()}


def cum_before(dec, key, steps):
    """sum of the per-step column over the pushes done before each output step"""
    c = np.concatenate(([0.0], np.cumsum(dec[key])))
    return c[np.searchsorted(dec["step"], steps, side="left")]


def lab_reference(gam, vzmin, nx=1500, nc=1500):
    """boosted Michel distribution: (sorted lab energies, cumulative probability of the kept ones, removed fraction)"""
    bet = np.sqrt(1 - 1 / gam**2)
    x = (np.arange(nx) + 0.5) / nx
    c = (np.arange(nc) + 0.5) / nc * 2 - 1
    w = (2 * x**2 * (3 - 2 * x) / nx)[:, None] * np.full(nc, 1.0 / nc)[None, :]
    ps = (x * M_MU / 2)[:, None]
    Es = np.sqrt(ps**2 + M_E**2)
    E = gam * (Es + bet * ps * c[None, :])
    pz = gam * (ps * c[None, :] + bet * Es)
    keep = pz > vzmin * E
    f_slow = w[~keep].sum()
    o = np.argsort(E[keep])
    return E[keep][o], np.cumsum(w[keep][o]) / w[keep].sum(), f_slow


def ks(sample, F):
    """Kolmogorov-Smirnov distance of a sample from the cumulative values F(sample) (sorted sample)"""
    n = len(sample)
    i = np.arange(1, n + 1)
    D = max(np.max(i / n - F), np.max(F - (i - 1) / n))
    return D * np.sqrt(n), stats.kstwobign.sf(D * np.sqrt(n))


if mode == "michel":
    out, muon, elec = sys.argv[2:5]
    gam, tau, vzmin = float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
    bet = np.sqrt(1 - 1 / gam**2)
    T = gam * tau * (bet if ZM else 1.0)
    log = read_beamlog(out + "/beams.txt")
    P, D = log[muon], log[elec]
    dec = read_decays(out + "/decays.txt")[muon]
    N0 = P["alive"][0]
    t = P["t"] - P["t"][0]
    fn = sorted(glob.glob(f"{out}/beam_{elec}_*.bin"))[-1]
    b = read_beam(fn)
    n = len(b["w"])
    E = np.sqrt(1 + b["px"]**2 + b["py"]**2 + b["pz"]**2) * M_E
    pz = b["pz"] * M_E
    Eref, Fref, f_slow = lab_reference(gam, vzmin)
    o = np.argsort(E)
    d_lab, p_lab = ks(E[o], np.interp(E[o], Eref, Fref))
    Emax = gam * (np.hypot(M_MU / 2, M_E) + bet * M_MU / 2)
    ok = p_lab > 1e-3 and E.max() <= Emax * (1 + 1e-12)
    print(f"  {n} electrons at {TN} = {t[-1]:.0f}: lab energy against the boosted Michel distribution"
          f"{'' if vzmin <= -1 else f' (v_z > {vzmin:g})'}: Kolmogorov-Smirnov D sqrt(N) = {d_lab:.2f}; mean {E.mean():.3f} MeV "
          f"(reference {np.sum(np.diff(np.concatenate(([0.0], Fref))) * Eref):.3f}), largest {E.max():.2f} MeV "
          f"(limit gamma (E*_max + beta p*_max) = {Emax:.2f})  {'OK' if ok else 'FAIL'} [verdict]")
    if vzmin <= -1:
        # all electrons are kept: back to the muon rest frame
        Es = gam * (E - bet * pz)
        psz = gam * (pz - bet * E)
        ps = np.sqrt(np.maximum(Es**2 - M_E**2, 0.0))
        x = np.sort(2 * ps / M_MU)
        d_x, p_x = ks(x, x**3 * (2 - x))
        cth = np.sort(np.clip(psz / ps, -1, 1))
        d_c, p_c = ks(cth, (cth + 1) / 2)
        sm = np.sqrt((8 / 15 - 0.49) / n) * M_MU / 2           # <x^2> = 8/15, <x> = 7/10
        ok = p_x > 1e-3 and p_c > 1e-3 and abs(ps.mean() - 0.35 * M_MU) < 4 * sm and x[-1] <= 1 + 1e-9
        print(f"  muon rest frame: Michel spectrum x^3 (2 - x): D sqrt(N) = {d_x:.2f}; mean momentum {ps.mean():.3f} MeV/c "
              f"((7/20) m_mu = {0.35 * M_MU:.3f}, statistical error {sm:.3f}); largest x = {x[-1]:.5f}; isotropy (cos th* flat): "
              f"D sqrt(N) = {d_c:.2f}  {'OK' if ok else 'FAIL'} [verdict]")
    # numbers: all decays, the removed products, the balance of macro-particles and charge
    made, slow, box, gone = [cum_before(dec, k, P["step"]) for k in ("n_made", "n_slow", "n_box", "n_gone")]
    ndec = made + slow + box + gone
    p = -np.expm1(-t / T)
    m = (p > 0) & (p < 1)
    z = np.abs(ndec[m] - N0 * p[m]) / np.sqrt(N0 * p[m] * (1 - p[m]))
    fs = slow[-1] / ndec[-1]
    sf = np.sqrt(max(f_slow * (1 - f_slow), 1e-300) / ndec[-1])
    bal = P["alive"] + ndec
    qd = np.abs(P["charge"] + D["charge"] + cum_before(dec, "q_slow", P["step"]) + cum_before(dec, "q_box", P["step"])
                - P["charge"][0]).max() / abs(P["charge"][0])
    ok = z.max() < 4 and np.all(bal == N0) and np.all(D["alive"] == made) and qd < 2e-9 \
        and (abs(fs - f_slow) < 4 * sf + 1e-12)
    print(f"  decays at {TN} = {t[-1]:.0f}: {int(ndec[-1])} of {int(N0)} muons, N (1 - exp(-{TN} / ({'beta ' if ZM else ''}gamma tau))) "
          f"= {N0 * p[-1]:.1f} (largest deviation on the way {z.max():.2f} sigma); electrons made {int(made[-1])}, removed "
          f"below v_z = {vzmin:g}: {int(slow[-1])} = {fs:.5f} of the decays (expected {f_slow:.5f} +- {sf:.5f}); left the "
          f"box at birth {int(box[-1])}; muons + decays = {int(bal.min())} ... {int(bal.max())}; electrons in the beam = made; "
          f"charge of muons + electrons + removed constant to {qd:.0e}  {'OK' if ok else 'FAIL'} [verdict]")

if mode == "bateman":
    out, pion, muon, elec = sys.argv[2:6]
    gam, n0, tau_mu, vzmin = float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8]), float(sys.argv[9])
    bet = np.sqrt(1 - 1 / gam**2)
    ps = (M_PI**2 - M_MU**2) / (2 * M_PI)
    Es = (M_PI**2 + M_MU**2) / (2 * M_PI)
    T = gam * TAU_PI * 5.64146e4 * np.sqrt(n0) * (bet if ZM else 1.0)
    log = read_beamlog(out + "/beams.txt")
    P, D, El = log[pion], log[muon], log[elec]
    dall = read_decays(out + "/decays.txt")
    dp, dm = dall[pion], dall[muon]
    N0 = P["alive"][0]
    t = P["t"] - P["t"][0]
    te = t[-1]
    # muons of the pion decay: cos th* flat; decays of these muons up to t (as decay_products_check.py chain)
    c = (np.arange(2000) + 0.5) / 1000 - 1
    gm = gam * (Es + bet * ps * c) / M_MU
    uz = gam * (ps * c + bet * Es) / M_MU
    rate = 1 / (tau_mu * (uz if ZM else gm))
    tb = (np.arange(2000) + 0.5) * te / 2000
    wb = np.exp(-tb / T) / T * te / 2000
    per_c = N0 * np.sum(wb[:, None] * -np.expm1(-(te - tb)[:, None] * rate[None, :]), axis=0) / len(c)   # decays per c
    exp_dec = per_c.sum()
    # fraction of slow electrons against the muon gamma (the muon direction is within 58 mrad of z)
    gg = np.linspace(gm.min(), gm.max(), 25)
    ff = np.array([lab_reference(g, vzmin, 400, 400)[2] for g in gg])
    f_slow = np.sum(per_c * np.interp(gm, gg, ff)) / exp_dec
    # row of the muon beam: all muon decays by outcome, including those in the step of the muon's birth (these happen
    # in the push of the pion beam, whose row counts them as n_gone)
    made, slow, box = [cum_before(dm, k, P["step"]) for k in ("n_made", "n_slow", "n_box")]
    birth = cum_before(dp, "n_gone", P["step"])
    lostp = cum_before(dp, "n_slow", P["step"]) + cum_before(dp, "n_box", P["step"])
    ndec = made + slow + box
    # decayed muons from the beam log alone: pions that became muons minus the muons still there
    dec_log = N0 - P["alive"] - lostp - D["alive"]
    bal = P["alive"] + D["alive"] + ndec + lostp
    # charge: pions + muons + electrons made + removed products = initial charge, at every step
    qsum = P["charge"] + D["charge"] + sum(cum_before(dm, k, P["step"]) for k in ("q_made", "q_slow", "q_box")) \
        + cum_before(dp, "q_slow", P["step"]) + cum_before(dp, "q_box", P["step"])
    qd = np.abs(qsum - P["charge"][0]).max() / abs(P["charge"][0])
    # the electrons made up to the end, minus those still in the beam, have left the box later (never more than made)
    npi = N0 * np.exp(-te / T)
    nmu = N0 - npi - exp_dec
    fs = slow[-1] / ndec[-1]
    sf = np.sqrt(f_slow * (1 - f_slow) / ndec[-1])
    pall = -np.expm1(-t / T)
    mm = (pall > 0) & (pall < 1)
    zpi = (np.abs(N0 - P["alive"][mm] - N0 * pall[mm]) / np.sqrt(N0 * pall[mm] * (1 - pall[mm]))).max()
    exact = np.all(made + slow + box == dec_log)
    ok = abs(P["alive"][-1] - npi) < 4 * np.sqrt(npi * (1 - npi / N0)) and abs(ndec[-1] - exp_dec) < 4 * np.sqrt(exp_dec) \
        and np.all(bal == N0) and abs(fs - f_slow) < 4 * sf and np.all(El["alive"] <= made) and exact and qd < 2e-9 \
        and zpi < 4 and birth[-1] > 0
    print(f"  populations at {TN} = {te:.0f} (run / expected): pions {int(P['alive'][-1])} / {npi:.1f} (survival curve: largest "
          f"deviation on the way {zpi:.2f} sigma), muons {int(D['alive'][-1])} / {nmu:.1f}, muon decays {int(ndec[-1])} / {exp_dec:.1f}"
          f"  {'OK' if ok else 'FAIL'} [verdict]")
    print(f"  every decayed muon gives its electron: decayed muons (pions gone - muons left, from beams.txt) {int(dec_log[-1])} = "
          f"electrons made {int(made[-1])} + removed below v_z = {vzmin:g}: {int(slow[-1])} + born outside the box {int(box[-1])}, "
          f"at every step: {'yes' if exact else 'NO'}; {int(birth[-1])} of these muons decayed in the step of their birth; "
          f"removed fraction {fs:.4f} (expected {f_slow:.4f} +- {sf:.4f}); electrons still in the box {int(El['alive'][-1])}; "
          f"charge of pions + muons + electrons made + removed constant to {qd:.0e}  {'OK' if ok else 'FAIL'} [verdict]")

if mode == "off":
    on, off = sys.argv[2], sys.argv[3]
    A, B = read_beamlog(on + "/beams.txt"), read_beamlog(off + "/beams.txt")
    same = all(len(A[b]["alive"]) == len(B[b]["alive"]) and np.all(A[b]["alive"] == B[b]["alive"]) for b in sys.argv[4:])
    extra = sorted(set(B) - set(sys.argv[4:]))
    nodec = not os.path.exists(off + "/decays.txt")
    ok = same and not extra and nodec
    left = ", ".join("%s: %d left" % (b, B[b]["alive"][-1]) for b in sys.argv[4:])
    print(f"  decay_products = off: the same macro-particles of {', '.join(sys.argv[4:])} decay at every step as with products "
          f"({left}): {'yes' if same else 'NO'}; product beams in the "
          f"run: {', '.join(extra) if extra else 'none'}; decays.txt: {'none' if nodec else 'written'}  {'OK' if ok else 'FAIL'} [verdict]")
