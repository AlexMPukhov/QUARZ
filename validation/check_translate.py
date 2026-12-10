"""Azimuthal modes m = 0 .. M in the nonlinear regime: a driver displaced by d from the axis in a uniform plasma
must give the axisymmetric solution of the centred driver translated by d (translation invariance; the wall at R
is far away). The sum over the modes of the displaced run is compared with the translated centred (m = 0) run
on a polar mesh (r, theta) for every slice in [xi0, xi1] and r < rmax:
   scalars psi, E_z;  W_perp = E_perp + z x B_perp = -grad psi (x, y);  B_perp (x, y) (the B+ solve with the chi_m
   coupling);  n_e (noisy: particles)
usage: python check_translate.py ref_dir shift_dir d rmax xi0 xi1 [label]
Prints the relative L2 error of each quantity (the error of the truncation at M and of the discretisation)."""
import sys
import numpy as np
sys.path.insert(0, "../tools")
from quarz_read import read_fields, at_angle

ref = read_fields(sys.argv[1] + "/fields_000000.bin")
sh = read_fields(sys.argv[2] + "/fields_000000.bin")
d, rmax, x0, x1 = (float(v) for v in sys.argv[3:7])
label = sys.argv[7] if len(sys.argv) > 7 else sys.argv[2]
r, xi = sh["r"], sh["xi"]
kk = (xi >= x0) & (xi <= x1)
jj = r < rmax
th = np.linspace(0, 2 * np.pi, 64, endpoint=False)


def polar(name):
    """displaced run, all modes: array [theta, K, M]"""
    return np.array([at_angle(sh, name, t)[kk][:, jj] for t in th])


def translated(name):
    """centred run at the distance rho = |x - d e_x| of each mesh point, and the angle of x - d e_x"""
    rr = r[jj][None, :]
    out, cs, sn = [], [], []
    for t in th:
        X, Y = rr * np.cos(t) - d, rr * np.sin(t)
        rho = np.hypot(X, Y)
        f = ref[name][kk]
        out.append(np.array([np.interp(rho[0], ref["r"], row) for row in f]))
        cs.append(np.where(rho > 0, X / np.where(rho > 0, rho, 1), 1.0)[0])
        sn.append(np.where(rho > 0, Y / np.where(rho > 0, rho, 1), 0.0)[0])
    return np.array(out), np.array(cs)[:, None, :], np.array(sn)[:, None, :]


ct, st = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
res = {}
for n in ["psi", "ez", "ne"]:
    a, _, _ = translated(n)
    res[n] = (polar(n), a)
# W_perp = (er - bth, eth + br) in polar components; B_perp = (br, bth)
wr, wt = polar("er") - polar("bth"), polar("eth") + polar("br")
br, bt = polar("br"), polar("bth")
w0, cs, sn = translated("er")
w0 = w0 - translated("bth")[0]
b0 = translated("bth")[0]
res["Wx"] = (wr * ct - wt * st, w0 * cs)
res["Wy"] = (wr * st + wt * ct, w0 * sn)
res["Bx"] = (br * ct - bt * st, -b0 * sn)
res["By"] = (br * st + bt * ct, b0 * cs)
# weights of the polar mesh (area elements)
dA = (np.gradient(r)[jj] * r[jj])[None, None, :]
txt = []
for n, (a, b) in res.items():
    e = np.sqrt((((a - b) ** 2) * dA).sum() / ((b ** 2) * dA).sum())
    txt.append(f"{n} {e:.2e}")
print(f"  {label}: L2 rel. errors vs the translated centred solution: " + ", ".join(txt))
