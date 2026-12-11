"""Independent reference for hosing in the linear regime: a Cartesian 3D quasi-static model with a linear cold
plasma fluid, written for the QUARZ validation (shares no code with QUARZ).

Model (normalized units of QUARZ: omega_p, c/omega_p, n0; s = -xi = distance behind the box head):
   d^2 dn / ds^2 + dn = rho_b                (linear plasma response, every (x, y) column)
   (lap_perp - 1) psi = dn,  (lap_perp - 1) psi_s = d dn / ds     (FFT, periodic box of half width Lb)
   beam electron (charge -1): dp_perp / dt = grad_perp psi,  dp_z / dt = -E_z = -psi_s,  d x_perp / dt = p_perp / gamma
The plasma response of a slice is integrated exactly for a source constant over the slice (rotation of
(dn, dn')); beam particles deposit with CIC in (x, y) and NGP in xi; xi of a particle is fixed (gamma >> 1);
time stepping is leapfrog. The beam self-field (~ 1/gamma^2) is neglected, as in QUARZ.

usage:
   python hose_linear.py gen  beam.bin  [n_b sigma_r sigma_xi xi0 xi_min slope gamma emit_n npart seed quiet]
          (defaults 0.02 0.5 4 -12 -24 0.002 1000 0.5 400000 7: emittance near the match to the beam's own
          neutralization focusing, so that the beam does not pinch)
          -> particle file (native QUARZ dump) for QUARZ (driver.profile = file) and for this model
   python hose_linear.py run  beam.bin out.npz  dt steps every [dx half_width dxi]
          -> centroid x_c(xi bins) and rms radius at t = 0, every, 2 every, ...
   python hose_linear.py cmp  out.npz quarz_dir label [beam_name]
          -> compares x_c(xi, t) of the QUARZ beam dumps with this model
"""
import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from quarz_read import write_dump, read_beam

NBIN = 48


def bins_of(xi, w, x, lo, hi, y=None):
    """weighted centroid of x (and rms of y if given) in NBIN equal xi bins on [lo, hi]"""
    b = np.clip(((xi - lo) / (hi - lo) * NBIN).astype(int), 0, NBIN - 1)
    sw = np.bincount(b, w, NBIN)
    xc = np.bincount(b, w * x, NBIN) / np.where(sw > 0, sw, 1)
    if y is None:
        return xc, sw
    return xc, sw, np.sqrt(np.bincount(b, w * y * y, NBIN) / np.where(sw > 0, sw, 1))


def gen(fn, nb=0.02, sr=0.5, sx=4.0, xi0=-12.0, ximin=-24.0, slope=0.002, gamma=1000.0, emit=0.5, n=400000, seed=7,
        quiet=0):
    rng = np.random.default_rng(seed)
    NR = 8                                       # rotated copies (quiet start in the modes m = 1 .. 7)
    su = emit / sr                               # rms of p_perp (normalized emittance = sigma_r * sigma_p)
    if quiet:
        # quasi-random (scrambled Sobol) sampling: for an offset beam the copies are rotated about the slice centre,
        # so the radial noise of the slices enters the mode m = 1 about the axis; Sobol makes it ~ 1/N
        from scipy.stats import qmc, truncnorm, norm
        q = 1 << int(np.ceil(np.log2(max(n // NR, 2))))
        u = np.clip(qmc.Sobol(d=5, scramble=True, seed=seed).random(q), 1e-12, 1 - 1e-12)
        xi = truncnorm.ppf(u[:, 0], (ximin - xi0) / sx, -xi0 / sx, loc=xi0, scale=sx)
        rr, ph = sr * np.sqrt(-2 * np.log(u[:, 1])), 2 * np.pi * u[:, 2]   # 2D Gaussian in polar form
        dx, dy = rr * np.cos(ph), rr * np.sin(ph)
        rp, pp = su * np.sqrt(-2 * np.log(u[:, 3])), 2 * np.pi * u[:, 4]
        ux, uy = rp * np.cos(pp), rp * np.sin(pp)
    else:
        q = n // NR
        # xi: Gaussian truncated to [ximin, 0]
        xi = np.empty(0)
        while xi.size < q:
            t = rng.normal(xi0, sx, 2 * q)
            xi = np.concatenate([xi, t[(t > ximin) & (t < 0)]])
        xi = xi[:q]
        dx, dy = rng.normal(0, sr, q), rng.normal(0, sr, q)
        ux, uy = rng.normal(0, su, q), rng.normal(0, su, q)
    xc = slope * (xi - xi0)                      # centroid tilt (seed); xi = z - t, head at xi = 0
    # NR copies rotated about the slice centroid (positions and momenta by 2 pi k / NR): no sampling noise in the
    # modes m = 1 .. NR - 1 (a mirror alone would leave the full m = 2 noise, seen by QUARZ with M >= 2 only)
    a = 2 * np.pi * np.arange(NR)[:, None] / NR
    c, s = np.cos(a), np.sin(a)
    X = (xc + c * dx - s * dy).ravel()
    Y = (s * dx + c * dy).ravel()
    PX = (c * ux - s * uy).ravel()
    PY = (s * ux + c * uy).ravel()
    XI = np.tile(xi, NR)
    PZ = np.full(NR * q, np.sqrt(gamma ** 2 - 1.0))
    # weight in n0 (c/omega_p)^3: total number = n_b (2 pi sr^2) Int f(xi) dxi over the box
    from math import erf
    tot = nb * 2 * np.pi * sr ** 2 * sx * np.sqrt(np.pi / 2) * (erf(-xi0 / (np.sqrt(2) * sx)) - erf((ximin - xi0) / (np.sqrt(2) * sx)))
    W = np.full(NR * q, tot / (NR * q))
    write_dump(fn, np.column_stack([X, Y, PX, PY, PZ, XI, W]))
    print(f"wrote {fn}: {NR * q} particles, total weight {tot:.4e}")


def run(fn, out, dt, steps, every, dx=0.05, L=6.0, dxi=0.05):
    a = read_beam(fn)
    x, y, px, py, pz, xi, w = (a[k].copy() for k in ["x", "y", "px", "py", "pz", "xi", "w"])
    lo = xi.min() - 1e-9
    n = int(round(2 * L / dx))
    kx = 2 * np.pi * np.fft.fftfreq(n, dx)
    ky = 2 * np.pi * np.fft.rfftfreq(n, dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    inv = -1.0 / (KX ** 2 + KY ** 2 + 1.0)
    s = -xi
    ks = np.floor(s / dxi).astype(int)                 # slice of every particle, s in [k dxi, (k+1) dxi)
    nsl = ks.max() + 1
    order = np.argsort(ks, kind="stable")
    cuts = np.searchsorted(ks[order], np.arange(nsl + 1))
    h = dxi
    ch, sh, c2, s2 = np.cos(h), np.sin(h), np.cos(h / 2), np.sin(h / 2)
    res = {"t": [], "xc": [], "w": [], "sy": []}
    lo, hi = -nsl * dxi, 0.0
    def diag(t):
        xc, sw, sy = bins_of(xi, w, x, lo, hi, y)
        res["t"].append(t); res["xc"].append(xc); res["w"].append(sw); res["sy"].append(sy)
    def cic(xp, yp):
        fx = (xp + L) / dx; fy = (yp + L) / dx
        i = np.floor(fx).astype(int); j = np.floor(fy).astype(int)
        tx, ty = fx - i, fy - j
        return i % n, j % n, (i + 1) % n, (j + 1) % n, tx, ty
    def forces():
        D = np.zeros((n, n)); Dp = np.zeros((n, n))   # dn, d dn/ds at the slice edge s = k dxi
        Fx = np.zeros_like(x); Fy = np.zeros_like(x); Fz = np.zeros_like(x)
        for k in range(nsl):
            idx = order[cuts[k]:cuts[k + 1]]
            rho = np.zeros((n, n))
            if idx.size:
                i0, j0, i1, j1, tx, ty = cic(x[idx], y[idx])
                q = -w[idx] / (dx * dx * dxi)          # electron beam
                for ii, jj, ww in ((i0, j0, (1 - tx) * (1 - ty)), (i1, j0, tx * (1 - ty)),
                                   (i0, j1, (1 - tx) * ty), (i1, j1, tx * ty)):
                    rho += np.bincount((ii * n + jj), q * ww, n * n).reshape(n, n)
            # centre of the slice: half rotation with the constant source rho
            Dc = (D - rho) * c2 + Dp * s2 + rho
            Dpc = -(D - rho) * s2 + Dp * c2
            if idx.size:
                Ph = np.fft.rfft2(Dc) * inv
                Psh = np.fft.rfft2(Dpc) * inv
                gx = np.fft.irfft2(1j * KX * Ph, s=(n, n))
                gy = np.fft.irfft2(1j * KY * Ph, s=(n, n))
                ps = np.fft.irfft2(Psh, s=(n, n))
                for ii, jj, ww in ((i0, j0, (1 - tx) * (1 - ty)), (i1, j0, tx * (1 - ty)),
                                   (i0, j1, (1 - tx) * ty), (i1, j1, tx * ty)):
                    Fx[idx] += ww * gx[ii, jj]
                    Fy[idx] += ww * gy[ii, jj]
                    Fz[idx] -= ww * ps[ii, jj]
            D, Dp = (D - rho) * ch + Dp * sh + rho, -(D - rho) * sh + Dp * ch
        return Fx, Fy, Fz
    diag(0.0)
    Fx, Fy, Fz = forces()
    px += 0.5 * dt * Fx; py += 0.5 * dt * Fy; pz += 0.5 * dt * Fz     # p at t + dt/2
    for it in range(1, steps + 1):
        g = np.sqrt(1 + px ** 2 + py ** 2 + pz ** 2)
        x += dt * px / g; y += dt * py / g
        Fx, Fy, Fz = forces()
        if it % every == 0:
            diag(it * dt)
            print(f"t = {it * dt:g}: max |x_c| = {np.abs(res['xc'][-1]).max():.4e}", flush=True)
        f = 0.5 if it == steps else 1.0
        px += f * dt * Fx; py += f * dt * Fy; pz += f * dt * Fz
    np.savez(out, t=np.array(res["t"]), xc=np.array(res["xc"]), w=np.array(res["w"]), sy=np.array(res["sy"]), lo=lo, hi=hi)


def cmp(ref, qdir, label, name="driver"):
    R = np.load(ref)
    lo, hi = float(R["lo"]), float(R["hi"])
    files = sorted(f for f in os.listdir(qdir) if f.startswith(f"beam_{name}_") and f.endswith(".bin"))
    # QUARZ dump step -> time: from the step numbers and the first nonzero reference time
    steps = [int(f[len(f"beam_{name}_"):-4]) for f in files]
    dtq = None
    rows = []
    worst = 0.0
    for f, st in zip(files, steps):
        a = read_beam(os.path.join(qdir, f))
        xc, sw, sy = bins_of(a["xi"], a["w"], a["x"], lo, hi, a["y"])
        rows.append((st, xc, sw, sy))
    # times of the reference are multiples of every * dt; match by order
    nmatch = min(len(rows), len(R["t"]))
    print(f"{label}:  t   max|x_c| QUARZ / linear 3D   L2 rel. diff x_c(xi)   max rel. diff sigma_y(xi)   growth")
    good = R["w"][0] > 0.02 * R["w"][0].max()
    x00 = np.abs(R["xc"][0][good]).max()
    for i in range(nmatch):
        xq, xr = rows[i][1][good], R["xc"][i][good]
        e = np.sqrt(((xq - xr) ** 2).sum() / (xr ** 2).sum())
        es = np.abs(rows[i][3][good] / R["sy"][i][good] - 1).max()
        worst = max(worst, e) if i > 0 else worst
        print(f"   {R['t'][i]:7.0f}   {np.abs(xq).max():.4e} / {np.abs(xr).max():.4e}   {e:.3e}   {es:.3e}   "
              f"{np.abs(xr).max() / x00:8.2f}")
    print(f"   worst L2 rel. diff (t > 0): {worst:.3e}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "gen":
        args = [float(v) for v in sys.argv[3:]]
        if len(args) >= 9: args[8] = int(args[8])
        if len(args) >= 10: args[9] = int(args[9])
        if len(args) >= 11: args[10] = int(args[10])
        gen(sys.argv[2], *args)
    elif mode == "run":
        dt, steps, every = float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        extra = [float(v) for v in sys.argv[7:]]
        run(sys.argv[2], sys.argv[3], dt, steps, every, *extra)
    elif mode == "cmp":
        cmp(sys.argv[2], sys.argv[3], sys.argv[4], *(sys.argv[5:6]))
