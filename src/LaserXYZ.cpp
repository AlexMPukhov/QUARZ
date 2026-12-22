// Laser envelope in the geometry xyz (grid.geometry = xyz): a^(x, y, xi) held as Fourier modes in y (SlabSolver),
// array a_(local slice, q (N + 1) + j, {Re, Im}). Same scheme in t and xi as Laser::advance_slice,
//     [alpha - (d_xx - k^2 - chi)] X_k = history + 2 (d_xx - k^2 - chi) a^n,   alpha = cd 2/(dt dxi) - 4 i k0/dt,
// where chi(x, y) couples the modes. The operator is complex symmetric: conjugate orthogonal conjugate gradients
// (COCG), preconditioned with the y-average of chi (one complex tridiagonal solve per mode).
#include "Laser.hpp"
#include "Parser.hpp"
#include "Slab.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace quarz {

namespace {
struct C2 { Real re, im; };
KOKKOS_INLINE_FUNCTION C2 mul(C2 a, C2 b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
KOKKOS_INLINE_FUNCTION C2 inv(C2 a) { const Real d = Real(1) / (a.re * a.re + a.im * a.im); return {a.re * d, -a.im * d}; }
KOKKOS_INLINE_FUNCTION C2 divc(C2 a, C2 b) { return mul(a, inv(b)); }
} // namespace

// a^(x, y, xi) = (planar pulse a0tmp(kl, j)) x Y(y):  Y = Gaussian beam of waist laser.wy (0: uniform), or the
// super-Gaussian exp(-|(y - y0)/wy|^y_order), times the optional real function laser.y_profile(y)
void Laser::init_xyz(const Config& cfg, const View3D& a0tmp) {
    const SlabSolver& S = *slab_;
    const int M = grid_.N + 1, KL = box_.nloc, ny = grid_.ny, nq = S.nq();
    const double wy = cfg.get_double("laser.wy"), y0 = cfg.get_double("laser.y0", 0.0), sg = cfg.get_double("laser.y_order", 2.0);
    const double zf = cfg.get_double("laser.focus", 0.0);
    if (wy < 0 || !(sg >= 1)) throw std::runtime_error("laser.wy must be >= 0 (0: uniform in y) and laser.y_order >= 1");
    if (sg != 2.0 && zf != 0) throw std::runtime_error("laser.y_order: a super-Gaussian in y only in its focus (laser.focus = 0)");
    Parser prof;
    const bool has = read_function(cfg, "laser.y_profile", 1, prof, {"y"}, true);
    const double sy = wy > 0 ? -zf / (0.5 * k0_ * wy * wy) : 0.0;
    std::vector<std::complex<double>> Y(ny);
    for (int i = 0; i < ny; ++i) {
        const double y = grid_.y(i), d0 = y - y0, d = d0 - grid_.Ly * std::floor(d0 / grid_.Ly + 0.5);
        std::complex<double> v = 1;
        if (wy > 0) {
            const std::complex<double> g(1.0, sy);
            v = sg == 2.0 ? std::pow(g, -0.5) * std::exp(-d * d / (wy * wy * g)) : std::complex<double>(std::exp(-std::pow(std::abs(d) / wy, sg)));
        }
        if (has) v *= prof(y);
        Y[i] = v;
    }
    // modes of Y (host): the pulse is separable at the start
    const int K = grid_.ky_modes;
    std::vector<std::complex<double>> q(nq);
    for (int k = 0; k <= K; ++k) {
        std::complex<double> c = 0, s = 0;
        for (int i = 0; i < ny; ++i) {
            const double ph = 2 * PI * ((static_cast<long long>(k) * i) % ny) / ny;
            c += Y[i] * std::cos(ph); s += Y[i] * std::sin(ph);
        }
        if (k == 0) q[0] = c / double(ny);
        else { q[2 * k - 1] = 2.0 * c / double(ny); q[2 * k] = 2.0 * s / double(ny); }
    }
    double err = 0, mx = 0;
    for (int i = 0; i < ny; ++i) {
        std::complex<double> v = q[0];
        for (int k = 1; k <= K; ++k) {
            const double ph = 2 * PI * ((static_cast<long long>(k) * i) % ny) / ny;
            v += q[2 * k - 1] * std::cos(ph) + q[2 * k] * std::sin(ph);
        }
        err = std::max(err, std::abs(v - Y[i])); mx = std::max(mx, std::abs(Y[i]));
    }
    auto hi = Kokkos::create_mirror_view_and_copy(HostSpace(), a0tmp);
    auto h = Kokkos::create_mirror_view(a_);
    for (int kl = 0; kl < KL; ++kl)
        for (int n = 0; n < nq; ++n)
            for (int j = 0; j < M; ++j) {
                const std::complex<double> v = q[n] * std::complex<double>(hi(kl, j, 0), hi(kl, j, 1));
                h(kl, n * M + j, 0) = v.real(); h(kl, n * M + j, 1) = v.imag();
            }
    Kokkos::deep_copy(a_, h);
    char b[240];
    if (wy > 0) std::snprintf(b, sizeof(b), "y: exp(-|(y - %g)/%g|^%g)%s; largest error of the %d Fourier modes on the planes: %.1e of the peak",
                              y0, wy, sg, has ? " x laser.y_profile(y)" : "", K, err / mx);
    else std::snprintf(b, sizeof(b), "y: uniform%s; largest error of the %d Fourier modes on the planes: %.1e of the peak",
                       has ? " x laser.y_profile(y)" : "", K, err / mx);
    mode_info_.push_back(b);
    if (err > 1e-2 * mx)
        std::fprintf(stderr, "WARNING: the y profile of the laser is not resolved by grid.ky_modes = %d: error %.1e of the peak\n", K, err / mx);
}

// real and imaginary part of the modes at (l, *, *) of a View3D into two arrays (q, j)
void Laser::xyz_load(const View3D& src, int l, const View2D& re, const View2D& im) const {
    const int M = grid_.N + 1;
    Kokkos::parallel_for("laser.xyz_load", Range(0, slab_->nq()), KOKKOS_LAMBDA(int q) {
        for (int j = 0; j < M; ++j) { re(q, j) = src(l, q * M + j, 0); im(q, j) = src(l, q * M + j, 1); }
    });
}

// max |a^| over the nodes of slice kl
double Laser::xyz_peak(int kl) const {
    xyz_load(a_, kl, xw_[0], xw_[1]);
    slab_->to_planes(xw_[0], xp_[0], false);
    slab_->to_planes(xw_[1], xp_[1], false);
    auto u = xp_[0]; auto w = xp_[1];
    Real mx = 0;
    Kokkos::parallel_reduce("laser.xyz_max", Range(0, static_cast<int>(u.extent(0))), KOKKOS_LAMBDA(int n, Real& m) {
        const Real t = u(n) * u(n) + w(n) * w(n);
        if (t > m) m = t;
    }, Kokkos::Max<Real>(mx));
    return std::sqrt(double(mx));
}

// fac |a^|^2 on the planes from the modes at (l, *, *) of src
void Laser::xyz_abs2(const View3D& src, int l, const View1D& out) const {
    const size_t n = out.extent(0);
    const Real fac = circular_ ? Real(1) : Real(0.5);
    xyz_load(src, l, xw_[0], xw_[1]);
    slab_->to_planes(xw_[0], xp_[0], false);
    slab_->to_planes(xw_[1], xp_[1], false);
    auto a = xp_[0]; auto b = xp_[1];
    Kokkos::parallel_for("laser.xyz_abs2", Kokkos::RangePolicy<ExecSpace>(0, n), KOKKOS_LAMBDA(size_t i) {
        out(i) = fac * (a(i) * a(i) + b(i) * b(i));
    });
}

// xp_[0] -> component comp of the beam arrays, and (gcomp >= 0) the plasma gather array
void Laser::xyz_put(int kl, int comp, const View2D& g3, int gcomp) const {
    auto pond = pond_; auto src = xp_[0];
    Kokkos::parallel_for("laser.xyz_pond", Range(0, static_cast<int>(src.extent(0))), KOKKOS_LAMBDA(int i) {
        pond(kl, i, comp) = src(i);
        if (gcomp >= 0) g3(i, gcomp) = src(i);
    });
}

// bilinear form (u, v) = sum_q w_q sum_j V_j u v (no complex conjugate), in which H is symmetric
void Laser::xyz_dot(const View2D& ur, const View2D& ui, const View2D& vr, const View2D& vi, Real* out) const {
    const int M = grid_.N + 1;
    auto V = xV_;
    double re = 0, im = 0;
    Kokkos::parallel_reduce("laser.xyz_dot", Range(0, slab_->nq()), KOKKOS_LAMBDA(int q, double& a, double& b) {
        double x = 0, y = 0;
        for (int j = 0; j < M; ++j) {
            x += V(j) * (ur(q, j) * vr(q, j) - ui(q, j) * vi(q, j));
            y += V(j) * (ur(q, j) * vi(q, j) + ui(q, j) * vr(q, j));
        }
        const double w = q == 0 ? 1.0 : 0.5;
        a += w * x; b += w * y;
    }, re, im);
    out[0] = Real(re); out[1] = Real(im);
}

void Laser::prepare_slice_xyz(int kl, SliceFields& f) {
    const int M = grid_.N + 1, nn = M * grid_.ny;
    const int kg = box_.k0 + kl;
    if (kl == 0) {   // |a^|^2 of the two slices upstream (guard; zero at the head of the box)
        if (kg >= 2) xyz_abs2(guard_, 0, xa2_); else Kokkos::deep_copy(xa2_, 0.0);
        if (kg >= 1) xyz_abs2(guard_, 1, xa1_); else Kokkos::deep_copy(xa1_, 0.0);
    }
    xyz_abs2(a_, kl, xa0_);
    slab_->to_modes(xa0_, xw_[0], false);          // the K modes of <a^2>; the products of modes do not alias into them
    slab_->to_planes(xw_[0], xp_[0], true);
    xyz_put(kl, 0, f.g3, G3_A);
    slab_->ddx(xw_[0], xw_[1], false);
    slab_->to_planes(xw_[1], xp_[0], true);
    xyz_put(kl, 1, f.g3, G3_AX);
    slab_->ddy(xw_[0], xw_[1]);
    slab_->to_planes(xw_[1], xp_[0], true);
    xyz_put(kl, 3, f.g3, G3_AY);
    {   // d<a^2>/dxi, backward second order as in the planar code
        auto m0 = xa0_; auto m1 = xa1_; auto m2 = xa2_; auto d = xp_[0];
        const Real c = Real(0.5) / box_.dxi;
        Kokkos::parallel_for("laser.xyz_dxi", Range(0, nn), KOKKOS_LAMBDA(int i) { d(i) = (Real(3) * m0(i) - Real(4) * m1(i) + m2(i)) * c; });
    }
    slab_->to_modes(xp_[0], xw_[1], false);
    slab_->to_planes(xw_[1], xp_[0], true);
    xyz_put(kl, 2, f.g3, -1);
    std::swap(xa2_, xa1_); std::swap(xa1_, xa0_);   // (oldest <- newer; xa0_ is overwritten at the next slice)
}

// absorbing part chi_i = P/(k0 <a^2>) of the susceptibility on the planes from the ionization losses P of the previous
// slice (the nodes and hat functions of PlasmaSpecies::ionize). The product chi_i a^ is formed on the planes, where
// sum |a^|^2 chi_i gives back sum P: the energy balance holds exactly on the grid. xa1_: <a^2> of this slice (prepare_slice_xyz)
void Laser::xyz_losses(int kl) {
    (void)kl;
    xlossy_ = false;
    if (!losses_) return;
    auto pl = ploss_; auto aa = xa1_; auto ci = xci_;
    const Real k0 = k0_;
    Real mx = 0;
    Kokkos::parallel_reduce("laser.xyz_loss", Range(0, static_cast<int>(pl.extent(0))), KOKKOS_LAMBDA(int n, Real& m) {
        ci(n) = pl(n) > Real(0) && aa(n) > Real(1e-30) ? pl(n) / (k0 * aa(n)) : Real(0);
        if (ci(n) > m) m = ci(n);
    }, Kokkos::Max<Real>(mx));
    xlossy_ = mx > Real(0);
    Kokkos::deep_copy(ploss_, 0.0);
}

// out = (d_xx - k^2 - chi + i chi_i) (re, im), zero in the wall nodes; chi, chi_i: values on the planes
void Laser::xyz_apply(const View2D& re, const View2D& im, const View2D& ore, const View2D& oim) const {
    const int M = grid_.N + 1, N = grid_.N, ny = grid_.ny;
    auto chi = slab_->chi_planes();
    const View2D in[2] = {re, im}, out[2] = {ore, oim};
    auto a = la_; auto b = lb_; auto c = lc_;
    const Real k0y = 2 * PI / grid_.Ly;
    const bool w0 = grid_.xb == XBoundary::Wall, lossy = xlossy_;
    if (lossy) {   // chi_i couples the real and the imaginary part
        const View1D p = xp_[0], q = xp_[1], ci = xci_;
        slab_->to_planes(re, p, false);
        slab_->to_planes(im, q, false);
        Kokkos::parallel_for("laser.xyz_chi_i", Range(0, ny * M), KOKKOS_LAMBDA(int n) {
            const Real u = p(n), v = q(n);
            p(n) = chi(n) * u + ci(n) * v;
            q(n) = chi(n) * v - ci(n) * u;
        });
    }
    for (int l = 0; l < 2; ++l) {
        const View2D x = in[l], o = out[l];
        const View1D p = lossy ? xp_[l] : xp_[0];
        if (!lossy) {
            slab_->to_planes(x, p, false);
            Kokkos::parallel_for("laser.xyz_chi", Range(0, ny), KOKKOS_LAMBDA(int i) {
                const size_t o0 = static_cast<size_t>(i) * M;
                for (int j = 0; j < M; ++j) p(o0 + j) *= chi(o0 + j);
            });
        }
        slab_->to_modes(p, o, false);
        Kokkos::parallel_for("laser.xyz_L", Range(0, slab_->nq()), KOKKOS_LAMBDA(int q) {
            const Real k = k0y * ((q + 1) / 2), k2 = k * k;
            for (int j = 0; j < N; ++j) {
                Real v = (b(j) - k2) * x(q, j) + c(j) * x(q, j + 1);
                if (j > 0) v += a(j) * x(q, j - 1);
                o(q, j) = v - o(q, j);
            }
            o(q, N) = Real(0);
            if (w0) o(q, 0) = Real(0);
        });
    }
}

// z = [alpha - (d_xx - k^2 - <chi>_y)]^{-1} r
void Laser::xyz_precond(const View2D& rr, const View2D& ri, const View2D& zr, const View2D& zi) const {
    const int N = grid_.N;
    const bool w0 = grid_.xb == XBoundary::Wall;
    auto a = la_; auto F = xfac_;
    Kokkos::parallel_for("laser.xyz_tri", Range(0, slab_->nq()), KOKKOS_LAMBDA(int q) {
        const int k = (q + 1) / 2;
        C2 d{0, 0};
        for (int j = 0; j < N; ++j) {
            if (w0 && j == 0) { zr(q, 0) = 0; zi(q, 0) = 0; continue; }
            const Real low = j > 0 ? -a(j) : Real(0);
            d = mul(C2{rr(q, j) - low * d.re, ri(q, j) - low * d.im}, C2{F(k, j, 2), F(k, j, 3)});
            zr(q, j) = d.re; zi(q, j) = d.im;
        }
        zr(q, N) = Real(0); zi(q, N) = Real(0);
        C2 x{0, 0};
        for (int j = N - 1; j >= 0; --j) {
            const C2 t = mul(C2{F(k, j, 0), F(k, j, 1)}, x);
            x = C2{zr(q, j) - t.re, zi(q, j) - t.im};
            zr(q, j) = x.re; zi(q, j) = x.im;
        }
    });
}

void Laser::advance_xyz(int kl, const View2D& s3) {
    const int M = grid_.N + 1, N = grid_.N, nq = slab_->nq();
    slab_->prepare_chi(s3);
    xyz_losses(kl);
    const int scheme = xi_scheme_;
    const Real dxi = box_.dxi, dt = dt_, k0 = k0_, k0y = 2 * PI / grid_.Ly;
    const Real cd = scheme == 0 ? Real(4) : (scheme == 1 ? Real(3) : Real(2));
    const Real c1 = scheme == 0 ? Real(4) : (scheme == 1 ? Real(4) : Real(2));
    const Real s0 = Real(2) / (dt * dxi), s2 = Real(4) / dt;
    const Real h1 = c1 * s0, h2 = scheme == 0 ? s2 : (scheme == 1 ? -s0 : Real(0));   // weights of the two carries
    const C2 alpha{cd * s0, -s2 * k0};
    const bool w0 = grid_.xb == XBoundary::Wall;
    {   // factors of the preconditioner, one system per |k|
        auto a = la_; auto b = lb_; auto c = lc_; auto F = xfac_;
        auto chi0 = slab_->chi_mean();
        Kokkos::parallel_for("laser.xyz_factor", Range(0, grid_.ky_modes + 1), KOKKOS_LAMBDA(int k) {
            const Real k2 = (k0y * k) * (k0y * k);
            C2 cp{0, 0};
            for (int j = 0; j < N; ++j) {
                if (w0 && j == 0) { for (int l = 0; l < 4; ++l) F(k, 0, l) = Real(0); continue; }
                const Real low = j > 0 ? -a(j) : Real(0);
                const C2 m{alpha.re - (b(j) - k2 - chi0(j)) - low * cp.re, alpha.im - low * cp.im};
                const C2 mi = inv(m);
                cp = C2{-c(j) * mi.re, -c(j) * mi.im};
                F(k, j, 0) = cp.re; F(k, j, 1) = cp.im; F(k, j, 2) = mi.re; F(k, j, 3) = mi.im;
            }
        });
    }
    const View2D ar = xw_[0], ai = xw_[1], Xr = xw_[2], Xi = xw_[3], rr = xw_[4], ri = xw_[5], zr = xw_[6], zi = xw_[7],
                 pr = xw_[8], pi = xw_[9], qr = xw_[10], qi = xw_[11];
    const View3D hist = kl == 0 ? guard_ : carry_;
    const int hl = kl == 0 ? 2 : 0;
    xyz_load(a_, kl, ar, ai);
    xyz_apply(ar, ai, qr, qi);                        // H a^n
    double bb = 0;
    Kokkos::parallel_reduce("laser.xyz_rhs", Range(0, nq), KOKKOS_LAMBDA(int q, double& s) {
        for (int j = 0; j < M; ++j) {
            const bool wall = j == N || (w0 && j == 0);
            const int n = q * M + j;
            rr(q, j) = wall ? Real(0) : h1 * hist(hl, n, 0) + h2 * hist(hl + 1, n, 0) + Real(2) * qr(q, j);
            ri(q, j) = wall ? Real(0) : h1 * hist(hl, n, 1) + h2 * hist(hl + 1, n, 1) + Real(2) * qi(q, j);
            Xr(q, j) = Real(0); Xi(q, j) = Real(0);
            s += double(rr(q, j)) * rr(q, j) + double(ri(q, j)) * ri(q, j);
        }
    }, bb);
    // ---- COCG
    auto bil = [&](const View2D& ur, const View2D& ui, const View2D& vr, const View2D& vi) {
        Real c[2];
        xyz_dot(ur, ui, vr, vi, c);
        return C2{c[0], c[1]};
    };
    int it = 0;
    double res = bb;
    const double tol = slab_->tolerance() * 1e-2, goal = tol * tol * bb;   // the increment X is integrated over many steps
    // far ahead of a short pulse |a^| falls below ~1e-60: the products of the iteration would underflow (0/0); such a slice
    // keeps its field
    const bool dark = !(bb > 1e-120);
    if (!dark) {
        xyz_precond(rr, ri, zr, zi);
        Kokkos::deep_copy(pr, zr); Kokkos::deep_copy(pi, zi);
        C2 rho = bil(rr, ri, zr, zi);
        while (it < slab_->max_iter()) {
            xyz_apply(pr, pi, qr, qi);                 // q = (alpha - H) p
            Kokkos::parallel_for("laser.xyz_q", Range(0, nq), KOKKOS_LAMBDA(int q) {
                for (int j = 0; j < M; ++j) {
                    const C2 t = mul(alpha, C2{pr(q, j), pi(q, j)});
                    qr(q, j) = t.re - qr(q, j); qi(q, j) = t.im - qi(q, j);
                }
            });
            const C2 pq = bil(pr, pi, qr, qi);
            if (pq.re == 0 && pq.im == 0) break;
            const C2 al = divc(rho, pq);
            res = 0;
            Kokkos::parallel_reduce("laser.xyz_x", Range(0, nq), KOKKOS_LAMBDA(int q, double& s) {
                for (int j = 0; j < M; ++j) {
                    const C2 u = mul(al, C2{pr(q, j), pi(q, j)}), v = mul(al, C2{qr(q, j), qi(q, j)});
                    Xr(q, j) += u.re; Xi(q, j) += u.im;
                    rr(q, j) -= v.re; ri(q, j) -= v.im;
                    s += double(rr(q, j)) * rr(q, j) + double(ri(q, j)) * ri(q, j);
                }
            }, res);
            ++it;
            if (!(res > goal)) break;
            xyz_precond(rr, ri, zr, zi);
            const C2 rn = bil(rr, ri, zr, zi);
            const C2 be = divc(rn, rho);
            rho = rn;
            Kokkos::parallel_for("laser.xyz_p", Range(0, nq), KOKKOS_LAMBDA(int q) {
                for (int j = 0; j < M; ++j) {
                    const C2 t = mul(be, C2{pr(q, j), pi(q, j)});
                    pr(q, j) = zr(q, j) + t.re; pi(q, j) = zi(q, j) + t.im;
                }
            });
        }
    } else res = 0;
    xit_ += it; ++xsolves_; xworst_ = std::max(xworst_, it);
    if (!dark) { xres_ = std::max(xres_, std::sqrt(res / bb)); if (res > goal) ++xbad_; }
    // ---- a^(n+1) = a^n + X; the carry of the next slice: (X, G) or (X_k, X_{k-1})
    if (scheme == 0) {   // G = i k0 X + (dt/4) H (X + 2 a^n)
        Kokkos::parallel_for("laser.xyz_y", Range(0, nq), KOKKOS_LAMBDA(int q) {
            for (int j = 0; j < M; ++j) { pr(q, j) = Xr(q, j) + Real(2) * ar(q, j); pi(q, j) = Xi(q, j) + Real(2) * ai(q, j); }
        });
        xyz_apply(pr, pi, qr, qi);
    }
    auto an = an_; auto ca = carry_;
    Kokkos::parallel_for("laser.xyz_new", Range(0, nq), KOKKOS_LAMBDA(int q) {
        for (int j = 0; j < M; ++j) {
            const int n = q * M + j;
            if (scheme == 0) {
                ca(1, n, 0) = -k0 * Xi(q, j) + Real(0.25) * dt * qr(q, j);
                ca(1, n, 1) = k0 * Xr(q, j) + Real(0.25) * dt * qi(q, j);
            } else {
                ca(1, n, 0) = hist(hl, n, 0); ca(1, n, 1) = hist(hl, n, 1);
            }
            ca(0, n, 0) = Xr(q, j); ca(0, n, 1) = Xi(q, j);
            an(kl, n, 0) = ar(q, j) + Xr(q, j); an(kl, n, 1) = ai(q, j) + Xi(q, j);
        }
    });
}

Kokkos::View<Real***, Kokkos::LayoutRight, HostSpace> Laser::envelope_planes() const {
    const int M = grid_.N + 1, nn = M * grid_.ny, KL = box_.nloc;
    Kokkos::View<Real***, Kokkos::LayoutRight, HostSpace> H("laser.planes", KL, nn, 2);
    auto a = Kokkos::create_mirror_view(xp_[0]); auto b = Kokkos::create_mirror_view(xp_[1]);
    for (int kl = 0; kl < KL; ++kl) {
        xyz_load(a_, kl, xw_[0], xw_[1]);
        slab_->to_planes(xw_[0], xp_[0], false); slab_->to_planes(xw_[1], xp_[1], false);
        Kokkos::deep_copy(a, xp_[0]); Kokkos::deep_copy(b, xp_[1]);
        for (int i = 0; i < nn; ++i) { H(kl, i, 0) = a(i); H(kl, i, 1) = b(i); }
    }
    return H;
}

// as Laser::sums (volume = dx dy dxi), then sum |a|^2 y dV, sum |a|^2 y^2 dV
std::vector<double> Laser::sums_xyz() const {
    const int M = grid_.N + 1, ny = grid_.ny;
    std::vector<double> S(7, 0.0);
    const auto H = envelope_planes();
    const double hy = grid_.Ly / ny * box_.dxi;
    for (int kl = 0; kl < box_.nloc; ++kl) {
        const double xi = xi_to_user(box_.xi_min + (box_.k0 + kl) * box_.dxi);
        for (int i = 0; i < ny; ++i)
            for (int j = 0; j < M; ++j) {
                const double re = H(kl, i * M + j, 0), im = H(kl, i * M + j, 1), m = re * re + im * im;
                const double w = m * grid_.V[j] * hy, x = grid_.r[j], y = grid_.y(i);
                S[0] += w; S[1] += w * xi; S[2] += w * x * x; S[4] += w * xi * xi; S[5] += w * y; S[6] += w * y * y;
                S[3] = std::max(S[3], m);
            }
    }
    S[3] = std::sqrt(S[3]);
    return S;
}

void Laser::setup_xyz() {
    const int M = grid_.N + 1, nn = M * grid_.ny, nq = slab_->nq();
    for (auto& v : xw_) v = View2D("laser.xw", nq, M);
    for (auto& v : xp_) v = View1D("laser.xp", nn);
    xa0_ = View1D("laser.xa0", nn); xa1_ = View1D("laser.xa1", nn); xa2_ = View1D("laser.xa2", nn);
    xci_ = View1D("laser.xci", nn);
    xfac_ = View3D("laser.xfac", grid_.ky_modes + 1, M, 4);
    xV_ = View1D("laser.xV", M);
    auto h = Kokkos::create_mirror_view(xV_);
    for (int j = 0; j < M; ++j) h(j) = grid_.V[j];
    Kokkos::deep_copy(xV_, h);
}

} // namespace quarz
