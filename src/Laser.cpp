#include "Laser.hpp"
#include "Slab.hpp"
#include "LaserFile.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>

namespace quarz {

namespace {
struct Cx { Real re, im; };
KOKKOS_INLINE_FUNCTION Cx cadd(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
KOKKOS_INLINE_FUNCTION Cx csub(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }
KOKKOS_INLINE_FUNCTION Cx cmul(Cx a, Cx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
KOKKOS_INLINE_FUNCTION Cx cscale(Real s, Cx a) { return {s * a.re, s * a.im}; }
KOKKOS_INLINE_FUNCTION Cx cdiv(Cx a, Cx b) {
    const Real d = b.re * b.re + b.im * b.im;
    return {(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d};
}
} // namespace

Laser::Laser(const Config& cfg, const RadialGrid& grid, const FieldSolver& solver, const BeamGrid& box, Real t0, Real dt,
             int nm, SlabSolver* slab)
    : slab_(slab), grid_(grid), box_(box), dt_(dt), solver_(solver), nm_(nm) {
    const int M = grid.N + 1, KL = box.nloc;
    // ---- azimuthal modes of the envelope (laser.m_max): a^ = sum_{m=-L..L} a_m e^{i m theta}
    nl_ = cfg.get_int("laser.m_max", 0);
    if (nl_ < 0 || nl_ > nm) throw std::runtime_error("laser.m_max must be between 0 and grid.m_max (" + std::to_string(nm) + ")");
    nmod_ = 2 * nl_ + 1;
    np_ = std::min(2 * nl_, nm);
    picard_ = cfg.get_int("laser.picard", 2);
    if (picard_ < 1) throw std::runtime_error("laser.picard must be >= 1");
    for (const char* k : {"laser.x0", "laser.y0", "laser.angle_x", "laser.angle_y"})
        if (cfg.has(k) && nl_ == 0 && !(slab_ && std::string(k) == "laser.y0"))
            throw std::runtime_error(std::string(k) + ": an offset or tilted laser needs the azimuthal modes laser.m_max >= 1");
    // ---- carrier: laser.k0 = omega0/omega_p, or laser.lambda0_um with units.n0_cm3
    if (cfg.has("laser.k0")) {
        k0_ = cfg.get_double("laser.k0");
    } else if (cfg.has("laser.lambda0_um")) {
        const double n0 = cfg.get_double("units.n0_cm3", 0.0);
        if (n0 <= 0) throw std::runtime_error("laser.lambda0_um needs the plasma density units.n0_cm3");
        const double lambda_p_um = 2 * PI * 299792458.0 /
                                   std::sqrt(n0 * 1e6 * 1.602176634e-19 * 1.602176634e-19 / (8.8541878128e-12 * 9.1093837015e-31)) * 1e6;
        k0_ = lambda_p_um / cfg.get_double("laser.lambda0_um");
    } else if (!cfg.has("laser.file")) {
        throw std::runtime_error("laser: give laser.k0 (= omega0/omega_p) or laser.lambda0_um and units.n0_cm3");
    } else {
        k0_ = 0;   // a LASY file without laser.k0: the file's omega_L (below)
    }
    const bool file = cfg.has("laser.file");
    const bool comb = cfg.has("laser.comb_a");
    if (file && cfg.has("laser.a0"))
        throw std::runtime_error("laser: laser.file or the Gaussian pulse (laser.a0, w0, L0): not both (laser.file_a0 rescales a file)");
    if (comb && (file || cfg.has("laser.a0") || cfg.has("laser.L0") || cfg.has("laser.focus")))
        throw std::runtime_error("laser.comb_a (a comb of lines) replaces laser.a0, L0, focus and laser.file");
    if (k0_ <= 1 && !file) throw std::runtime_error("laser: k0 = omega0/omega_p must be > 1 (underdense plasma)");
    const std::string pol = cfg.get_string("laser.polarization", "linear");
    if (pol != "linear" && pol != "circular") throw std::runtime_error("laser.polarization must be linear or circular");
    if (file && cfg.has("laser.polarization")) throw std::runtime_error("laser.file: the polarization comes from the file");
    circular_ = (pol == "circular");
    if (cfg.has("laser.pol_angle")) {
        if (!slab_ || file || circular_) throw std::runtime_error("laser.pol_angle: only with grid.geometry = xyz and laser.polarization = linear (a file brings its polarization)");
        pol_ = cfg.get_double("laser.pol_angle");
    }
    // xi discretisation of the march: BDF2 (default; backward differences towards the head of the box, as in
    // QuickPIC-FD: A-stable, weakly dissipative, |g| < 1 except at kappa = 0), backward Euler (first order), or the
    // trapezoid (box scheme, neutral; the default up to 2026-11-10).
    const std::string xs = cfg.get_string("laser.xi_scheme", "bdf2");
    if (xs == "trapezoid") xi_scheme_ = 0;
    else if (xs == "bdf2") xi_scheme_ = 1;
    else if (xs == "euler") xi_scheme_ = 2;
    else throw std::runtime_error("laser.xi_scheme must be trapezoid, bdf2 or euler");

    // laser.second_derivative = on: the second derivative along s = z (Laser.hpp), off by default (bit-identical)
    d2_ = cfg.get_bool("laser.second_derivative", false);
    if (d2_ && (slab_ || nl_ > 0 || grid.periodic()))
        throw std::runtime_error("laser.second_derivative: only with the axisymmetric or planar envelope (no laser.m_max, no xyz, no periodic box)");
    if (d2_ && xi_scheme_ == 0) throw std::runtime_error("laser.second_derivative needs laser.xi_scheme = bdf2 or euler");

    (void)t0;
    // Laguerre-Gaussian vortex LG_0l (laser.l = l >= 1): a = Re[a^(r) e^{i l theta} e^{-i k0 xi}], so |a^|^2 and the
    // plasma response stay axisymmetric and the envelope obeys the same equation with grad_perp^2 -> L_l = L_0 - l^2/r^2.
    //   a^ = a0 N_l (sqrt(2) r / w0)^l / (1 + i s)^(l+1) exp(-r^2 / (w0^2 (1 + i s))) exp(-(xi - xi0)^2 / L0^2),
    // N_l = (e / l)^(l/2): laser.a0 is the peak of |a^| over r at the focus (at r = w0 sqrt(l/2)).
    l_ = cfg.get_int("laser.l", 0);
    if (l_ < 0) throw std::runtime_error("laser.l must be >= 0 (the sense of rotation does not change |a|^2)");
    if (cfg.get_int("laser.p", 0) != 0) throw std::runtime_error("laser.p: only radial index p = 0 is implemented");

    if (nl_ > 0 && l_ > nl_) throw std::runtime_error("laser.l must not exceed laser.m_max (the vortex is the mode m = l)");
    Mn_ = slab_ ? M * slab_->nq() : M;
    a_ = View3D("laser.a", KL, Mn_, 2 * nmod_);
    an_ = View3D("laser.an", KL, Mn_, 2 * nmod_);
    pond_ = View3D("laser.pond", KL, slab_ ? M * grid.ny : M, nl_ > 0 || slab_ ? 4 * (2 * np_ + 1) : 3);
    guard_ = View3D("laser.guard", d2_ ? 6 : 4, Mn_, 2 * nmod_);
    carry_ = View3D("laser.carry", d2_ ? 4 : 2, Mn_, 2 * nmod_);
    if (slab_) setup_xyz();
    if (nl_ > 0) {
        lma_ = View2D("laser.lma", nl_ + 1, M); lmb_ = View2D("laser.lmb", nl_ + 1, M); lmc_ = View2D("laser.lmc", nl_ + 1, M);
        for (int m = 0; m <= nl_; ++m) {
            View1D a, b, c;
            solver.ln_coefficients(m, a, b, c);
            Kokkos::deep_copy(Kokkos::subview(lma_, m, Kokkos::ALL), a);
            Kokkos::deep_copy(Kokkos::subview(lmb_, m, Kokkos::ALL), b);
            Kokkos::deep_copy(Kokkos::subview(lmc_, m, Kokkos::ALL), c);
        }
        tcpr_ = View2D("laser.tcpr", nmod_, M); tcpi_ = View2D("laser.tcpi", nmod_, M);
        tdpr_ = View2D("laser.tdpr", nmod_, M); tdpi_ = View2D("laser.tdpi", nmod_, M);
        xa_ = View3D("laser.xa", 2, M, 2 * nmod_);
    }
    aa_tmp_ = View1D("laser.aa", M);
    losses_ = cfg.get_bool("laser.ionization_losses", true);
    loss_ip_ = cfg.get_bool("laser.ionization_potential_loss", true);
    ploss_ = View1D("laser.ploss", slab_ ? M * grid.ny : M);   // stays zero without ionizable species
    cpr_ = View1D("laser.cpr", M); cpi_ = View1D("laser.cpi", M);
    dpr_ = View1D("laser.dpr", M); dpi_ = View1D("laser.dpi", M);
    if (grid.periodic()) sw_ = View2D("laser.sw", M, 8);
    solver.ln_coefficients(l_, la_, lb_, lc_);

    const bool planar = grid.planar;
    // nodes where a^ = 0: the wall at the high end (RZ, planar wall / symmetric box) and a planar wall at the low end
    auto wall_node = [&](int j) {
        if (grid.periodic()) return false;
        return j == M - 1 || (planar && grid.xb == XBoundary::Wall && j == 0);
    };
    // the pulse of the m = 0 code (laser.m_max = 0: directly the envelope; with modes the axisymmetric pulse of a
    // file or comb, placed into the mode m = 0 by init_modes; the Gaussian is resampled there with offset and angle)
    const View3D ainit = nl_ > 0 || slab_ ? View3D("laser.ainit", KL, M, 2) : a_;
    auto h = Kokkos::create_mirror_view(ainit);
    double head = 0, peak = 0;          // |a^| at the head of the box and the peak (the head must be free of light)
    std::function<std::complex<double>(int, double, double)> comb_field;   // offset / tilted comb (laser.m_max >= 1)
    if (file) {
        // ---- LASY file (LaserFile.hpp): the exact vacuum snapshot of the file's pulse at t = 0
        LaserFileInput in;
        in.path = cfg.get_string("laser.file");
        in.iteration = cfg.get_int("laser.file_iteration", -1);
        in.n0_cm3 = cfg.get_double("units.n0_cm3", 0.0);
        in.xi0 = xi_from_user(cfg.get_double("laser.xi0"));   // internal xi, like the slices xs below (Types.hpp)
        in.file_z = cfg.get_double("laser.file_z", 0.0);
        if (cfg.has("laser.file_t_center_fs"))
            in.t_center = cfg.get_double("laser.file_t_center_fs") * 1e-15 * 5.64146e4 * std::sqrt(in.n0_cm3);
        in.a0 = cfg.get_double("laser.file_a0", 0.0);
        in.l = l_;
        in.k0 = k0_;
        std::vector<double> rr(static_cast<size_t>(M)), xs(static_cast<size_t>(KL));
        for (int j = 0; j < M; ++j) rr[size_t(j)] = grid.r[j];
        for (int kl = 0; kl < KL; ++kl) xs[size_t(kl)] = box.xi_min + (box.k0 + kl) * box.dxi;
        LaserFileResult R;
        if (slab_) {   // the full transverse structure, as Fourier modes in y
            for (const char* k : {"laser.w0", "laser.wy", "laser.L0", "laser.y_order", "laser.y_profile", "laser.focus"})
                if (cfg.has(k)) throw std::runtime_error(std::string(k) + ": not with laser.file (the file holds the pulse; laser.y0 shifts it, laser.file_z sets its plane)");
            LaserFileBox bx;
            bx.Ly = grid.Ly; bx.y0 = cfg.get_double("laser.y0", 0.0); bx.K = grid.ky_modes;
            bx.even = grid.xb == XBoundary::Symmetric;
            R = laser_from_file_xyz(in, bx, rr, xs);
            pol_ = R.pol_angle;
            const int nq = slab_->nq();
            auto ha = Kokkos::create_mirror_view(a_);
            double wall = 0;
            for (int kl = 0; kl < KL; ++kl)
                for (int q = 0; q < nq; ++q)
                    for (int j = 0; j < M; ++j) {
                        std::complex<double> v = R.a[(size_t(kl) * nq + q) * M + j];
                        if (wall_node(j)) { wall = std::max(wall, std::abs(v)); v = 0; }
                        ha(kl, q * M + j, 0) = v.real(); ha(kl, q * M + j, 1) = v.imag();
                    }
            Kokkos::deep_copy(a_, ha);
            for (int kl = 0; kl < KL; ++kl) {
                const double mx = xyz_peak(kl);
                peak = std::max(peak, mx);
                if (box.k0 == 0 && kl == 0) head = mx;
            }
            if (wall > 1e-2 * R.peak_file)
                std::fprintf(stderr, "WARNING: laser.file: the pulse reaches the wall in x (a Fourier mode has |a| = %.2g of the peak there): increase grid.rmax\n", wall / R.peak_file);
            if (box.k0 == 0 && R.ky_loss > 1e-3)
                std::fprintf(stderr, "WARNING: laser.file: %.2g of the energy lies beyond the modes of the box in y (grid.ky_modes = %d)\n", R.ky_loss, grid.ky_modes);
            if (box.k0 == 0 && R.odd_loss > 1e-6)
                std::fprintf(stderr, "WARNING: laser.file: %.2g of the energy is odd in x and is dropped by grid.x_boundary = symmetric\n", R.odd_loss);
        } else
            R = laser_from_file(in, rr, xs);
        k0_ = R.k0;
        circular_ = R.circular;
        file_info_ = R.info;
        if (k0_ <= 1) throw std::runtime_error("laser.file: omega_L / omega_p must be > 1 (underdense plasma)");
        for (int kl = 0; kl < (slab_ ? 0 : KL); ++kl)
            for (int j = 0; j < M; ++j) {
                std::complex<double> v = R.a[size_t(kl) * M + j];
                if (j == M - 1 || (l_ > 0 && j == 0)) v = 0;      // a^ = 0 at the wall (and on the axis for a vortex)
                h(kl, j, 0) = v.real(); h(kl, j, 1) = v.imag();
                peak = std::max(peak, std::abs(v));
                if (box.k0 == 0 && kl == 0) head = std::max(head, std::abs(v));
            }
        peak = std::max(peak, R.peak_file);
    } else if (comb) {
        // ---- comb of lines (luminal ladder): line q at omega_q = k0 + dw_q in the radial mode LG_p (l = 0) of spot w,
        //   a^ = sum_q a_q f(xi - xi0) L_p(2 r^2/w^2) e^{-r^2/w^2} e^{-i kap_q (xi - xi0) + i phi_q},
        //   f = exp(-|(xi - xi0)/L|^sg), L from the intensity FWHM (exp(-2 (x/L)^sg) = 1/2).
        // a_q is the normalized vector potential of line q on the axis (L_p(0) = 1). The box holds a snapshot at t = 0, so
        // a line is set by its wavenumber k0 + kap_q; it is chosen such that the line has the frequency omega_q in the
        // envelope model, 2 nu (k0 + kap) = -K, omega = k0 + kap - nu, with K = chi0 + 4 (2p + 1)/w^2 the eigenvalue of
        // LG_p in the matched channel chi = chi0 (1 + r^2/R^2), R = w^2/2 (exact for that channel; elsewhere approximate):
        //   kap_q = (omega_q + sqrt(omega_q^2 - 2 K))/2 - k0.
        if (l_ != 0) throw std::runtime_error("laser.comb_a: the comb lines are LG_p with l = 0 (laser.l must be 0)");
        auto nums = [&](const std::string& key, size_t n, double def) {
            std::vector<double> v;
            for (const auto& t : cfg.get_list(key)) v.push_back(std::stod(t));
            if (v.empty()) v.assign(n, def);
            if (v.size() != n) throw std::runtime_error(key + ": give one value per comb line (" + std::to_string(n) + ")");
            return v;
        };
        const std::vector<double> amp = nums("laser.comb_a", cfg.get_list("laser.comb_a").size(), 0.0);
        const size_t nl = amp.size();
        std::vector<double> dw;
        if (cfg.has("laser.comb_dw") == cfg.has("laser.comb_lambda_um"))
            throw std::runtime_error("laser.comb_a: give the line frequencies as laser.comb_dw (omega_q - omega0 in omega_p) or "
                                     "laser.comb_lambda_um (wavelengths, with units.n0_cm3): one of them");
        if (cfg.has("laser.comb_dw")) {
            dw = nums("laser.comb_dw", nl, 0.0);
        } else {
            const double n0 = cfg.get_double("units.n0_cm3", 0.0);
            if (n0 <= 0) throw std::runtime_error("laser.comb_lambda_um needs the plasma density units.n0_cm3");
            const double lambda_p_um = 2 * PI * 299792458.0 /
                                       std::sqrt(n0 * 1e6 * 1.602176634e-19 * 1.602176634e-19 / (8.8541878128e-12 * 9.1093837015e-31)) * 1e6;
            for (double lam : nums("laser.comb_lambda_um", nl, 0.0)) {
                if (!(lam > 0)) throw std::runtime_error("laser.comb_lambda_um: wavelengths must be positive");
                dw.push_back(lambda_p_um / lam - k0_);
            }
        }
        const std::vector<double> pv = nums("laser.comb_p", nl, 0.0), phi = nums("laser.comb_phase", nl, 0.0);
        const double w = cfg.get_double("laser.w0"), fwhm = cfg.get_double("laser.fwhm"), xi0 = xi_from_user(cfg.get_double("laser.xi0"));   // internal xi (Types.hpp)
        const double sg = cfg.get_double("laser.sg", 2.0), chi0 = cfg.get_double("laser.comb_chi0", 1.0);
        if (!(w > 0) || !(fwhm > 0) || !(sg >= 1)) throw std::runtime_error("laser.comb_a: needs laser.w0 > 0, laser.fwhm > 0, laser.sg >= 1");
        const double L = fwhm / (2 * std::pow(0.5 * std::log(2.0), 1 / sg));
        std::vector<double> kap(nl);
        std::vector<int> pi(nl);
        for (size_t q = 0; q < nl; ++q) {
            pi[q] = static_cast<int>(std::lround(pv[q]));
            if (pi[q] < 0 || std::abs(pv[q] - pi[q]) > 1e-12) throw std::runtime_error("laser.comb_p: radial indices must be integers >= 0");
            // eigenvalue of the mode: LG_p (RZ) 4 (2p + 1)/w^2, HG_n (planar, channel chi0 (1 + x^2/X^2), w^2 = 2 X) 2 (2n + 1)/w^2
            const double om = k0_ + dw[q], K = chi0 + (planar ? 2.0 : 4.0) * (2 * pi[q] + 1) / (w * w);
            if (!(om * om > 2 * K)) throw std::runtime_error("laser.comb_a: line " + std::to_string(q) + " does not propagate (omega^2 < 2 K)");
            kap[q] = 0.5 * (om + std::sqrt(om * om - 2 * K)) - k0_;
            char b[200];
            std::snprintf(b, sizeof(b), "line %zu: a = %g, omega = k0 %+.6f, %s_%d, phase %g: wavenumber k0 %+.8f (K = %.6f)", q,
                          amp[q], dw[q], planar ? "HG" : "LG", pi[q], phi[q], kap[q], K);
            comb_info_.push_back(b);
        }
        char b[200];
        std::snprintf(b, sizeof(b), "envelope exp(-|(xi - %g)/%g|^%g) (intensity FWHM %g), spot w = %g, chi0 = %g", xi_to_user(xi0), L, sg, fwhm, w, chi0);
        comb_info_.push_back(b);
        auto laguerre = [](int p, double x) {   // L_p(x)
            double l0 = 1, l1 = 1 - x;
            if (p == 0) return l0;
            for (int k = 1; k < p; ++k) { const double l2 = ((2 * k + 1 - x) * l1 - k * l0) / (k + 1); l0 = l1; l1 = l2; }
            return l1;
        };
        // planar: HG_n(x) = H_n(sqrt(2) x / w) e^{-x^2/w^2} / sqrt(2^n n!): the same power per unit y as an HG_0 line of peak a_q
        auto hermite = [](int n, double y) {   // physicists' H_n(y) / sqrt(2^n n!) (recurrence of the normalized functions)
            double h0 = 1, h1 = std::sqrt(2.0) * y;
            if (n == 0) return h0;
            for (int k = 1; k < n; ++k) { const double h2 = std::sqrt(2.0 / (k + 1)) * y * h1 - std::sqrt(double(k) / (k + 1)) * h0; h0 = h1; h1 = h2; }
            return h1;
        };
        for (int kl = 0; kl < KL; ++kl) {
            const double xi = box.xi_min + (box.k0 + kl) * box.dxi, d = xi - xi0;
            const double f = std::exp(-std::pow(std::abs(d) / L, sg));
            for (int j = 0; j < M; ++j) {
                const double r = grid.r[j], x = 2 * r * r / (w * w);
                std::complex<double> v = 0;
                for (size_t q = 0; q < nl; ++q)
                    v += amp[q] * (planar ? hermite(pi[q], std::sqrt(2.0) * r / w) : laguerre(pi[q], x)) * std::exp(-0.5 * x) *
                         std::polar(1.0, -kap[q] * d + phi[q]);
                v *= f;
                if (wall_node(j)) v = 0;   // a^ = 0 at the wall
                h(kl, j, 0) = v.real(); h(kl, j, 1) = v.imag();
                peak = std::max(peak, std::abs(v));
                if (box.k0 == 0 && kl == 0) head = std::max(head, std::abs(v));
            }
        }
        double s = 0;
        for (double a : amp) s += std::abs(a);
        peak = std::max(peak, s);   // the head check is relative to the largest possible peak (all lines in phase)
        // offset (laser.x0, y0) and tilted (laser.angle_x, angle_y) comb, sampled in theta by init_modes: X = x - x0,
        // Y = y - y0, every line tilted with its own wavenumber, a^_q times exp(i (k0 + kap_q)(angle_x X + angle_y Y)),
        // so that every line moves transversely at angle_x, angle_y (envelope model: v_perp = k_perp / (k0 + kap))
        if (!planar) {
            const double ax = cfg.get_double("laser.angle_x", 0.0), ay = cfg.get_double("laser.angle_y", 0.0);
            const double xmin = box.xi_min, bdx = box.dxi, kc = k0_;
            const int bk0 = box.k0;
            comb_field = [=](int kl, double X, double Y) {
                const double d = xmin + (bk0 + kl) * bdx - xi0, x = 2 * (X * X + Y * Y) / (w * w);
                std::complex<double> v = 0;
                for (size_t q = 0; q < nl; ++q)
                    v += amp[q] * laguerre(pi[q], x) * std::exp(-0.5 * x) *
                         std::polar(1.0, -kap[q] * d + phi[q] + (kc + kap[q]) * (ax * X + ay * Y));
                return v * std::exp(-std::pow(std::abs(d) / L, sg));
            };
        }
    } else {
        // ---- Gaussian pulse:  a^ = a0 / (1 + i s) exp(-r^2 / (w0^2 (1 + i s))) exp(-(xi - xi0)^2 / L0^2),
        //      s = (t - t_focus)/Z_R,  Z_R = k0 w0^2 / 2;  laser.focus = distance to the focal plane
        const double a0 = cfg.get_double("laser.a0");
        const double w0 = cfg.get_double("laser.w0");
        const double L0 = cfg.get_double("laser.L0");
        const double xi0 = xi_from_user(cfg.get_double("laser.xi0"));   // internal xi (Types.hpp)
        const double zf = cfg.get_double("laser.focus", 0.0);
        if (w0 <= 0 || L0 <= 0) throw std::runtime_error("laser: w0 and L0 must be positive");
        const double zR = 0.5 * k0_ * w0 * w0;
        const double s = -zf / zR;
        const double lnorm = l_ > 0 ? std::pow(std::exp(1.0) / l_, 0.5 * l_) : 1.0;
        for (int kl = 0; kl < KL; ++kl) {
            const double xi = box.xi_min + (box.k0 + kl) * box.dxi;
            const double lon = std::exp(-(xi - xi0) * (xi - xi0) / (L0 * L0));
            for (int j = 0; j < M; ++j) {
                const double r = grid.r[j];
                // 1/(1+is) and exp(-r^2/(w0^2 (1+is))) = exp(-r^2 (1 - i s)/(w0^2 (1+s^2)))
                const double den = 1 + s * s;
                const double pre_re = 1 / den, pre_im = -s / den;
                const double ex = std::exp(-r * r / (w0 * w0 * den)), ph = r * r * s / (w0 * w0 * den);
                const double e_re = ex * std::cos(ph), e_im = ex * std::sin(ph);
                const double amp = wall_node(j) ? 0.0 : a0 * lon;   // a^ = 0 at the wall
                h(kl, j, 0) = amp * (pre_re * e_re - pre_im * e_im);
                h(kl, j, 1) = amp * (pre_re * e_im + pre_im * e_re);
                if (planar) {   // 1D transverse: the Gouy factor is (1 + i s)^(-1/2)
                    const std::complex<double> v = amp * std::pow(std::complex<double>(1.0, s), -0.5) *
                                                   std::complex<double>(e_re, e_im);
                    h(kl, j, 0) = v.real(); h(kl, j, 1) = v.imag();
                }
                if (l_ > 0) {   // LG_0l: times N_l (sqrt(2) r / w0)^l / (1 + i s)^l  (Gouy phase (l + 1) atan s)
                    const std::complex<double> f = lnorm * std::pow(std::sqrt(2.0) * r / w0, l_) *
                                                   std::pow(std::complex<double>(1.0, s), -l_) *
                                                   std::complex<double>(h(kl, j, 0), h(kl, j, 1));
                    h(kl, j, 0) = (j == 0) ? 0.0 : f.real();
                    h(kl, j, 1) = (j == 0) ? 0.0 : f.imag();
                }
            }
        }
        peak = a0;
        head = a0 * std::exp(-(box.xi_min - xi0) * (box.xi_min - xi0) / (L0 * L0));
    }
    if (grid.periodic())   // node N = node 0
        for (int kl = 0; kl < KL; ++kl) { h(kl, M - 1, 0) = h(kl, 0, 0); h(kl, M - 1, 1) = h(kl, 0, 1); }
    Kokkos::deep_copy(ainit, h);
    if (nl_ > 0) {
        const bool moved = cfg.has("laser.x0") || cfg.has("laser.y0") || cfg.has("laser.angle_x") || cfg.has("laser.angle_y");
        if (file && moved)
            throw std::runtime_error("laser.x0, y0, angle_x, angle_y: for the Gaussian / LG pulse (laser.a0) and the comb (laser.comb_a), not with laser.file");
        init_modes(cfg, ainit, !(file || comb), comb && moved ? comb_field : std::function<std::complex<double>(int, double, double)>());
    }
    if (slab_ && !file) init_xyz(cfg, ainit);
    Kokkos::deep_copy(an_, a_);
    // the head of the box must be free of light
    if (box.k0 == 0 && head > 1e-2 * peak)
        std::fprintf(stderr, "WARNING: the laser is not negligible at the head of the box (xi = %g): |a| = %.2g of its peak there\n",
                     xi_to_user(box.xi_min), head / peak);
}

std::string Laser::description() const {
    char b[320];
    static const char* xsn[] = {"Crank-Nicolson in t, trapezoid in xi", "Crank-Nicolson in t, BDF2 in xi",
                                "Crank-Nicolson in t, backward Euler in xi"};
    char m[64];
    if (slab_) std::snprintf(m, sizeof(m), "envelope a^(x, y, xi), Fourier modes in y");
    else if (grid_.planar) std::snprintf(m, sizeof(m), "planar envelope a^(x, xi)");
    else if (nl_ > 0) std::snprintf(m, sizeof(m), "envelope modes m = -%d .. %d", nl_, nl_);
    else if (l_ > 0) std::snprintf(m, sizeof(m), "LG_0%d vortex, a^ e^{i %d theta}", l_, l_);
    else std::snprintf(m, sizeof(m), "m = 0 envelope");
    std::snprintf(b, sizeof(b), "Laser envelope: k0 = omega0/omega_p = %g, %s polarisation (%s, %s)",
                  k0_, circular_ ? "circular" : "linear", m, xsn[xi_scheme_]);
    std::string s = b;
    if (d2_) s += "\n  second derivative of the envelope along s = z kept (laser.second_derivative); the steps are planes z = s";
    s += !losses_ ? "\n  ionization losses: off (laser.ionization_losses = 0)"
         : loss_ip_ ? "\n  ionization losses: on (ionization energy, birth quiver and drift energy taken from the laser)"
                    : "\n  ionization losses: on without Ip (birth quiver and drift energy; laser.ionization_potential_loss = 0)";
    for (const std::string& line : file_info_) s += "\n  laser file: " + line;
    for (const std::string& line : comb_info_) s += "\n  comb " + line;
    for (const std::string& line : mode_info_) s += "\n  " + line;
    return s;
}

void Laser::begin_step() {
    if (advanced_) std::swap(a_, an_);
    advanced_ = false;
    Kokkos::deep_copy(ploss_, 0.0);   // the head of the box (other ranks: set_guard)
}

void Laser::set_guard(const double* p) {
    auto h = Kokkos::create_mirror_view(guard_);
    const int M = static_cast<int>(ploss_.extent(0));
    size_t o = 0;
    const int nc = 2 * nmod_;
    for (int l = 0; l < static_cast<int>(guard_.extent(0)); ++l)
        for (int j = 0; j < Mn_; ++j)
            for (int c = 0; c < nc; ++c) h(l, j, c) = p[o++];
    Kokkos::deep_copy(guard_, h);
    auto hl = Kokkos::create_mirror_view(ploss_);
    for (int j = 0; j < M; ++j) hl(j) = p[o++];
    Kokkos::deep_copy(ploss_, hl);
}

void Laser::get_guard(std::vector<double>& buf) const {
    // [old KL-2, old KL-1, X(KL-1), G(KL-1)] of this rank = guard of the next rank
    auto ha = Kokkos::create_mirror_view_and_copy(HostSpace(), a_);
    auto hc = Kokkos::create_mirror_view_and_copy(HostSpace(), carry_);
    const int M = static_cast<int>(ploss_.extent(0)), KL = box_.nloc, nc = 2 * nmod_;
    for (int d = 2; d >= 1; --d)
        for (int j = 0; j < Mn_; ++j)
            for (int c = 0; c < nc; ++c) buf.push_back(ha(KL - d, j, c));
    for (int l = 0; l < static_cast<int>(carry_.extent(0)); ++l)
        for (int j = 0; j < Mn_; ++j)
            for (int c = 0; c < nc; ++c) buf.push_back(hc(l, j, c));
    auto hl = Kokkos::create_mirror_view_and_copy(HostSpace(), ploss_);   // losses of the last local slice
    for (int j = 0; j < M; ++j) buf.push_back(hl(j));
}

void Laser::prepare_slice(int kl, SliceFields& f) {
    if (slab_) { prepare_slice_xyz(kl, f); return; }
    if (nl_ > 0) { prepare_slice_modes(kl, f); return; }
    const int M = grid_.N + 1;
    auto a = a_; auto g = guard_; auto pond = pond_;
    auto aa = f.aa;
    const Real fac = circular_ ? Real(1) : Real(0.5);
    const Real idxi = Real(1) / box_.dxi;
    const int kglob = box_.k0 + kl;
    Kokkos::parallel_for("laser.aa", Range(0, M), KOKKOS_LAMBDA(int j) {
        auto mag = [&](int l) -> Real {   // |a^|^2 at local slice l (may be -1, -2: guard), old level
            if (l >= 0) return a(l, j, 0) * a(l, j, 0) + a(l, j, 1) * a(l, j, 1);
            const int gi = l + 2;   // -2 -> 0, -1 -> 1
            return g(gi, j, 0) * g(gi, j, 0) + g(gi, j, 1) * g(gi, j, 1);
        };
        const Real m0 = fac * mag(kl);
        aa(j) = m0;
        pond(kl, j, 0) = m0;
        const Real m1 = kglob >= 1 ? fac * mag(kl - 1) : Real(0);
        const Real m2 = kglob >= 2 ? fac * mag(kl - 2) : Real(0);
        pond(kl, j, 2) = (Real(3) * m0 - Real(4) * m1 + m2) * Real(0.5) * idxi;
    });
    solver_.gradient(f.aa, f.daa);
    auto daa = f.daa;
    Kokkos::parallel_for("laser.daa", Range(0, M), KOKKOS_LAMBDA(int j) { pond(kl, j, 1) = daa(j); });
}

void Laser::advance_slice(int kl, const MScalar& chis) {
    if (!(dt_ > 0)) return;
    if (nl_ > 0) { advance_modes(kl, chis); return; }
    const View1D chi0 = chis.a0;
    // Unknown X = a^(n+1) - a^n.  Crank-Nicolson in t of  2 d/dt (i k0 - d/dxi) a^ = -H a^:
    //     2 (i k0 - d/dxi) X / dt = -(1/2) H (X + 2 a^n),   H = L0 - chi,
    // i.e. the ODE in xi   dX/dxi = G,   G = i k0 X + (dt/4) H (X + 2 a^n),
    // integrated with the trapezoidal rule from slice k-1 to k (box scheme: second order and
    // neutrally stable in xi and t; laser.xi_scheme = trapezoid). Default laser.xi_scheme = bdf2 (or euler): backward
    // differences towards the head of the box instead.
    // The carry (X, G) of the previous slice comes from the guard for the first local slice.
    const int N = grid_.N;
    auto a = a_; auto an = an_; auto g = guard_; auto carry = carry_;
    auto la = la_; auto lb = lb_; auto lc = lc_;
    auto chi = chi0;
    auto pl = ploss_; auto pond = pond_;
    const bool lossy = losses_;
    auto cpr = cpr_, cpi = cpi_, dpr = dpr_, dpi = dpi_;
    const Real dxi = box_.dxi, dt = dt_, k0 = k0_;
    const bool first = (kl == 0);
    const int scheme = xi_scheme_;
    const bool d2 = d2_;
    const bool axis0 = (l_ > 0) || (grid_.planar && grid_.xb == XBoundary::Wall);   // a^ = 0 at a planar wall too
    const bool per = grid_.periodic();
    auto sw = sw_;
    Kokkos::parallel_for("laser.advance", Range(0, 1), KOKKOS_LAMBDA(int) {
        // trapezoid: carry = (X_{k-1}, G_{k-1});  bdf2 / euler: carry = (X_{k-1}, X_{k-2})
        auto Xp = [&](int j) -> Cx { return first ? Cx{g(2, j, 0), g(2, j, 1)} : Cx{carry(0, j, 0), carry(0, j, 1)}; };
        auto Gp = [&](int j) -> Cx { return first ? Cx{g(3, j, 0), g(3, j, 1)} : Cx{carry(1, j, 0), carry(1, j, 1)}; };
        auto A = [&](int j) -> Cx { return Cx{a(kl, j, 0), a(kl, j, 1)}; };
        // d/dxi X_k = (cd X_k - c1 X_{k-1} - c2 X_{k-2}) / (2 dxi) [trapezoid: 2 (X_k - X_{k-1}) / dxi - G_{k-1}];
        // times 4/dt:  [cd 2/(dt dxi) - 4 i k0/dt - H] X_k = 2/(dt dxi) (c1 X_{k-1} + c2 X_{k-2}) (+ 4/dt G_{k-1}) + 2 H a^n
        const Real cd = scheme == 0 ? Real(4) : (scheme == 1 ? Real(3) : Real(2));
        const Real c1 = scheme == 0 ? Real(4) : (scheme == 1 ? Real(4) : Real(2));
        const Real c2 = scheme == 1 ? Real(-1) : Real(0);
        const Real s0 = Real(2) / (dt * dxi);
        const Real s1 = cd * s0, s2 = Real(4) / dt;
        const Cx alpha{s1, -s2 * k0};   // trapezoid: 8/(dt dxi) - 4 i k0 / dt
        // laser.second_derivative (Laser.hpp):  D X = -(dt/2) H (a^n + X/2) + V/4,  D V = H X,  D = i k0 - d/dxi.
        // With D X_k = dd X_k + (c1 X_{k-1} + c2 X_{k-2}) / (2 dxi) and V_k eliminated:
        //     [alpha - beta H] X_k = 2 H a^n + hist(X) + hV / (dt dd),   beta = 1 - 1/(dt dd),   hV = hist part of D V,
        //     V_k = (H X_k - hV) / dd.   Off: beta = 1, hV = 0.
        const Cx dd{-cd * Real(0.5) / dxi, k0};
        const Cx beta = d2 ? csub(Cx{Real(1), Real(0)}, cdiv(Cx{Real(1) / dt, Real(0)}, dd)) : Cx{Real(1), Real(0)};
        auto hV = [&](int j) -> Cx {
            const Cx v1 = first ? Cx{g(4, j, 0), g(4, j, 1)} : Cx{carry(2, j, 0), carry(2, j, 1)};
            const Cx v2 = first ? Cx{g(5, j, 0), g(5, j, 1)} : Cx{carry(3, j, 0), carry(3, j, 1)};
            return cscale(Real(0.5) / dxi, cadd(cscale(c1, v1), cscale(c2, v2)));
        };
        // H = L - chi + i chi_i at node j: chi_i = P / (k0 <a^2>) absorbs the ionization losses P of the previous slice
        auto Hd = [&](int j, Real bj) -> Cx {
            Real ci = 0;
            if (lossy && pl(j) > Real(0)) {
                const Real aa = pond(kl, j, 0);
                if (aa > Real(1e-30)) ci = pl(j) / (k0 * aa);
            }
            return Cx{bj - chi(j), ci};
        };
        if (per) {
            // periodic planar box: rows 0..N-1 are cyclic (node N = node 0); Sherman-Morrison with two complex
            // Thomas sweeps. sw(j, 0..7): diag, rhs, u, then the Thomas scratch
            auto wrap = [&](int j) { return j < 0 ? j + N : (j >= N ? j - N : j); };
            for (int j = 0; j < N; ++j) {
                const Real aj = la(j), bj = lb(j), cj = lc(j);
                const Cx hd = Hd(j, bj);
                Cx Ha = cmul(hd, A(j));
                Ha = cadd(Ha, cscale(aj, A(wrap(j - 1))));
                Ha = cadd(Ha, cscale(cj, A(wrap(j + 1))));
                const Cx hist = scheme == 0 ? cadd(cscale(c1 * s0, Xp(j)), cscale(s2, Gp(j)))
                                            : cadd(cscale(c1 * s0, Xp(j)), cscale(c2 * s0, Gp(j)));
                const Cx rhs = cadd(hist, cscale(Real(2), Ha));
                const Cx diag = csub(alpha, hd);
                sw(j, 0) = diag.re; sw(j, 1) = diag.im; sw(j, 2) = rhs.re; sw(j, 3) = rhs.im;
            }
            const Real low0 = -la(0), upN = -lc(N - 1);
            const Cx gam = Cx{-sw(0, 0), -sw(0, 1)};
            sw(0, 0) -= gam.re; sw(0, 1) -= gam.im;
            {
                const Cx corr = cdiv(Cx{low0 * upN, Real(0)}, gam);
                sw(N - 1, 0) -= corr.re; sw(N - 1, 1) -= corr.im;
            }
            // two right-hand sides: rhs -> y (into an), u = (gam, 0, .., upN) -> z (into sw 4, 5)
            for (int pass = 0; pass < 2; ++pass) {
                Cx cprev{0, 0}, dprev{0, 0};
                for (int j = 0; j < N; ++j) {
                    const Real low = j > 0 ? -la(j) : Real(0), up = j < N - 1 ? -lc(j) : Real(0);
                    const Cx d = pass == 0 ? Cx{sw(j, 2), sw(j, 3)} : (j == 0 ? gam : (j == N - 1 ? Cx{upN, Real(0)} : Cx{0, 0}));
                    const Cx m = csub(Cx{sw(j, 0), sw(j, 1)}, cscale(low, cprev));
                    const Cx cpj = cdiv(Cx{up, Real(0)}, m);
                    const Cx dpj = cdiv(csub(d, cscale(low, dprev)), m);
                    sw(j, 6) = cpj.re; sw(j, 7) = cpj.im; cpr(j) = dpj.re; cpi(j) = dpj.im;
                    cprev = cpj; dprev = dpj;
                }
                Cx xn{0, 0};
                for (int j = N - 1; j >= 0; --j) {
                    const Cx x = csub(Cx{cpr(j), cpi(j)}, cmul(Cx{sw(j, 6), sw(j, 7)}, xn));
                    if (pass == 0) { an(kl, j, 0) = x.re; an(kl, j, 1) = x.im; }
                    else { sw(j, 4) = x.re; sw(j, 5) = x.im; }
                    xn = x;
                }
            }
            {
                const Cx y0{an(kl, 0, 0), an(kl, 0, 1)}, yN{an(kl, N - 1, 0), an(kl, N - 1, 1)};
                const Cx z0{sw(0, 4), sw(0, 5)}, zN{sw(N - 1, 4), sw(N - 1, 5)};
                const Cx num = cadd(y0, cdiv(cscale(low0, yN), gam));
                const Cx den = cadd(cadd(Cx{Real(1), Real(0)}, z0), cdiv(cscale(low0, zN), gam));
                const Cx fact = cdiv(num, den);
                for (int j = 0; j < N; ++j) {
                    const Cx x = csub(Cx{an(kl, j, 0), an(kl, j, 1)}, cmul(fact, Cx{sw(j, 4), sw(j, 5)}));
                    an(kl, j, 0) = x.re; an(kl, j, 1) = x.im;
                }
                an(kl, N, 0) = an(kl, 0, 0); an(kl, N, 1) = an(kl, 0, 1);
            }
            auto Y = [&](int j) -> Cx { return Cx{an(kl, j, 0) + Real(2) * a(kl, j, 0), an(kl, j, 1) + Real(2) * a(kl, j, 1)}; };
            if (scheme != 0) {
                for (int j = 0; j <= N; ++j) {
                    const Cx xp = Xp(j);
                    carry(1, j, 0) = xp.re; carry(1, j, 1) = xp.im;
                    carry(0, j, 0) = an(kl, j, 0); carry(0, j, 1) = an(kl, j, 1);
                }
            } else {
                for (int j = 0; j < N; ++j) {
                    const Cx X{an(kl, j, 0), an(kl, j, 1)};
                    Cx HY = cmul(Hd(j, lb(j)), Y(j));
                    HY = cadd(HY, cscale(la(j), Y(wrap(j - 1))));
                    HY = cadd(HY, cscale(lc(j), Y(wrap(j + 1))));
                    const Cx G = cadd(cmul(Cx{Real(0), k0}, X), cscale(Real(0.25) * dt, HY));
                    carry(0, j, 0) = X.re; carry(0, j, 1) = X.im;
                    carry(1, j, 0) = G.re; carry(1, j, 1) = G.im;
                }
                for (int c = 0; c < 2; ++c) for (int l = 0; l < 2; ++l) carry(l, N, c) = carry(l, 0, c);
            }
            for (int j = 0; j <= N; ++j) {
                an(kl, j, 0) += a(kl, j, 0);
                an(kl, j, 1) += a(kl, j, 1);
                pl(j) = Real(0);
            }
            return;
        }
        Cx dprev{0, 0}, cprev{0, 0};
        for (int j = 0; j < N; ++j) {
            if (axis0 && j == 0) {   // vortex (l >= 1): a^ = 0 on the axis
                cpr(0) = 0; cpi(0) = 0; dpr(0) = 0; dpi(0) = 0;
                continue;   // cprev = dprev = 0
            }
            const Real aj = j > 0 ? la(j) : Real(0), bj = lb(j), cj = lc(j);
            // H a^n at node j
            const Cx hd = Hd(j, bj);
            Cx Ha = cmul(hd, A(j));
            if (j > 0) Ha = cadd(Ha, cscale(aj, A(j - 1)));
            Ha = cadd(Ha, cscale(cj, A(j + 1)));
            // [8/(dt dxi) - 4 i k0/dt - H] X_k = 8/(dt dxi) X_{k-1} + 4/dt G_{k-1} + 2 H a^n_k
            const Cx hist = scheme == 0 ? cadd(cscale(c1 * s0, Xp(j)), cscale(s2, Gp(j)))
                                        : cadd(cscale(c1 * s0, Xp(j)), cscale(c2 * s0, Gp(j)));
            Cx rhs = cadd(hist, cscale(Real(2), Ha));
            Cx m, cpj, dpj;
            if (d2) {
                rhs = cadd(rhs, cdiv(cscale(Real(1) / dt, hV(j)), dd));
                const Cx low = cscale(-aj, beta), up = cscale(-cj, beta);
                m = csub(csub(alpha, cmul(beta, hd)), cmul(low, cprev));
                cpj = cdiv(up, m);
                dpj = cdiv(csub(rhs, cmul(low, dprev)), m);
            } else {
                const Cx diag = csub(alpha, hd);
                const Real low = -aj, up = -cj;
                m = csub(diag, cscale(low, cprev));
                cpj = cdiv(Cx{up, Real(0)}, m);
                dpj = cdiv(csub(rhs, cscale(low, dprev)), m);
            }
            cpr(j) = cpj.re; cpi(j) = cpj.im; dpr(j) = dpj.re; dpi(j) = dpj.im;
            cprev = cpj; dprev = dpj;
        }
        // back substitution: X into an (temporarily), X_N = 0
        an(kl, N, 0) = Real(0); an(kl, N, 1) = Real(0);
        Cx xn{0, 0};
        for (int j = N - 1; j >= 0; --j) {
            const Cx x = csub(Cx{dpr(j), dpi(j)}, cmul(Cx{cpr(j), cpi(j)}, xn));
            an(kl, j, 0) = x.re; an(kl, j, 1) = x.im;
            xn = x;
        }
        // carry for the next slice: X and G = i k0 X + (dt/4) H (X + 2 a^n); then a^(n+1) = a^n + X
        auto Y = [&](int j) -> Cx { return Cx{an(kl, j, 0) + Real(2) * a(kl, j, 0), an(kl, j, 1) + Real(2) * a(kl, j, 1)}; };
        if (d2) {   // V_k = (H X_k - hV) / dd; carry(2, 3) = (V_k, V_{k-1})
            auto X = [&](int j) -> Cx { return Cx{an(kl, j, 0), an(kl, j, 1)}; };
            for (int j = 0; j <= N; ++j) {
                const Cx vp = first ? Cx{g(4, j, 0), g(4, j, 1)} : Cx{carry(2, j, 0), carry(2, j, 1)};
                Cx V{0, 0};
                if (j < N && !(axis0 && j == 0)) {
                    Cx HX = cmul(Hd(j, lb(j)), X(j));
                    if (j > 0) HX = cadd(HX, cscale(la(j), X(j - 1)));
                    HX = cadd(HX, cscale(lc(j), X(j + 1)));
                    V = cdiv(csub(HX, hV(j)), dd);
                }
                carry(3, j, 0) = vp.re; carry(3, j, 1) = vp.im;
                carry(2, j, 0) = V.re; carry(2, j, 1) = V.im;
            }
        }
        if (scheme != 0) {   // bdf2 / euler: carry = (X_k, X_{k-1})
            for (int j = 0; j <= N; ++j) {
                const Cx xp = Xp(j);
                carry(1, j, 0) = xp.re; carry(1, j, 1) = xp.im;
                carry(0, j, 0) = an(kl, j, 0); carry(0, j, 1) = an(kl, j, 1);
            }
        }
        for (int j = 0; j <= N && scheme == 0; ++j) {
            const Cx X{an(kl, j, 0), an(kl, j, 1)};
            Cx G{0, 0};
            if (j < N) {
                const Real aj = j > 0 ? la(j) : Real(0), bj = lb(j), cj = lc(j);
                Cx HY = cmul(Hd(j, bj), Y(j));
                if (j > 0) HY = cadd(HY, cscale(aj, Y(j - 1)));
                HY = cadd(HY, cscale(cj, Y(j + 1)));
                G = cadd(cmul(Cx{Real(0), k0}, X), cscale(Real(0.25) * dt, HY));
            }
            carry(0, j, 0) = X.re; carry(0, j, 1) = X.im;
            carry(1, j, 0) = G.re; carry(1, j, 1) = G.im;
        }
        for (int j = 0; j <= N; ++j) {
            an(kl, j, 0) += a(kl, j, 0);
            an(kl, j, 1) += a(kl, j, 1);
            pl(j) = Real(0);   // consumed; the ionization of this slice fills it for the next one
        }
    });
}

std::vector<double> Laser::sums() const {
    if (slab_) return sums_xyz();
    auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), a_);
    std::vector<double> S(nl_ > 0 ? 7 : 5, 0.0);
    const int M = grid_.N + 1, KL = box_.nloc, nl = nl_;
    const int nth = 4 * nl + 4;   // azimuths for max |a|
    std::vector<double> ct(static_cast<size_t>(nth * nmod_)), st(ct.size());
    for (int i = 0; i < nth; ++i)
        for (int q = 0; q < nmod_; ++q) {
            ct[size_t(i * nmod_ + q)] = std::cos(2 * PI * i * (q - nl) / nth);
            st[size_t(i * nmod_ + q)] = std::sin(2 * PI * i * (q - nl) / nth);
        }
    for (int kl = 0; kl < KL; ++kl) {
        const double xi = box_.xi_min + (box_.k0 + kl) * box_.dxi;
        for (int j = 0; j < M; ++j) {
            const double dv = grid_.V[j] * box_.dxi;
            if (nl == 0) {
                const double m2 = h(kl, j, 0) * h(kl, j, 0) + h(kl, j, 1) * h(kl, j, 1);
                S[0] += m2 * dv;
                S[1] += m2 * xi_to_user(xi) * dv;   // centroid in the user xi
                S[2] += m2 * grid_.r[j] * grid_.r[j] * dv;
                S[3] = std::max(S[3], std::sqrt(m2));
                S[4] += m2 * xi * xi * dv;
                continue;
            }
            // azimuthal average of |a^|^2 = sum |a_m|^2;  (1/2 pi) Int |a^|^2 (cos, sin) = (Re, -Im) sum a_{n+1} conj(a_n)
            double m2 = 0, s1r = 0, s1i = 0;
            for (int q = 0; q < nmod_; ++q) {
                const double ar = h(kl, j, 2 * q), ai = h(kl, j, 2 * q + 1);
                m2 += ar * ar + ai * ai;
                if (q + 1 < nmod_) {
                    const double br = h(kl, j, 2 * q + 2), bi = h(kl, j, 2 * q + 3);   // a_{n+1} conj(a_n)
                    s1r += br * ar + bi * ai;
                    s1i += bi * ar - br * ai;
                }
            }
            const double r = grid_.r[j];
            S[0] += m2 * dv;
            S[1] += m2 * xi_to_user(xi) * dv;
            S[2] += m2 * r * r * dv;
            S[4] += m2 * xi * xi * dv;
            S[5] += r * s1r * dv;
            S[6] -= r * s1i * dv;   // <y> = -Im sum a_{n+1} conj(a_n)
            if (nmod_ * m2 <= S[3] * S[3]) continue;   // cannot exceed the maximum: |a| <= sqrt(nmod sum |a_m|^2)
            for (int i = 0; i < nth; ++i) {
                double vr = 0, vi = 0;
                for (int q = 0; q < nmod_; ++q) {
                    const double c = ct[size_t(i * nmod_ + q)], s = st[size_t(i * nmod_ + q)];
                    vr += h(kl, j, 2 * q) * c - h(kl, j, 2 * q + 1) * s;
                    vi += h(kl, j, 2 * q) * s + h(kl, j, 2 * q + 1) * c;
                }
                S[3] = std::max(S[3], std::sqrt(vr * vr + vi * vi));
            }
        }
    }
    return S;
}

// ============================================================================ azimuthal modes (laser.m_max >= 1)

void Laser::init_modes(const Config& cfg, const View3D& ainit, bool gaussian,
                       const std::function<std::complex<double>(int, double, double)>& comb) {
    const int M = grid_.N + 1, KL = box_.nloc, nl = nl_;
    auto h = Kokkos::create_mirror_view(a_);
    Kokkos::deep_copy(h, 0.0);
    if (!gaussian && !comb) {   // laser file / comb on the axis: axisymmetric, into the mode m = 0
        auto h0 = Kokkos::create_mirror_view_and_copy(HostSpace(), ainit);
        for (int kl = 0; kl < KL; ++kl)
            for (int j = 0; j < M; ++j) { h(kl, j, 2 * nl) = h0(kl, j, 0); h(kl, j, 2 * nl + 1) = h0(kl, j, 1); }
        mode_info_.push_back("azimuthal modes: the pulse is axisymmetric (mode m = 0); m != 0 grow from the plasma");
        Kokkos::deep_copy(a_, h);
        return;
    }
    // Gaussian (LG_0l) pulse or comb (laser.comb_a) centred at (x0, y0), propagating at the angles (angle_x, angle_y)
    // to the z axis (paraxial: a^ times exp(i k0 (angle_x X + angle_y Y)), X = x - x0, Y = y - y0; a comb line with
    // its own wavenumber k0 + kap_q), sampled at nth azimuths on every radial node and decomposed into the modes
    // m = -L .. L
    const double x0 = cfg.get_double("laser.x0", 0.0), y0 = cfg.get_double("laser.y0", 0.0);
    const double ax = cfg.get_double("laser.angle_x", 0.0), ay = cfg.get_double("laser.angle_y", 0.0);
    std::function<std::complex<double>(int, double, double)> field = comb;
    if (!field) {
        const double a0 = cfg.get_double("laser.a0"), w0 = cfg.get_double("laser.w0"), L0 = cfg.get_double("laser.L0");
        const double xi0 = xi_from_user(cfg.get_double("laser.xi0")), zf = cfg.get_double("laser.focus", 0.0);
        const double zR = 0.5 * k0_ * w0 * w0, s = -zf / zR;
        const std::complex<double> is(1.0, s);
        const double lnorm = l_ > 0 ? std::pow(std::exp(1.0) / l_, 0.5 * l_) : 1.0;
        const double xmin = box_.xi_min, bdx = box_.dxi, k0 = k0_;
        const int bk0 = box_.k0, l = l_;
        field = [=](int kl, double X, double Y) {
            const double xi = xmin + (bk0 + kl) * bdx;
            const double lon = a0 * std::exp(-(xi - xi0) * (xi - xi0) / (L0 * L0));
            std::complex<double> u = lon / is * std::exp(-(X * X + Y * Y) / (w0 * w0) / is);
            if (l > 0) u *= lnorm * std::pow(std::sqrt(2.0) * std::complex<double>(X, Y) / w0, l) * std::pow(is, -l);
            u *= std::polar(1.0, k0 * (ax * X + ay * Y));
            return u;
        };
    }
    const int nth = std::max(64, 16 * (nl + 1));
    std::vector<std::complex<double>> v(static_cast<size_t>(nth));
    double etot = 0, ein = 0;
    for (int kl = 0; kl < KL; ++kl) {
        for (int j = 0; j < M - 1; ++j) {   // a^ = 0 at the wall
            const double r = grid_.r[j];
            double e = 0;
            for (int i = 0; i < nth; ++i) {
                const double th = 2 * PI * i / nth;
                const double X = r * std::cos(th) - x0, Y = r * std::sin(th) - y0;
                const std::complex<double> u = field(kl, X, Y);
                v[size_t(i)] = u;
                e += std::norm(u) / nth;
            }
            double ek = 0;
            for (int m = -nl; m <= nl; ++m) {
                if (j == 0 && m != 0) continue;   // a_m ~ r^|m|
                std::complex<double> am = 0;
                for (int i = 0; i < nth; ++i) am += v[size_t(i)] * std::polar(1.0, -2 * PI * m * i / nth);
                am /= nth;
                h(kl, j, 2 * (m + nl)) = am.real();
                h(kl, j, 2 * (m + nl) + 1) = am.imag();
                ek += std::norm(am);
            }
            etot += e * grid_.V[j];
            ein += ek * grid_.V[j];
        }
    }
    Kokkos::deep_copy(a_, h);
    char b[300];
    std::snprintf(b, sizeof(b), comb ? "azimuthal modes: comb centred at" : "azimuthal modes: pulse centred at (x0, y0) = (%g, %g), angles (%g, %g); part of |a|^2 outside "
                  "|m| <= %d on this rank: %.2e", x0, y0, ax, ay, nl, etot > 0 ? 1 - ein / etot : 0.0);
    mode_info_.push_back(b);
    std::snprintf(b, sizeof(b), "chi coupling: modes |k| <= %d, %d Jacobi sweep(s) per slice (laser.picard); <a^2> to the "
                  "particles in modes 0 .. %d", std::min(2 * nl, nm_), picard_, np_);
    mode_info_.push_back(b);
}

void Laser::prepare_slice_modes(int kl, SliceFields& f) {
    // <a^2> = fac |a^|^2 = sum_k P_k e^{i k theta},  P_k = fac sum_m a_m conj(a_{m-k}); stored for k = 0 .. np as the
    // scalar rows (row 0 = P_0, rows 2k-1, 2k = Re, Im P_k), d/dxi by BDF2 from the two previous slices (old level)
    const int M = grid_.N + 1, nl = nl_, np = np_;
    auto a = a_; auto g = guard_; auto pond = pond_;
    auto lp = f.lp;
    const Real fac = circular_ ? Real(1) : Real(0.5);
    const Real idxi = Real(1) / box_.dxi;
    const int kglob = box_.k0 + kl;
    Kokkos::parallel_for("laser.pmodes", Range(0, M), KOKKOS_LAMBDA(int j) {
        auto A = [&](int l, int q, int c) -> Real { return l >= 0 ? a(l, j, 2 * q + c) : g(l + 2, j, 2 * q + c); };
        for (int k = 0; k <= np; ++k) {
            Real pr[3] = {0, 0, 0}, pi[3] = {0, 0, 0};
            for (int lev = 0; lev < 3; ++lev) {
                if (kglob - lev < 0) continue;
                const int l = kl - lev;
                for (int m = k - nl > -nl ? k - nl : -nl; m <= nl; ++m) {   // m - k >= -nl
                    const int q = m + nl, qk = m - k + nl;
                    const Real ar = A(l, q, 0), ai = A(l, q, 1), br = A(l, qk, 0), bi = A(l, qk, 1);
                    pr[lev] += ar * br + ai * bi;   // a_m conj(a_{m-k})
                    pi[lev] += ai * br - ar * bi;
                }
                pr[lev] *= fac; pi[lev] *= fac;
            }
            const int rr = k == 0 ? 0 : 2 * k - 1, ri = 2 * k;
            lp(rr, j) = pr[0];
            pond(kl, j, 4 * rr) = pr[0];
            pond(kl, j, 4 * rr + 2) = (Real(3) * pr[0] - Real(4) * pr[1] + pr[2]) * Real(0.5) * idxi;
            if (k > 0) {
                lp(ri, j) = pi[0];
                pond(kl, j, 4 * ri) = pi[0];
                pond(kl, j, 4 * ri + 2) = (Real(3) * pi[0] - Real(4) * pi[1] + pi[2]) * Real(0.5) * idxi;
            }
        }
    });
    // radial derivative and value / r of every row (angular number k: ~ r^k on the axis)
    for (int row = 0; row <= 2 * np; ++row) {
        const int k = (row + 1) / 2;
        const View1D src = detail::row_alias(f.lp, row), d = detail::row_alias(f.dlp, row), o = detail::row_alias(f.lpr, row);
        solver_.gradient_n(k, src, d);
        if (k > 0) solver_.over_r_n(k, src, o);
        else Kokkos::deep_copy(o, 0.0);   // not used for k = 0
        Kokkos::parallel_for("laser.pmodes2", Range(0, M), KOKKOS_LAMBDA(int j) {
            pond(kl, j, 4 * row + 1) = d(j);
            pond(kl, j, 4 * row + 3) = o(j);
        });
    }
    if (np >= 0) {   // m = 0 aliases for the code that reads only the axisymmetric part (ionization losses)
        auto aa = f.aa, daa = f.daa, l0 = detail::row_alias(f.lp, 0), d0 = detail::row_alias(f.dlp, 0);
        Kokkos::parallel_for("laser.pmodes3", Range(0, M), KOKKOS_LAMBDA(int j) { aa(j) = l0(j); daa(j) = d0(j); });
    }
}

void Laser::advance_modes(int kl, const MScalar& chis) {
    // The m = 0 scheme of advance_slice for every mode m, with H_m = L_|m| - chi_0 (+ the absorbing part) on the
    // diagonal; the coupling  -sum_{k != 0} chi_k (X + 2 a^n)_{m-k}  on the right-hand side from the previous Jacobi
    // iterate of X (first iterate: X of the previous slice).
    const int N = grid_.N, nl = nl_, nmod = nmod_;
    const int nk = std::min(2 * nl, nm_);
    auto a = a_; auto an = an_; auto g = guard_; auto carry = carry_; auto xa = xa_;
    auto la = lma_; auto lb = lmb_; auto lc = lmc_;
    auto chi = chis.c;
    auto pl = ploss_; auto pond = pond_;
    const bool lossy = losses_;
    auto cpr = tcpr_, cpi = tcpi_, dpr = tdpr_, dpi = tdpi_;
    const Real dxi = box_.dxi, dt = dt_, k0 = k0_;
    const bool first = (kl == 0);
    const int scheme = xi_scheme_;
    const Real cd = scheme == 0 ? Real(4) : (scheme == 1 ? Real(3) : Real(2));
    const Real c1 = scheme == 0 ? Real(4) : (scheme == 1 ? Real(4) : Real(2));
    const Real c2 = scheme == 1 ? Real(-1) : Real(0);
    const Real s0 = Real(2) / (dt * dxi);
    const Real s1 = cd * s0, s2 = Real(4) / dt;
    // previous slice: X_{k-1} (carry 0) and G_{k-1} / X_{k-2} (carry 1)
    Kokkos::parallel_for("laser.m.init", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        for (int c = 0; c < 2 * nmod; ++c) xa(0, j, c) = first ? g(2, j, c) : carry(0, j, c);
    });
    // coupling term at node j for mode index q:  sum_{k != 0} chi_k Y_{m-k},  Y = X (iterate it) + 2 a^n
    auto coupling = KOKKOS_LAMBDA(int it, int j, int q, Real& cr, Real& ci) {
        cr = Real(0); ci = Real(0);
        const int m = q - nl;
        for (int k = -nk; k <= nk; ++k) {
            if (k == 0) continue;
            const int mk = m - k;
            if (mk < -nl || mk > nl) continue;
            const int kk = k > 0 ? k : -k;
            const Real hr = chi(2 * kk - 1, j), hi = k > 0 ? chi(2 * kk, j) : -chi(2 * kk, j);
            const int qk = mk + nl;
            const Real yr = xa(it, j, 2 * qk) + Real(2) * a(kl, j, 2 * qk);
            const Real yi = xa(it, j, 2 * qk + 1) + Real(2) * a(kl, j, 2 * qk + 1);
            cr += hr * yr - hi * yi;
            ci += hr * yi + hi * yr;
        }
    };
    auto Hd = KOKKOS_LAMBDA(int j, Real bj) -> Cx {
        Real cim = 0;
        if (lossy && pl(j) > Real(0)) {
            const Real aa = pond(kl, j, 0);
            if (aa > Real(1e-30)) cim = pl(j) / (k0 * aa);
        }
        return Cx{bj - chi(0, j), cim};
    };
    int cur = 0;
    for (int it = 0; it < picard_; ++it) {
        const int src = cur, dst = 1 - cur;
        Kokkos::parallel_for("laser.m.solve", Range(0, nmod), KOKKOS_LAMBDA(int q) {
            const int m = q - nl, am = m < 0 ? -m : m;
            auto A = [&](int j) -> Cx { return Cx{a(kl, j, 2 * q), a(kl, j, 2 * q + 1)}; };
            auto Xp = [&](int j) -> Cx { return first ? Cx{g(2, j, 2 * q), g(2, j, 2 * q + 1)} : Cx{carry(0, j, 2 * q), carry(0, j, 2 * q + 1)}; };
            auto Gp = [&](int j) -> Cx { return first ? Cx{g(3, j, 2 * q), g(3, j, 2 * q + 1)} : Cx{carry(1, j, 2 * q), carry(1, j, 2 * q + 1)}; };
            const Cx alpha{s1, -s2 * k0};
            Cx dprev{0, 0}, cprev{0, 0};
            for (int j = 0; j < N; ++j) {
                if (m != 0 && j == 0) {   // a_m = 0 on the axis
                    cpr(q, 0) = 0; cpi(q, 0) = 0; dpr(q, 0) = 0; dpi(q, 0) = 0;
                    continue;
                }
                const Real aj = j > 0 ? la(am, j) : Real(0), bj = lb(am, j), cj = lc(am, j);
                const Cx hd = Hd(j, bj);
                Cx Ha = cmul(hd, A(j));
                if (j > 0) Ha = cadd(Ha, cscale(aj, A(j - 1)));
                Ha = cadd(Ha, cscale(cj, A(j + 1)));
                Real cr, ci;
                coupling(src, j, q, cr, ci);
                const Cx hist = scheme == 0 ? cadd(cscale(c1 * s0, Xp(j)), cscale(s2, Gp(j)))
                                            : cadd(cscale(c1 * s0, Xp(j)), cscale(c2 * s0, Gp(j)));
                const Cx rhs = csub(cadd(hist, cscale(Real(2), Ha)), Cx{cr, ci});
                const Cx diag = csub(alpha, hd);
                const Real low = -aj, up = -cj;
                const Cx mm = csub(diag, cscale(low, cprev));
                const Cx cpj = cdiv(Cx{up, Real(0)}, mm);
                const Cx dpj = cdiv(csub(rhs, cscale(low, dprev)), mm);
                cpr(q, j) = cpj.re; cpi(q, j) = cpj.im; dpr(q, j) = dpj.re; dpi(q, j) = dpj.im;
                cprev = cpj; dprev = dpj;
            }
            xa(dst, N, 2 * q) = Real(0); xa(dst, N, 2 * q + 1) = Real(0);
            Cx xn{0, 0};
            for (int j = N - 1; j >= 0; --j) {
                const Cx x = csub(Cx{dpr(q, j), dpi(q, j)}, cmul(Cx{cpr(q, j), cpi(q, j)}, xn));
                xa(dst, j, 2 * q) = x.re; xa(dst, j, 2 * q + 1) = x.im;
                xn = x;
            }
        });
        cur = dst;
    }
    // carry for the next slice and a^(n+1) = a^n + X
    const int fin = cur;
    Kokkos::parallel_for("laser.m.carry", Range(0, nmod), KOKKOS_LAMBDA(int q) {
        const int m = q - nl, am = m < 0 ? -m : m;
        for (int j = 0; j <= N; ++j) {
            const Real xr = xa(fin, j, 2 * q), xi = xa(fin, j, 2 * q + 1);
            if (scheme != 0) {   // bdf2 / euler: carry = (X_k, X_{k-1})
                const Real pr = first ? g(2, j, 2 * q) : carry(0, j, 2 * q), pim = first ? g(2, j, 2 * q + 1) : carry(0, j, 2 * q + 1);
                carry(1, j, 2 * q) = pr; carry(1, j, 2 * q + 1) = pim;
            } else {             // trapezoid: G = i k0 X + (dt/4) H (X + 2 a^n), with the coupling
                Cx G{0, 0};
                if (j < N && !(m != 0 && j == 0)) {
                    auto Y = [&](int jj) -> Cx { return Cx{xa(fin, jj, 2 * q) + Real(2) * a(kl, jj, 2 * q),
                                                           xa(fin, jj, 2 * q + 1) + Real(2) * a(kl, jj, 2 * q + 1)}; };
                    const Real aj = j > 0 ? la(am, j) : Real(0), bj = lb(am, j), cj = lc(am, j);
                    Cx HY = cmul(Hd(j, bj), Y(j));
                    if (j > 0) HY = cadd(HY, cscale(aj, Y(j - 1)));
                    HY = cadd(HY, cscale(cj, Y(j + 1)));
                    Real cr, ci;
                    coupling(fin, j, q, cr, ci);
                    HY = csub(HY, Cx{cr, ci});
                    G = cadd(cmul(Cx{Real(0), k0}, Cx{xr, xi}), cscale(Real(0.25) * dt, HY));
                }
                carry(1, j, 2 * q) = G.re; carry(1, j, 2 * q + 1) = G.im;
            }
        }
    });
    Kokkos::parallel_for("laser.m.update", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        for (int c = 0; c < 2 * nmod; ++c) {
            carry(0, j, c) = xa(fin, j, c);
            an(kl, j, c) = a(kl, j, c) + xa(fin, j, c);
        }
        pl(j) = Real(0);   // consumed; the ionization of this slice fills it for the next one
    });
}

} // namespace quarz
