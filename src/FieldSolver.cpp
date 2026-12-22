#include "FieldSolver.hpp"

#include <cmath>
#include <vector>

namespace quarz {

namespace {
View1D to_device(const char* name, const std::vector<Real>& v) {
    View1D d(std::string(name), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
}

// rows of the finite-volume operator L_n (n >= 1) with f(0) = 0 and f(R) = 0 (rows 0 and N: Dirichlet):
//   L_n f = r^{n-1} (D_{j+1/2} - D_{j-1/2}) / dV,  D_{j+1/2} = (r_{j+1}^n f_{j+1} - r_j^n f_j) / (h_j r_{j+1/2}^{2n-1}).
// Self-adjoint with the weights r_j dV_j and negative definite.
void fv_rows(const RadialGrid& g, int n, std::vector<Real>& a, std::vector<Real>& b, std::vector<Real>& c) {
    const int N = g.N, M = N + 1;
    a.assign(M, 0); b.assign(M, 0); c.assign(M, 0);
    b[0] = 1.0;   // f(0) = 0
    b[N] = 1.0;   // f(R) = 0
    auto kp = [&](int j) { return 1.0 / (g.h[j] * std::pow(g.rmid[j], 2 * n - 1)); };
    for (int j = 1; j < N; ++j) {
        const Real dV = 0.5 * (g.h[j] + g.h[j - 1]);
        const Real pre = std::pow(g.r[j], n - 1) / dV;
        c[j] = pre * std::pow(g.r[j + 1], n) * kp(j);
        a[j] = pre * std::pow(g.r[j - 1], n) * kp(j - 1);
        b[j] = -pre * std::pow(g.r[j], n) * (kp(j) + kp(j - 1));
    }
}
} // namespace

void FieldSolver::ln_coefficients(int n, View1D& a, View1D& b, View1D& c) const {
    if (n == 0 || grid_.planar) { l0_coefficients(a, b, c); return; }
    std::vector<Real> ha, hb, hc;
    fv_rows(grid_, n, ha, hb, hc);
    a = to_device("Ln.a", ha); b = to_device("Ln.b", hb); c = to_device("Ln.c", hc);
}

FieldSolver::FieldSolver(const RadialGrid& g, TridiagMethod method, int nmax)
    : grid_(g), tri_(g.N + 1, method), nmax_(nmax < 2 ? 2 : nmax) {
    const int N = g.N;
    const int M = N + 1;
    V_ = to_device("fs.V", g.V);
    bw_ = View1D("fs.bw", M);
    dw_ = View1D("fs.dw", M);
    if (g.planar) { build_planar(); return; }

    // ---- n = 0: lumped-mass FEM, rows 0..N-1, Dirichlet at N
    {
        std::vector<Real> a(M, 0), b(M, 0), c(M, 0);
        for (int j = 0; j < N; ++j) {
            const Real invV = 2 * PI / g.V[j];
            a[j] = (j > 0) ? g.rmid[j - 1] / g.h[j - 1] * invV : 0.0;
            c[j] = g.rmid[j] / g.h[j] * invV;
            b[j] = -(a[j] + c[j]);
        }
        b[N] = 1.0;
        L0_.a = to_device("L0.a", a); L0_.b = to_device("L0.b", b); L0_.c = to_device("L0.c", c);
        L0_.axis_regular = true;
    }

    // ---- n >= 1: finite volume  L_n f = r^{n-1} (D_{j+1/2} - D_{j-1/2}) / dV,
    //      D_{j+1/2} = (r_{j+1}^n f_{j+1} - r_j^n f_j) / (h_j r_{j+1/2}^{2n-1})
    auto build_fv = [&](int n, bool flux, Op& op, const char* tag) {
        std::vector<Real> a, b, c;
        fv_rows(g, n, a, b, c);
        auto kp = [&](int j) { return 1.0 / (g.h[j] * std::pow(g.rmid[j], 2 * n - 1)); };
        if (flux) {   // (D_R - D_{N-1/2}) / (h_{N-1}/2) = rhs,  D_R = g  (n = 1 only)
            const Real dV = 0.5 * g.h[N - 1];
            const Real k = kp(N - 1) / dV;
            a[N] = g.r[N - 1] * k;
            b[N] = -g.r[N] * k;
            flux_coef_ = 1.0 / dV;
        } else {
            b[N] = 1.0;
        }
        std::string s(tag);
        op.a = to_device((s + ".a").c_str(), a);
        op.b = to_device((s + ".b").c_str(), b);
        op.c = to_device((s + ".c").c_str(), c);
        op.flux = flux;
        op.axis_regular = false;
    };
    build_fv(1, false, L1D_, "L1D");
    build_fv(1, true, L1F_, "L1F");
    build_fv(2, false, L2D_, "L2D");
    Ln_.resize(nmax_ + 1);
    Ln_[0] = L0_; Ln_[1] = L1D_; Ln_[2] = L2D_;
    for (int n = 3; n <= nmax_; ++n) build_fv(n, false, Ln_[n], ("L" + std::to_string(n) + "D").c_str());

    // ---- gradient stencils
    std::vector<Real> gm(M, 0), g0(M, 0), gp(M, 0), ir(M, 0);
    for (int j = 1; j < N; ++j) {
        const Real hm = g.h[j - 1], hp = g.h[j];
        const Real den = hm * hp * (hm + hp);
        gp[j] = hm * hm / den;
        gm[j] = -hp * hp / den;
        g0[j] = (hp * hp - hm * hm) / den;
    }
    {
        const Real h1 = g.h[N - 1], h2 = (N >= 2) ? g.h[N - 2] : g.h[N - 1];
        const Real s = h1 + h2;
        g0[N] = (2 * h1 + h2) / (h1 * s);
        gm[N] = -s / (h1 * h2);
        gp[N] = h1 / (h2 * s);
    }
    for (int j = 1; j <= N; ++j) ir[j] = 1.0 / g.r[j];
    ir[0] = 1.0 / g.r[1];
    gc_m_ = to_device("fs.gm", gm); gc_0_ = to_device("fs.g0", g0); gc_p_ = to_device("fs.gp", gp);
    inv_r_ = to_device("fs.ir", ir);
    L0_.lo = 0; L0_.hi = 1;
    L1D_.lo = 1; L1D_.hi = 1;
    L1F_.lo = 1; L1F_.hi = 2;
    L2D_.lo = 1; L2D_.hi = 1;
}

void FieldSolver::finish_op(Op& o, const std::vector<Real>& a, const std::vector<Real>& b, const std::vector<Real>& c,
                            const std::string& tag) const {
    const int N = grid_.N;
    o.a = to_device((tag + ".a").c_str(), a);
    o.b = to_device((tag + ".b").c_str(), b);
    o.c = to_device((tag + ".c").c_str(), c);
    o.flux = (o.hi == 2);
    o.axis_regular = (o.lo != 1);
    if (o.cyclic) {
        std::vector<Real> aT(a), cT(c), cP(c);
        o.a0 = a[0]; o.cN1 = c[N - 1];
        aT[0] = 0; cT[N - 1] = 0; aT[N] = 0; cT[N] = 0;
        cP = cT; cP[0] = 0;
        o.aT = to_device((tag + ".aT").c_str(), aT);
        o.cT = to_device((tag + ".cT").c_str(), cT);
        o.cP = to_device((tag + ".cP").c_str(), cP);
    }
}

// planar: d^2/dx^2 on the hat functions, V_j = Int W_j dx; the operator kinds differ in their boundary rows
void FieldSolver::build_planar() {
    const RadialGrid& g = grid_;
    const int N = g.N, M = N + 1;
    const bool per = g.periodic();
    const bool sym = g.xb == XBoundary::Symmetric;
    // interior rows (and row 0 / N as natural rows of a symmetry plane / periodic box)
    std::vector<Real> ia(M, 0), ib(M, 0), ic(M, 0);
    for (int j = 0; j <= N; ++j) {
        const Real iv = 1.0 / g.V[j];
        Real a = 0, c = 0;
        if (j > 0) a = iv / g.h[j - 1];
        else if (per) a = iv / g.h[N - 1];
        if (j < N) c = iv / g.h[j];
        ia[j] = a; ic[j] = c; ib[j] = -(a + c);
    }
    flux_coef_ = 2.0 / g.h[N - 1];
    flux_coef0_ = 2.0 / g.h[0];
    auto make = [&](Op& o, int lo, int hi, const char* tag) {
        std::vector<Real> a(ia), b(ib), c(ic);
        o.lo = per ? 0 : lo; o.hi = per ? 1 : hi; o.cyclic = per;
        if (per) { b[N] = 1; a[N] = c[N] = 0; }
        else {
            if (o.lo == 1) { a[0] = c[0] = 0; b[0] = 1; }
            if (o.lo == 2) { a[0] = 0; c[0] = flux_coef0_ / g.h[0]; b[0] = -c[0]; }   // (D_1/2 - g) / (h_0/2)
            if (o.hi == 1) { a[N] = c[N] = 0; b[N] = 1; }
            if (o.hi == 2) { c[N] = 0; a[N] = flux_coef_ / g.h[N - 1]; b[N] = -a[N]; }   // (g - D_N-1/2) / (h/2)
        }
        finish_op(o, a, b, c, tag);
    };
    // lo: 0 natural (zero slope at the symmetry plane), 1 Dirichlet, 2 flux; a wall at the low end: Dirichlet / flux
    make(L0_, sym ? 0 : 1, 1, "P0");
    make(L1D_, 1, 1, "P1D");
    make(L1F_, sym ? 1 : 2, 2, "P1F");
    make(L2D_, 1, 1, "P2D");
    Ln_.assign(nmax_ + 1, L1D_);   // (solve_n is not used in planar geometry: m_max = 0)
    Ln_[0] = L0_;
    // gradient stencils (interior as in RZ)
    std::vector<Real> gm(M, 0), g0(M, 0), gp(M, 0), ir(M, 0);
    for (int j = 1; j < N; ++j) {
        const Real hm = g.h[j - 1], hp = g.h[j];
        const Real den = hm * hp * (hm + hp);
        gp[j] = hm * hm / den;
        gm[j] = -hp * hp / den;
        g0[j] = (hp * hp - hm * hm) / den;
    }
    {
        const Real h1 = g.h[N - 1], h2 = (N >= 2) ? g.h[N - 2] : g.h[N - 1];
        const Real s = h1 + h2;
        g0[N] = (2 * h1 + h2) / (h1 * s);
        gm[N] = -s / (h1 * h2);
        gp[N] = h1 / (h2 * s);
    }
    if (per) {   // node 0 (= node N): neighbours N-1 and 1
        glo_ = 2;
        const Real hm = g.h[N - 1], hp = g.h[0];
        const Real den = hm * hp * (hm + hp);
        gp[0] = hm * hm / den; gm[0] = -hp * hp / den; g0[0] = (hp * hp - hm * hm) / den;
    } else if (!sym) {   // wall: one-sided, df(0) = g0 f0 + gm f1 + gp f2
        glo_ = 1;
        const Real h1 = g.h[0], h2 = (N >= 2) ? g.h[1] : g.h[0];
        const Real s = h1 + h2;
        g0[0] = -(2 * h1 + h2) / (h1 * s);
        gm[0] = s / (h1 * h2);
        gp[0] = -h1 / (h2 * s);
    } else {
        glo_ = 0;
    }
    for (int j = 1; j <= N; ++j) ir[j] = g.r[j] != 0 ? 1.0 / g.r[j] : 0.0;
    ir[0] = 1.0 / g.h[0];   // gradient_odd at the symmetry plane: f_1 / h_0
    gc_m_ = to_device("fs.gm", gm); gc_0_ = to_device("fs.g0", g0); gc_p_ = to_device("fs.gp", gp);
    inv_r_ = to_device("fs.ir", ir);
    if (per) { zw_ = View1D("fs.zw", M); uw_ = View1D("fs.uw", M); sm_ = View1D("fs.sm", 2); }
}

Real FieldSolver::mean(const View1D& f) const {
    const int N = grid_.N;
    const int n = grid_.periodic() ? N : N + 1;
    auto V = V_;
    Real s = 0, v = 0;
    Kokkos::parallel_reduce("fs.mean", Range(0, n), KOKKOS_LAMBDA(int j, Real& acc) { acc += V(j) * f(j); }, s);
    for (int j = 0; j < n; ++j) v += grid_.V[j];
    return s / v;
}

void FieldSolver::cyclic_solve(const Op& o, const View1D& bw, const View1D& dw, const View1D& x, bool singular) const {
    const int N = grid_.N;
    if (singular) {
        // constants are in the kernel: remove the mean of the right-hand side, pin x_0 = 0, return zero mean
        const Real md = mean(dw);
        auto d = dw; auto b = bw;
        Kokkos::parallel_for("fs.pin", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
            if (j == 0 || j == N) { d(j) = Real(0); b(j) = Real(1); }
            else d(j) -= md;
        });
        tri_.solve(o.aT, bw, o.cP, dw, x);
        const Real mx = mean(x);
        Kokkos::parallel_for("fs.unpin", Range(0, N + 1), KOKKOS_LAMBDA(int j) { x(j) -= mx; });
        Kokkos::parallel_for("fs.image", Range(0, 1), KOKKOS_LAMBDA(int) { x(N) = x(0); });
        return;
    }
    // Sherman-Morrison: A = T + u v^T, u = (gamma, 0, .., c_{N-1}), v = (1, 0, .., a_0 / gamma)
    auto b = bw; auto u = uw_; auto z = zw_; auto sm = sm_;
    const Real a0 = o.a0, cN1 = o.cN1;
    Kokkos::parallel_for("fs.sm_prep", Range(0, 1), KOKKOS_LAMBDA(int) {
        const Real gam = -b(0);
        sm(0) = gam;
        b(0) -= gam;
        b(N - 1) -= a0 * cN1 / gam;
    });
    Kokkos::parallel_for("fs.sm_u", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        u(j) = (j == 0) ? sm(0) : (j == N - 1 ? cN1 : Real(0));
    });
    tri_.solve(o.aT, bw, o.cT, dw, x);
    tri_.solve(o.aT, bw, o.cT, uw_, zw_);
    Kokkos::parallel_for("fs.sm_fact", Range(0, 1), KOKKOS_LAMBDA(int) {
        const Real gam = sm(0);
        sm(1) = (x(0) + a0 * x(N - 1) / gam) / (Real(1) + z(0) + a0 * z(N - 1) / gam);
    });
    Kokkos::parallel_for("fs.sm_fix", Range(0, N), KOKKOS_LAMBDA(int j) { x(j) -= sm(1) * z(j); });
    Kokkos::parallel_for("fs.image", Range(0, 1), KOKKOS_LAMBDA(int) { x(N) = x(0); });
}

void FieldSolver::set_filter(const std::vector<Real>& a2) {
    const RadialGrid& g = grid_;
    const int N = g.N, M = N + 1;
    filter_on_ = false;
    for (int j = 0; j < N; ++j)
        if (a2[j] > 0) filter_on_ = true;
    if (!filter_on_) return;
    fw_ = View1D("fs.fw", M);
    if (g.planar) {   // (1 - a^2 d^2/dx^2): n = 0 zero flux at the ends, n >= 1 the end values pass unchanged
        const bool per = g.periodic();
        F_.resize(nmax_ + 1);
        for (int n = 0; n <= nmax_; ++n) {
            std::vector<Real> a(M, 0), b(M, 1), c(M, 0);
            for (int j = 0; j <= N; ++j) {
                const Real iv = 1.0 / g.V[j];
                Real am = (j > 0) ? a2[j - 1] / g.h[j - 1] * iv : (per ? a2[N - 1] / g.h[N - 1] * iv : 0.0);
                Real cp = (j < N) ? a2[j] / g.h[j] * iv : 0.0;
                if (!per && n >= 1 && (j == 0 || j == N)) am = cp = 0;
                if (per && j == N) am = cp = 0;
                a[j] = -am; c[j] = -cp; b[j] = 1 + am + cp;
            }
            F_[n].lo = 0; F_[n].hi = 0; F_[n].cyclic = per;
            finish_op(F_[n], a, b, c, "F" + std::to_string(n));
            F_[n].axis_regular = true;
        }
        return;
    }
    // n = 0: (V_j f_j - a^2 flux differences) = V_j s_j; flux_{j+1/2} = 2 pi a^2 r_{j+1/2} (f_{j+1} - f_j) / h_j
    {
        std::vector<Real> a(M, 0), b(M, 1), c(M, 0);
        for (int j = 0; j <= N; ++j) {
            const Real invV = 2 * PI / g.V[j];
            const Real am = (j > 0) ? a2[j - 1] * g.rmid[j - 1] / g.h[j - 1] * invV : 0.0;
            const Real cp = (j < N) ? a2[j] * g.rmid[j] / g.h[j] * invV : 0.0;   // zero-flux wall
            a[j] = -am; c[j] = -cp; b[j] = 1 + am + cp;
        }
        F_.resize(nmax_ + 1);
        F_[0].a = to_device("F0.a", a); F_[0].b = to_device("F0.b", b); F_[0].c = to_device("F0.c", c);
        F_[0].axis_regular = true;
    }
    // n >= 1: finite volume as L_n, with a^2 inside the flux
    for (int n = 1; n <= nmax_; ++n) {
        std::vector<Real> a(M, 0), b(M, 1), c(M, 0);
        auto kp = [&](int j) { return a2[j] / (g.h[j] * std::pow(g.rmid[j], 2 * n - 1)); };
        for (int j = 1; j < N; ++j) {
            const Real dV = 0.5 * (g.h[j] + g.h[j - 1]);
            const Real pre = std::pow(g.r[j], n - 1) / dV;
            c[j] = -pre * std::pow(g.r[j + 1], n) * kp(j);
            a[j] = -pre * std::pow(g.r[j - 1], n) * kp(j - 1);
            b[j] = 1 + pre * std::pow(g.r[j], n) * (kp(j) + kp(j - 1));
        }
        const std::string s = "F" + std::to_string(n);
        F_[n].a = to_device((s + ".a").c_str(), a);
        F_[n].b = to_device((s + ".b").c_str(), b);
        F_[n].c = to_device((s + ".c").c_str(), c);
        F_[n].axis_regular = false;
    }
}

void FieldSolver::filter(int n, const View1D& f) const {
    if (!filter_on_) return;
    const Op& o = F_[n];
    const int N = grid_.N;
    auto b0 = o.b; auto bw = bw_; auto dw = dw_;
    Kokkos::parallel_for("fs.filter_prep", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        bw(j) = b0(j);
        dw(j) = f(j);   // n >= 1: rows 0 and N are identity rows (values passed through unchanged)
    });
    if (o.cyclic) cyclic_solve(o, bw, dw, fw_, false);
    else tri_.solve(o.a, bw, o.c, dw, fw_);
    Kokkos::deep_copy(f, fw_);
}

const FieldSolver::Op& FieldSolver::op(OpKind k) const {
    switch (k) {
        case OpKind::L0: return L0_;
        case OpKind::L1D: return L1D_;
        case OpKind::L1F: return L1F_;
        default: return L2D_;
    }
}

void FieldSolver::solve(OpKind k, const View1D& rhs, const View1D& f, const View1D& chi, const View1D& wall,
                        Real scale) const {
    const Op& o = op(k);
    const int N = grid_.N;
    auto b0 = o.b;
    auto bw = bw_;
    auto dw = dw_;
    const bool has_chi = chi.extent(0) > 0;
    const bool flux = o.flux;
    const bool regular = o.axis_regular;
    const bool flux0 = (o.lo == 2);
    const bool cyc = o.cyclic;
    const Real fc = flux_coef_, fc0 = flux_coef0_;
    // planar, B_y between two walls (dB_y/dx given at both): without electrons the constant is free. The solution of zero
    // mean is taken (as in SlabSolver::solve_b, which explains it); width of the box X = r_N - r_0, limit <chi> X^2 < 1e-9
    bool pin = false;
    if (flux && flux0 && !cyc) {
        const Real X = grid_.r[N] - grid_.r[0];
        pin = !has_chi || !(mean(chi) * X * X > Real(1e-9));
    }
    Kokkos::parallel_for("fs.prep", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        const bool dirichlet_row = (j == N && (!flux || cyc)) || (j == 0 && !regular);
        if (dirichlet_row) { bw(j) = b0(j); dw(j) = Real(0); return; }
        bw(j) = has_chi ? b0(j) - chi(j) : b0(j);
        dw(j) = scale * rhs(j);
        if (j == N && flux) dw(j) -= fc * wall(N);
        if (j == 0 && flux0) dw(j) += fc0 * wall(0);
        if (j == 0 && pin) bw(j) -= Kokkos::fabs(b0(j));
    });
    if (pin) {
        tri_.solve(o.a, bw, o.c, dw, f);
        const Real m = mean(f);
        Kokkos::parallel_for("fs.zero_mean", Range(0, N + 1), KOKKOS_LAMBDA(int j) { f(j) -= m; });
        return;
    }
    if (cyc) {
        // without chi (or with chi = 0 everywhere) the periodic problem is singular
        const bool singular = !has_chi || !(mean(chi) > Real(0));
        cyclic_solve(o, bw, dw, f, singular);
        return;
    }
    tri_.solve(o.a, bw, o.c, dw, f);
}

void FieldSolver::solve_n(int n, const View1D& rhs, const View1D& f, const View1D& chi, Real scale) const {
    const Op& o = Ln_[n];
    const int N = grid_.N;
    auto b0 = o.b;
    auto bw = bw_;
    auto dw = dw_;
    const bool has_chi = chi.extent(0) > 0;
    const bool regular = o.axis_regular;
    Kokkos::parallel_for("fs.prep_n", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        const bool dirichlet_row = (j == N) || (j == 0 && !regular);
        if (dirichlet_row) { bw(j) = b0(j); dw(j) = Real(0); return; }
        bw(j) = has_chi ? b0(j) - chi(j) : b0(j);
        dw(j) = scale * rhs(j);
    });
    tri_.solve(o.a, bw, o.c, dw, f);
}

void FieldSolver::gradient_n(int n, const View1D& f, const View1D& df) const {
    if (n == 0) { gradient(f, df); return; }
    gradient_odd(f, df);
    if (n >= 2) Kokkos::deep_copy(Kokkos::subview(df, 0), Real(0));
}

void FieldSolver::over_r_n(int n, const View1D& f, const View1D& out) const {
    over_r(f, out);
    if (n >= 2) Kokkos::deep_copy(Kokkos::subview(out, 0), Real(0));
}

void FieldSolver::gradient(const View1D& f, const View1D& df) const {
    const int N = grid_.N;
    auto gm = gc_m_; auto g0 = gc_0_; auto gp = gc_p_;
    const int lo = glo_;
    Kokkos::parallel_for("fs.grad", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        if (lo == 2 && (j == 0 || j == N)) { df(j) = gm(0) * f(N - 1) + g0(0) * f(0) + gp(0) * f(1); return; }
        if (lo == 1 && j == 0) { df(0) = g0(0) * f(0) + gm(0) * f(1) + gp(0) * f(2); return; }
        if (j == 0) { df(0) = Real(0); return; }
        if (j == N) { df(N) = g0(N) * f(N) + gm(N) * f(N - 1) + gp(N) * f(N - 2); return; }
        df(j) = gm(j) * f(j - 1) + g0(j) * f(j) + gp(j) * f(j + 1);
    });
}

void FieldSolver::gradient_odd(const View1D& f, const View1D& df) const {
    const int N = grid_.N;
    auto gm = gc_m_; auto g0 = gc_0_; auto gp = gc_p_; auto ir = inv_r_;
    const int lo = glo_;
    Kokkos::parallel_for("fs.grad_odd", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        if (lo == 2 && (j == 0 || j == N)) { df(j) = gm(0) * f(N - 1) + g0(0) * f(0) + gp(0) * f(1); return; }
        if (lo == 1 && j == 0) { df(0) = g0(0) * f(0) + gm(0) * f(1) + gp(0) * f(2); return; }
        if (j == 0) { df(0) = f(1) * ir(0); return; }
        if (j == N) { df(N) = g0(N) * f(N) + gm(N) * f(N - 1) + gp(N) * f(N - 2); return; }
        df(j) = gm(j) * f(j - 1) + g0(j) * f(j) + gp(j) * f(j + 1);
    });
}

void FieldSolver::over_r(const View1D& f, const View1D& out) const {
    const int N = grid_.N;
    auto ir = inv_r_;
    if (grid_.planar) { Kokkos::deep_copy(out, 0.0); return; }   // Cartesian: no 1/r terms
    Kokkos::parallel_for("fs.over_r", Range(0, N + 1), KOKKOS_LAMBDA(int j) {
        out(j) = (j == 0 ? f(1) : f(j)) * ir(j);
    });
}

} // namespace quarz
