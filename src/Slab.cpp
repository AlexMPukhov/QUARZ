#include "Slab.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace quarz {

namespace {
constexpr int MAXB = 64;   // nodes per block of the transforms on a host backend (vectorized over x)

View1D dev1(const char* name, const std::vector<Real>& v) {
    View1D d(std::string(name), v.size());
    auto h = Kokkos::create_mirror_view(d);
    for (size_t i = 0; i < v.size(); ++i) h(i) = v[i];
    Kokkos::deep_copy(d, h);
    return d;
}
View2D row_view(const View3D& a, int c) { return Kokkos::subview(a, c, Kokkos::ALL, Kokkos::ALL); }
} // namespace

SlabSolver::SlabSolver(const RadialGrid& g, const FieldSolver& fs, Real tol, int maxit)
    : grid_(g), N_(g.N), M_(g.N + 1), ny_(g.ny), K_(g.ky_modes), nq_(2 * g.ky_modes + 1), tol_(tol), maxit_(maxit) {
    block_ = exec_is_host() ? MAXB : 1;
    k0y_ = 2 * PI / g.Ly;
    C_ = View2D("slab.C", K_ + 1, ny_);
    S_ = View2D("slab.S", K_ + 1, ny_);
    {
        auto c = Kokkos::create_mirror_view(C_);
        auto s = Kokkos::create_mirror_view(S_);
        for (int k = 0; k <= K_; ++k)
            for (int i = 0; i < ny_; ++i) {
                const double ph = 2 * PI * ((static_cast<long long>(k) * i) % ny_) / ny_;
                c(k, i) = std::cos(ph); s(k, i) = std::sin(ph);
            }
        Kokkos::deep_copy(C_, c); Kokkos::deep_copy(S_, s);
        std::vector<Real> co(K_ + 1, 1.0);
        for (int k = 1; k <= K_; ++k) {
            const double u = PI * k / ny_;
            co[k] = std::pow(u / std::sin(u), 4);
        }
        corr_ = dev1("slab.corr", co);
    }
    const OpKind kinds[3] = {OpKind::L0, OpKind::L1D, OpKind::L1F};
    for (int i = 0; i < 3; ++i) fs.op_rows(kinds[i], ops_[i].a, ops_[i].b, ops_[i].c, ops_[i].lo, ops_[i].hi);
    fs.flux_coefficients(fc0_, fc_);
    fs.gradient_stencils(gm_, g0_, gp_, ir_, glo_);
    V_ = dev1("slab.V", g.V);
    b_ = View3D("slab.b", 2, nq_, M_);
    chip_ = View1D("slab.chip", static_cast<size_t>(ny_) * M_);
    pw_ = View1D("slab.pw", static_cast<size_t>(ny_) * M_);
    pw2_ = View1D("slab.pw2", static_cast<size_t>(ny_) * M_);
    chi0_ = View1D("slab.chi0", M_);
    fold_ = View2D("slab.fold", ny_, M_);
    for (View2D* v : {&m1_, &m2_, &m3_, &m4_, &r_, &z_, &p_, &q_}) *v = View2D("slab.work", nq_, M_);
    factor(OpKind::L0, View1D(), F0_);
    factor(OpKind::L1D, View1D(), F1_);
}

// ---------------------------------------------------------------------------- transforms in y
// Direct sums over the half range: with e_i = f_i + f_{ny-i} and o_i = f_i - f_{ny-i} the cos rows need only e and the
// sin rows only o. ny and K are small (tens to a few hundred), any ny is allowed, and one code serves CPU and GPU.
void SlabSolver::to_modes(const View1D& f, const View2D& m, bool correct) const { to_modes_raw(f.data(), 1, m, correct); }
void SlabSolver::to_modes(const View2D& f, int c, const View2D& m, bool correct) const { to_modes_raw(f.data() + c, static_cast<int>(f.extent(1)), m, correct); }
void SlabSolver::to_planes(const View2D& m, const View1D& f, bool correct) const { to_planes_raw(m, f.data(), 1, correct); }
void SlabSolver::to_planes(const View2D& m, const View2D& f, int c, bool correct) const { to_planes_raw(m, f.data() + c, static_cast<int>(f.extent(1)), correct); }

void SlabSolver::to_modes_raw(const Real* f, int st, const View2D& m, bool correct) const {
    const int M = M_, ny = ny_, H = ny / 2, L = (ny - 1) / 2, B = block_, nb = (M + B - 1) / B;
    auto w = fold_; auto C = C_; auto S = S_; auto co = corr_;
    Kokkos::parallel_for("slab.fold", Range(0, (L + 1) * nb), KOKKOS_LAMBDA(int n) {
        const int i = n / nb, j0 = (n % nb) * B, j1 = j0 + B < M ? j0 + B : M;
        if (i == 0) {
            for (int j = j0; j < j1; ++j) w(0, j) = f[static_cast<size_t>(j) * st];
            if (2 * H == ny) for (int j = j0; j < j1; ++j) w(H, j) = f[(static_cast<size_t>(H) * M + j) * st];
            return;
        }
        const Real* a = f + static_cast<size_t>(i) * M * st;
        const Real* b = f + static_cast<size_t>(ny - i) * M * st;
        Real* e = &w(i, 0); Real* o = &w(ny - i, 0);
        if (st == 1) for (int j = j0; j < j1; ++j) { e[j] = a[j] + b[j]; o[j] = a[j] - b[j]; }
        else for (int j = j0; j < j1; ++j) { const Real u = a[j * st], v = b[j * st]; e[j] = u + v; o[j] = u - v; }
    });
    const Real nrm = Real(1) / ny;
    Kokkos::parallel_for("slab.to_modes", Range(0, nq_ * nb), KOKKOS_LAMBDA(int n) {
        const int q = n / nb, j0 = (n % nb) * B, len = (j0 + B < M ? j0 + B : M) - j0;
        const int k = (q + 1) / 2;
        const bool sn = q > 0 && q % 2 == 0;
        Real acc[MAXB];
        for (int j = 0; j < len; ++j) acc[j] = Real(0);
        if (!sn)
            for (int i = 0; i <= H; ++i) {
                const Real c = C(k, i);
                const Real* e = &w(i, j0);
                for (int j = 0; j < len; ++j) acc[j] += c * e[j];
            }
        else
            for (int i = 1; i <= L; ++i) {
                const Real c = S(k, i);
                const Real* o = &w(ny - i, j0);
                for (int j = 0; j < len; ++j) acc[j] += c * o[j];
            }
        const Real s = (q == 0 ? nrm : Real(2) * nrm) * (correct ? co(k) : Real(1));
        Real* out = &m(q, j0);
        for (int j = 0; j < len; ++j) out[j] = s * acc[j];
    });
}

void SlabSolver::to_planes_raw(const View2D& m, Real* f, int st, bool correct) const {
    const int M = M_, ny = ny_, H = ny / 2, L = (ny - 1) / 2, B = block_, nb = (M + B - 1) / B, K = K_;
    auto C = C_; auto S = S_; auto co = corr_;
    Kokkos::parallel_for("slab.to_planes", Range(0, (H + 1) * nb), KOKKOS_LAMBDA(int n) {
        const int i = n / nb, j0 = (n % nb) * B, len = (j0 + B < M ? j0 + B : M) - j0;
        Real e[MAXB], o[MAXB];
        const Real* m0 = &m(0, j0);
        for (int j = 0; j < len; ++j) { e[j] = m0[j]; o[j] = Real(0); }
        for (int k = 1; k <= K; ++k) {
            const Real s = correct ? co(k) : Real(1);
            const Real c = s * C(k, i), d = s * S(k, i);
            const Real* mc = &m(2 * k - 1, j0);
            const Real* ms = &m(2 * k, j0);
            for (int j = 0; j < len; ++j) { e[j] += c * mc[j]; o[j] += d * ms[j]; }
        }
        Real* a = f + (static_cast<size_t>(i) * M + j0) * st;
        if (st == 1) for (int j = 0; j < len; ++j) a[j] = e[j] + o[j];
        else for (int j = 0; j < len; ++j) a[j * st] = e[j] + o[j];
        if (i >= 1 && i <= L) {
            Real* b = f + (static_cast<size_t>(ny - i) * M + j0) * st;
            for (int j = 0; j < len; ++j) b[j * st] = e[j] - o[j];
        }
    });
}

std::vector<double> SlabSolver::output_kernel(bool field) const {
    std::vector<double> c(ny_, 1.0 / ny_);
    for (int l = 0; l < ny_; ++l)
        for (int k = 1; k <= K_; ++k) {
            const double u = PI * k / ny_, sc = std::pow(std::sin(u) / u, 4);
            c[l] += 2.0 / ny_ * (field ? sc : 1 / sc) * std::cos(2 * PI * ((static_cast<long long>(k) * l) % ny_) / ny_);
        }
    return c;
}

// ---------------------------------------------------------------------------- derivatives
void SlabSolver::ddx(const View2D& f, const View2D& df, bool odd) const {   // FieldSolver::gradient / gradient_odd
    const int N = N_, lo = glo_;
    auto gm = gm_; auto g0 = g0_; auto gp = gp_; auto ir = ir_;
    Kokkos::parallel_for("slab.ddx", Range(0, nq_), KOKKOS_LAMBDA(int q) {
        for (int j = 1; j < N; ++j) df(q, j) = gm(j) * f(q, j - 1) + g0(j) * f(q, j) + gp(j) * f(q, j + 1);
        if (lo == 1) df(q, 0) = g0(0) * f(q, 0) + gm(0) * f(q, 1) + gp(0) * f(q, 2);
        else df(q, 0) = odd ? f(q, 1) * ir(0) : Real(0);
        df(q, N) = g0(N) * f(q, N) + gm(N) * f(q, N - 1) + gp(N) * f(q, N - 2);
    });
}

void SlabSolver::ddy(const View2D& f, const View2D& df) const {   // (c cos + s sin)' = k (s cos - c sin)
    const int M = M_;
    const Real k0 = k0y_;
    Kokkos::parallel_for("slab.ddy", Range(0, K_ + 1), KOKKOS_LAMBDA(int k) {
        if (k == 0) { for (int j = 0; j < M; ++j) df(0, j) = Real(0); return; }
        const Real kk = k0 * k;
        for (int j = 0; j < M; ++j) {
            const Real c = f(2 * k - 1, j), s = f(2 * k, j);
            df(2 * k - 1, j) = kk * s;
            df(2 * k, j) = -kk * c;
        }
    });
}

// ---------------------------------------------------------------------------- tridiagonal systems in x
void SlabSolver::factor(OpKind op, const View1D& chi, SlabFactor& F, bool pin) const {
    const int N = N_;
    const XOp& o = ops_[oi(op)];
    if (F.cp.extent(0) == 0) { F.cp = View2D("slab.cp", K_ + 1, M_); F.im = View2D("slab.im", K_ + 1, M_); }
    F.a = o.a;
    auto a = o.a; auto b = o.b; auto c = o.c; auto cp = F.cp; auto im = F.im;
    const bool hc = chi.extent(0) > 0;
    const bool d0 = o.lo == 1, dN = o.hi == 1;
    const Real k0 = k0y_;
    Kokkos::parallel_for("slab.factor", Range(0, K_ + 1), KOKKOS_LAMBDA(int k) {
        const Real k2 = (k0 * k) * (k0 * k);
        Real prev = Real(0);
        for (int j = 0; j <= N; ++j) {
            const bool dir = (j == 0 && d0) || (j == N && dN);
            Real bj = dir ? b(j) : b(j) - k2 - (hc ? chi(j) : Real(0));
            if (pin && k == 0 && j == 0) bj -= Kokkos::fabs(b(0));
            const Real mi = Real(1) / (bj - (j > 0 ? a(j) * prev : Real(0)));
            im(k, j) = mi;
            prev = j < N ? c(j) * mi : Real(0);
            cp(k, j) = prev;
        }
    });
}

void SlabSolver::zero_dirichlet(OpKind op, const View2D& f) const {
    const int N = N_;
    const bool d0 = ops_[oi(op)].lo == 1, dN = ops_[oi(op)].hi == 1;
    Kokkos::parallel_for("slab.dirichlet", Range(0, nq_), KOKKOS_LAMBDA(int q) {
        if (d0) f(q, 0) = Real(0);
        if (dN) f(q, N) = Real(0);
    });
}

// x = (L - chi0)^{-1} (scale rhs); the Dirichlet rows of rhs must be zero; x may be rhs
void SlabSolver::tri_solve(const SlabFactor& F, const View2D& rhs, const View2D& x, Real scale) const {
    const int N = N_;
    auto a = F.a; auto cp = F.cp; auto im = F.im;
    Kokkos::parallel_for("slab.tri", Range(0, nq_), KOKKOS_LAMBDA(int q) {
        const int k = (q + 1) / 2;
        Real d = scale * rhs(q, 0) * im(k, 0);
        x(q, 0) = d;
        for (int j = 1; j <= N; ++j) {
            d = (scale * rhs(q, j) - a(j) * d) * im(k, j);
            x(q, j) = d;
        }
        for (int j = N - 1; j >= 0; --j) {
            d = x(q, j) - cp(k, j) * d;
            x(q, j) = d;
        }
    });
}

// ---------------------------------------------------------------------------- psi, E_z, W, B_z
void SlabSolver::solve_explicit(const View2D& s3, const View2D& g3, const View1D& psi) {
    // (d_x^2 - k^2) psi = -(rho - J_z);  W = -grad psi
    to_modes(s3, S3_RT, m1_, true);
    zero_dirichlet(OpKind::L0, m1_);
    tri_solve(F0_, m1_, m2_, Real(-1));
    to_planes(m2_, psi, false);
    ddx(m2_, m3_, false); negate(m3_);
    to_planes(m3_, g3, G3_WX, true);
    ddy(m2_, m3_); negate(m3_);
    to_planes(m3_, g3, G3_WY, true);
    // E_z = d psi / d xi
    to_modes(s3, S3_DRT, m1_, true);
    zero_dirichlet(OpKind::L0, m1_);
    tri_solve(F0_, m1_, m2_, Real(-1));
    to_planes(m2_, g3, G3_EZ, true);
    // (d_x^2 - k^2) B_z = -(d_x J_y - d_y J_x);  J_y is even at a symmetry plane
    to_modes(s3, S3_JY, m1_, true);
    ddx(m1_, m2_, false);
    to_modes(s3, S3_JX, m1_, true);
    ddy(m1_, m3_);
    {
        const int M = M_;
        auto a = m2_; auto b = m3_;
        Kokkos::parallel_for("slab.curl", Range(0, nq_), KOKKOS_LAMBDA(int q) { for (int j = 0; j < M; ++j) a(q, j) = b(q, j) - a(q, j); });
    }
    zero_dirichlet(OpKind::L1D, m2_);
    tri_solve(F1_, m2_, m3_, Real(1));
    to_planes(m3_, g3, G3_BZ, true);
}

// ---------------------------------------------------------------------------- B_x, B_y
void SlabSolver::negate(const View2D& f) const {
    const int M = M_;
    Kokkos::parallel_for("slab.neg", Range(0, nq_), KOKKOS_LAMBDA(int q) { for (int j = 0; j < M; ++j) f(q, j) = -f(q, j); });
}

void SlabSolver::reset_b() { Kokkos::deep_copy(b_, 0.0); }

void SlabSolver::prepare_chi(const View2D& s3) {
    to_modes(s3, S3_CHI, m1_, true);
    to_planes(m1_, chip_, false);
    Kokkos::deep_copy(chi0_, detail::row_alias(m1_, 0));
}

void SlabSolver::solve_b(const View2D& s3, const View2D& g3) {
    const int M = M_, N = N_;
    prepare_chi(s3);
    factor(OpKind::L0, chi0_, Px_);
    // Between two walls the y average of B_y is fixed by the plasma response only: with chi = 0 any constant solves
    // d^2 B_y/dx^2 = d_x J_z with dB_y/dx = J_z at both walls, and round-off would choose it. Without electrons (chi so
    // small that it is lost in round-off) take the solution of zero mean: int B_y dx = int E_x dx = 0 between plates of
    // one potential, which is also the limit chi -> 0 of a uniform plasma. The extra diagonal term of `pin` makes the
    // system regular and leaves x_0 = 0 for a compatible right-hand side.
    Real cs = 0, vs = 0;
    {
        auto c0 = chi0_; auto V = V_;
        Kokkos::parallel_reduce("slab.chi_mean", Range(0, M), KOKKOS_LAMBDA(int j, Real& a, Real& b) { a += V(j) * c0(j); b += V(j); }, cs, vs);
    }
    const bool empty = ops_[2].lo == 2 && !(cs * vs > Real(1e-9));   // <chi> X^2, X = width of the box = sum V
    if (empty) factor(OpKind::L1F, View1D(), Py_, true);
    else factor(OpKind::L1F, chi0_, Py_);
    // right-hand sides:  (L - chi) B_x = -(d_y J_z + S_y),   (L - chi) B_y = d_x J_z + S_x
    to_modes(s3, S3_JZ, m1_, true);
    ddy(m1_, m2_);
    to_modes(s3, S3_SY, m3_, true);
    {
        auto a = m2_; auto b = m3_;
        Kokkos::parallel_for("slab.rhs_bx", Range(0, nq_), KOKKOS_LAMBDA(int q) { for (int j = 0; j < M; ++j) a(q, j) = -(a(q, j) + b(q, j)); });
    }
    zero_dirichlet(OpKind::L0, m2_);
    pcg(OpKind::L0, Px_, m2_, row_view(b_, 0));
    ddx(m1_, m2_, false);
    to_modes(s3, S3_SX, m3_, true);
    {
        auto a = m2_; auto b = m3_; auto jz = m1_;
        const Real fc = fc_, fc0 = fc0_;
        const bool f0 = ops_[2].lo == 2;
        Kokkos::parallel_for("slab.rhs_by", Range(0, nq_), KOKKOS_LAMBDA(int q) {
            for (int j = 0; j < M; ++j) a(q, j) += b(q, j);
            a(q, N) -= fc * jz(q, N);             // conducting wall: dB_y/dx = J_z
            if (f0) a(q, 0) += fc0 * jz(q, 0);
        });
    }
    zero_dirichlet(OpKind::L1F, m2_);
    if (empty) {
        auto by = row_view(b_, 1); auto V = V_;
        tri_solve(Py_, m2_, by, Real(1));
        Real m = 0;
        Kokkos::parallel_reduce("slab.by_mean", Range(0, M), KOKKOS_LAMBDA(int j, Real& a) { a += V(j) * by(0, j); }, m);
        m /= vs;
        Kokkos::parallel_for("slab.by_shift", Range(0, M), KOKKOS_LAMBDA(int j) { by(0, j) -= m; });
    } else pcg(OpKind::L1F, Py_, m2_, row_view(b_, 1));
    to_planes(row_view(b_, 0), g3, G3_BX, true);
    to_planes(row_view(b_, 1), g3, G3_BY, true);
}

void SlabSolver::apply(OpKind op, const View2D& x, const View2D& out) const {
    const int N = N_, M = M_;
    const XOp& o = ops_[oi(op)];
    auto a = o.a; auto b = o.b; auto c = o.c;
    auto chi = chip_; auto f = pw_;
    const Real k0 = k0y_;
    to_planes(x, f, false);
    Kokkos::parallel_for("slab.chib", Range(0, ny_), KOKKOS_LAMBDA(int i) {
        const size_t o0 = static_cast<size_t>(i) * M;
        for (int j = 0; j < M; ++j) f(o0 + j) *= chi(o0 + j);
    });
    to_modes(f, out, false);
    Kokkos::parallel_for("slab.apply", Range(0, nq_), KOKKOS_LAMBDA(int q) {
        const Real kk = k0 * ((q + 1) / 2), k2 = kk * kk;
        for (int j = 0; j <= N; ++j) {
            Real l = (b(j) - k2) * x(q, j);
            if (j > 0) l += a(j) * x(q, j - 1);
            if (j < N) l += c(j) * x(q, j + 1);
            out(q, j) -= l;
        }
    });
    zero_dirichlet(op, out);
}

Real SlabSolver::dot(const View2D& a, const View2D& b) const {
    const int M = M_;
    auto V = V_;
    Real s = 0;
    Kokkos::parallel_reduce("slab.dot", Range(0, nq_), KOKKOS_LAMBDA(int q, Real& acc) {
        Real t = 0;
        for (int j = 0; j < M; ++j) t += V(j) * a(q, j) * b(q, j);
        acc += q == 0 ? t : Real(0.5) * t;
    }, s);
    return s;
}

// (L - chi) x = rhs, solved as (-L + chi) x = -rhs; x holds the initial guess (its Dirichlet rows are zero).
// Convergence is measured in the norm of the preconditioner: sqrt(<r, P^-1 r> / <b, P^-1 b>) < tolerance.
void SlabSolver::pcg(OpKind op, const SlabFactor& P, const View2D& rhs, const View2D& x) {
    const int M = M_;
    auto r = r_; auto z = z_; auto p = p_; auto q = q_;
    tri_solve(P, rhs, z, Real(1));             // P^-1 b with b = -rhs, P = -(L - chi0)
    const Real bb = -dot(rhs, z);
    ++st_.solves;
    if (!(bb > Real(0))) { Kokkos::deep_copy(x, 0.0); return; }
    apply(op, x, q);
    Kokkos::parallel_for("slab.r0", Range(0, nq_), KOKKOS_LAMBDA(int n) { for (int j = 0; j < M; ++j) r(n, j) = -rhs(n, j) - q(n, j); });
    tri_solve(P, r, z, Real(-1));
    Real rz = dot(r, z);
    Kokkos::deep_copy(p, z);
    int it = 0;
    const Real goal = tol_ * tol_ * bb;
    while (rz > goal && it < maxit_) {
        apply(op, p, q);
        const Real pq = dot(p, q);
        if (!(pq > Real(0))) break;            // chi not positive enough (truncated modes of a very sharp sheath)
        const Real al = rz / pq;
        Kokkos::parallel_for("slab.cg1", Range(0, nq_), KOKKOS_LAMBDA(int n) {
            for (int j = 0; j < M; ++j) { x(n, j) += al * p(n, j); r(n, j) -= al * q(n, j); }
        });
        tri_solve(P, r, z, Real(-1));
        const Real rn = dot(r, z);
        const Real be = rn / rz;
        rz = rn;
        ++it;
        Kokkos::parallel_for("slab.cg2", Range(0, nq_), KOKKOS_LAMBDA(int n) { for (int j = 0; j < M; ++j) p(n, j) = z(n, j) + be * p(n, j); });
    }
    st_.iterations += it;
    st_.worst = std::max(st_.worst, it);
    if (rz > goal) ++st_.unconverged;
    st_.residual = std::max(st_.residual, std::sqrt(std::max(0.0, double(rz / bb))));
}

} // namespace quarz
