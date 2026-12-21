// Per-slice quasi-static field solver on the non-uniform radial grid, for
// azimuthal modes.  All equations reduce to scalar radial problems
//
//     (L_n - chi0) f = rhs,     L_n f = (1/r)(r f')' - n^2 f / r^2 ,   n = 0 .. m_max + 1
//
// with the discretisations
//   n = 0 : lumped-mass linear FEM on the hat functions (conservative, exact Gauss law);
//           axis: regular;  wall: f(R) = 0
//   n >= 1: conservative finite volume of  L_n f = r^{n-1} d/dr[ r^{1-2n} d/dr( r^n f ) ];
//           axis: f(0) = 0;  wall: f(R) = 0  or (n = 1) the flux condition
//           (1/r) d(r f)/dr |_R = g   (used for B_theta of mode 0, g = J_z(R))
// Both are second order on smoothly stretched grids (tests/test_solvers.cpp).
//
// Planar geometry (grid.geometry = planar): every operator is d^2/dx^2 on the hat functions (the same lumped FEM
// with the weight 1 instead of r; L_n has no n^2/r^2 term); the kinds differ only in their boundary rows:
//   L0  (even fields: psi, E_z, B_x, laser): symmetry plane: zero slope; wall: f = 0; periodic
//   L1D (odd fields: B_z):                   symmetry plane: f = 0;      wall: f = 0; periodic
//   L1F (B_y):                               symmetry plane: f = 0;      wall: the flux condition df/dx = g; periodic
// The high end is a wall (f = 0, L1F: the flux condition) or periodic. Periodic boxes: node N is node 0; a problem
// with chi solves the cyclic system (Sherman-Morrison: two tridiagonal solves); a problem without chi is singular
// (constants): the mean of the right-hand side is removed and the solution with zero mean is returned (the mean
// of E_z comes from the longitudinal equation, Simulation).
#pragma once

#include "RadialGrid.hpp"
#include "Tridiag.hpp"

#include <vector>

namespace quarz {

enum class OpKind { L0, L1D, L1F, L2D };

class FieldSolver {
public:
    // nmax: largest angular number n of the operators (m_max + 1: the vector modes k = 1 +- m_max)
    FieldSolver(const RadialGrid& grid, TridiagMethod method, int nmax = 2);
    int nmax() const { return nmax_; }

    // (L - chi) f = rhs.  chi may be an empty View (then chi = 0); wall (only for L1F) supplies g = wall(N).
    //  the right-hand side used is scale * rhs.
    void solve(OpKind op, const View1D& rhs, const View1D& f, const View1D& chi = View1D(),
               const View1D& wall = View1D(), Real scale = Real(1)) const;
    // L_n with Dirichlet rows (n >= 1: f(0) = 0, f(R) = 0;  n = 0: L0, regular axis)
    void solve_n(int n, const View1D& rhs, const View1D& f, const View1D& chi = View1D(), Real scale = Real(1)) const;

    // node derivative df/dr (2nd order on smooth non-uniform grids); df/dr(0) = 0 (even functions)
    void gradient(const View1D& f, const View1D& df) const;
    // derivative of a function vanishing on the axis (odd): df/dr(0) = f_1 / r_1
    void gradient_odd(const View1D& f, const View1D& df) const;
    // f / r, with the axis value f_1 / r_1 (for functions vanishing linearly on the axis); planar: 0
    void over_r(const View1D& f, const View1D& out) const;
    // V-weighted mean of f over the box (periodic: nodes 0..N-1)
    Real mean(const View1D& f) const;
    bool planar() const { return grid_.planar; }
    bool periodic() const { return grid_.periodic(); }
    // for the angular number n: n = 0 gradient (even), n = 1 gradient_odd / over_r, n >= 2 the same with the
    // axis value 0 (f ~ r^n: f' and f/r vanish on the axis)
    void gradient_n(int n, const View1D& f, const View1D& df) const;
    void over_r_n(int n, const View1D& f, const View1D& out) const;

    // Radial smoothing filter  f <- (1 - div a^2 grad)^{-1} f  for angular number n = 0 .. nmax
    // (the scalar filter applied to each Cartesian component / azimuthal mode). a2mid: a^2 at the
    // cell mid points (N values). n = 0: lumped FEM with a zero-flux wall (conserves sum V_j f_j and
    // constants); n >= 1: finite volume, the axis and wall values are passed through unchanged
    // (the wall value of S enters the flux condition of B_theta). Green's function in 2D
    // for constant a: K_0(r/a) / (2 pi a^2).
    void set_filter(const std::vector<Real>& a2mid);
    bool filter_on() const { return filter_on_; }
    void filter(int n, const View1D& f) const;

    const RadialGrid& grid() const { return grid_; }
    // tridiagonal coefficients of the m = 0 operator L0 (rows 0..N-1; row N is the Dirichlet row 0 1 0)
    void l0_coefficients(View1D& a, View1D& b, View1D& c) const { a = L0_.a; b = L0_.b; c = L0_.c; }
    // rows, boundary kinds and stencils for the solver of the geometry xyz (Slab.hpp)
    void op_rows(OpKind k, View1D& a, View1D& b, View1D& c, int& lo, int& hi) const {
        const Op& o = op(k);
        a = o.a; b = o.b; c = o.c; lo = o.lo; hi = o.hi;
    }
    void flux_coefficients(Real& low, Real& high) const { low = flux_coef0_; high = flux_coef_; }
    void gradient_stencils(View1D& gm, View1D& g0, View1D& gp, View1D& ir, int& lo) const {
        gm = gc_m_; g0 = gc_0_; gp = gc_p_; ir = inv_r_; lo = glo_;
    }
    // the same for L_n, any n >= 0 (n >= 1: finite volume, rows 0 and N Dirichlet; laser envelope with e^{i n theta})
    void ln_coefficients(int n, View1D& a, View1D& b, View1D& c) const;

    // boundary rows: lo / hi = 0 natural (the row of the operator; RZ axis, planar symmetry plane of an even field),
    // 1 Dirichlet (identity row, f = 0), 2 flux condition (wall value g); cyclic: periodic (aT, cT without the
    // corners a(0), c(N-1); aP, cP: the same with row 0 pinned for the singular problems)
    struct Op {
        View1D a, b, c;
        bool flux = false; bool axis_regular = false;
        int lo = 0, hi = 1;
        bool cyclic = false;
        View1D aT, cT, cP;
        Real a0 = 0, cN1 = 0;
    };
    // the periodic solve of rows 0..N-1 (bw, dw prepared, row N an identity row); x(N) = x(0). Public: it holds
    // KOKKOS_LAMBDAs (CUDA extended lambdas cannot live in private member functions)
    void cyclic_solve(const Op& o, const View1D& bw, const View1D& dw, const View1D& x, bool singular) const;

private:
    const Op& op(OpKind k) const;
    void build_planar();
    void finish_op(Op& o, const std::vector<Real>& a, const std::vector<Real>& b, const std::vector<Real>& c,
                   const std::string& tag) const;

    const RadialGrid& grid_;
    TridiagSolver tri_;
    Op L0_, L1D_, L1F_, L2D_;
    std::vector<Op> Ln_;          // L_n with Dirichlet rows, n = 0 .. nmax (Ln_[0] = L0_, [1] = L1D_, [2] = L2D_)
    std::vector<Op> F_;           // smoothing filter operators, n = 0 .. nmax
    int nmax_ = 2;
    bool filter_on_ = false;
    View1D fw_;                   // filter work array
    Real flux_coef_ = 0;          // coefficient of g in the last row of L1F
    Real flux_coef0_ = 0;         // planar wall: coefficient of g in the first row of L1F
    int glo_ = 0;                 // gradient at node 0: 0 symmetry axis / plane, 1 one-sided (wall), 2 periodic
    View1D V_, zw_, uw_, sm_;     // node volumes; periodic scratch
    View1D bw_, dw_;              // work arrays
    View1D gc_m_, gc_0_, gc_p_;   // gradient stencils
    View1D inv_r_;                // 1/r_j (axis: 1/r_1)
};

} // namespace quarz
