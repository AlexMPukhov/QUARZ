// Transverse solver of the geometry xyz (grid.geometry = xyz): planar, non-uniform finite-element grid in x and
// Fourier modes in y.
//
// A field is held in two forms:
//   planes  f(i, j)  = f(x_j, y_i),  y_i = -Ly/2 + i Ly/ny, i = 0 .. ny-1   (flat index i (N + 1) + j)
//   modes   f(q, j),  f(x, y) = sum_q f_q(x) phi_q(y),  phi_0 = 1, phi_{2k-1} = cos(k K0 y'), phi_{2k} = sin(k K0 y'),
//           K0 = 2 pi / Ly, y' = y + Ly/2, k = 0 .. K (grid.ky_modes), nq = 2 K + 1 rows
// Every transverse operator d^2/dx^2 + d^2/dy^2 is one tridiagonal system in x per row q (the planar operator minus
// (k K0)^2), so the freedom of the x grid is kept. Products of two fields (chi B, chi a, |a|^2) are formed on the
// planes; ny >= 3 K + 1 keeps them free of aliasing into the K modes.
//
// Particles use hat functions in x and cubic B-splines in y. The spline multiplies a mode k by sinc^4(k K0 dy / 2);
// deposited sources are divided by it, and the fields handed to the particles are divided by it as well ("gather
// planes"), so that a particle anywhere between the planes sees the band-limited field.
//
// B_x, B_y obey (d^2/dx^2 + d^2/dy^2 - chi) B = rhs with chi(x, y) >= 0, which couples the modes. The operator is
// symmetric and definite: preconditioned conjugate gradients, the preconditioner being the same operator with the
// y-average of chi (one tridiagonal solve per mode). A plasma uniform in y needs one iteration.
#pragma once

#include "FieldSolver.hpp"
#include "RadialGrid.hpp"
#include "SliceData.hpp"
#include "Types.hpp"

#include <Kokkos_ScatterView.hpp>

#include <vector>

namespace quarz {

// sources of one slice on the planes: s3(node, comp)
enum SlabSource : int { S3_RT = 0, S3_DRT, S3_JZ, S3_CHI, S3_RHO, S3_NE, S3_NI, S3_JX, S3_JY, S3_SX, S3_SY, S3_N };
// fields of one slice for the particles (gather planes): g3(node, comp); A = <a^2>, AX, AY its derivatives
enum SlabGather : int { G3_WX = 0, G3_WY, G3_EZ, G3_BZ, G3_BX, G3_BY, G3_A, G3_AX, G3_AY, G3_N };

// tridiagonal systems in x, one per mode number k = 0 .. K, factorized (Thomas)
struct SlabFactor {
    View2D cp, im;   // (k, j): c' and 1/m
    View1D a;        // sub-diagonal
};

class SlabSolver {
public:
    SlabSolver(const RadialGrid& grid, const FieldSolver& fs, Real tolerance, int max_iter);

    int nq() const { return nq_; }
    Real ky(int q) const { return k0y_ * ((q + 1) / 2); }

    // planes <-> modes; correct = true: divide by the spline factor sinc^4. The second pair takes component comp of an
    // array (node, comp)
    void to_modes(const View1D& planes, const View2D& modes, bool correct) const;
    void to_planes(const View2D& modes, const View1D& planes, bool correct) const;
    void to_modes(const View2D& planes, int comp, const View2D& modes, bool correct) const;
    void to_planes(const View2D& modes, const View2D& planes, int comp, bool correct) const;
    void to_modes_raw(const Real* planes, int stride, const View2D& modes, bool correct) const;
    void to_planes_raw(const View2D& modes, Real* planes, int stride, bool correct) const;
    void ddx(const View2D& f, const View2D& df, bool odd) const;   // odd: f = 0 at a symmetry plane x = 0
    void ddy(const View2D& f, const View2D& df) const;

    // psi, E_z, W, B_z from the sources s3; fills the gather planes and psi (true values on the planes)
    void solve_explicit(const View2D& s3, const View2D& g3, const View1D& psi);
    // B_x, B_y from J_z, chi and S (after deposit_S); warm start: the solution of the previous slice
    void solve_b(const View2D& s3, const View2D& g3);
    void reset_b();                                  // B = 0 (head of the box)
    const View3D& b_modes() const { return b_; }     // (2, nq, N + 1): warm start, handed to the next rank

    // statistics of the iteration since the last call: solves, iterations, largest count, unconverged solves,
    // largest relative residual
    struct Stats { long solves = 0, iterations = 0, unconverged = 0; int worst = 0; double residual = 0; };
    Stats take_stats() { Stats s = st_; st_ = Stats(); return s; }
    Real tolerance() const { return tol_; }
    int max_iter() const { return maxit_; }

    // chi of the slice for the laser: mean over y and true values on the planes (modes <= K)
    void prepare_chi(const View2D& s3);
    const View1D& chi_planes() const { return chip_; }
    const View1D& chi_mean() const { return chi0_; }

    // host helpers for the output, one value per plane: the true values of a band-limited field from its gather planes
    // (field = true, factor sinc^4), or a density from the particle deposit (field = false, 1 / sinc^4, modes <= K).
    // The operation is a cyclic convolution over the planes, out(i) = sum_l c(l) f(i - l).
    std::vector<double> output_kernel(bool field) const;

    // implementation (public only because nvcc needs device lambdas in public functions)
    void factor(OpKind op, const View1D& chi, SlabFactor& F, bool pin = false) const;   // pin: see solve_b, no plasma
    void tri_solve(const SlabFactor& F, const View2D& rhs, const View2D& x, Real scale) const;
    void negate(const View2D& f) const;
    void zero_dirichlet(OpKind op, const View2D& f) const;
    void apply(OpKind op, const View2D& x, const View2D& out) const;    // out = (-L + chi) x
    Real dot(const View2D& a, const View2D& b) const;                   // sum_q w_q sum_j V_j a b
    void pcg(OpKind op, const SlabFactor& P, const View2D& rhs, const View2D& x);

private:
    const RadialGrid& grid_;
    int N_ = 0, M_ = 0, ny_ = 0, K_ = 0, nq_ = 1, block_ = 1;
    Real k0y_ = 0, tol_ = 1e-6;
    int maxit_ = 50;
    View2D C_, S_;           // (k, i): cos, sin of 2 pi k i / ny
    View1D corr_;            // (k): 1 / sinc^4(k K0 dy / 2)
    struct XOp { View1D a, b, c; int lo = 0, hi = 1; };
    XOp ops_[3];             // L0, L1D, L1F
    static int oi(OpKind k) { return k == OpKind::L0 ? 0 : (k == OpKind::L1D ? 1 : 2); }
    Real fc_ = 0, fc0_ = 0;  // flux rows of L1F
    View1D gm_, g0_, gp_, ir_, V_;
    int glo_ = 0;
    SlabFactor F0_, F1_;     // psi / E_z and B_z (no chi)
    SlabFactor Px_, Py_;     // preconditioners of B_x (L0) and B_y (L1F)
    View3D b_;               // B_x, B_y modes
    View1D chip_, chi0_, pw_, pw2_;
    mutable View2D fold_;
    View2D m1_, m2_, m3_, m4_, r_, z_, p_, q_;
    Stats st_;
};

} // namespace quarz
