// Laser envelope solver (axisymmetric, m = 0) on the non-uniform radial grid.
//
// The laser vector potential is  a(r, xi, t) = Re[ a^(r, xi, t) exp(-i k0 xi) ],  xi = t - z,
// k0 = omega0 / omega_p.  Without the second time derivative (slowly varying in the frame
// moving with c) the envelope obeys
//
//     [ grad_perp^2 + 2 d/dt ( i k0 - d/dxi ) ] a^ = chi a^ ,   chi = sum_s q_s^2 n_s / (m_s gamma_s),
//
// where chi is the plasma susceptibility (the same chi = sum q^2 w / (m Delta) per volume that
// enters the B_perp solve).  Discretisation, time step n -> n+1 (dt of the beam push), for the
// increment X = a^(n+1) - a^n:
//   * Crank-Nicolson in t:   dX/dxi = G = i k0 X + (dt/4) (grad_perp^2 - chi)(X + 2 a^n);
//   * this ODE in xi is integrated with the trapezoidal rule from slice k-1 to slice k, which
//     the sweep from the head of the box has just produced (the laser must vanish at the head
//     of the box).  Both directions are centred: second order; in vacuum every Fourier mode
//     keeps its amplitude (|g| = 1) and the march in xi damps (|z| < 1) instead of amplifying;
//   * grad_perp^2 = the m = 0 operator L0 of the field solver (lumped FEM on the hat functions).
// Each slice is one complex tridiagonal solve (Thomas, one thread; dominated by the plasma
// work for typical grids).
//
// Coupling to the plasma (ponderomotive force, time-averaged): with <a^2> = |a^|^2 / 2
// (linear polarisation; |a^|^2 for circular) the plasma particles use
//     gamma = (1 + p_perp^2 + qhat^2 <a^2> + Delta^2) / (2 Delta),
//     dp_perp/dxi  += - qhat^2 grad_perp <a^2> / (2 Delta)          (qhat = q/m)
// and Delta = gamma - p_z is unchanged (d/dt + d/dz of a function of xi vanishes).  Beam
// particles get the kick  du/dt = - qhat^2 grad <a^2> / (2 gamma_bar),  gamma_bar^2 = 1 + u^2 + qhat^2 <a^2>,
// with d/dz = -d/dxi.  The ponderomotive potential is evaluated at time level n.
//
// Vortex: laser.l = l >= 1 gives an LG_0l pulse a^(r) e^{i l theta}; |a^|^2 stays axisymmetric, grad_perp^2 -> L_l.
//
// Azimuthal modes (laser.m_max = L >= 1, L <= grid.m_max): a^(r, theta) = sum_{m=-L..L} a_m(r) e^{i m theta}, every
// a_m complex (a^ is complex, so +m and -m are independent). Each mode obeys the envelope equation with L_|m|
// (a_m ~ r^|m| on the axis: a_m(0) = 0 for m != 0) and the modes are coupled by the azimuthal parts of chi:
//     (chi a^)_m = sum_k chi_k a_{m-k},   chi_k = <chi e^{-i k theta}>  (k = -min(2L, M) .. min(2L, M), |m - k| <= L)
// The diagonal (chi_0) is implicit as for m = 0; the coupling is iterated (Jacobi over the modes, laser.picard
// sweeps, default 2, starting from the increment X of the previous slice). The ponderomotive potential
// <a^2> = fac |a^|^2 is a scalar mode field up to min(2L, grid.m_max); plasma and beam particles get its radial and
// azimuthal gradient. The ionization losses act as an absorbing chi_0 (azimuthal average). laser.m_max = 0: the
// m = 0 code above, unchanged (bit-identical).
// Limitations: the d/dxi discretisation is accurate while the local wavenumber stays close to k0
// (|k - k0| dxi << 1); no second time derivative (no backward-propagating light) unless laser.second_derivative = on.
//
// Second derivative (laser.second_derivative = on, default off; m = 0 envelope, bdf2 or euler). With the steps read as
// planes z = s (t and s give the same equation when the second derivative is dropped) the full wave equation is
//     d2a/ds2 + 2 D da/ds + H a = 0,   D = i k0 - d/dxi,  H = grad_perp^2 - chi.
// Its forward wave to the next order (one step of the continued fraction, Pade [1/1] of the square root) is
//     da/ds = -(2 D - (2 D)^-1 H)^-1 H a,
// so that light of frequency w in a plasma has the index (4 + 3 chi)/(4 + chi), chi = -1/w^2 (the exact index is
// sqrt(1 + chi), without the term 1 + chi/2). Written for the increment X with an auxiliary field V:
//     D X = -(ds/2) H (a + X/2) + V/4,   D V = H X :
// both are marched from the head of the box like the envelope itself (both roots are damped in xi), with one
// tridiagonal solve per slice. No backward wave.
#pragma once

#include "Beam.hpp"
#include "Config.hpp"
#include "FieldSolver.hpp"
#include "RadialGrid.hpp"
#include "SliceData.hpp"

#include <array>
#include <complex>
#include <functional>
#include <string>
#include <vector>

namespace quarz {

class SlabSolver;   // Slab.hpp

class Laser {
public:
    // nm: grid.m_max (the laser modes laser.m_max must not exceed it)
    Laser(const Config& cfg, const RadialGrid& grid, const FieldSolver& solver, const BeamGrid& box, Real t0, Real dt,
          int nm = 0, SlabSolver* slab = nullptr);   // slab: geometry xyz (LaserXYZ.cpp)

    Real k0() const { return k0_; }
    int modes() const { return nl_; }        // laser.m_max L (0: axisymmetric envelope)
    int pmodes() const { return np_; }       // modes of <a^2> passed to the particles: min(2L, grid.m_max)
    bool circular() const { return circular_; }
    Real pol_angle() const { return pol_; }   // geometry xyz, linear polarization (field ionization)
    std::string description() const;

    // start of a sweep: the envelope advanced in the previous sweep becomes the current one
    void begin_step();
    // from the upstream rank: a^n of slices k0-2, k0-1, the carry (X, G) of slice k0-1 and the ionization losses of
    // slice k0-1 (applied at k0): (8 (2L + 1) + 1) M doubles (9 M for L = 0; xyz: 8 (2K + 1) M + ny M)
    void set_guard(const double* p);
    void get_guard(std::vector<double>& buf) const;   // the same for the last local slices
    size_t guard_size() const { return (d2_ ? 12 : 8) * static_cast<size_t>(nmod_) * static_cast<size_t>(Mn_) + ploss_.extent(0); }

    // laser.ionization_losses (default on): the ionization of slice k adds to loss() the energy per unit volume and
    // unit xi that the laser must give (PlasmaSpecies::ionize); the advance of slice k+1, where the new electrons
    // first enter chi, removes it with an absorbing (imaginary) susceptibility  chi -> chi - i P / (k0 <a^2>),
    // which takes  d(k0^2 <a^2>)/dt = -P  from the cycle-averaged laser energy density. Empty view when off.
    bool second_derivative() const { return d2_; }
    const View1D& loss() const { return ploss_; }
    bool losses() const { return losses_; }

    // slice kl: <a^2>, d<a^2>/dr (into f.aa, f.daa; with modes f.lp, f.dlp, f.lpr) and the beam ponderomotive arrays
    void prepare_slice(int kl, SliceFields& f);
    // slice kl: advance the envelope to the next time level with the plasma susceptibility chi (modes 0 .. M)
    void advance_slice(int kl, const MScalar& chi);
    void end_sweep() { advanced_ = true; }

    // (local slice, node, comp): L = 0: <a^2>, d<a^2>/dr, d<a^2>/dxi (3 comps) at the current time (beam push);
    // L >= 1: 4 comps {<a^2>, d/dr, d/dxi, <a^2>/r} for every scalar row of the mode field (row 0, rows 2k-1, 2k)
    const View3D& ponderomotive() const { return pond_; }
    // (local slice, node, 2 (2L + 1)): Re, Im of the current envelope modes a_m, m = -L .. L (L = 0: Re, Im of a^)
    const View3D& envelope() const { return a_; }
    // checkpoints: the envelope at the start of the next step (a^n+1 once the sweep is done)
    const View3D& current() const { return advanced_ ? an_ : a_; }
    void restore(const View3D& a) { Kokkos::deep_copy(a_, a); advanced_ = false; }

    // per-rank sums for diagnostics: {sum |a|^2 dV, sum |a|^2 xi dV, sum |a|^2 r^2 dV, max |a|, sum |a|^2 xi^2 dV}
    // (|a|^2 averaged over theta); with modes also {sum |a|^2 x dV, sum |a|^2 y dV}
    std::vector<double> sums() const;

    // implementation of the azimuthal modes (public only because nvcc needs device lambdas in public functions)
    void init_modes(const Config& cfg, const View3D& a0tmp, bool gaussian,
                    const std::function<std::complex<double>(int, double, double)>& comb = {});
    void prepare_slice_modes(int kl, SliceFields& f);
    void advance_modes(int kl, const MScalar& chi);

    // geometry xyz (LaserXYZ.cpp): the envelope in Fourier modes in y; a_(local slice, q (N + 1) + j, {Re, Im})
    bool xyz() const { return slab_ != nullptr; }
    int log_size() const { return nl_ > 0 || slab_ ? 7 : 5; }   // number of sums()
    Kokkos::View<Real***, Kokkos::LayoutRight, HostSpace> envelope_planes() const;   // (slice, node, 2)
    struct XStats { long solves = 0, iterations = 0, unconverged = 0; int worst = 0; double residual = 0; };
    XStats take_stats() {
        XStats r{xsolves_, xit_, xbad_, xworst_, xres_};
        xsolves_ = xit_ = xbad_ = 0; xworst_ = 0; xres_ = 0;
        return r;
    }
    // implementation (public for the device lambdas)
    void setup_xyz();
    void init_xyz(const Config& cfg, const View3D& a0tmp);
    void prepare_slice_xyz(int kl, SliceFields& f);
    void advance_slice_xyz(int kl, const View2D& s3) { if (dt_ > 0) advance_xyz(kl, s3); }
    void advance_xyz(int kl, const View2D& s3);
    void xyz_losses(int kl);
    std::vector<double> sums_xyz() const;
    void xyz_load(const View3D& src, int l, const View2D& re, const View2D& im) const;
    double xyz_peak(int kl) const;
    void xyz_abs2(const View3D& src, int l, const View1D& out) const;
    void xyz_put(int kl, int comp, const View2D& g3, int gcomp) const;
    void xyz_dot(const View2D& ur, const View2D& ui, const View2D& vr, const View2D& vi, Real* out) const;
    void xyz_apply(const View2D& re, const View2D& im, const View2D& ore, const View2D& oim) const;
    void xyz_precond(const View2D& rr, const View2D& ri, const View2D& zr, const View2D& zi) const;

private:
    SlabSolver* slab_ = nullptr;
    int Mn_ = 0;                            // nodes per slice of the envelope arrays: N + 1, xyz: (2 K + 1)(N + 1)
    View2D xw_[12];                         // xyz scratch, modes (q, j)
    View1D xp_[2], xa0_, xa1_, xa2_, xV_;   // xyz scratch on the planes; <a^2> of the last slices; V_j
    View1D xci_;                            // xyz: absorbing part of chi (ionization losses) on the planes
    bool xlossy_ = false;                   // xyz: xci_ is not zero in this slice
    Real pol_ = 0;                          // laser.pol_angle (xyz): direction of a linear polarization, rad from x
    View3D xfac_;                           // xyz preconditioner factors (k, j, {Re c', Im c', Re 1/m, Im 1/m})
    long xit_ = 0, xsolves_ = 0, xbad_ = 0;
    int xworst_ = 0;
    double xres_ = 0;
    const RadialGrid& grid_;
    BeamGrid box_;
    Real k0_ = 1, dt_ = 0;
    bool circular_ = false;
    bool advanced_ = false;
    std::vector<std::string> file_info_;   // laser.file: lines for the run summary
    std::vector<std::string> comb_info_;   // laser.comb_a: the comb lines for the run summary
    int l_ = 0;          // laser.l: azimuthal index of an LG_0l vortex, a^ e^{i l theta} (0 = Gaussian)
    int xi_scheme_ = 1;  // laser.xi_scheme: 0 trapezoid, 1 bdf2 (default), 2 euler (backward differences)
    bool d2_ = false;    // laser.second_derivative
    View3D a_, an_;      // (KL, M, 2): envelope at time n and n+1
    View3D pond_;        // (KL, M, 3)
    View3D guard_;       // (4, M, 2): [a^n at k0-2, a^n at k0-1, X(k0-1), G(k0-1)] from the upstream rank
    View3D carry_;       // (2, M, 2): X, G of the previous slice (bdf2/euler: X_{k-1}, X_{k-2}; second_derivative: also V_{k-1}, V_{k-2})
    bool losses_ = true; // laser.ionization_losses
    bool loss_ip_ = true;// laser.ionization_potential_loss (read by the ionizable species; here for the run summary)
    View1D ploss_;       // (M; xyz: the nodes of all planes): ionization losses of the previous slice (energy per volume and xi), consumed by advance_slice
    View1D la_, lb_, lc_;                   // L0 coefficients
    View1D aa_tmp_;                         // scratch
    View1D cpr_, cpi_, dpr_, dpi_;          // Thomas scratch (complex)
    View2D sw_;                             // periodic planar box: cyclic solve scratch (M, 8)
    const FieldSolver& solver_;
    // ---- azimuthal modes (laser.m_max = nl_ >= 1)
    int nm_ = 0;          // grid.m_max
    int nl_ = 0;          // laser.m_max
    int nmod_ = 1;        // 2 nl_ + 1
    int np_ = 0;          // modes of <a^2>: min(2 nl_, nm_)
    int picard_ = 2;      // laser.picard: Jacobi sweeps of the chi_k coupling
    std::vector<std::string> mode_info_;
    View2D lma_, lmb_, lmc_;                // L_|m| coefficients, rows |m| = 0 .. nl_
    View2D tcpr_, tcpi_, tdpr_, tdpi_;      // Thomas scratch per mode (nmod, M)
    View3D xa_;                             // (2, M, 2 nmod): Jacobi iterates of the increment X
};

} // namespace quarz
