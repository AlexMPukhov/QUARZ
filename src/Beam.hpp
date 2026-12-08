// Relativistic particle beams (drivers / witnesses): 3D macro-particles
// (x, y, p_x, p_y, p_z, xi, w) pushed in lab time t with a selectable momentum
// pusher (see Pushers.hpp), using the mode-decomposed fields stored on the
// (xi, r) grid.  They deposit rho - J_z, J_z, J+ and rho in azimuthal modes.
#pragma once

#include "BeamLine.hpp"
#include "FieldStore.hpp"
#include "Parser.hpp"
#include "RadialGrid.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace quarz {

class Config;

struct BeamDiag {
    double t = 0, npart = 0, charge = 0, gamma_mean = 0, gamma_rms = 0, xi_mean = 0, xi_rms = 0;
    double r_rms = 0, emit_nx = 0, emit_ny = 0, x_mean = 0, y_mean = 0, sigma_x = 0, sigma_y = 0;
    long alive = 0;
};

struct BeamGrid {           // longitudinal grid of the box
    Real xi_min = 0, dxi = 0;
    int nxi = 0;               // global number of slices
    int k0 = 0, nloc = 0;      // slices owned by this rank: [k0, k0 + nloc)  (field arrays are local)
    bool ngp = false;          // nearest-slice (NGP) beam deposit/gather in xi instead of linear
};

enum class BeamPusher { Vay = 0, Boris = 1, HC = 2, IMP = 3, IMP_RR = 4 };

class Beam {
public:
    // qm != nullptr: an initially empty beam with charge qm[0] and mass qm[1] (trapped plasma
    // particles); the pusher, spin and scattering keys of <name> still apply
    // tau_default_s: proper lifetime (s) used if the deck gives no <name>.lifetime (daughter beams)
    Beam(const Config& cfg, const std::string& name, const RadialGrid& grid, const BeamGrid& bg, bool mode1,
         const double* qm = nullptr, double tau_default_s = 0);

    // add this beam's sources to src(xi, r, comp)  (layout BeamComp)
    void deposit(const View3D& src) const;
    // impact-ionization sources imp(xi, r, 3) (m = 0):  sum z^2 n beta,  sum z^2 n L / beta,  sum z^2 n / beta,
    // L = ln(beta^2 gamma^2) - beta^2  (beam number density n in units of n0)
    void deposit_impact(const View3D& imp) const;
    // advance by dt with the stored fields fld(xi, r, comp)  (layout FieldComp)
    // pond: laser ponderomotive arrays (local slice, node, {<a^2>, d/dr, d/dxi}); empty = no laser
    // Leapfrog with a variable step: the momenta live at t_{n-1/2}; the kick spans
    // dt_kick = (dt_{n-1} + dt_n)/2 and the drift dt_drift = dt_n (equal for a constant dt).
    // diag (local slice, node, D_*): plasma densities for Coulomb scattering; step: random key
    void push(const View3D& fld, Real dt_kick, Real dt_drift, const View3D& pond = View3D(),
              const View3D& diag = View3D(), int step = 0);
    // one pusher step (move=false: explicit kick only, for the leapfrog start). Public because
    // CUDA extended lambdas may not live in private member functions.
    void advance(const View3D& fld, Real dt_kick, Real dt_drift, bool move, const View3D& pond,
                 const View3D& diag = View3D(), int step = 0, int i0 = 0);
    // new particles (7 doubles each: x y p_x p_y p_z xi w, momenta at the current time t_n) are
    // appended; if the leapfrog is running their momenta (and spins) are moved back to
    // t_n - dt_prev/2 with the fields fld of this step
    void add_new(const std::vector<double>& p7, const View3D& fld, Real dt_prev, const View3D& pond);
    // multiple Coulomb scattering on the plasma ions and electrons (<beam>.scattering)
    struct Scatter {
        bool on = false;
        Real kappa = 0;          // k_p r_e (q/m)^2 * scattering.factor: d<p_x^2>/dt = kappa n Z^2 L per target
        Real Z = 1, zeta = 1;    // nuclear charge, ion charge state (bound electrons Z - zeta)
        Real Li = -1, Le = -1;   // fixed Coulomb logarithms (< 0: computed per particle)
        Real bmax_i = 1;         // ion screening length (k_p^-1 if fully ionized, else Thomas-Fermi), c/omega_p
        Real a0 = 0;             // Bohr radius (bound electrons), c/omega_p
        Real RN = 0, lamC = 0;   // nuclear radius, reduced Compton wavelength / (m/m_e), c/omega_p
        Real lnbmax_i = 0, lnRN = 0, lnlamC = 0, lna0 = 0;   // their logarithms
        uint64_t seed = 1;
    };
    bool scattering() const { return sc_.on && !rigid_; }
    std::string scattering_description() const;
    // charge, mass, name of the particle if it is a known one, lifetime and decay model
    std::string particle_description() const;
    int decay() const { return rigid_ ? 0 : decay_; }
    Real lifetime() const { return tau_; }
    // decay products (<beam>.decay_products): a decayed macro-particle becomes one daughter of the same weight
    // (pi -> mu nu: the muon; mu -> e nu nu: the electron; neutrinos are not followed), which moves to the beam
    // decay_beam()
    int decay_model() const { return pmodel_; }      // 0 none, 1 two-body (pi -> mu nu), 2 Michel (mu -> e nu nu)
    // decays of the last push: number and weight of the products made [0, 1], of the products removed because they
    // are slower than time.vz_min [2, 3] or left the box in the step of their birth [4, 5], and of the products
    // that decayed themselves in the step of their birth [6, 7]
    const std::array<double, 8>& decay_stats() const { return dstat_; }
    bool decay_products() const { return products_; }
    const std::string& decay_beam() const { return dname_; }
    Real daughter_mass() const { return dm_; }
    double daughter_lifetime_s() const { return dtau_s_; }
    // the daughters made by the last push (7 doubles each: x y p_x p_y p_z xi w, momenta in units of the daughter
    // mass, already advanced to the end of the step); their slots in this beam are emptied
    std::vector<double> take_converted();
    // (public for the CUDA lambdas) state of the slots with the given flag, 7 doubles each
    std::vector<double> gather_flag(int flag);
    // append particles (7 doubles each) that are already in the leapfrog layout; nothing else is touched
    void append_new(const std::vector<double>& p7);
    void set_passive(bool p) { passive_ = p; }
    void set_scattering_off() { sc_.on = false; }
    // decay of the daughter in the rest of its birth step: decay model (0, 1 remove, 2 weight) and proper lifetime
    // of the daughter beam
    void set_daughter_decay(int model, Real tau) { ddecay_ = model; ditau_ = model != 0 ? Real(1) / tau : Real(0); }
    // the daughter beam has decay products of its own (mu -> e nu nu, Michel): a daughter that decays in the rest
    // of its birth step leaves its product in this beam's slot; us_max = largest u* of that product
    void set_granddaughter(Real us_max) { gprod_ = true; gdu_ = us_max; }
    Real product_u() const { return du_; }
    // products of daughters that decayed in the step of their birth (last push): number and weight made [0, 1],
    // removed below time.vz_min [2, 3], born outside the box [4, 5]; and the made ones (7 doubles each)
    const std::array<double, 6>& secondary_stats() const { return dstat2_; }
    std::vector<double> take_secondary() { std::vector<double> o; o.swap(born2_); return o; }
    // adaptive time step: min over live particles of max(gamma, gthr) * m / |q|
    // (omega_beta^2 = (|q|/m) n / (2 gamma)); +inf for rigid beams or with <beam>.adaptive_dt = 0
    double min_gamma_eff(double gthr) const;

    BeamDiag diagnostics(Real t) const;
    // weighted sums for (global) diagnostics: S[0] = sum w, S[1..15] moments, S[16] = live count
    std::array<double, 17> sums() const;
    BeamDiag from_sums(const std::array<double, 17>& S, Real t) const;   // S from sums() (any ranks summed)
    std::vector<double> slice_sums(double lo, double hi, int nbins) const;   // bins [lo, hi) in the user xi (Types.hpp)
    static void write_slices_file(const std::string& filename, Real t, Real q, double lo, double hi, int nbins,
                                  const std::vector<double>& sums);
    void dump(const std::string& filename, int stride = 1) const;   // every stride-th live particle
    // native dump header (24 bytes): char magic[8] = "QUARZDMP", int32 version (1), int32 columns per particle
    // (7, or 10 with spin), int64 n; then n x columns doubles. Dumps of QUARZ v1.0.0 have no header (xi = t - z).
    static constexpr char kDumpMagic[9] = "QUARZDMP";
    static constexpr int32_t kDumpVersion = 1;
    static void write_dump_header(std::ostream& out, int ncols, long long n);
    Real charge() const { return q_; }
    Real mass() const { return m_; }
    bool adaptive_dt() const { return adaptive_dt_ && !rigid_; }
    bool passive() const { return passive_; }

    // decomposition along xi: ownership by nearest slice, migration to the downstream rank
    std::vector<double> packed(const Kokkos::View<int*, HostSpace>* sel = nullptr) const;
    // checkpoints: all particles in memory order, including removed ones (w = 0), so that a
    // restarted run is bit-identical; the leapfrog start flag
    std::vector<double> packed_all() const;
    bool started() const { return started_; }
    void set_started(bool s) { started_ = s; }
    void set_particles(const std::vector<double>& p);
    void restrict_to_local();
    std::vector<double> extract_outgoing();
    void append(const double* p, size_t n);
    int slice_of(double xi) const;

    const std::string& name() const { return name_; }
    bool rigid() const { return rigid_; }
    bool analytic() const { return analytic_; }
    // ---- transport outside the plasma (BeamLine.hpp)
    // slow variable of the step (time, or the plane z = s): set before deposit and push
    void set_now(Real s) { now_ = s; }
    // <beam>.z_start: the beam enters the box when the run reaches that plane (time); before, it is not deposited
    // and not pushed
    bool active() const { return now_ >= zact_ - 1e-9 * (std::abs(zact_) > 1 ? std::abs(zact_) : 1.0); }
    double z_active() const { return zact_; }
    void set_z_active(double z) { zact_ = z; }
    // decay products born in the line of this beam (7 doubles each, momenta in units of the daughter mass), local
    std::vector<double> take_line_born() { std::vector<double> o; o.swap(line_born_); return o; }
    // particles given at the start (7 doubles each) join an initially empty beam
    void adopt(const std::vector<double>& p7);
    std::string transport_description() const;
    std::string line_report() const { return line_ ? line_->report(name_) : std::string(); }
    int  num_particles() const { return Np_; }
    int  ncomp() const { return nc_; }              // packed doubles per particle (7, 10 with spin)
    bool spin() const { return spin_; }
    Real anomalous() const { return anom_; }
    std::array<double, 4> spin_sums() const;        // sum w, sum w s_x, s_y, s_z (live particles)
    long num_global() const { return np_global_; }   // particles of the whole beam at the start

private:
    void init_gaussian(const Config& cfg);
    void init_file(const std::string& filename, const std::string& format, size_t block);   // text or native dump
    void init_dump(const std::string& filename, size_t block);   // native beam_<name>_NNNNNN.bin, in blocks
    void init_openpmd(const Config& cfg);           // <beam>.profile = openpmd (OpenPMDReader.hpp)
    void init_parsed(const Config& cfg);
public:
    void deposit_analytic(const View3D& src) const;
    void deposit_analytic_parsed(const View3D& src) const;
private:

    std::string name_;
    const RadialGrid& grid_;
    BeamGrid bg_;
    bool m1_ = false;
    Real q_ = -1, m_ = 1;
    double gref_ = 0, xiref_ = 0;   // reference values for the moment sums
    void set_reference();
    // the generators draw the whole beam (same random sequence on every rank) but store only
    // the particles of the local slices; the reference values are those of the whole beam,
    // accumulated in generation order exactly as sums() would
    bool local_xi(double xi) const;
    struct RefAcc { double w = 0, wg = 0, wxi = 0; long n = 0; };
    void accumulate(RefAcc& a, const double* p) const;   // p = x y px py pz xi w
    void adopt_local(const std::vector<double>& all);    // whole beam (packed 7) -> local particles + refs
    // local: 7 doubles per particle (the initial spin s0 is appended for a beam with spin), or
    // 10 with have_spin (spins already set)
    void finish_init(std::vector<double>& local, const RefAcc& a, bool have_spin = false);
    long np_global_ = 0;
    bool rigid_ = false;
    bool adaptive_dt_ = true;
    bool passive_ = false;      // <beam>.passive: test particles, no charge or current deposited   // <beam>.adaptive_dt: counts for the adaptive time step
    bool started_ = false;
    // analytic rigid beam: rho = q n0 exp(-|x_perp - c(xi)|^2 / 2 sigma^2) f(xi), c = centroid
    bool analytic_ = false;
    Real an_n0_ = 0, an_sr_ = 1, an_xi0_ = 0, an_sxi_ = 1, an_len_ = 0, an_gamma_ = 1, an_cut_head_ = -1e300;
    Real an_x0_ = 0, an_y0_ = 0, an_xs_ = 0, an_ys_ = 0;
    bool an_flat_ = false;
    // parsed profile: density(x, y, xi) in units of n0
    bool parsed_ = false;
    Parser dens_;
    BeamPusher pusher_ = BeamPusher::Vay;
    Scatter sc_;   // <beam>.scattering
    // decay of unstable particles (<beam>.lifetime, <beam>.decay): 0 off, 1 removal of macro-particles with
    // probability 1 - exp(-dt / (gamma tau)), 2 the weight falls by exp(-dt / (gamma tau)) (no random numbers)
    int decay_ = 0;
    bool zstep_ = false;                // time.variable = z: the step is ds along z, particles advance by ds / v_z
    Real vz_min_ = Real(1e-3);          // ... particles with v_z below this cannot be stepped in z: removed
    Real tau_ = 0;                  // proper lifetime, 1/omega_p
    double tau_s_ = 0;              // the same in seconds (0: given in 1/omega_p)
    uint64_t decay_seed_ = 1;
    bool products_ = false;         // <beam>.decay_products
    std::string dname_;             // name of the daughter beam
    Real dm_ = 0;                   // daughter mass, m_e
    Real du_ = 0, dg_ = 0;          // daughter momentum and energy in the parent rest frame, units of the daughter mass
    double dtau_s_ = 0;             // proper lifetime of the daughter, s
    IView1D conv_;                  // 1: this slot holds a daughter made in the last push
    int pmodel_ = 0;                // 1: two-body decay, 2: Michel spectrum (du_ = largest u*)
    std::array<double, 8> dstat_{};
    std::array<double, 6> dstat2_{};
    std::vector<double> born2_;
    bool gprod_ = false;           // the daughter's own decay makes a product (set_granddaughter)
    Real gdu_ = 0;
    int ddecay_ = 0;               // decay model of the daughter beam
    Real ditau_ = 0;                // 1 / proper lifetime of the daughter, omega_p
    Real rr_ = 0;   // (2/3) r_e k_p q^2/m, 0 = no radiation reaction
    int rrmodel_ = 0;                       // pusher.rr_model: 0 classical (imp_rr), 1 stochastic, 2 gaussian
    Real rr_chiK_ = 0, rr_nK_ = 0;          // see Radiation.hpp
    uint64_t rr_seed_ = 1;
    int Np_ = 0;
    View1D x_, y_, px_, py_, pz_, xi_, w_;
    View1D sx_, sy_, sz_;           // spin (unit vector), with <beam>.spin
    bool spin_ = false;
    Real anom_ = 0;                 // anomalous magnetic moment a = (g - 2)/2
    double s0_[3] = {0, 0, 1};      // initial spin direction
    int nc_ = 7;                    // doubles per packed particle: 7, or 10 with spin
    // transport: line of the beam, entry plane, static elements on the axis
    std::unique_ptr<BeamLine> line_;
    double zstart_ = -1e300, zact_ = -1e300, zdrift_ = 0;   // entry plane, the step plane at or behind it, their distance
    Real now_ = 0;
    std::vector<double> line_born_;
    View2D ext_;                    // elements on the axis: (kind, z0, z1, strength, radius^2, ramp)
    int next_ = 0;
    std::string ext_text_;
    // a particle as generated or read (x y p_x p_y p_z xi w, internal xi) passes its line and the drift to the entry
    // step; false: it does not join the beam (lost in the line, or a decay product: kept in line_born_)
    bool stage_in(double* p);
    bool staged() const { return line_ || zdrift_ != 0; }
    std::vector<View1D*> comps();
    std::vector<const View1D*> comps() const;
};

} // namespace quarz
