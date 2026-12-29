#include "Beam.hpp"
#include "Radiation.hpp"
#include <functional>
#include "Ionization.hpp"
#include "Config.hpp"
#include "OpenPMDReader.hpp"
#include "Particles.hpp"
#include "Pushers.hpp"
#include "SliceData.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace quarz {

namespace {
// <beam>.read_block: particles per read of a beam file (native dump, openPMD); default 2^18
size_t read_block(const Config& cfg, const std::string& p) {
    const long b = cfg.get_int(p + ".read_block", 1 << 18);
    if (b < 1) throw std::runtime_error(p + ".read_block must be >= 1");
    return static_cast<size_t>(b);
}

// <beam>.profile = openpmd: the deck keys of the import (OpenPMDReader.hpp)
OpenPMDBeamRequest openpmd_request(const Config& cfg, const std::string& p) {
    OpenPMDBeamRequest r;
    r.file = cfg.get_string(p + ".file");
    r.iteration = cfg.get_int(p + ".openpmd_iteration", -1);
    r.species = cfg.get_string(p + ".openpmd_species", p);
    r.xi_shift = cfg.get_double(p + ".openpmd_xi_shift", 0.0);
    r.n0_deck_cm3 = cfg.get_double("units.n0_cm3", 0.0);
    r.n0_file_cm3 = cfg.get_double(p + ".openpmd_n0_cm3", 0.0);
    r.units = cfg.get_string(p + ".openpmd_units", "auto");
    if (r.units != "auto" && r.units != "si" && r.units != "normalised")
        throw std::runtime_error(p + ".openpmd_units must be auto|si|normalised");
    r.scale_stride = cfg.get_bool(p + ".openpmd_scale_stride", false);
    r.block = read_block(cfg, p);
    return r;
}
} // namespace

Beam::Beam(const Config& cfg, const std::string& name, const RadialGrid& grid, const BeamGrid& bg, int m_max,
           const double* qm, double tau_default_s)
    : name_(name), grid_(grid), bg_(bg), m1_(m_max >= 1), nm_(m_max) {
    q_ = qm ? qm[0] : cfg.get_double(name + ".charge", -1.0);
    m_ = qm ? qm[1] : cfg.get_double(name + ".mass", 1.0);
    // an openPMD beam takes the charge and mass of the species in the file unless the deck sets them
    // (needed here: the mass sets the defaults of the spin and the radiation reaction below)
    if (!qm && cfg.get_string(name + ".profile", "gaussian") == "openpmd" && (!cfg.has(name + ".charge") || !cfg.has(name + ".mass"))) {
        OpenPMDBeamRequest r = openpmd_request(cfg, name);
        r.info_only = true;
        const OpenPMDBeamData d = read_openpmd_beam(r);
        std::string from;
        if (!cfg.has(name + ".charge") && d.has_charge) { q_ = d.charge; from += " charge " + std::to_string(q_) + " e"; }
        if (!cfg.has(name + ".mass") && d.has_mass) { m_ = d.mass; from += " mass " + std::to_string(m_) + " m_e"; }
        if (bg_.k0 == 0 && !from.empty()) std::cout << "Beam '" << name << "': from the openPMD species:" << from << "\n";
    }
    rigid_ = qm ? false : cfg.get_bool(name + ".rigid", false);
    adaptive_dt_ = cfg.get_bool(name + ".adaptive_dt", true);
    passive_ = cfg.get_bool(name + ".passive", false);
    loading_ = !qm && cfg.get_bool(name + ".optimal_loading", false);
    record_lost_ = cfg.get_bool(name + ".lost_particles", false);
    sub_n_ = cfg.get_double(name + ".substeps_per_betatron", 0.0);
    sub_max_ = cfg.get_int(name + ".substeps_max", 10000);
    if (sub_n_ != 0 && !(sub_n_ >= 4)) throw std::runtime_error(name + ".substeps_per_betatron must be 0 (off) or >= 4");
    if (sub_max_ < 1) throw std::runtime_error(name + ".substeps_max must be >= 1");
    const std::string pm = cfg.get_string(name + ".pusher", cfg.get_string("pusher.beam", "vay"));
    if (pm == "vay") pusher_ = BeamPusher::Vay;
    else if (pm == "boris") pusher_ = BeamPusher::Boris;
    else if (pm == "hc") pusher_ = BeamPusher::HC;
    else if (pm == "imp") pusher_ = BeamPusher::IMP;
    else if (pm == "imp_rr") pusher_ = BeamPusher::IMP_RR;
    else throw std::runtime_error("pusher.beam must be vay|boris|hc|imp|imp_rr");
    const double n0cm3 = cfg.get_double("pusher.rr_n0_cm3", 0.0);
    {
        const std::string rm = cfg.get_string(name + ".rr_model", cfg.get_string("pusher.rr_model", "classical"));
        if (rm == "classical") rrmodel_ = 0;
        else if (rm == "stochastic") rrmodel_ = 1;
        else if (rm == "gaussian") rrmodel_ = 2;
        else throw std::runtime_error("pusher.rr_model must be classical|stochastic|gaussian");
        if (rrmodel_ != 0 && !(n0cm3 > 0))
            throw std::runtime_error("pusher.rr_model = " + rm + " needs the plasma density pusher.rr_n0_cm3");
    }
    if (n0cm3 > 0) {
        const double re = 2.8179403262e-13;                              // cm
        const double kp = 5.64146e4 * std::sqrt(n0cm3) / 2.99792458e10;  // 1/cm
        rr_ = (2.0 / 3.0) * re * kp * q_ * q_ / m_;
        if (rrmodel_ == 0 && pusher_ != BeamPusher::IMP_RR)
            throw std::runtime_error("radiation reaction (pusher.rr_n0_cm3) requires pusher.beam = imp_rr "
                                     "(or pusher.rr_model = stochastic with any pusher)");
        // stochastic recoil: K = hbar omega_p / (m_e c^2) = k_p * reduced Compton wavelength
        const double K = kp * 3.8615926796e-11;
        const double sc = cfg.get_double("pusher.rr_scale", 1.0);
        rr_chiK_ = K * std::abs(q_) / (m_ * m_);
        rr_nK_ = sc * q_ * q_ * rad::ALPHA * m_ / K;
        rr_seed_ = static_cast<uint64_t>(cfg.get_int("pusher.rr_seed", 1)) * 0xd1b54a32d192ed03ULL ^
                   std::hash<std::string>{}(name + "#rr");
    }
    rr_ *= cfg.get_double("pusher.rr_scale", 1.0);
    if (rrmodel_ != 0) rr_ = 0;   // the deterministic drag of imp_rr is replaced by the stochastic recoil
    // ---- spin (Thomas-BMT), <beam>.spin = sx sy sz (initial direction)
    {
        const auto sv = cfg.get_list(name + ".spin");
        if (!sv.empty()) {
            if (sv.size() != 3) throw std::runtime_error(name + ".spin: give three numbers (initial spin direction)");
            double n2 = 0;
            for (int c = 0; c < 3; ++c) { s0_[c] = std::stod(sv[c]); n2 += s0_[c] * s0_[c]; }
            if (!(n2 > 0)) throw std::runtime_error(name + ".spin: zero vector");
            for (double& c : s0_) c /= std::sqrt(n2);
            spin_ = true;
            nc_ = 10;
            double a = -1;
            if (std::abs(m_ - 1.0) < 1e-6) a = 0.00115965218128;                  // electron, positron
            else if (std::abs(m_ - 1836.15267343) < 1.0) a = 1.79284734463;       // proton
            else if (std::abs(m_ - 206.7682830) < 0.1) a = 0.00116592061;         // muon
            anom_ = cfg.get_double(name + ".anomalous_moment", a);
            if (anom_ == -1) throw std::runtime_error(name + ".spin: give " + name + ".anomalous_moment (a = (g-2)/2) for this mass");
        }
    }
    // ---- multiple Coulomb scattering on the plasma (small-angle, Gaussian per step)
    // on by default when the physical density is known (cheap: a few % of a beam push, negligible
    // against the plasma sweep in realistic runs); <beam>.scattering = 0 switches it off
    {
        const double n0 = cfg.get_double("units.n0_cm3", cfg.get_double("pusher.rr_n0_cm3", 0.0));
        const bool expl = cfg.has(name + ".scattering");
        sc_.on = cfg.get_bool(name + ".scattering", n0 > 0 && !rigid_);
        if (sc_.on && !(n0 > 0)) throw std::runtime_error(name + ".scattering needs the plasma density units.n0_cm3");
        if (sc_.on && rigid_ && !expl) sc_.on = false;
    }
    if (sc_.on) {
        const double n0 = cfg.get_double("units.n0_cm3", cfg.get_double("pusher.rr_n0_cm3", 0.0));
        const double re = 2.8179403262e-13;                                // cm
        const double kp = 5.64146e4 * std::sqrt(n0) / 2.99792458e10;     // 1/cm
        const double qm = q_ / m_;
        sc_.kappa = kp * re * qm * qm * cfg.get_double("scattering.factor", 1.0);
        sc_.Z = cfg.get_double("scattering.Z", 1.0);
        sc_.zeta = cfg.get_double("scattering.ion_charge", sc_.Z);
        const double A = cfg.get_double("scattering.A", sc_.Z <= 1 ? 1.0 : 2.0 * sc_.Z);
        if (sc_.Z < 1 || sc_.zeta < 0 || sc_.zeta > sc_.Z) throw std::runtime_error("scattering: need Z >= 1 and 0 <= ion_charge <= Z");
        const double a0 = 5.29177210903e-9;                                 // Bohr radius, cm
        sc_.a0 = a0 * kp;
        sc_.bmax_i = (sc_.zeta >= sc_.Z) ? 1.0 : std::min(1.0, 0.885 * a0 * std::pow(sc_.Z, -1.0 / 3.0) * kp);
        sc_.RN = 1.2e-13 * std::cbrt(A) * kp;                             // nuclear radius
        sc_.lamC = 3.8615926796e-11 * kp / m_;                            // hbar / (m c), m in m_e
        sc_.lnbmax_i = std::log(sc_.bmax_i);
        sc_.lnRN = std::log(sc_.RN);
        sc_.lnlamC = std::log(sc_.lamC);
        sc_.lna0 = std::log(sc_.a0);
        sc_.Li = cfg.get_double("scattering.coulomb_log_ions", -1.0);
        sc_.Le = cfg.get_double("scattering.coulomb_log_electrons", -1.0);
        sc_.seed = static_cast<uint64_t>(cfg.get_int("scattering.seed", 1)) * 0x9e3779b97f4a7c15ULL ^
                   std::hash<std::string>{}(name);
        if (rigid_) throw std::runtime_error(name + ".scattering: not for rigid beams");
    }
    // ---- decay of unstable particles: <beam>.lifetime = proper lifetime (set by <beam>.species for muons and
    // pions), <beam>.decay = 1 | remove (Monte-Carlo removal, default when a lifetime is given) | weight | 0
    {
        const bool deck_tau = cfg.has(name + ".lifetime");
        const bool has_tau = deck_tau || tau_default_s > 0;
        std::string d = cfg.get_string(name + ".decay", has_tau ? "1" : "0");
        std::transform(d.begin(), d.end(), d.begin(), ::tolower);
        if (d == "0" || d == "false" || d == "no" || d == "off") decay_ = 0;
        else if (d == "1" || d == "true" || d == "yes" || d == "on" || d == "remove") decay_ = 1;
        else if (d == "weight") decay_ = 2;
        else throw std::runtime_error(name + ".decay must be 0 | 1 (= remove) | weight");
        if (decay_ && !has_tau)
            throw std::runtime_error(name + ".decay needs the proper lifetime " + name + ".lifetime (e.g. 2.2e-6 s), or a "
                                     "named unstable particle (" + name + ".species = muon- | muon+ | pion- | pion+)");
        if (decay_ && rigid_) {
            if (cfg.has(name + ".decay")) throw std::runtime_error(name + ".decay: not for rigid beams");
            decay_ = 0;
        }
        if (has_tau) {
            const double n0 = cfg.get_double("units.n0_cm3", 0.0);
            if (decay_ && deck_tau) {
                try { tau_ = cfg.get_double(name + ".lifetime"); }
                catch (const std::exception& e) {
                    throw std::runtime_error(std::string(e.what()) + "\n  (the particles of beam '" + name + "' decay: give the "
                                             "reference density units.n0, or switch the decay off with " + name + ".decay = 0)");
                }
                if (!(tau_ > 0)) throw std::runtime_error(name + ".lifetime must be positive");
                if (n0 > 0) tau_s_ = tau_ / (5.64146e4 * std::sqrt(n0));
            } else if (decay_) {   // the lifetime of the particle in seconds (daughter beam)
                if (!(n0 > 0))
                    throw std::runtime_error("the particles of beam '" + name + "' decay (proper lifetime " +
                                             std::to_string(tau_default_s * 1e6) + " us): give the reference density units.n0, "
                                             "the lifetime " + name + ".lifetime in 1/omega_p, or switch the decay off with " +
                                             name + ".decay = 0");
                tau_s_ = tau_default_s;
                tau_ = tau_default_s * 5.64146e4 * std::sqrt(n0);
            }
        }
        decay_seed_ = static_cast<uint64_t>(cfg.get_int(name + ".decay_seed", 1)) * 0xc2b2ae3d27d4eb4fULL ^
                      std::hash<std::string>{}(name + "#decay");
    }
    // ---- decay products: pi+- -> mu+- nu_mu (two-body, branching taken as 100 %). The decayed macro-particle
    // becomes one muon of the same weight (no new macro-particles); the neutrino is not followed.
    {
        const std::string pn = particle_name(q_, m_);
        const bool pion = pn == "pion-" || pn == "pion+", muon = pn == "muon-" || pn == "muon+";
        products_ = cfg.get_bool(name + ".decay_products", (pion || muon) && decay_ == 1);
        if (products_) {
            if (!pion && !muon)
                throw std::runtime_error(name + ".decay_products: only pi+- -> mu+- nu and mu+- -> e+- nu nu are implemented (" +
                                         name + ".species = pion- | pion+ | muon- | muon+)");
            if (rigid_) throw std::runtime_error(name + ".decay_products: not for rigid beams");
            if (decay_ != 1)
                throw std::runtime_error(name + ".decay_products needs " + name + ".decay = on (= remove: a decayed macro-particle "
                                         "becomes one daughter; with decay = weight | off set " + name + ".decay_products = off)");
            if (pion) {
                const NamedParticle* mu = find_particle("muon-");
                pmodel_ = 1;
                dm_ = mu->mass_MeV / kElectronMassMeV;
                dtau_s_ = mu->lifetime_s;
                du_ = (m_ * m_ - dm_ * dm_) / (2 * m_ * dm_);   // p* / (m_mu c)
                dg_ = (m_ * m_ + dm_ * dm_) / (2 * m_ * dm_);   // E* / (m_mu c^2)
                dname_ = cfg.get_string(name + ".decay_beam", name + "_mu");
            } else {   // mu -> e nu nu: the electron has p* = x m_mu c / 2, x from the Michel spectrum
                pmodel_ = 2;
                dm_ = 1;
                dtau_s_ = 0;
                du_ = Real(0.5) * m_;                           // largest p* / (m_e c)
                dg_ = 0;
                dname_ = cfg.get_string(name + ".decay_beam", name + "_e");
            }
        }
    }
    if (sub_n_ > 0) {
        if (rigid_ || (!qm && cfg.get_bool(name + ".analytic", false)))
            throw std::runtime_error(name + ".substeps_per_betatron: not for rigid beams");
        if (products_)
            throw std::runtime_error(name + ".substeps_per_betatron: not together with decay products (" + name + ".decay_products = off)");
        nc_ += 2;   // length of the last sub-step, time still to catch up
    }
    // ---- slow variable of the run: the time t (snapshots of the box) or z (planes z = s; see Simulation)
    zstep_ = time_variable_is_z(cfg);
    vz_min_ = cfg.get_double("time.vz_min", 1e-3);
    if (qm) {   // empty beam, filled by add_new
        std::vector<double> none;
        set_particles(none);
        np_global_ = 0;
        gref_ = 0; xiref_ = 0;
        return;
    }
    const std::string prof = cfg.get_string(name + ".profile", "gaussian");
    for (const char* k : {".twiss_alpha", ".twiss_beta", ".z_focus"})
        if (cfg.has(name + k) && ((prof != "gaussian" && prof != "flattop") || cfg.get_bool(name + ".analytic", false)))
            throw std::runtime_error(name + k + ": only for beams of macro-particles with profile = gaussian or flattop");
    analytic_ = cfg.get_bool(name + ".analytic", false);
    if (prof == "parsed") {
        parsed_ = true;
        if (!read_function(cfg, name + ".density", 3, dens_, {"x", "y", "xi"}))
            throw std::runtime_error(name + ": profile = parsed needs " + name + ".density(x,y,xi) = \"...\"");
    }
    if (grid_.xyz()) {
        const std::string yp = cfg.get_string(name + ".y_profile", "gaussian");
        if (prof == "gaussian" || prof == "flattop") {
            if (yp == "gaussian") {
                sy0_ = cfg.get_double(name + ".sigma_y", cfg.get_double(name + ".sigma_r"));
                if (!(sy0_ > 0)) throw std::runtime_error(name + ".sigma_y must be > 0 (y_profile = uniform: no dependence on y)");
            } else if (yp == "uniform") yprof_ = 1;
            else if (yp == "flattop") {
                yprof_ = 2;
                ylen_ = cfg.get_double(name + ".length_y");
                yedge_ = cfg.get_double(name + ".edge_y");
                if (!(ylen_ > 0) || !(yedge_ > 0) || ylen_ >= grid_.Ly)
                    throw std::runtime_error(name + ": y_profile = flattop needs 0 < length_y < grid.Ly and edge_y > 0");
            } else throw std::runtime_error(name + ".y_profile must be gaussian, uniform or flattop");
        } else if (parsed_ && !analytic_)
            throw std::runtime_error(name + ": profile = parsed with grid.geometry = xyz: only with analytic = 1 (rigid beam)");
        if (bg_.nxi > 0 && cfg.get_int(name + ".nsym", 1) != 1) throw std::runtime_error(name + ": nsym is for RZ beams");
    }
    if (analytic_ && parsed_) {
        // noise-free rigid beam from the parsed density, deposited directly on the grid
        rigid_ = true;
        an_gamma_ = cfg.get_double(name + ".gamma");
        Np_ = 0;
        for (View1D* v : {&x_, &y_, &px_, &py_, &pz_, &xi_, &w_}) *v = View1D(name + ".empty", 0);
        return;
    }
    if (parsed_) { init_parsed(cfg); return; }   // reference values set by the generator
    if (analytic_) {
        // noise-free rigid beam deposited directly on the grid (no macro-particles)
        rigid_ = true;
        an_n0_ = cfg.get_double(name + ".n0");
        an_sr_ = cfg.get_double(name + ".sigma_r");
        an_xi0_ = xi_from_user(cfg.get_double(name + ".xi0"));
        an_gamma_ = cfg.get_double(name + ".gamma");
        an_flat_ = (prof == "flattop");
        if (an_flat_) an_len_ = cfg.get_double(name + ".length");
        else if (prof == "gaussian") an_sxi_ = cfg.get_double(name + ".sigma_xi");
        else throw std::runtime_error(name + ": analytic beams need profile gaussian|flattop");
        an_cut_head_ = cfg.has(name + ".xi_cut_head") ? xi_from_user(cfg.get_double(name + ".xi_cut_head")) : -1e300;
        an_x0_ = cfg.get_double(name + ".x0", 0.0); an_y0_ = cfg.get_double(name + ".y0", 0.0);
        // slopes d x_c / d xi_user -> internal d x_c / d xi = -slope
        an_xs_ = -cfg.get_double(name + ".x_slope", 0.0); an_ys_ = -cfg.get_double(name + ".y_slope", 0.0);
        if (grid_.planar) {   // a sheet beam: offsets in x only, and not with the symmetry plane x = 0
            if (!grid_.xyz() && (an_y0_ != 0 || an_ys_ != 0)) throw std::runtime_error(name + ": planar geometry: offsets in x only (y is uniform)");
            if ((an_x0_ != 0 || an_xs_ != 0) && grid_.xb == XBoundary::Symmetric)
                throw std::runtime_error(name + ": an x offset breaks the symmetry plane x = 0 (grid.x_boundary = wall or periodic)");
        } else if (!m1_ && (an_x0_ != 0 || an_y0_ != 0 || an_xs_ != 0 || an_ys_ != 0))
            throw std::runtime_error(name + ": transverse offsets/tilts need the azimuthal modes m >= 1 (grid.m_max >= 1)");
        Np_ = 0;
        for (View1D* v : {&x_, &y_, &px_, &py_, &pz_, &xi_, &w_}) *v = View1D(name + ".empty", 0);
        return;
    }
    if (prof == "file") init_file(cfg.get_string(name + ".file"), cfg.get_string(name + ".file_format", "auto"), read_block(cfg, name));
    else if (prof == "openpmd") init_openpmd(cfg);
    else init_gaussian(cfg);
}

// reference gamma and xi (initial means of the whole beam, identical on all ranks): the
// moment sums are accumulated relative to them, which avoids the cancellation in
// <g^2> - <g>^2 for a beam with a small relative energy spread
void Beam::set_reference() {
    gref_ = 0; xiref_ = 0;
    const auto S = sums();
    if (S[0] > 0) { gref_ = S[1] / S[0]; xiref_ = S[3] / S[0]; }
}

namespace {
// exponentially scaled modified Bessel functions e^{-z} I0(z), e^{-z} I1(z), z >= 0
// (Abramowitz & Stegun 9.8.1-9.8.4, |rel. error| < 2e-7)
KOKKOS_INLINE_FUNCTION void bessel_i01_scaled(Real z, Real& i0, Real& i1) {
    if (z < Real(3.75)) {
        const Real t = (z / Real(3.75)) * (z / Real(3.75));
        const Real I0 = 1 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))));
        const Real I1 = z * (0.5 + t * (0.87890594 + t * (0.51498869 + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))))));
        const Real e = Kokkos::exp(-z);
        i0 = I0 * e; i1 = I1 * e;
    } else {
        const Real u = Real(3.75) / z;
        const Real s = Real(1) / Kokkos::sqrt(z);
        i0 = s * (0.39894228 + u * (0.01328592 + u * (0.00225319 + u * (-0.00157565 + u * (0.00916281 + u * (-0.02057706 + u * (0.02635537 + u * (-0.01647633 + u * 0.00392377))))))));
        i1 = s * (0.39894228 + u * (-0.03988024 + u * (-0.00362018 + u * (0.00163801 + u * (-0.01031555 + u * (0.02282967 + u * (-0.02895312 + u * (0.01787654 - u * 0.00420059))))))));
    }
}
} // namespace

// e^{-z} I_m(z) for m = 0 .. nm (z >= 0), from e^{-z} I_0, e^{-z} I_1: power series for small z (upward recurrence
// is unstable there), upward recurrence I_{m+1} = I_{m-1} - (2m/z) I_m for z > max(2 nm, 12)
KOKKOS_INLINE_FUNCTION void bessel_im_scaled(Real z, int nm, Real i0, Real i1, Real* out) {
    out[0] = i0;
    if (nm >= 1) out[1] = i1;
    if (nm < 2) return;
    if (z > Real(2 * nm) && z > Real(12)) {
        for (int m = 1; m < nm; ++m) out[m + 1] = out[m - 1] - Real(2 * m) / z * out[m];
        return;
    }
    const Real h = Real(0.5) * z, q = h * h, ez = Kokkos::exp(-z);
    Real hm = h;   // (z/2)^m / m!
    for (int m = 1; m <= nm; ++m) {
        if (m > 1) hm *= h / Real(m);
        if (m < 2) continue;
        Real t = hm, s = hm;
        for (int k = 1; k < 200; ++k) {
            t *= q / (Real(k) * Real(k + m));
            s += t;
            if (t < Real(1e-17) * s) break;
        }
        out[m] = s * ez;
    }
}

// Analytic Gaussian displaced by c = (c_x, c_y) = d (cos phi, sin phi):
//   exp(-(r^2 + d^2 - 2 r d cos(th - phi)) / 2 s^2) = e^{-(r-d)^2/2s^2} [e^{-z} I0(z) + 2 e^{-z} I1(z) cos(th - phi) + ...]
//   z = r d / s^2  ->  mode 0: e^{-(r-d)^2/2s^2} e^{-z}I0(z);  mode 1 coefficient f1 = e^{-(r-d)^2/2s^2} e^{-z}I1(z) e^{-i phi}
void Beam::deposit_analytic(const View3D& src) const {
    const GridD g = grid_.d;
    const int K = bg_.nloc, M = grid_.N + 1;
    const Real xmin = bg_.xi_min, dxi = bg_.dxi;
    const int k0 = bg_.k0;   // local slice k is global slice k0 + k (same rounding as a serial run)
    const Real q = q_, n0 = an_n0_, s2 = an_sr_ * an_sr_, xi0 = an_xi0_, sxi = an_sxi_, len = an_len_;
    const Real cut = an_cut_head_, x0 = an_x0_, y0 = an_y0_, xs = an_xs_, ys = an_ys_;
    const bool flat = an_flat_, m1 = m1_;
    const bool planar = g.planar;
    const int nm = nm_;
    const Real gam = an_gamma_;
    const Real vz = Kokkos::sqrt(Real(1) - Real(1) / (gam * gam));
    const Real omvz = Real(1) / (gam * gam * (Real(1) + vz));
    Kokkos::parallel_for("beam.analytic", Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {K, M}),
                         KOKKOS_LAMBDA(int k, int j) {
        const Real xi = xmin + (k0 + k) * dxi;
        if (xi < cut) return;
        Real fxi;
        if (flat) fxi = (Kokkos::fabs(xi - xi0) <= Real(0.5) * len) ? Real(1) : Real(0);
        else fxi = Kokkos::exp(-Real(0.5) * (xi - xi0) * (xi - xi0) / (sxi * sxi));
        if (fxi == Real(0)) return;
        const Real cx = x0 + xs * (xi - xi0), cy = y0 + ys * (xi - xi0);
        // planar: a sheet beam, Gaussian in x around c_x (r = x - c_x, no Bessel factor)
        const Real d = planar ? Real(0) : Kokkos::sqrt(cx * cx + cy * cy);
        const Real r = planar ? g.r(j) - cx : g.r(j);
        const Real z = r * d / s2;
        Real i0, i1;
        bessel_i01_scaled(z, i0, i1);
        const Real env = q * n0 * fxi * Kokkos::exp(-Real(0.5) * (r - d) * (r - d) / s2);
        const Real rho0 = env * i0;
        src(k, j, B_RHO0) += rho0;
        src(k, j, B_RT0) += rho0 * omvz;
        src(k, j, B_JZ0) += rho0 * vz;
        if (m1 && d > Real(0)) {
            const Real cp = cx / d, sp = cy / d;          // f1 = env i1 e^{-i phi}
            const Real f1r = env * i1 * cp, f1i = -env * i1 * sp;
            src(k, j, B_RHO1R) += f1r;  src(k, j, B_RHO1I) += f1i;
            src(k, j, B_RT1R) += f1r * omvz;  src(k, j, B_RT1I) += f1i * omvz;
            src(k, j, B_JZ1R) += f1r * vz;  src(k, j, B_JZ1I) += f1i * vz;
            if (nm >= 2) {   // f_m = env e^{-z} I_m(z) e^{-i m phi}
                Real im[MAX_MODES + 1], C[MAX_MODES + 2], S[MAX_MODES + 2];
                bessel_im_scaled(z, nm, i0, i1, im);
                harmonics(cp, sp, nm, C, S);
                for (int m = 2; m <= nm; ++m) {
                    const Real fr = env * im[m] * C[m], fi = -env * im[m] * S[m];
                    src(k, j, b_rho(m, 0)) += fr;  src(k, j, b_rho(m, 1)) += fi;
                    src(k, j, b_rt(m, 0)) += fr * omvz;  src(k, j, b_rt(m, 1)) += fi * omvz;
                    src(k, j, b_jz(m, 0)) += fr * vz;  src(k, j, b_jz(m, 1)) += fi * vz;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Parsed rigid beam: modes of rho(r, theta, xi) by azimuthal quadrature at every node
//   rho0 = < rho >,  rho_m = < rho e^{-i m theta} >   (NQ-point rule, exact for |m| < NQ - 1)
void Beam::deposit_analytic_parsed(const View3D& src) const {
    const GridD g = grid_.d;
    const int K = bg_.nloc, M = grid_.N + 1;
    const Real xmin = bg_.xi_min, dxi = bg_.dxi;
    const int k0 = bg_.k0;   // local slice k is global slice k0 + k (same rounding as a serial run)
    const Real q = q_;
    const int nm = nm_;
    const ParserExec f = dens_.exec();
    const Real gam = an_gamma_;
    const Real vz = Kokkos::sqrt(Real(1) - Real(1) / (gam * gam));
    const Real omvz = Real(1) / (gam * gam * (Real(1) + vz));
    constexpr int NQ = 32;
    Kokkos::parallel_for("beam.analytic_parsed", Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {K, M}),
                         KOKKOS_LAMBDA(int k, int j) {
        const Real xi = xmin + (k0 + k) * dxi, r = g.r(j);
        Real n0 = 0, nr[MAX_MODES + 1], ni[MAX_MODES + 1];
        for (int m = 1; m <= nm; ++m) nr[m] = ni[m] = 0;
        if (g.planar) n0 = Real(NQ) * f(r, Real(0), xi_to_user(xi));   // planar: n(x, 0, xi) (nm = 0)
        else
        for (int l = 0; l < NQ; ++l) {
            const Real th = Real(2) * Real(PI) * l / NQ, c = Kokkos::cos(th), s = Kokkos::sin(th);
            const Real n = f(r * c, r * s, xi_to_user(xi));   // parsed functions take the user xi
            n0 += n;
            Real C[MAX_MODES + 2], S[MAX_MODES + 2];
            harmonics(c, s, nm, C, S);
            for (int m = 1; m <= nm; ++m) { nr[m] += n * C[m]; ni[m] -= n * S[m]; }
        }
        n0 /= NQ;
        for (int m = 1; m <= nm; ++m) { nr[m] /= NQ; ni[m] /= NQ; if (j == 0) { nr[m] = 0; ni[m] = 0; } }
        const Real rho0 = q * n0;
        src(k, j, B_RHO0) += rho0;
        src(k, j, B_RT0) += rho0 * omvz;
        src(k, j, B_JZ0) += rho0 * vz;
        for (int m = 1; m <= nm; ++m) {
            const Real fr = q * nr[m], fi = q * ni[m];
            src(k, j, b_rho(m, 0)) += fr;  src(k, j, b_rho(m, 1)) += fi;
            src(k, j, b_rt(m, 0)) += fr * omvz;  src(k, j, b_rt(m, 1)) += fi * omvz;
            src(k, j, b_jz(m, 0)) += fr * vz;  src(k, j, b_jz(m, 1)) += fi * vz;
        }
    });
}

// ---------------------------------------------------------------------------
// Parsed macro-particle beam.  Particles are placed deterministically (quiet start):
//   radial: the cells of the simulation grid inside r_max, ppc_r sub-rings each, particles at the
//           volume centroid of the sub-ring (fine grid near the axis -> fine sampling there);
//   xi    : xi_range split into cells of dxi/ppc_xi;   azimuth: ntheta equidistant angles.
// weight = density(x,y,xi) * (sub-ring volume) * dxi_sub / ntheta.  Momenta: mean values from the
// parsed functions ux_mean(x,y,xi), uy_mean, uz_mean (or gamma); Gaussian spreads ux_std(x,y,xi), uy_std,
// uz_std (or u_std = sx sy sz).
void Beam::init_parsed(const Config& cfg) {
    const std::string p = name_;
    const auto xr = cfg.get_list(p + ".xi_range");
    if (xr.size() != 2) throw std::runtime_error(p + ".xi_range = xi_min xi_max is required for parsed beams");
    // xi_range in the user convention (xi_user = z - t); x0 < x1 are the internal bounds
    const double x0 = xi_from_user(std::stod(xr[1])), x1 = xi_from_user(std::stod(xr[0]));
    const double rmax = cfg.get_double(p + ".r_max");
    const auto ppc = cfg.get_list(p + ".ppc");
    const int pr = ppc.size() > 0 ? std::stoi(ppc[0]) : 1;
    const int pxi = ppc.size() > 1 ? std::stoi(ppc[1]) : 1;
    const int nth = cfg.get_int(p + ".ntheta", m1_ ? 4 * nm_ + 4 : 1);
    if (m1_ && nth < 2 * nm_ + 2)
        throw std::runtime_error(p + ".ntheta must be >= 2 m_max + 2 = " + std::to_string(2 * nm_ + 2));
    if (pr < 1 || pxi < 1 || nth < 1 || x1 <= x0 || rmax <= 0) throw std::runtime_error(p + ": bad parsed-beam sampling parameters");

    Parser ux, uy, uz;
    if (!read_function(cfg, p + ".ux_mean", 3, ux, {"x", "y", "xi"}, true)) ux = Parser("0", {});
    if (!read_function(cfg, p + ".uy_mean", 3, uy, {"x", "y", "xi"}, true)) uy = Parser("0", {});
    if (!read_function(cfg, p + ".uz_mean", 3, uz, {"x", "y", "xi"}, true)) {
        if (!cfg.has(p + ".gamma")) throw std::runtime_error(p + ": give " + p + ".uz_mean(x,y,xi) or " + p + ".gamma");
        const double g = cfg.get_double(p + ".gamma");
        uz = Parser(std::to_string(std::sqrt(g * g - 1.0)), {});
    }
    // Gaussian momentum spread: ux_std(x,y,xi), uy_std, uz_std (functions or numbers);
    // u_std = sx sy sz (numbers) is still accepted.  Negative values are treated as 0.
    Parser sx("0", {}), sy("0", {}), sz("0", {});
    const auto us = cfg.get_list(p + ".u_std");
    if (!us.empty()) {
        if (us.size() != 3) throw std::runtime_error(p + ".u_std needs 3 values (or use ux_std(x,y,xi) etc.)");
        sx = Parser(us[0], {}); sy = Parser(us[1], {}); sz = Parser(us[2], {});
    }
    read_function(cfg, p + ".ux_std", 3, sx, {"x", "y", "xi"}, true);
    read_function(cfg, p + ".uy_std", 3, sy, {"x", "y", "xi"}, true);
    read_function(cfg, p + ".uz_std", 3, sz, {"x", "y", "xi"}, true);
    auto spread = [](const Parser& f, double x, double y, double xi) { const double v = f(x, y, xi); return v > 0 ? v : 0.0; };
    std::mt19937_64 rng(cfg.get_int(p + ".seed", 12345));
    std::normal_distribution<double> N01(0.0, 1.0);

    // Rods: <beam>.rods = momentum samples per radial position (even: antithetic pairs +-g). A rod keeps its
    // transverse sample (r, theta, the unit Gaussian draws g of the momentum spreads) at every xi, so the
    // transverse mixing of the rods stays smooth along xi: no macro-particle noise in xi, also after the
    // bunch has evolved. <beam>.dr: radial shell width of the loader (default: the cells of the grid).
    const int nrod = cfg.get_int(p + ".rods", 0);
    if (nrod < 0 || nrod % 2) throw std::runtime_error(p + ".rods must be an even number (antithetic pairs)");
    const double drl = cfg.get_double(p + ".dr", 0.0);
    // Shot noise of the real particles: the macro-particle stands for N = w nu real particles (nu per unit
    // weight); its weight is redrawn from Poisson(N) (Gaussian N + sqrt(N) g above N = 100). Each phase-space
    // cell then carries the count noise of the real beam: the right noise power at every k (up to the
    // sampling limit 1/dxi) and for every radial kernel.  <beam>.shot_noise = amplitude factor (1 = physical).
    const double shot = cfg.get_double(p + ".shot_noise", 0.0);
    double nu = 0;
    if (shot > 0) {
        const double n0 = cfg.get_double("units.n0_cm3", 0.0);
        if (!(n0 > 0)) throw std::runtime_error(p + ".shot_noise needs the density unit units.n0_cm3");
        const double kp_inv = 2.99792458e10 / (5.64146e4 * std::sqrt(n0));   // c/omega_p in cm
        nu = n0 * kp_inv * kp_inv * kp_inv;
    }
    std::mt19937_64 rng_shot(cfg.get_int(p + ".seed", 12345) ^ 0x5d1f2a3b7c4e9081ULL);
    std::normal_distribution<double> G01(0.0, 1.0);
    auto noisy = [&](double w) {
        if (!(shot > 0)) return w;
        const double N = w * nu;
        double Nn;
        if (N < 100 && shot == 1.0) Nn = static_cast<double>(std::poisson_distribution<long long>(N)(rng_shot));
        else Nn = std::max(0.0, N + shot * std::sqrt(N) * G01(rng_shot));
        return Nn / nu;
    };

    std::vector<std::array<double, 3>> shells;   // ra, rb, parity of the azimuthal offset
    const bool planar = grid_.planar;
    if (planar && nth != 1) throw std::runtime_error(p + ".ntheta: planar geometry has sheets (ntheta = 1)");
    const double xlo = std::max(grid_.r[0], -rmax);   // planar: sheets in [max(x_0, -r_max), r_max]
    if (planar) {
        if (drl > 0) {
            for (int j = 0; xlo + j * drl < rmax; ++j)
                for (int m = 0; m < pr; ++m) {
                    const double ra = xlo + j * drl + m * drl / pr, rb = std::min(rmax, xlo + j * drl + (m + 1) * drl / pr);
                    if (rb > ra) shells.push_back({ra, rb, 0.0});
                }
        } else {
            for (int j = 0; j < grid_.N && grid_.r[j] < rmax; ++j) {
                const double h = grid_.h[j];
                for (int m = 0; m < pr; ++m) {
                    const double ra = std::max(xlo, grid_.r[j] + m * h / pr), rb = std::min(rmax, grid_.r[j] + (m + 1) * h / pr);
                    if (rb > ra) shells.push_back({ra, rb, 0.0});
                }
            }
        }
    } else if (drl > 0) {
        for (int j = 0; j * drl < rmax; ++j)
            for (int m = 0; m < pr; ++m) {
                const double ra = j * drl + m * drl / pr, rb = std::min(rmax, j * drl + (m + 1) * drl / pr);
                if (rb > ra) shells.push_back({ra, rb, double((j * pr + m) % 2)});
            }
    } else {
        for (int j = 0; j < grid_.N && grid_.r[j] < rmax; ++j) {
            const double h = grid_.h[j];
            for (int m = 0; m < pr; ++m) {
                const double ra = grid_.r[j] + m * h / pr, rb = std::min(rmax, grid_.r[j] + (m + 1) * h / pr);
                if (rb > ra) shells.push_back({ra, rb, double((j * pr + m) % 2)});
            }
        }
    }

    const double dxs = bg_.dxi / pxi;
    const int nxs = std::max(1, static_cast<int>(std::lround((x1 - x0) / dxs)));
    std::vector<double> X, Y, PX, PY, PZ, XI, W;
    auto density = [&](double r, double x, double y, double xi) {
        if (nth != 1 || planar) return dens_(x, y, xi);
        double n = 0;   // axisymmetric run: azimuthal average (m = 0 part of the profile)
        for (int q = 0; q < 16; ++q) n += dens_(r * std::cos(2 * PI * q / 16), r * std::sin(2 * PI * q / 16), xi);
        return n / 16;
    };
    for (const auto& sh : shells) {
        const double ra = sh[0], rb = sh[1];
        const double r = planar ? 0.5 * (ra + rb) : (2.0 / 3.0) * (rb * rb * rb - ra * ra * ra) / (rb * rb - ra * ra);
        const double vol = planar ? (rb - ra) * (x1 - x0) / nxs : PI * (rb * rb - ra * ra) * (x1 - x0) / nxs / nth;
        const double off = sh[2] * 0.5;
        if (nrod == 0) {
            for (int k = 0; k < nxs; ++k) {
                const double xi = x0 + (k + 0.5) * (x1 - x0) / nxs;
                const double xu = xi_to_user(xi);   // the parsed functions take the user xi
                for (int l = 0; l < nth; ++l) {
                    const double th = 2 * PI * (l + off) / nth;
                    const double x = r * std::cos(th), y = r * std::sin(th);
                    const double n = density(r, x, y, xu);
                    if (!(n > 0)) continue;
                    const double px = ux(x, y, xu) + spread(sx, x, y, xu) * N01(rng);
                    const double py = uy(x, y, xu) + spread(sy, x, y, xu) * N01(rng);
                    const double pz = uz(x, y, xu) + spread(sz, x, y, xu) * N01(rng);
                    if (pz <= 0) throw std::runtime_error(p + ": uz <= 0 at xi = " + std::to_string(xu));
                    X.push_back(x); Y.push_back(y); PX.push_back(px); PY.push_back(py); PZ.push_back(pz);
                    XI.push_back(xi); W.push_back(noisy(n * vol));
                }
            }
            continue;
        }
        for (int l = 0; l < nth; ++l) {
            const double th = 2 * PI * (l + off) / nth;
            const double x = r * std::cos(th), y = r * std::sin(th);
            // nrod/2 draws, each component scaled to unit variance over the set (with the antithetic partners:
            // exact first and second moments of the momentum spreads in every shell)
            std::vector<std::array<double, 3>> gs(nrod / 2);
            double v2[3] = {0, 0, 0};
            for (auto& g : gs)
                for (int c = 0; c < 3; ++c) { g[c] = N01(rng); v2[c] += g[c] * g[c]; }
            for (auto& g : gs)
                for (int c = 0; c < 3; ++c) g[c] *= v2[c] > 0 ? std::sqrt(gs.size() / v2[c]) : 0.0;
            for (int q = 0; q < nrod / 2; ++q) {
                const auto& g = gs[q];
                for (int s = 1; s >= -1; s -= 2) {
                    for (int k = 0; k < nxs; ++k) {
                        const double xi = x0 + (k + 0.5) * (x1 - x0) / nxs;
                        const double xu = xi_to_user(xi);   // the parsed functions take the user xi
                        const double n = density(r, x, y, xu);
                        if (!(n > 0)) continue;
                        const double px = ux(x, y, xu) + spread(sx, x, y, xu) * s * g[0];
                        const double py = uy(x, y, xu) + spread(sy, x, y, xu) * s * g[1];
                        const double pz = uz(x, y, xu) + spread(sz, x, y, xu) * s * g[2];
                        if (pz <= 0) throw std::runtime_error(p + ": uz <= 0 at xi = " + std::to_string(xu));
                        X.push_back(x); Y.push_back(y); PX.push_back(px); PY.push_back(py); PZ.push_back(pz);
                        XI.push_back(xi); W.push_back(noisy(n * vol / nrod));
                    }
                }
            }
        }
    }
    if (X.empty()) throw std::runtime_error(p + ": the parsed density is zero everywhere inside r_max / xi_range");
    std::vector<double> all(7 * X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        const double q[7] = {X[i], Y[i], PX[i], PY[i], PZ[i], XI[i], W[i]};
        std::copy(q, q + 7, all.begin() + 7 * i);
    }
    adopt_local(all);
}

void Beam::init_gaussian(const Config& cfg) {
    const std::string p = name_;
    const std::string lprof = cfg.get_string(p + ".profile", "gaussian");   // gaussian | flattop
    const double n0 = cfg.get_double(p + ".n0");
    const double xi0 = xi_from_user(cfg.get_double(p + ".xi0"));   // internal xi (Types.hpp)
    const double gamma0 = cfg.get_double(p + ".gamma");
    const double espread = cfg.get_double(p + ".espread", 0.0);
    const double emit = cfg.get_double(p + ".emit_n", 0.0);
    // Twiss parameters at the start: sigma^2 = beta emit_n / (gamma v), <x p_x> = -alpha emit_n; or a focus:
    // the beam described by sigma_r and emit_n is the one at the plane z = z_focus, and every particle is moved
    // back to its place at the start on a straight line (no plasma, no space charge in between)
    const double bg0 = std::sqrt(std::max(0.0, gamma0 * gamma0 - 1));
    const double alpha = cfg.get_double(p + ".twiss_alpha", 0.0);
    const bool has_beta = cfg.has(p + ".twiss_beta"), has_focus = cfg.has(p + ".z_focus");
    if ((has_beta || alpha != 0 || has_focus) && !(emit > 0)) throw std::runtime_error(p + ": twiss_alpha, twiss_beta and z_focus need emit_n > 0");
    if (has_beta && cfg.has(p + ".sigma_r")) throw std::runtime_error(p + ": give either sigma_r or twiss_beta");
    if (has_beta && !(cfg.get_double(p + ".twiss_beta") > 0)) throw std::runtime_error(p + ".twiss_beta must be > 0");
    if (has_focus && alpha != 0) throw std::runtime_error(p + ": give either twiss_alpha or z_focus");
    const double sr = has_beta ? std::sqrt(cfg.get_double(p + ".twiss_beta") * emit / bg0) : cfg.get_double(p + ".sigma_r");
    const double z_focus = cfg.get_double(p + ".z_focus", 0.0), z_start = cfg.get_double("time.start", 0.0);
    if ((has_beta || alpha != 0 || has_focus) && bg_.k0 == 0) {
        const double L = has_focus ? z_focus - (z_start - (zstep_ ? 0.0 : xi0)) : 0.0;   // distance to the focus
        const double b0 = sr * sr * bg0 / emit;
        const double al = has_focus ? L / b0 : alpha, be = has_focus ? b0 * (1 + al * al) : b0;
        std::cout << "Beam '" << p << "': at the start sigma_r = " << std::sqrt(be * emit / bg0) << ", Twiss alpha = " << al
                  << ", beta = " << be << "; in vacuum the focus is " << al * be / (1 + al * al) << " ahead of the beam centre, with sigma_r = "
                  << std::sqrt(be / (1 + al * al) * emit / bg0) << "\n";
    }
    const double cut = cfg.get_double(p + ".cut", 3.0);
    // transverse centroid:  x_c = x0 + x_slope (xi_user - xi0_user) = x0 - x_slope (xi - xi0) (internal xi);
    // angles xp0, yp0 (p_x = p_z xp0)
    const double cx0 = cfg.get_double(p + ".x0", 0.0), cy0 = cfg.get_double(p + ".y0", 0.0);
    const double cxs = -cfg.get_double(p + ".x_slope", 0.0), cys = -cfg.get_double(p + ".y_slope", 0.0);
    const double xp0 = cfg.get_double(p + ".xp0", 0.0), yp0 = cfg.get_double(p + ".yp0", 0.0);
    const bool planar = grid_.planar;
    if (planar) {
        if (!grid_.xyz() && (cy0 != 0 || cys != 0 || yp0 != 0)) throw std::runtime_error(p + ": planar geometry: offsets in x only (y is uniform)");
        if ((cx0 != 0 || cxs != 0 || xp0 != 0) && grid_.xb == XBoundary::Symmetric)
            throw std::runtime_error(p + ": an x offset breaks the symmetry plane x = 0 (grid.x_boundary = wall or periodic)");
        if (cfg.get_int(p + ".nsym", 1) != 1 || (!grid_.xyz() && cfg.get_bool(p + ".mirror_y", false)))
            throw std::runtime_error(p + ": nsym / mirror_y are for RZ beams");
    } else if (!m1_ && (cx0 != 0 || cy0 != 0 || cxs != 0 || cys != 0 || xp0 != 0 || yp0 != 0))
        throw std::runtime_error(p + ": transverse offsets/tilts need the azimuthal modes m >= 1 (grid.m_max >= 1)");
    Np_ = cfg.get_int(p + ".nparticles", 100000);
    // quiet start: every sampled particle is replicated at nsym azimuths around the beam
    // centroid (removes the m = 1 sampling noise of a symmetric beam exactly)
    const int nrot = cfg.get_int(p + ".nsym", 1);
    // mirror_y: add the image (x, -y, p_x, -p_y) of every particle (keeps a beam that is
    // displaced/tilted only in x exactly symmetric in y)
    const bool mirror = cfg.get_bool(p + ".mirror_y", false);
    const int nsym = nrot * (mirror ? 2 : 1);
    if (nrot < 1 || Np_ % nsym != 0)
        throw std::runtime_error(p + ".nparticles must be a multiple of nsym (x2 with mirror_y)");
    // nsym copies cancel the sampling noise of the modes m that are not multiples of nsym: m = nsym keeps it
    if (nrot > 1 && nrot <= nm_ && bg_.k0 == 0)
        std::cout << "  WARNING (" << p << "): nsym = " << nrot << " <= m_max = " << nm_ << ": the mode m = " << nrot
                  << " keeps the full sampling noise of the beam; use nsym > m_max\n";
    const unsigned long long seed = cfg.get_int(p + ".seed", 12345);
    // xi_cut_head: drop the particles ahead of it (xi_user > value, i.e. internal xi < -value)
    const double xcut = cfg.has(p + ".xi_cut_head") ? xi_from_user(cfg.get_double(p + ".xi_cut_head")) : -1e300;

    double sxi = 0, len = 0;
    if (lprof == "gaussian") sxi = cfg.get_double(p + ".sigma_xi");
    else if (lprof == "flattop") len = cfg.get_double(p + ".length");
    else throw std::runtime_error(p + ".profile must be gaussian|flattop|file|openpmd|parsed");

    auto Phi = [](double x) { return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0))); };
    // transverse integral of n0 exp(-r^2 / 2 sr^2) inside the cut: RZ 2 pi sr^2 Pr, planar (sheets, per unit y)
    // sqrt(2 pi) sr (2 Phi(cut) - 1)
    const double Pr = planar ? (2 * Phi(cut) - 1) / (std::sqrt(2 * PI) * sr) : 1.0 - std::exp(-0.5 * cut * cut);
    double wtot;
    if (lprof == "gaussian") {
        const double lo = std::max(-cut, (xcut - xi0) / sxi);
        if (lo >= cut) throw std::runtime_error(p + ": xi_cut_head removes the whole beam");
        wtot = n0 * std::pow(2 * PI, 1.5) * sr * sr * sxi * Pr * (Phi(cut) - Phi(lo));
    } else {
        const double lo = std::max(xi0 - 0.5 * len, xcut), hi = xi0 + 0.5 * len;
        if (lo >= hi) throw std::runtime_error(p + ": xi_cut_head removes the whole beam");
        wtot = n0 * 2 * PI * sr * sr * Pr * (hi - lo);
    }
    if (planar && grid_.xb == XBoundary::Symmetric) wtot *= 0.5;   // the half x >= 0 of the box
    // geometry xyz: times the integral of the profile in y
    const bool xyz = grid_.xyz();
    if (xyz) wtot *= yprof_ == 0 ? std::sqrt(2 * PI) * sy0_ * (2 * Phi(cut) - 1) : (yprof_ == 1 ? grid_.Ly : ylen_);
    // momentum spread in y: emittance_y over the rms width of the profile (uniform in y: none)
    const double yrms = yprof_ == 0 ? sy0_ : std::sqrt(ylen_ * ylen_ / 12 + yedge_ * yedge_);
    const double spy = xyz && yprof_ != 1 ? cfg.get_double(p + ".emittance_y", emit) / yrms : 0.0;
    const double wmac = wtot / Np_;

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double spx = (sr > 0) ? emit / sr : 0.0;

    const int Ntot = Np_;
    RefAcc acc;
    std::vector<double> local;
    for (int i0 = 0; i0 < Ntot; i0 += nsym) {
        double x, y;
        if (planar) {   // sheet: Gaussian in x; the symmetric box holds x >= 0 (the mirror image is implied)
            do { x = sr * N01(rng); } while (std::abs(x) > cut * sr);
            y = 0;
            if (grid_.xb == XBoundary::Symmetric) x = std::abs(x);
            if (xyz) {
                if (yprof_ == 0) { do { y = sy0_ * N01(rng); } while (std::abs(y) > cut * sy0_); }
                else if (yprof_ == 1) y = grid_.Ly * (U01(rng) - 0.5);
                else { y = ylen_ * (U01(rng) - 0.5); y += yedge_ * N01(rng); }
            }
        } else
        do { x = sr * N01(rng); y = sr * N01(rng); } while (x * x + y * y > cut * cut * sr * sr);
        double xi;
        do {
            if (lprof == "gaussian") { do { xi = N01(rng); } while (std::abs(xi) > cut); xi = xi0 + sxi * xi; }
            else xi = xi0 + len * (U01(rng) - 0.5);
        } while (xi < xcut);
        double px = spx * N01(rng), py = spx * N01(rng);
        if (planar) py = xyz ? spy * N01(rng) : 0;   // sheets: no motion along y
        if (alpha != 0) {
            px -= alpha * spx * x / sr;
            if (!planar) py -= alpha * spx * y / sr;
            else if (xyz && yprof_ == 0) py -= alpha * spy * y / sy0_;
        }
        if (planar && grid_.xb == XBoundary::Symmetric && x == 0) px = std::abs(px);
        const double gam = gamma0 * (1.0 + espread * N01(rng));
        px += gam * xp0;
        py += gam * yp0;
        const double pz2 = gam * gam - 1.0 - px * px - py * py;
        if (pz2 <= 0) throw std::runtime_error(p + ": gamma too small for the transverse momentum spread");
        // thermal part of the transverse momentum (the angle xp0, yp0 is not rotated)
        const double tpx = px - gam * xp0, tpy = py - gam * yp0;
        if (has_focus) {   // back from the focus along a straight line (the snapshot holds xi: z = t - xi)
            const double L = z_focus - (z_start - (zstep_ ? 0.0 : xi));
            x -= L * tpx / std::sqrt(pz2);
            if (!planar || xyz) y -= L * tpy / std::sqrt(pz2);
        }
        const bool keep = local_xi(xi);
        for (int l = 0; l < nsym; ++l) {
            const int lr = l % nrot;
            const double sgn = (l >= nrot) ? -1.0 : 1.0;   // mirrored copies: y -> -y
            const double ph = 2 * PI * lr / nrot, cp = std::cos(ph), sp = std::sin(ph);
            const double q[7] = {cp * x - sp * y + cx0 + cxs * (xi - xi0), sgn * (sp * x + cp * y) + cy0 + cys * (xi - xi0),
                                 cp * tpx - sp * tpy + gam * xp0, sgn * (sp * tpx + cp * tpy) + gam * yp0,
                                 std::sqrt(pz2), xi, wmac};
            accumulate(acc, q);
            if (keep) local.insert(local.end(), q, q + 7);
        }
    }
    finish_init(local, acc);
}

bool Beam::local_xi(double xi) const {
    // as restrict_to_local: particles outside the box stay with the first / last rank
    const int k = slice_of(xi);
    if (bg_.k0 > 0 && k < bg_.k0) return false;
    if (bg_.k0 + bg_.nloc < bg_.nxi && k >= bg_.k0 + bg_.nloc) return false;
    return true;
}

void Beam::accumulate(RefAcc& a, const double* p) const {
    const double w = p[6];
    ++a.n;
    if (w == 0) return;
    const double g = std::sqrt(1 + p[2] * p[2] + p[3] * p[3] + p[4] * p[4]);   // as in sums()
    a.w += w;
    a.wg += w * g;
    a.wxi += w * p[5];
}

void Beam::finish_init(std::vector<double>& local, const RefAcc& a, bool have_spin) {
    np_global_ = a.n;
    if (grid_.planar && grid_.xb == XBoundary::Symmetric) {   // the mirror image of x < 0 (files)
        const size_t nc = have_spin ? 10 : 7;
        for (size_t i = 0; i + nc <= local.size(); i += nc)
            if (local[i] < 0) { local[i] = -local[i]; local[i + 2] = -local[i + 2]; }
    }
    if (spin_ && !have_spin) {   // generators give 7 doubles per particle; append the initial spin
        const size_t n = local.size() / 7;
        std::vector<double> e(10 * n);
        for (size_t i = 0; i < n; ++i) {
            std::copy(local.begin() + 7 * i, local.begin() + 7 * i + 7, e.begin() + 10 * i);
            e[10 * i + 7] = s0_[0]; e[10 * i + 8] = s0_[1]; e[10 * i + 9] = s0_[2];
        }
        local.swap(e);
    }
    if (substeps()) {   // h_ = lag_ = 0
        const size_t nb = static_cast<size_t>(ncomp_out()), nc = static_cast<size_t>(nc_), n = local.size() / nb;
        std::vector<double> e(nc * n, 0.0);
        for (size_t i = 0; i < n; ++i) std::copy(local.begin() + nb * i, local.begin() + nb * i + nb, e.begin() + nc * i);
        local.swap(e);
    }
    set_particles(local);
    std::vector<double>().swap(local);
    gref_ = 0; xiref_ = 0;
    if (a.w > 0) { gref_ = a.wg / a.w; xiref_ = a.wxi / a.w; }
}

void Beam::adopt_local(const std::vector<double>& all) {
    RefAcc acc;
    std::vector<double> local;
    for (size_t i = 0; i < all.size(); i += 7) {
        accumulate(acc, &all[i]);
        if (local_xi(all[i + 5])) local.insert(local.end(), all.begin() + i, all.begin() + i + 7);
    }
    finish_init(local, acc);
}

// <beam>.file: a text file, one particle per line  x  y  p_x  p_y  p_z  xi  w, or (file_format = native,
// or auto and the name ends in .bin) a native particle dump beam_<name>_NNNNNN.bin of a QUARZ run.
// Both: positions in c/omega_p, xi = z - t (user convention, Types.hpp), momenta in m c of the beam's
// species, weights in n0 (c/omega_p)^3.
void Beam::init_file(const std::string& filename, const std::string& format, size_t block) {
    const bool bin = filename.size() > 4 && filename.compare(filename.size() - 4, 4, ".bin") == 0;
    if (format != "auto" && format != "text" && format != "native")
        throw std::runtime_error(name_ + ".file_format must be auto|text|native");
    if (format == "native" || (format == "auto" && bin)) { init_dump(filename, block); return; }
    std::ifstream in(filename);
    if (!in) throw std::runtime_error(name_ + ": cannot open beam file '" + filename + "'");
    // streamed: every particle is converted and kept (if it is in this rank's slices) as it is read
    RefAcc acc;
    std::vector<double> local;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        double a[7];
        if (!(ss >> a[0] >> a[1] >> a[2] >> a[3] >> a[4] >> a[5] >> a[6])) continue;
        a[5] = xi_from_user(a[5]);
        accumulate(acc, a);
        if (local_xi(a[5])) local.insert(local.end(), a, a + 7);
    }
    finish_init(local, acc);
}

// native dump: header (Beam.hpp: magic, version, columns, n), then n records of 7 doubles (x y px py pz xi w) or
// 10 (+ sx sy sz), as written by dump(). A file without the header is a dump of QUARZ v1.0.0 (xi = t - z) and is
// refused (tools/convert_deck.py --beam-file converts it). Read in chunks; every rank keeps the particles of its slices (as adopt_local). Spins in the file
// are used if the beam has <beam>.spin, otherwise <beam>.spin sets them (or a file with spins is read
// without them).
void Beam::init_dump(const std::string& filename, size_t block) {
    std::FILE* f = std::fopen(filename.c_str(), "rb");
    if (!f) throw std::runtime_error(name_ + ": cannot open beam dump '" + filename + "'");
    std::error_code ec;
    const auto size = std::filesystem::file_size(filename, ec);
    char magic[8] = {};
    int32_t ver = 0, nf = 0;
    int64_t n = -1;
    const bool head = !ec && size >= 24 && std::fread(magic, 1, 8, f) == 8 && std::fread(&ver, 4, 1, f) == 1 &&
                      std::fread(&nf, 4, 1, f) == 1 && std::fread(&n, 8, 1, f) == 1;
    if (!head || std::memcmp(magic, kDumpMagic, 8) != 0) {
        std::fclose(f);
        throw std::runtime_error(name_ + ": '" + filename + "' is not a native beam dump of QUARZ v2 (no QUARZDMP header). "
                                 "A dump of QUARZ v1.0.0 (xi = t - z) must be converted with tools/convert_deck.py "
                                 "--beam-file OLD NEW");
    }
    if (ver != kDumpVersion || (nf != 7 && nf != 10) || n <= 0 ||
        size != 24ULL + 8ULL * static_cast<unsigned long long>(nf) * static_cast<unsigned long long>(n)) {
        std::fclose(f);
        throw std::runtime_error(name_ + ": '" + filename + "' is not a native beam dump with particles (version " +
                                 std::to_string(ver) + ", " + std::to_string(nf) + " columns, n = " + std::to_string(n) +
                                 ", size " + std::to_string(size) + " bytes; expected version 1, 7 or 10 columns, n > 0 "
                                 "and 24 + 8 columns n bytes)");
    }
    const unsigned long long nn = static_cast<unsigned long long>(n);
    const bool keep = spin_ && nf == 10;
    if (bg_.k0 == 0 && nf == 10 && !spin_)
        std::cout << "Beam '" << name_ << "': the dump has spins, read without them (no " << name_ << ".spin)\n";
    RefAcc acc;
    std::vector<double> local, buf;
    const size_t chunk = block;   // particles per read
    for (size_t done = 0; done < nn;) {
        const size_t m = std::min(chunk, static_cast<size_t>(nn - done));
        buf.resize(m * nf);
        if (std::fread(buf.data(), sizeof(double), buf.size(), f) != buf.size()) {
            std::fclose(f);
            throw std::runtime_error(name_ + ": beam dump '" + filename + "' ends early");
        }
        for (size_t i = 0; i < m; ++i) {
            double* p = &buf[nf * i];
            p[5] = xi_from_user(p[5]);
            accumulate(acc, p);
            if (local_xi(p[5])) local.insert(local.end(), p, p + (keep ? 10 : 7));
        }
        done += m;
    }
    std::fclose(f);
    finish_init(local, acc, keep);
}

// <beam>.profile = openpmd: particles of an openPMD species (QUARZ output or another code's, co-moving
// frame); every rank reads the species and keeps the particles of its slices
void Beam::init_openpmd(const Config& cfg) {
    const std::string p = name_;
    OpenPMDBeamRequest r = openpmd_request(cfg, p);
    r.charge = q_; r.mass = m_;   // the deck's, or the file's (constructor)
    r.want_spin = spin_;
    RefAcc acc;
    std::vector<double> local;   // only this rank's particles are kept; the file is read in blocks
    int nf = 7;
    const OpenPMDBeamData d = read_openpmd_beam(r, [&](double* rows, size_t m, int ncol) {
        nf = ncol;
        for (size_t i = 0; i < m; ++i) {
            double* q = rows + static_cast<size_t>(ncol) * i;
            q[5] = xi_from_user(q[5]);
            accumulate(acc, q);
            if (local_xi(q[5])) local.insert(local.end(), q, q + ncol);
        }
    });
    if (bg_.k0 == 0) {
        std::cout << "Beam '" << p << "': " << d.summary << "\n";
        for (const auto& w : d.warnings) std::cout << "  WARNING (" << p << "): " << w << "\n";
    }
    finish_init(local, acc, nf == 10);
}

void Beam::deposit(const View3D& src) const {
    if (passive_) return;
    if (grid_.xyz()) { if (analytic_) deposit_analytic_xyz(src); else deposit_xyz(src); return; }
    if (analytic_ && parsed_) { deposit_analytic_parsed(src); return; }
    if (analytic_) { deposit_analytic(src); return; }
    const GridD g = grid_.d;
    auto x = x_; auto y = y_; auto px = px_; auto py = py_; auto pz = pz_; auto xi = xi_; auto w = w_;
    const Real q = q_;
    const Real xmin = bg_.xi_min, idxi = Real(1) / bg_.dxi;
    const int k0 = bg_.k0, nloc = bg_.nloc;
    const bool ngp = bg_.ngp;
    const Real R = grid_.R;
    const int nm = nm_;
    const bool zstep = zstep_;
    const Real vzmin = vz_min_;
    Kokkos::parallel_for("beam.deposit", Range(0, Np_), KOKKOS_LAMBDA(int i) {
        const Real wi = w(i);
        if (wi == Real(0)) return;
        const Real X = x(i), Y = y(i);
        Real r, c, s;
        g.position(X, Y, r, c, s);
        if (!g.inside(r)) return;
        const Real sx = (xi(i) - xmin) * idxi;
        // xi shape: linear (CIC) or nearest slice (NGP, slice-local: needed for the xi decomposition)
        const int k = ngp ? static_cast<int>(Kokkos::floor(sx + Real(0.5))) : static_cast<int>(Kokkos::floor(sx));
        if (k < k0 - 1 || k >= k0 + nloc) return;
        const Real tk = ngp ? Real(0) : sx - k;
        const Real p2 = px(i) * px(i) + py(i) * py(i);
        const Real gam = Kokkos::sqrt(Real(1) + p2 + pz(i) * pz(i));
        const Real omvz = (Real(1) + p2) / (gam * (gam + pz(i)));   // 1 - v_z without cancellation
        const Real vz = pz(i) / gam, vx = px(i) / gam, vy = py(i) / gam;
        // time.variable = z: the particles are the crossings of the plane z = s, their weight per xi is the
        // flux; the density is flux / v_z
        if (zstep && !(vz > vzmin)) return;
        const Real fl = zstep ? Real(1) / vz : Real(1);
        const Real vr = c * vx + s * vy, vt = c * vy - s * vx;
        int j; Real t;
        g.weights(r, j, t);
        const Real Wr[2] = {Real(1) - t, t};
        const Real Wk[2] = {Real(1) - tk, tk};
        Real C[MAX_MODES + 2], S[MAX_MODES + 2];
        if (nm >= 1) harmonics(c, s, nm + 1, C, S);
        for (int a = 0; a < (ngp ? 1 : 2); ++a) {
            const int kk = k + a - k0;          // local slice
            if (kk < 0 || kk >= nloc) continue;
            for (int b = 0; b < 2; ++b) {
                const int jj = b == 0 ? j : g.right(j);
                const Real d = wi * q * Wk[a] * Wr[b] * g.inv_V(jj) * idxi * fl;
                Kokkos::atomic_add(&src(kk, jj, B_RT0), d * omvz);
                Kokkos::atomic_add(&src(kk, jj, B_JZ0), d * vz);
                Kokkos::atomic_add(&src(kk, jj, B_JP1R), d * vr);
                Kokkos::atomic_add(&src(kk, jj, B_JP1I), d * vt);
                Kokkos::atomic_add(&src(kk, jj, B_RHO0), d);
                for (int m = 1; m <= nm; ++m) {   // < f e^{-i m th} >; J+ modes k = 1 -+ m
                    const Real cm = C[m], sm = S[m];
                    Kokkos::atomic_add(&src(kk, jj, b_rt(m, 0)), d * omvz * cm);
                    Kokkos::atomic_add(&src(kk, jj, b_rt(m, 1)), -d * omvz * sm);
                    Kokkos::atomic_add(&src(kk, jj, b_jz(m, 0)), d * vz * cm);
                    Kokkos::atomic_add(&src(kk, jj, b_jz(m, 1)), -d * vz * sm);
                    Kokkos::atomic_add(&src(kk, jj, b_rho(m, 0)), d * cm);
                    Kokkos::atomic_add(&src(kk, jj, b_rho(m, 1)), -d * sm);
                    const Real cl = C[m - 1], sl = S[m - 1], ch = C[m + 1], sh = S[m + 1];
                    Kokkos::atomic_add(&src(kk, jj, b_jp(1 - m, 0)), d * (vx * cl - vy * sl));
                    Kokkos::atomic_add(&src(kk, jj, b_jp(1 - m, 1)), d * (vy * cl + vx * sl));
                    Kokkos::atomic_add(&src(kk, jj, b_jp(1 + m, 0)), d * (vx * ch + vy * sh));
                    Kokkos::atomic_add(&src(kk, jj, b_jp(1 + m, 1)), d * (vy * ch - vx * sh));
                }
            }
        }
    });
}

// geometry xyz: density on the planes; node (iy, j) has the flat index iy M + j; J_x, J_y in B_JP1R, B_JP1I
void Beam::deposit_xyz(const View3D& src) const {
    const GridD g = grid_.d;
    auto x = x_; auto y = y_; auto px = px_; auto py = py_; auto pz = pz_; auto xi = xi_; auto w = w_;
    const Real q = q_ * g.idy;
    const Real xmin = bg_.xi_min, idxi = Real(1) / bg_.dxi;
    const int k0 = bg_.k0, nloc = bg_.nloc, M = grid_.N + 1;
    const bool ngp = bg_.ngp, zstep = zstep_;
    const Real vzmin = vz_min_;
    Kokkos::parallel_for("beam.deposit_xyz", Range(0, Np_), KOKKOS_LAMBDA(int i) {
        const Real wi = w(i);
        if (wi == Real(0) || !g.inside(x(i))) return;
        const Real sx = (xi(i) - xmin) * idxi;
        const int k = ngp ? static_cast<int>(Kokkos::floor(sx + Real(0.5))) : static_cast<int>(Kokkos::floor(sx));
        if (k < k0 - 1 || k >= k0 + nloc) return;
        const Real tk = ngp ? Real(0) : sx - k;
        const Real p2 = px(i) * px(i) + py(i) * py(i);
        const Real gam = Kokkos::sqrt(Real(1) + p2 + pz(i) * pz(i));
        const Real omvz = (Real(1) + p2) / (gam * (gam + pz(i)));
        const Real vz = pz(i) / gam, vx = px(i) / gam, vy = py(i) / gam;
        if (zstep && !(vz > vzmin)) return;
        const Real fl = zstep ? Real(1) / vz : Real(1);     // flux / v_z, as in deposit()
        int j, iy[4]; Real t, Wy[4], dWy[4];
        g.weights(x(i), j, t);
        g.spline_y(y(i), iy, Wy, dWy);
        const Real Wr[2] = {Real(1) - t, t}, Wk[2] = {Real(1) - tk, tk};
        for (int a = 0; a < (ngp ? 1 : 2); ++a) {
            const int kk = k + a - k0;
            if (kk < 0 || kk >= nloc) continue;
            for (int b = 0; b < 2; ++b)
                for (int l = 0; l < 4; ++l) {
                    const int n = iy[l] * M + j + b;
                    const Real d = wi * q * Wk[a] * Wr[b] * Wy[l] * g.inv_V(j + b) * idxi * fl;
                    Kokkos::atomic_add(&src(kk, n, B_RT0), d * omvz);
                    Kokkos::atomic_add(&src(kk, n, B_JZ0), d * vz);
                    Kokkos::atomic_add(&src(kk, n, B_JP1R), d * vx);
                    Kokkos::atomic_add(&src(kk, n, B_JP1I), d * vy);
                    Kokkos::atomic_add(&src(kk, n, B_RHO0), d);
                }
        }
    });
}

// rigid beam: its density convolved with the cubic B-spline in y (16-point Gauss-Legendre quadrature, four points per
// plane spacing), i.e. exactly what infinitely many particles would deposit; the solver divides the spline factor out
void Beam::deposit_analytic_xyz(const View3D& src) const {
    const GridD g = grid_.d;
    const int K = bg_.nloc, M = grid_.N + 1, ny = g.ny;
    const Real xmin = bg_.xi_min, dxi = bg_.dxi;
    const int k0 = bg_.k0;
    const Real q = q_, n0 = an_n0_, s2 = an_sr_ * an_sr_, xi0 = an_xi0_, sxi = an_sxi_, len = an_len_;
    const Real cut = an_cut_head_, x0 = an_x0_, y0 = an_y0_, xs = an_xs_, ys = an_ys_;
    const bool flat = an_flat_, parsed = parsed_;
    const int yp = yprof_;
    const Real sy = sy0_, yl = ylen_, ye = yedge_;
    const Real gam = an_gamma_;
    const Real vz = Kokkos::sqrt(Real(1) - Real(1) / (gam * gam));
    const Real omvz = Real(1) / (gam * gam * (Real(1) + vz));
    const ParserExec f = parsed_ ? dens_.exec() : ParserExec();
    Kokkos::parallel_for("beam.analytic_xyz", Range(0, K * ny), KOKKOS_LAMBDA(int kn) {
        const int k = kn / ny, i = kn % ny;
        const Real xi = xmin + (k0 + k) * dxi;
        Real fxi = Real(1);
        if (!parsed) {
            if (xi < cut) return;
            if (flat) fxi = (Kokkos::fabs(xi - xi0) <= Real(0.5) * len) ? Real(1) : Real(0);
            else fxi = Kokkos::exp(-Real(0.5) * (xi - xi0) * (xi - xi0) / (sxi * sxi));
            if (fxi == Real(0)) return;
        }
        const Real gx[2] = {Real(0.33998104358485626), Real(0.86113631159405258)};
        const Real gw[2] = {Real(0.32607257743127307), Real(0.17392742256872693)};
        Real yq[16], wq[16];
        for (int c = 0; c < 4; ++c)
            for (int l = 0; l < 4; ++l) {
                const int h = l < 2 ? 0 : 1;
                const Real u = Real(c) - Real(2) + Real(0.5) * (Real(1) + ((l & 1) ? gx[h] : -gx[h]));   // in units of dy
                const Real a = Kokkos::fabs(u);
                const Real W = a < Real(1) ? (Real(4) - Real(6) * a * a + Real(3) * a * a * a) / Real(6)
                                           : (Real(2) - a) * (Real(2) - a) * (Real(2) - a) / Real(6);
                yq[4 * c + l] = g.y0 + (i + u) * g.dy;
                wq[4 * c + l] = gw[h] * W;
            }
        Real fy = Real(0);
        const Real cy = y0 + ys * (xi - xi0);
        if (!parsed) {
            if (yp == 1) fy = Real(1);
            else
                for (int l = 0; l < 16; ++l) {
                    const Real d = g.wrap_y(yq[l] - cy);                // nearest periodic image
                    for (int m = -1; m <= 1; ++m) {                     // with its neighbours: smooth at the ends of the box
                        const Real e = d + m * g.Ly;
                        if (yp == 0) fy += wq[l] * Kokkos::exp(-Real(0.5) * e * e / (sy * sy));
                        else {
                            const Real i2 = Real(0.70710678118654752) / ye;
                            fy += wq[l] * Real(0.5) * (Kokkos::erf((e + Real(0.5) * yl) * i2) - Kokkos::erf((e - Real(0.5) * yl) * i2));
                        }
                    }
                }
        }
        const Real cx = x0 + xs * (xi - xi0);
        for (int j = 0; j < M; ++j) {
            Real rho;
            if (parsed) {
                Real v = Real(0);
                for (int l = 0; l < 16; ++l) v += wq[l] * f(g.r(j), g.wrap_y(yq[l]), xi_to_user(xi));
                rho = q * v;
            } else {
                const Real r = g.r(j) - cx;
                rho = q * n0 * fxi * Kokkos::exp(-Real(0.5) * r * r / s2) * fy;
            }
            const int n = i * M + j;
            src(k, n, B_RHO0) += rho;
            src(k, n, B_RT0) += rho * omvz;
            src(k, n, B_JZ0) += rho * vz;
        }
    });
}

namespace {
// delta electrons: ln W_max (m c^2) and kappa = (E + m c^2)/(p c) of a projectile of mass M (electron
// masses), charge sign qs, Lorentz factor gam, u2 = (beta gamma)^2  (see Ionization.hpp)
KOKKOS_INLINE_FUNCTION void delta_kin(Real M, Real qs, Real gam, Real u2, Real& lnwm, Real& kap) {
    Real wm;
    if (M == Real(1)) wm = qs < Real(0) ? Real(0.5) * (gam - Real(1)) : gam - Real(1);
    else wm = Real(2) * u2 / (Real(1) + Real(2) * gam / M + Real(1) / (M * M));
    lnwm = Kokkos::log(wm);
    kap = (gam + Real(1) / M) / Kokkos::sqrt(u2);
}
} // namespace

void Beam::deposit_impact(const View3D& imp) const {
    if (passive_) return;
    const GridD g = grid_.d;
    const Real z2 = q_ * q_;
    const bool dl = imp.extent(2) > 3;   // delta-electron sums
    const Real Mb = m_, qs = q_;
    if (analytic_ && grid_.xyz()) { deposit_impact_xyz(imp); return; }
    if (analytic_) {   // rigid analytic beam: m = 0 density at every node
        const int K = bg_.nloc, M = grid_.N + 1;
        const Real xmin = bg_.xi_min, dxi = bg_.dxi;
        const int k0 = bg_.k0;
        const Real gam = an_gamma_;
        const Real b2 = Real(1) - Real(1) / (gam * gam), be = std::sqrt(b2);
        const Real L = std::log(b2 * gam * gam) - b2;
        const Real c0 = z2 * be, c1 = z2 * L / be, c2 = z2 / be;
        Real lw = 0, ka = 0;
        if (dl) delta_kin(Mb, qs, gam, b2 * gam * gam, lw, ka);
        const Real c3 = c2 * lw, c4 = c2 * ka;
        if (parsed_) {
            const ParserExec f = dens_.exec();
            constexpr int NQ = 32;
            Kokkos::parallel_for("beam.impact_parsed", Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {K, M}),
                                 KOKKOS_LAMBDA(int k, int j) {
                const Real xi = xmin + (k0 + k) * dxi, r = g.r(j);
                Real n = 0;
                if (g.planar) n = f(r, Real(0), xi_to_user(xi));
                else {
                for (int l = 0; l < NQ; ++l) {
                    const Real th = Real(2) * Real(PI) * l / NQ;
                    n += f(r * Kokkos::cos(th), r * Kokkos::sin(th), xi_to_user(xi));
                }
                n /= NQ;
                }
                imp(k, j, 0) += c0 * n; imp(k, j, 1) += c1 * n; imp(k, j, 2) += c2 * n;
                if (dl) { imp(k, j, 3) += c3 * n; imp(k, j, 4) += c4 * n; }
            });
            return;
        }
        const Real n0 = an_n0_, s2 = an_sr_ * an_sr_, xi0 = an_xi0_, sxi = an_sxi_, len = an_len_;
        const Real cut = an_cut_head_, x0 = an_x0_, y0 = an_y0_, xs = an_xs_, ys = an_ys_;
        const bool flat = an_flat_;
        const bool planar = g.planar;
        Kokkos::parallel_for("beam.impact_analytic", Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({0, 0}, {K, M}),
                             KOKKOS_LAMBDA(int k, int j) {
            const Real xi = xmin + (k0 + k) * dxi;
            if (xi < cut) return;
            Real fxi;
            if (flat) fxi = (Kokkos::fabs(xi - xi0) <= Real(0.5) * len) ? Real(1) : Real(0);
            else fxi = Kokkos::exp(-Real(0.5) * (xi - xi0) * (xi - xi0) / (sxi * sxi));
            if (fxi == Real(0)) return;
            const Real cx = x0 + xs * (xi - xi0), cy = y0 + ys * (xi - xi0);
            const Real d = planar ? Real(0) : Kokkos::sqrt(cx * cx + cy * cy);
            const Real r = planar ? g.r(j) - cx : g.r(j);
            Real i0, i1;
            bessel_i01_scaled(r * d / s2, i0, i1);
            const Real n = n0 * fxi * Kokkos::exp(-Real(0.5) * (r - d) * (r - d) / s2) * i0;
            imp(k, j, 0) += c0 * n; imp(k, j, 1) += c1 * n; imp(k, j, 2) += c2 * n;
            if (dl) { imp(k, j, 3) += c3 * n; imp(k, j, 4) += c4 * n; }
        });
        return;
    }
    auto x = x_; auto y = y_; auto px = px_; auto py = py_; auto pz = pz_; auto xi = xi_; auto w = w_;
    const Real xmin = bg_.xi_min, idxi = Real(1) / bg_.dxi;
    const int k0 = bg_.k0, nloc = bg_.nloc;
    const bool ngp = bg_.ngp;
    const Real R = grid_.R;
    const bool zstep = zstep_, xyz = g.xyz();
    const Real vzmin = vz_min_;
    Kokkos::parallel_for("beam.impact", Range(0, Np_), KOKKOS_LAMBDA(int i) {
        const Real wi = w(i);
        if (wi == Real(0)) return;
        const Real X = x(i), Y = y(i);
        Real r, cdum, sdum;
        g.position(X, Y, r, cdum, sdum);
        if (!g.inside(r)) return;
        const Real sx = (xi(i) - xmin) * idxi;
        const int k = ngp ? static_cast<int>(Kokkos::floor(sx + Real(0.5))) : static_cast<int>(Kokkos::floor(sx));
        if (k < k0 - 1 || k >= k0 + nloc) return;
        const Real tk = ngp ? Real(0) : sx - k;
        const Real u2 = px(i) * px(i) + py(i) * py(i) + pz(i) * pz(i);
        const Real g2 = Real(1) + u2;
        const Real b2 = u2 / g2, be = Kokkos::sqrt(b2);
        if (!(be > Real(0))) return;
        if (zstep && !(pz(i) > vzmin * Kokkos::sqrt(g2))) return;
        const Real fl = zstep ? Kokkos::sqrt(g2) / pz(i) : Real(1);   // flux -> density (time.variable = z)
        const Real L = Kokkos::log(u2) - b2;   // ln(beta^2 gamma^2) - beta^2
        const Real c0 = z2 * be, c1 = z2 * L / be, c2 = z2 / be;
        Real lw = 0, ka = 0;
        if (dl) delta_kin(Mb, qs, Kokkos::sqrt(g2), u2, lw, ka);
        int j; Real t;
        g.weights(r, j, t);
        const Real Wr[2] = {Real(1) - t, t};
        const Real Wk[2] = {Real(1) - tk, tk};
        int iy[2] = {0, 0};
        Real Wy[2] = {1, 0};
        if (xyz) g.hat_y(Y, iy, Wy);
        for (int a = 0; a < (ngp ? 1 : 2); ++a) {
            const int kk = k + a - k0;
            if (kk < 0 || kk >= nloc) continue;
            if (xyz) {   // hat functions in x and y (as the interpolation to the atoms)
                for (int q = 0; q < 4; ++q) {
                    const int jx = j + q % 2, n = iy[q / 2] * (g.N + 1) + jx;
                    const Real d = wi * Wk[a] * Wr[q % 2] * Wy[q / 2] * g.inv_V(jx) * g.idy * idxi * fl;
                    Kokkos::atomic_add(&imp(kk, n, 0), d * c0);
                    Kokkos::atomic_add(&imp(kk, n, 1), d * c1);
                    Kokkos::atomic_add(&imp(kk, n, 2), d * c2);
                    if (dl) { Kokkos::atomic_add(&imp(kk, n, 3), d * c2 * lw); Kokkos::atomic_add(&imp(kk, n, 4), d * c2 * ka); }
                }
                continue;
            }
            for (int b = 0; b < 2; ++b) {
                const int jj = b == 0 ? j : g.right(j);
                const Real d = wi * Wk[a] * Wr[b] * g.inv_V(jj) * idxi * fl;
                Kokkos::atomic_add(&imp(kk, jj, 0), d * c0);
                Kokkos::atomic_add(&imp(kk, jj, 1), d * c1);
                Kokkos::atomic_add(&imp(kk, jj, 2), d * c2);
                if (dl) {
                    Kokkos::atomic_add(&imp(kk, jj, 3), d * c2 * lw);
                    Kokkos::atomic_add(&imp(kk, jj, 4), d * c2 * ka);
                }
            }
        }
    });
}

// geometry xyz, rigid beam: the impact sources from its density at the nodes
void Beam::deposit_impact_xyz(const View3D& imp) const {
    const GridD g = grid_.d;
    const int M = grid_.N + 1, ny = g.ny;
    const Real xmin = bg_.xi_min, dxi = bg_.dxi, z2 = q_ * q_, gam = an_gamma_;
    const int k0 = bg_.k0;
    const Real b2 = Real(1) - Real(1) / (gam * gam), be = std::sqrt(b2), L = std::log(b2 * gam * gam) - b2;
    const bool dl = imp.extent(2) > 3;
    Real lw = 0, ka = 0;
    if (dl) delta_kin(m_, q_, gam, b2 * gam * gam, lw, ka);
    const Real c0 = z2 * be, c1 = z2 * L / be, c2 = z2 / be, c3 = c2 * lw, c4 = c2 * ka;
    const Real n0 = an_n0_, s2 = an_sr_ * an_sr_, xi0 = an_xi0_, sxi = an_sxi_, len = an_len_, cut = an_cut_head_;
    const Real x0 = an_x0_, y0 = an_y0_, xs = an_xs_, ys = an_ys_, sy = sy0_, yl = ylen_, ye = yedge_;
    const bool flat = an_flat_, parsed = parsed_;
    const int yp = yprof_;
    const ParserExec f = parsed_ ? dens_.exec() : ParserExec();
    Kokkos::parallel_for("beam.impact_analytic_xyz", Range(0, bg_.nloc * ny), KOKKOS_LAMBDA(int kn) {
        const int k = kn / ny, i = kn % ny;
        const Real xi = xmin + (k0 + k) * dxi, Y = g.y0 + i * g.dy;
        Real fxi = Real(1), fy = Real(1);
        if (!parsed) {
            if (xi < cut) return;
            if (flat) fxi = (Kokkos::fabs(xi - xi0) <= Real(0.5) * len) ? Real(1) : Real(0);
            else fxi = Kokkos::exp(-Real(0.5) * (xi - xi0) * (xi - xi0) / (sxi * sxi));
            if (fxi == Real(0)) return;
            if (yp != 1) {   // Gaussian or flat top, with the neighbouring periodic images
                fy = Real(0);
                const Real d = g.wrap_y(Y - (y0 + ys * (xi - xi0)));
                for (int m = -1; m <= 1; ++m) {
                    const Real e = d + m * g.Ly, i2 = Real(0.70710678118654752) / ye;
                    if (yp == 0) fy += Kokkos::exp(-Real(0.5) * e * e / (sy * sy));
                    else fy += Real(0.5) * (Kokkos::erf((e + Real(0.5) * yl) * i2) - Kokkos::erf((e - Real(0.5) * yl) * i2));
                }
            }
        }
        const Real cx = x0 + xs * (xi - xi0);
        for (int j = 0; j < M; ++j) {
            const Real r = g.r(j) - cx;
            const Real n = parsed ? f(g.r(j), Y, xi_to_user(xi)) : n0 * fxi * fy * Kokkos::exp(-Real(0.5) * r * r / s2);
            const int q = i * M + j;
            imp(k, q, 0) += c0 * n; imp(k, q, 1) += c1 * n; imp(k, q, 2) += c2 * n;
            if (dl) { imp(k, q, 3) += c3 * n; imp(k, q, 4) += c4 * n; }
        }
    });
}

void Beam::push(const View3D& fld, Real dt_kick, Real dt_drift, const View3D& pond, const View3D& diag, int step) {
    if (rigid_) return;
    // leapfrog start-up: momenta are given at t, the scheme needs them at t - dt_kick/2
    // (sub-steps: every particle carries the length h_ of its last sub-step, 0 at the start: momenta at t)
    if (!started_ && !substeps()) advance(fld, -0.5 * dt_kick, -0.5 * dt_kick, false, pond);
    started_ = true;
    last_dt_ = dt_drift;
    advance(fld, dt_kick, dt_drift, true, pond, diag, step);
}

std::string Beam::scattering_description() const {
    if (!sc_.on) return "";
    std::ostringstream o;
    o << "Coulomb scattering on the plasma: Z = " << sc_.Z << ", ion charge " << sc_.zeta << ", k_p r_e (q/m)^2 = "
      << sc_.kappa << "; Coulomb logarithms "
      << (sc_.Li > 0 ? std::to_string(sc_.Li) : std::string("auto: ln(b_max / max(lambda_C/gamma, R_N))")) << " (ions), "
      << (sc_.Le > 0 ? std::to_string(sc_.Le) : std::string("auto: ln(b_max / (lambda_C sqrt(2/gamma)))")) << " (electrons)";
    return o.str();
}

std::string Beam::particle_description() const {
    std::ostringstream o;
    o << std::setprecision(10) << "charge " << q_ << " e, mass " << m_ << " m_e";
    const std::string pn = particle_name(q_, m_);
    if (!pn.empty()) o << " (" << pn << ")";
    if (decay() != 0) {
        o << std::setprecision(8) << "; proper lifetime " << tau_ << " / omega_p";
        if (tau_s_ > 0) o << " (" << tau_s_ << " s)";
        o << ", decay: " << (decay_ == 1 ? "macro-particles removed with probability 1 - exp(-dt / (gamma tau))"
                                         : "weights fall by exp(-dt / (gamma tau))");
    } else if (decay_ != 0) o << "; rigid: no decay";
    if (products_ && pmodel_ == 2)
        o << "\n  decay products: mu -> e nu nu, the decayed macro-particle becomes one " << (q_ < 0 ? "electron" : "positron")
          << " of the same weight in beam '" << dname_ << "' (Michel spectrum up to p* = " << std::setprecision(8)
          << du_ * kElectronMassMeV << " MeV/c, isotropic in the muon rest frame); products with v_z < " << vz_min_
          << " c are removed and counted in decays.txt";
    if (products_ && pmodel_ == 1)
        o << "\n  decay products: pi -> mu nu, the decayed macro-particle becomes one muon of the same weight in beam '"
          << dname_ << "' (p* = " << std::setprecision(8) << du_ * dm_ * kElectronMassMeV << " MeV/c, isotropic in the pion rest frame)";
    return o.str();
}

double Beam::min_gamma_eff(double gthr) const {
    if (!adaptive_dt()) return std::numeric_limits<double>::infinity();
    auto px = px_; auto py = py_; auto pz = pz_; auto w = w_;
    const Real thr = gthr;
    Real g = std::numeric_limits<Real>::max();
    Kokkos::parallel_reduce("beam.min_gamma", Range(0, Np_), KOKKOS_LAMBDA(int i, Real& m) {
        if (w(i) == Real(0)) return;
        Real gi = Kokkos::sqrt(Real(1) + px(i) * px(i) + py(i) * py(i) + pz(i) * pz(i));
        if (gi < thr) gi = thr;
        if (gi < m) m = gi;
    }, Kokkos::Min<Real>(g));
    if (g == std::numeric_limits<Real>::max()) return std::numeric_limits<double>::infinity();
    return static_cast<double>(g) * m_ / std::abs(q_);
}

void Beam::add_new(const std::vector<double>& p7, const View3D& fld, Real dt_prev, const View3D& pond) {
    const size_t n = p7.size() / 7;
    if (n == 0) return;
    std::vector<double> e;
    const size_t nc = static_cast<size_t>(nc_);
    if (nc > 7) {   // the initial spin; sub-steps: h_ = 0, the momenta are those of the present time
        e.assign(nc * n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            std::copy(p7.begin() + 7 * i, p7.begin() + 7 * i + 7, e.begin() + nc * i);
            if (spin_) for (int c = 0; c < 3; ++c) e[nc * i + 7 + c] = s0_[c];
        }
    }
    append(nc > 7 ? e.data() : p7.data(), n);
    // before the first push the start-up of push() moves all momenta back
    if (started_ && !substeps()) advance(fld, -0.5 * dt_prev, -0.5 * dt_prev, false, pond, View3D(), 0, Np_ - static_cast<int>(n));
}

namespace {
// planar: periodic wrap, mirror at the symmetry plane x = 0; true if the particle left the box (walls)
KOKKOS_INLINE_FUNCTION bool planar_wrap(Real& xx, Real& ux, bool planar, bool xper, bool xsym, Real xlo, Real xhi) {
    if (!planar) return false;
    if (xper) { const Real L = xhi - xlo; if (xx >= xhi) xx -= L; else if (xx < xlo) xx += L; return false; }
    if (xsym && xx < Real(0)) { xx = -xx; ux = -ux; }
    return xx >= xhi || xx < xlo;
}
} // namespace

void Beam::advance(const View3D& fld, Real dt_kick, Real dt, bool move, const View3D& pond, const View3D& diag, int step, int i0) {
    const bool scat = sc_.on && move && diag.extent(0) > 0;
    const Scatter sc = sc_;
    const uint64_t skey = ion_mix(sc_.seed ^ ion_mix(static_cast<uint64_t>(step) + 0x51ed27ULL));
    const bool laser = pond.extent(0) > 0;
    const GridD g = grid_.d;
    auto x = x_; auto y = y_; auto px = px_; auto py = py_; auto pz = pz_; auto xi = xi_; auto w = w_;
    const Real qm = q_ / m_;
    const Real xmin = bg_.xi_min, idxi = Real(1) / bg_.dxi;
    const Real xmax = bg_.xi_min + (bg_.nxi - 1) * bg_.dxi;
    const int k0 = bg_.k0, nloc = bg_.nloc;
    const bool ngp = bg_.ngp;
    const Real R = grid_.R;
    const int mode = static_cast<int>(pusher_);
    const Real rr = rr_;
    const int rrmodel = move ? rrmodel_ : 0;
    const Real chiK = rr_chiK_, nK = rr_nK_;
    const uint64_t rkey = ion_mix(rr_seed_ ^ ion_mix(static_cast<uint64_t>(step) + 0x7a3c19ULL));
    const bool m1 = m1_;
    const int nm = nm_;
    const int decay = move ? decay_ : 0;
    const bool zstep = zstep_;
    const Real vzmin = vz_min_;
    const Real itau = decay_ ? Real(1) / tau_ : Real(0);
    const uint64_t dkey = ion_mix(decay_seed_ ^ ion_mix(static_cast<uint64_t>(step) + 0x3c6ef372ULL));
    const bool spin = spin_;
    const Real an = anom_;
    auto sx = sx_; auto sy = sy_; auto sz = sz_;
    // decay products: the slot of a decayed particle receives the daughter and is flagged (take_converted)
    const bool prod = products_ && decay == 1;
    const Real ust = du_, gst = dg_;
    const int pmodel = pmodel_;
    const int ddec = ddecay_;
    const Real ditau = ditau_;
    const bool gprod = gprod_ && ddecay_ == 1;
    const Real gust = gdu_;
    if (prod && static_cast<int>(conv_.extent(0)) != Np_) conv_ = IView1D(name_ + ".conv", Np_);
    auto conv = conv_;
    // planar: periodic wrap, mirror at the symmetry plane x = 0; true if the particle left the box (walls)
    const bool planar = g.planar, xper = g.periodic, xsym = g.planar && !g.periodic && g.R0 == Real(0);
    const Real xlo = g.R0, xhi = g.R;
    const bool xyz = g.xyz();
    const int Mx = g.N + 1;
    // sub-steps of slow particles (Beam.hpp)
    const bool sub = substeps() && move;
    auto hs = h_; auto lag = lag_;
    const Real sdens = sub_dens_ > 0 ? Real(sub_dens_) * Kokkos::fabs(qm) : Real(0);
    const Real sphi = sub ? Real(2 * PI / sub_n_) : Real(0), shmin = dt / Real(sub_max_), sdxi = bg_.dxi;
    const View3D fprev = fprev_;
    const Real sith = sub && fprev.extent(0) > 0 && fprev_dt_ > 0 ? Real(1 / fprev_dt_) : Real(0);
    const int kend = k0 + nloc;
    const bool split = kend < bg_.nxi;
    View1D scount("beam.subcount", sub ? 2 : 0);
    Kokkos::parallel_for("beam.push", Range(i0, Np_), KOKKOS_LAMBDA(int i) {
        if (w(i) == Real(0)) return;
        // one step: kick over dt_kick, drift over dt
        auto one = [&](const Real dt_kick, const Real dt, const Real th) {
        const Real X = x(i), Y = y(i);
        Real r, c, sn;
        g.position(X, Y, r, c, sn);
        // --- gather (bilinear in r, xi) of all components, then mode sums at the azimuth
        // local slice index and weight (NGP: the particle's own slice only)
        Real s = (xi(i) - xmin) * idxi - k0;
        int k;
        Real tk;
        if (ngp) {
            k = static_cast<int>(Kokkos::floor(s + Real(0.5)));
            k = k < 0 ? 0 : (k > nloc - 1 ? nloc - 1 : k);
            tk = Real(0);
        } else {
            k = static_cast<int>(Kokkos::floor(s));
            if (k < 0) { k = 0; s = 0; }
            if (k > nloc - 2) { k = nloc - 2; s = nloc - 1; }
            tk = s - k;
        }
        const int k1 = ngp ? k : k + 1;
        int j; Real t;
        g.weights(r, j, t);
        const int j1 = g.right(j);
        int iy[4]; Real Wy[4], dWy[4];
        if (xyz) g.spline_y(Y, iy, Wy, dWy);
        auto bil3 = [&](const View3D& f, int comp) {   // geometry xyz: hat functions in x, cubic B-spline in y
            Real v = Real(0);
            for (int a = 0; a < 4; ++a) {
                const int n0 = iy[a] * Mx + j, n1 = n0 + 1;
                v += Wy[a] * ((Real(1) - tk) * ((Real(1) - t) * f(k, n0, comp) + t * f(k, n1, comp)) +
                              tk * ((Real(1) - t) * f(k1, n0, comp) + t * f(k1, n1, comp)));
            }
            return v;
        };
        auto bil = [&](int comp) {
            auto at = [&](const View3D& f) {
                if (xyz) return bil3(f, comp);
                return (Real(1) - tk) * ((Real(1) - t) * f(k, j, comp) + t * f(k, j1, comp)) +
                       tk * ((Real(1) - t) * f(k1, j, comp) + t * f(k1, j1, comp));
            };
            const Real v = at(fld);
            return th == Real(0) ? v : v + th * (v - at(fprev));   // sub-steps: linear in time from the last two steps
        };
        Real Ex, Ey, Bx, By, Ez, Bz;
        if (nm >= 2) {
            Real C[MAX_MODES + 2], S[MAX_MODES + 2];
            harmonics(c, sn, nm + 1, C, S);
            eval_vector_m(nm, C, S, [&](int q, int ri) { return bil(f_ep(q, ri)); }, Ex, Ey);
            eval_vector_m(nm, C, S, [&](int q, int ri) { return bil(f_bp(q, ri)); }, Bx, By);
            Ez = eval_scalar_m(nm, C, S, [&](int m, int ri) { return bil(f_ez(m, ri)); });
            Bz = eval_scalar_m(nm, C, S, [&](int m, int ri) { return bil(f_bz(m, ri)); });
        } else if (m1) {
            eval_vector(bil(F_EP0R), bil(F_EP0I), bil(F_EP1R), bil(F_EP1I), bil(F_EP2R), bil(F_EP2I), c, sn, true, Ex, Ey);
            eval_vector(bil(F_BP0R), bil(F_BP0I), bil(F_BP1R), bil(F_BP1I), bil(F_BP2R), bil(F_BP2I), c, sn, true, Bx, By);
            Ez = eval_scalar(bil(F_EZ0), bil(F_EZ1R), bil(F_EZ1I), c, sn, true);
            Bz = eval_scalar(bil(F_BZ0), bil(F_BZ1R), bil(F_BZ1I), c, sn, true);
        } else {
            eval_vector(Real(0), Real(0), bil(F_EP1R), bil(F_EP1I), Real(0), Real(0), c, sn, false, Ex, Ey);
            eval_vector(Real(0), Real(0), bil(F_BP1R), bil(F_BP1I), Real(0), Real(0), c, sn, false, Bx, By);
            Ez = bil(F_EZ0);
            Bz = bil(F_BZ0);
        }
        const push::V3 E{Ex, Ey, Ez}, B{Bx, By, Bz};
        push::V3 u{px(i), py(i), pz(i)};
        // time.variable = z: the step is ds along z, the particle's own time step is ds / v_z. v_z of the kick is
        // that of the mean momentum of the kick (one predictor push), so the scheme stays centred in s.
        Real tsc = Real(1);
        if (zstep) {
            const Real g0 = Kokkos::sqrt(Real(1) + push::dot(u, u));
            if (!(u.z > vzmin * g0)) { w(i) = Real(0); return; }       // cannot be stepped in z: removed
            tsc = g0 / u.z;
            if (move) {
                push::V3 up = u;
                const Real hp = Real(0.5) * qm * dt_kick * tsc;
                switch (mode) {
                    case 0: up = push::vay(up, E, B, hp); break;
                    case 1: up = push::boris(up, E, B, hp); break;
                    case 2: up = push::higuera_cary(up, E, B, hp); break;
                    default: up = push::imp(up, E, B, hp);
                }
                const push::V3 um = Real(0.5) * (u + up);
                const Real gm = Kokkos::sqrt(Real(1) + push::dot(um, um));
                if (!(um.z > vzmin * gm)) { w(i) = Real(0); return; }
                tsc = gm / um.z;
            }
        }
        const Real dtk = dt_kick * tsc;                     // time of the kick
        const Real h = Real(0.5) * qm * dtk;
        // laser ponderomotive force (time-averaged):  du/dt = -qhat^2 grad<a^2> / (2 gamma_bar),  d/dz = -d/dxi
        push::V3 Fp{Real(0), Real(0), Real(0)};
        if (laser) {
            auto bilp = [&](int comp) {
                if (xyz) return bil3(pond, comp);
                return (Real(1) - tk) * ((Real(1) - t) * pond(k, j, comp) + t * pond(k, j1, comp)) +
                       tk * ((Real(1) - t) * pond(k1, j, comp) + t * pond(k1, j1, comp));
            };
            Real A, dAr, dAxi, dAt = Real(0);
            if (pond.extent(2) == 3) { A = bilp(0); dAr = bilp(1); dAxi = bilp(2); }
            else {   // laser with azimuthal modes: 4 comps {P, dP/dr, dP/dxi, P/r} per scalar row
                const int np = static_cast<int>(pond.extent(2) / 4 - 1) / 2;
                Real C[MAX_MODES + 2], S[MAX_MODES + 2];
                harmonics(c, sn, np, C, S);
                A = bilp(0); dAr = bilp(1); dAxi = bilp(2);
                if (xyz) dAt = bilp(3);   // geometry xyz: d<a^2>/dy
                for (int kk = 1; kk <= np; ++kk) {
                    const int rr = 4 * (2 * kk - 1), ri = 4 * (2 * kk);
                    A += Real(2) * (bilp(rr) * C[kk] - bilp(ri) * S[kk]);
                    dAr += Real(2) * (bilp(rr + 1) * C[kk] - bilp(ri + 1) * S[kk]);
                    dAxi += Real(2) * (bilp(rr + 2) * C[kk] - bilp(ri + 2) * S[kk]);
                    dAt += Real(2 * kk) * (-bilp(rr + 3) * S[kk] - bilp(ri + 3) * C[kk]);
                }
            }
            const Real gb = Kokkos::sqrt(Real(1) + push::dot(u, u) + qm * qm * A);
            const Real f = -Real(0.5) * qm * qm / gb;
            Fp = push::V3{f * (dAr * c - dAt * sn), f * (dAr * sn + dAt * c), -f * dAxi};
        }
        // Thomas-BMT precession, ds/dt = (q/m) s x W,
        // W = (a + 1/g) B - a g/(g+1) (beta.B) beta - (a + 1/(g+1)) beta x E, at the mean momentum ub;
        // Boris rotation (|s| exact to round-off). Spin lives at half steps like the momentum.
        auto rotate_spin = [&](const push::V3& ub, Real tau) {
            const Real gb = Kokkos::sqrt(Real(1) + push::dot(ub, ub));
            const push::V3 be = (Real(1) / gb) * ub;
            const push::V3 W = (an + Real(1) / gb) * B - (an * gb / (gb + Real(1)) * push::dot(be, B)) * be -
                               (an + Real(1) / (gb + Real(1))) * push::cross(be, E);
            const push::V3 tv = (Real(0.5) * qm * tau) * W;
            const push::V3 s0{sx(i), sy(i), sz(i)};
            const push::V3 s1 = s0 + push::cross(s0, tv);
            const push::V3 s2 = s0 + (Real(2) / (Real(1) + push::dot(tv, tv))) * push::cross(s1, tv);
            sx(i) = s2.x; sy(i) = s2.y; sz(i) = s2.z;
        };
        if (!move) {
            if (spin) rotate_spin(u, dtk);
            const Real g0 = Kokkos::sqrt(Real(1) + push::dot(u, u));
            u = u + (Real(2) * h) * (E + push::cross((Real(1) / g0) * u, B)) + dtk * Fp;
            px(i) = u.x; py(i) = u.y; pz(i) = u.z;
            return;
        }
        const push::V3 uold = u;
        u = u + (Real(0.5) * dtk) * Fp;   // half kick (Strang splitting around the Lorentz push)
        // stochastic radiation reaction: chi and the photon statistics from the momentum before the push (as nu of
        // imp_rr), the loss removed along u after it. Random numbers from a hash of the particle's state at the
        // start of the step (independent of memory index, rank and thread)
        Real rloss = Real(0);
        if (rrmodel != 0) {
            const Real g0 = Kokkos::sqrt(Real(1) + push::dot(u, u));
            const push::V3 v = (Real(1) / g0) * u;
            const push::V3 F = E + push::cross(v, B);
            const Real ve = push::dot(v, E);
            const Real wq = Kokkos::fmax(push::dot(F, F) - ve * ve, Real(0));
            const rad::Step st = rad::step(g0, rad::chi(g0, wq, chiK), nK, Kokkos::fabs(dtk));
            union { double d; uint64_t u; } bx{X}, by{Y}, bz{xi(i)}, bp{pz(i)};
            const uint64_t id = ion_mix(bx.u ^ ion_mix(by.u ^ ion_mix(bz.u ^ ion_mix(bp.u + 0x2545f491ULL))));
            rloss = rad::sample_loss(st, rrmodel, rkey, id);
        }
        switch (mode) {
            case 0: u = push::vay(u, E, B, h); break;
            case 1: u = push::boris(u, E, B, h); break;
            case 2: u = push::higuera_cary(u, E, B, h); break;
            case 3: u = push::imp(u, E, B, h); break;
            default: {
                const Real nu = push::rr_rate(u, E, B, qm, rr);
                u = push::imp_rr(u, E, B, h, nu * dtk);
            }
        }
        u = u + (Real(0.5) * dtk) * Fp;
        if (rloss != Real(0)) rad::apply_loss(u.x, u.y, u.z, rloss);
        if (spin) rotate_spin(Real(0.5) * (uold + u), dtk);
        if (scat) {
            // multiple Coulomb scattering, d<p_x^2>/dt = kappa [Z^2 n_i L_i + (n_e + (Z - zeta) n_i) L_e]
            // per transverse axis; elastic: |p| is kept. Random numbers from a hash of the particle's
            // state at the start of the step (independent of its memory index and rank).
            auto bild = [&](int comp) {
                if (xyz) return bil3(diag, comp);
                return (Real(1) - tk) * ((Real(1) - t) * diag(k, j, comp) + t * diag(k, j1, comp)) +
                       tk * ((Real(1) - t) * diag(k1, j, comp) + t * diag(k1, j1, comp));
            };
            const Real ne = Kokkos::fmax(bild(1), Real(0)), ni = Kokkos::fmax(bild(2), Real(0));   // D_NE0, D_NI0
            const Real pp = Kokkos::sqrt(push::dot(u, u));
            // Coulomb logarithms from one log(gamma) (lnb* = precomputed logs of the lengths)
            const Real lg = Kokkos::log(Kokkos::sqrt(Real(1) + pp * pp));
            const Real Li = sc.Li > 0 ? sc.Li : sc.lnbmax_i - Kokkos::fmax(sc.lnlamC - lg, sc.lnRN);
            const Real lnbe = sc.lnlamC + Real(0.5) * (Real(0.6931471805599453) - lg);   // ln(lamC sqrt(2/gamma))
            const Real Le = sc.Le > 0 ? sc.Le : -lnbe;
            const Real Lb = sc.Le > 0 ? sc.Le : Kokkos::fmax(sc.lna0 - lnbe, Real(0));
            const Real D = sc.kappa * (sc.Z * sc.Z * ni * Kokkos::fmax(Li, Real(0)) + ne * Kokkos::fmax(Le, Real(0)) +
                                       (sc.Z - sc.zeta) * ni * Kokkos::fmax(Lb, Real(0)));
            if (D > Real(0)) {
                union { double d; uint64_t u; } bx{X}, by{Y}, bz{xi(i)}, bp{pz(i)};
                const uint64_t id = ion_mix(bx.u ^ ion_mix(by.u ^ ion_mix(bz.u ^ ion_mix(bp.u))));
                const Real u1 = Kokkos::fmax(ion_rand(skey, id, 0), Real(1e-300)), u2 = ion_rand(skey, id, 1);
                const Real s = Kokkos::sqrt(D * Kokkos::fabs(dtk)) * Kokkos::sqrt(Real(-2) * Kokkos::log(u1));
                const Real ph = Real(6.283185307179586) * u2;
                const push::V3 ub = u;
                u.x += s * Kokkos::cos(ph);
                u.y += s * Kokkos::sin(ph);
                const Real pt2 = u.x * u.x + u.y * u.y;
                const Real pz2 = pp * pp - pt2;
                if (pz2 > Real(0)) u.z = (u.z >= Real(0) ? Real(1) : Real(-1)) * Kokkos::sqrt(pz2);
                if (spin) {
                    // the deflection is electric (fields of charges at rest): the spin turns about the same
                    // axis by kappa theta, kappa = g beta^2 (a + 1/(g+1)) (T-BMT with B = 0, E perp beta)
                    const push::V3 ax = push::cross(ub, u);
                    const Real sa = Kokkos::sqrt(push::dot(ax, ax));
                    if (sa > Real(0)) {
                        const Real gg = Kokkos::sqrt(Real(1) + pp * pp);
                        const Real ang = pp * pp / gg * (an + Real(1) / (gg + Real(1))) * Kokkos::atan2(sa, push::dot(ub, u));
                        const push::V3 n = (Real(1) / sa) * ax;
                        const push::V3 s0{sx(i), sy(i), sz(i)};
                        const Real ca = Kokkos::cos(ang), si = Kokkos::sin(ang);
                        const push::V3 s1 = ca * s0 + si * push::cross(n, s0) + ((Real(1) - ca) * push::dot(n, s0)) * n;
                        sx(i) = s1.x; sy(i) = s1.y; sz(i) = s1.z;
                    }
                }
            }
        }
        const Real p2 = u.x * u.x + u.y * u.y;
        const Real gam = Kokkos::sqrt(Real(1) + p2 + u.z * u.z);
        const Real omvz = (Real(1) + p2) / (gam * (gam + u.z));
        // drift: over the time dt, or (time.variable = z) over ds = dt along z, i.e. the time ds / v_z
        Real dtd = dt;
        if (zstep) {
            if (!(u.z > vzmin * gam)) { px(i) = u.x; py(i) = u.y; pz(i) = u.z; w(i) = Real(0); return; }
            dtd = dt * gam / u.z;
        }
        if (decay != 0) {
            // decay in flight over the lab time dt at the time-centred gamma: survival exp(-dt / (gamma tau)).
            // Removal: random number from a hash of the particle's state at the start of the step (independent
            // of its memory index, rank and thread).
            const Real a = dtd * itau / gam;
            if (decay == 2) w(i) *= Kokkos::exp(-a);
            else {
                union { double d; uint64_t u; } bx{X}, by{Y}, bz{xi(i)}, bp{pz(i)};
                const uint64_t id = ion_mix(bx.u ^ ion_mix(by.u ^ ion_mix(bz.u ^ ion_mix(bp.u + 0x6a09e667ULL))));
                const Real P = -Kokkos::expm1(-a);
                if (ion_rand(dkey, id, 0) < P) {
                    if (!prod) w(i) = Real(0);
                    else {
                        // two-body decay into a daughter (mass m_d) and a massless particle that is not followed:
                        // in the parent rest frame the daughter has u* = p*/(m_d c), gamma* = E*/(m_d c^2), direction
                        // n isotropic; boost with the parent four-velocity (gam, u). The decay point is drawn from
                        // the exponential law within the step: the parent covers the fraction f, the daughter the rest.
                        const Real r1 = ion_rand(dkey, id, 1);
                        const Real f = a > Real(1e-6) ? -Kokkos::log1p(-r1 * P) / a : r1;
                        const Real ct = Real(1) - Real(2) * ion_rand(dkey, id, 2);
                        const Real st = Kokkos::sqrt(Kokkos::fmax(Real(0), Real(1) - ct * ct));
                        const Real ph = Real(6.283185307179586) * ion_rand(dkey, id, 3);
                        const push::V3 n{st * Kokkos::cos(ph), st * Kokkos::sin(ph), ct};
                        Real us = ust, gs = gst;
                        if (pmodel == 2) {
                            // Michel spectrum dN/dx = 2 x^2 (3 - 2 x), x = 2 p* / (m_mu c): x^3 (2 - x) = r by bisection
                            const Real r5 = ion_rand(dkey, id, 5);
                            Real xa = Real(0), xb = Real(1);
                            for (int it = 0; it < 50; ++it) {
                                const Real xm = Real(0.5) * (xa + xb);
                                if (xm * xm * xm * (Real(2) - xm) < r5) xa = xm; else xb = xm;
                            }
                            us = ust * Real(0.5) * (xa + xb);
                            gs = Kokkos::sqrt(Real(1) + us * us);
                        }
                        const Real un = push::dot(u, n);
                        const Real gd = gam * gs + un * us;
                        const push::V3 ud = us * n + (un * us / (gam + Real(1)) + gs) * u;
                        const Real t1 = f * dtd;
                        const Real s2 = (Real(1) - f) * dt;      // rest of the step (time, or distance along z)
                        Real t2 = s2;
                        // a product slower than time.vz_min (backward in the lab, or nearly at rest) cannot be
                        // followed by the window: removed and counted (flag 2)
                        int flag = 1;
                        if (!(ud.z > vzmin * gd)) { flag = 2; t2 = Real(0); }
                        else if (zstep) t2 *= gd / ud.z;
                        // the daughter decays in turn within its own part of the step, with the same law
                        // P = 1 - exp(-t2 / (gamma_d tau_d)). If its beam makes decay products (mu -> e nu nu), the
                        // slot receives that product (flag 4; 5: below vz_min, 6: born outside the box); otherwise
                        // the daughter is only removed (flag 7).
                        push::V3 uo = ud;
                        Real go = gd, t3 = Real(0);
                        if (flag == 1 && ddec != 0) {
                            const Real ad = t2 * ditau / gd;
                            const Real Pd = -Kokkos::expm1(-ad);
                            if (ddec == 2) w(i) *= Kokkos::exp(-ad);
                            else if (ion_rand(dkey, id, 4) < Pd) {
                                flag = 7;
                                if (gprod) {
                                    // decay point of the daughter from the exponential law within t2
                                    const Real r6 = ion_rand(dkey, id, 6);
                                    const Real f2 = ad > Real(1e-6) ? -Kokkos::log1p(-r6 * Pd) / ad : r6;
                                    const Real c2 = Real(1) - Real(2) * ion_rand(dkey, id, 7);
                                    const Real q2 = Kokkos::sqrt(Kokkos::fmax(Real(0), Real(1) - c2 * c2));
                                    const Real p2h = Real(6.283185307179586) * ion_rand(dkey, id, 8);
                                    const push::V3 n2{q2 * Kokkos::cos(p2h), q2 * Kokkos::sin(p2h), c2};
                                    const Real r9 = ion_rand(dkey, id, 9);
                                    Real xa = Real(0), xb = Real(1);
                                    for (int it = 0; it < 50; ++it) {
                                        const Real xm = Real(0.5) * (xa + xb);
                                        if (xm * xm * xm * (Real(2) - xm) < r9) xa = xm; else xb = xm;
                                    }
                                    const Real ue = gust * Real(0.5) * (xa + xb), ge = Kokkos::sqrt(Real(1) + ue * ue);
                                    const Real un2 = push::dot(ud, n2);
                                    go = gd * ge + un2 * ue;
                                    uo = ue * n2 + (un2 * ue / (gd + Real(1)) + ge) * ud;
                                    t3 = (Real(1) - f2) * s2;
                                    t2 *= f2;
                                    flag = 4;
                                    if (!(uo.z > vzmin * go)) { flag = 5; t3 = Real(0); }
                                    else if (zstep) t3 *= go / uo.z;
                                }
                            }
                        }
                        const Real omvzd = (Real(1) + ud.x * ud.x + ud.y * ud.y) / (gd * (gd + ud.z));
                        const Real omvzo = (Real(1) + uo.x * uo.x + uo.y * uo.y) / (go * (go + uo.z));
                        Real xd = X + u.x / gam * t1 + ud.x / gd * t2 + uo.x / go * t3;
                        const Real yd = Y + u.y / gam * t1 + ud.y / gd * t2 + uo.y / go * t3;
                        const bool outd = planar_wrap(xd, uo.x, planar, xper, xsym, xlo, xhi);
                        x(i) = xd; y(i) = yd;
                        px(i) = uo.x; py(i) = uo.y; pz(i) = uo.z;
                        xi(i) += omvz * t1 + omvzd * t2 + omvzo * t3;
                        if ((flag == 1 || flag == 4) && ((planar ? outd : xd * xd + yd * yd >= R * R) || xi(i) < xmin || xi(i) > xmax))
                            flag = flag == 1 ? 3 : 6;                                            // born outside the box
                        conv(i) = flag;                  // the weight stays until take_converted has counted it
                        return;
                    }
                }
            }
        }
        Real xn = X + u.x / gam * dtd;
        const Real yn = Y + u.y / gam * dtd;
        const bool outp = planar_wrap(xn, u.x, planar, xper, xsym, xlo, xhi);
        x(i) = xn; y(i) = yn;
        px(i) = u.x; py(i) = u.y; pz(i) = u.z;
        xi(i) += omvz * dtd;
        if ((planar ? outp : xn * xn + yn * yn >= R * R) || xi(i) < xmin || xi(i) > xmax) w(i) = Real(0);   // left the box
        };
        if (!sub) { one(dt_kick, dt, Real(0)); return; }
        // the momenta are at t_n - hold/2 (hold: last sub-step of the particle); variable-step leapfrog with the
        // fields of this step
        Real rem = dt + lag(i), hold = hs(i), count = Real(0);
        lag(i) = Real(0);
        while (true) {
            const Real p2 = px(i) * px(i) + py(i) * py(i);
            const Real g0 = Kokkos::sqrt(Real(1) + p2 + pz(i) * pz(i));
            Real hm = rem;
            if (sdens > Real(0)) hm = Kokkos::fmin(hm, sphi * Kokkos::sqrt(Real(2) * g0 / sdens));   // betatron phase
            Real slip = pz(i) > Real(0) ? (Real(1) + p2) / (g0 * (g0 + pz(i))) : Real(1) - pz(i) / g0;   // 1 - v_z
            if (zstep && pz(i) > Real(0)) slip *= g0 / pz(i);
            hm = Kokkos::fmin(hm, sdxi / slip);                                                     // one slice
            hm = Kokkos::fmax(hm, shmin);
            const Real m = Kokkos::ceil(rem / hm - Real(1e-9));
            const Real h = m > Real(1) ? rem / m : rem;
            one(Real(0.5) * (hold + h), h, (dt - rem) * sith);
            hold = h;
            rem -= h;
            count += Real(1);
            if (w(i) == Real(0) || !(m > Real(1))) break;
            // slipped to a slice of the next rank, whose fields are not here: the rest of the step is made there
            if (split && static_cast<int>(Kokkos::floor((xi(i) - xmin) * idxi + Real(0.5))) >= kend) { lag(i) = rem; break; }
        }
        hs(i) = hold;
        if (count > Real(1)) Kokkos::atomic_add(&scount(0), Real(1));
        Kokkos::atomic_add(&scount(1), count);
    });
    if (sub) {
        auto hc = Kokkos::create_mirror_view_and_copy(HostSpace(), scount);
        sub_stat_[0] = hc(0); sub_stat_[1] = hc(1);
    }
}

// the daughters made by the last push leave this beam (their slots become empty); the number of live
// macro-particles of parent + daughter beam does not change
std::vector<double> Beam::take_converted() {
    dstat_.fill(0.0);
    dstat2_.fill(0.0);
    born2_.clear();
    if (!products_ || Np_ == 0 || static_cast<int>(conv_.extent(0)) != Np_) return {};
    auto conv = conv_;
    auto wv = w_;
    {
        // flags 1 made, 2 below vz_min, 3 outside the box; 4 ... 7: the daughter decayed in the step of its birth
        double s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        Kokkos::parallel_reduce("beam.conv_count", Range(0, Np_),
            KOKKOS_LAMBDA(int i, double& n1, double& w1, double& n2, double& w2, double& n3, double& w3, double& n4, double& w4) {
                const int c = conv(i);
                if (c == 1) { n1 += 1; w1 += wv(i); }
                else if (c == 2) { n2 += 1; w2 += wv(i); }
                else if (c == 3) { n3 += 1; w3 += wv(i); }
                else if (c >= 4) { n4 += 1; w4 += wv(i); }
            }, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
        for (int c = 0; c < 8; ++c) dstat_[c] = s[c];
        if (s[0] + s[2] + s[4] + s[6] == 0) return {};
        if (s[6] > 0 && gprod_) {
            // the products of those daughters: 4 made, 5 below vz_min, 6 outside the box
            double g[6] = {0, 0, 0, 0, 0, 0};
            Kokkos::parallel_reduce("beam.conv_count2", Range(0, Np_),
                KOKKOS_LAMBDA(int i, double& n1, double& w1, double& n2, double& w2, double& n3, double& w3) {
                    const int c = conv(i);
                    if (c == 4) { n1 += 1; w1 += wv(i); }
                    else if (c == 5) { n2 += 1; w2 += wv(i); }
                    else if (c == 6) { n3 += 1; w3 += wv(i); }
                }, g[0], g[1], g[2], g[3], g[4], g[5]);
            for (int c = 0; c < 6; ++c) dstat2_[c] = g[c];
            if (g[0] > 0) born2_ = gather_flag(4);
        }
    }
    std::vector<double> out = gather_flag(1);
    Kokkos::parallel_for("beam.conv_clear", Range(0, Np_), KOKKOS_LAMBDA(int i) {
        if (conv(i) != 0) { wv(i) = Real(0); conv(i) = 0; }
    });
    return out;
}

// state of the slots with the given flag (7 doubles each: x y p_x p_y p_z xi w), in the order of the slots
std::vector<double> Beam::gather_flag(int flag) {
    auto conv = conv_;
    IView1D pos(Kokkos::view_alloc(Kokkos::WithoutInitializing, name_ + ".convpos"), Np_);
    int n = 0;
    Kokkos::parallel_scan("beam.conv_scan", Range(0, Np_), KOKKOS_LAMBDA(int i, int& a, bool fin) {
        if (fin) pos(i) = a;
        a += conv(i) == flag ? 1 : 0;
    }, n);
    if (n == 0) return {};
    Kokkos::View<double**, Kokkos::LayoutRight, MemSpace> buf(name_ + ".convbuf", n, 7);
    auto x = x_; auto y = y_; auto px = px_; auto py = py_; auto pz = pz_; auto xi = xi_; auto w = w_;
    Kokkos::parallel_for("beam.conv_take", Range(0, Np_), KOKKOS_LAMBDA(int i) {
        if (conv(i) != flag) return;
        const int k = pos(i);
        buf(k, 0) = x(i); buf(k, 1) = y(i); buf(k, 2) = px(i); buf(k, 3) = py(i); buf(k, 4) = pz(i);
        buf(k, 5) = xi(i); buf(k, 6) = w(i);
    });
    auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), buf);
    std::vector<double> out(7 * static_cast<size_t>(n));
    for (int k = 0; k < n; ++k)
        for (int c = 0; c < 7; ++c) out[7 * static_cast<size_t>(k) + c] = h(k, c);
    return out;
}

// particles in the leapfrog layout (positions at t_{n+1}, momenta at t_{n+1/2}) join the beam. Only the new
// particles are copied from the host; the arrays grow on the device in steps of half their size (they may be
// longer than Np_: all loops run to Np_), so the hand-over of a few particles per step costs no copy of the beam.
void Beam::append_new(const std::vector<double>& p7) {
    const int n = static_cast<int>(p7.size() / 7);
    if (n == 0) return;
    const int N0 = Np_;
    const auto views = comps();
    const size_t cap = views[0]->extent(0), need = static_cast<size_t>(N0) + static_cast<size_t>(n);
    const size_t grown = std::max(need, cap + cap / 2 + 4096);
    for (size_t c = 0; c < static_cast<size_t>(nc_); ++c) {
        if (need > cap) Kokkos::resize(*views[c], grown);
        Kokkos::View<double*, HostSpace> h("h", n);
        const bool isspin = spin_ && c >= 7 && c < 10;
        const double fill = isspin ? s0_[c - 7] : (c + 2 == static_cast<size_t>(nc_) ? last_dt_ : 0.0);   // h_, lag_
        for (int i = 0; i < n; ++i) h(i) = c < 7 ? p7[7 * static_cast<size_t>(i) + c] : fill;
        Kokkos::deep_copy(Kokkos::subview(*views[c], std::make_pair(N0, N0 + n)), h);
    }
    Np_ = N0 + n;
    started_ = true;
}

std::array<double, 17> Beam::sums() const {
    auto hx = Kokkos::create_mirror_view_and_copy(HostSpace(), x_);
    auto hy = Kokkos::create_mirror_view_and_copy(HostSpace(), y_);
    auto hpx = Kokkos::create_mirror_view_and_copy(HostSpace(), px_);
    auto hpy = Kokkos::create_mirror_view_and_copy(HostSpace(), py_);
    auto hpz = Kokkos::create_mirror_view_and_copy(HostSpace(), pz_);
    auto hxi = Kokkos::create_mirror_view_and_copy(HostSpace(), xi_);
    auto hw = Kokkos::create_mirror_view_and_copy(HostSpace(), w_);
    std::array<double, 17> S{};   // S[0] = sum w, S[1..15] = sum w v, S[16] = number of live particles
    for (int i = 0; i < Np_; ++i) {
        const double w = hw(i);
        if (w == 0) continue;
        S[16] += 1;
        const double g = std::sqrt(1 + hpx(i) * hpx(i) + hpy(i) * hpy(i) + hpz(i) * hpz(i));
        const double X = hx(i), Y = hy(i), PX = hpx(i), PY = hpy(i);
        const double G = g - gref_, XI = hxi(i) - xiref_;
        const double v[15] = {G, G * G, XI, XI * XI, X * X + Y * Y, X, Y, X * X, Y * Y,
                              PX, PY, PX * PX, PY * PY, X * PX, Y * PY};
        S[0] += w;
        for (int c = 0; c < 15; ++c) S[c + 1] += w * v[c];
    }
    return S;
}

BeamDiag Beam::from_sums(const std::array<double, 17>& S, Real t) const {
    const Real q = q_;
    BeamDiag d;
    d.t = t;
    d.alive = static_cast<long>(S[16]);
    const double sw = S[0];
    if (sw > 0) {
        auto m = [&](int c) { return S[c + 1] / sw; };
        d.npart = sw;
        d.charge = q * sw;
        d.gamma_mean = gref_ + m(0);
        d.gamma_rms = std::sqrt(std::max(0.0, m(1) - m(0) * m(0)));
        d.xi_mean = xi_to_user(xiref_ + m(2));   // user convention (Types.hpp)
        d.xi_rms = std::sqrt(std::max(0.0, m(3) - m(2) * m(2)));
        d.r_rms = std::sqrt(m(4));
        d.x_mean = m(5);
        d.y_mean = m(6);
        double xx = m(7) - m(5) * m(5), yy = m(8) - m(6) * m(6);
        double pxx = m(11) - m(9) * m(9), pyy = m(12) - m(10) * m(10);
        double xpx = m(13) - m(5) * m(9), ypy = m(14) - m(6) * m(10);
        if (!m1_ && !grid_.xyz()) {
            // m = 0: a macro-particle stands for a ring; its (x, y) is one point of it (the parsed loader puts all
            // of them at y = 0). The moments of the axisymmetric beam are the averages over the azimuth:
            // <x^2> = <r^2>/2, <p_x^2> = <p_perp^2>/2, <x p_x> = <r . p_perp>/2, means 0.
            d.x_mean = d.y_mean = 0;
            xx = yy = 0.5 * m(4);
            pxx = pyy = 0.5 * (m(11) + m(12));
            xpx = ypy = 0.5 * (m(13) + m(14));
        }
        d.sigma_x = std::sqrt(std::max(0.0, xx));
        d.sigma_y = std::sqrt(std::max(0.0, yy));
        d.emit_nx = std::sqrt(std::max(0.0, xx * pxx - xpx * xpx));
        d.emit_ny = std::sqrt(std::max(0.0, yy * pyy - ypy * ypy));
    }
    return d;
}

BeamDiag Beam::diagnostics(Real t) const { return from_sums(sums(), t); }

// per-bin sums over fixed bins [lo, hi): 9 numbers per bin
//   w, w x, w y, w x^2, w y^2, w gamma, w px, w px^2, w x px
std::vector<double> Beam::slice_sums(double lo, double hi, int nbins) const {
    auto hx = Kokkos::create_mirror_view_and_copy(HostSpace(), x_);
    auto hy = Kokkos::create_mirror_view_and_copy(HostSpace(), y_);
    auto hpx = Kokkos::create_mirror_view_and_copy(HostSpace(), px_);
    auto hpy = Kokkos::create_mirror_view_and_copy(HostSpace(), py_);
    auto hpz = Kokkos::create_mirror_view_and_copy(HostSpace(), pz_);
    auto hxi = Kokkos::create_mirror_view_and_copy(HostSpace(), xi_);
    auto hw = Kokkos::create_mirror_view_and_copy(HostSpace(), w_);
    std::vector<double> B(9 * static_cast<size_t>(nbins), 0.0);
    const double db = (hi - lo) / nbins;
    for (int i = 0; i < Np_; ++i) {
        const double w = hw(i);
        if (w == 0) continue;
        const int b = static_cast<int>(std::floor((xi_to_user(hxi(i)) - lo) / db));   // bins in the user xi
        if (b < 0 || b >= nbins) continue;
        const double g = std::sqrt(1 + hpx(i) * hpx(i) + hpy(i) * hpy(i) + hpz(i) * hpz(i));
        const double v[9] = {1.0, hx(i), hy(i), hx(i) * hx(i), hy(i) * hy(i), g, hpx(i), hpx(i) * hpx(i), hx(i) * hpx(i)};
        for (int c = 0; c < 9; ++c) B[9 * b + c] += w * v[c];
    }
    return B;
}

void Beam::write_slices_file(const std::string& filename, Real t, Real q, double lo, double hi, int nbins,
                             const std::vector<double>& B) {
    std::ofstream out(filename);
    out << "# t = " << t << "\n# xi  charge  x_mean  y_mean  sigma_x  sigma_y  gamma_mean  emit_nx\n";
    out << std::setprecision(8);
    const double db = (hi - lo) / nbins;
    for (int b = 0; b < nbins; ++b) {
        const double sw = B[9 * b];
        if (sw <= 0) continue;
        auto m = [&](int c) { return B[9 * b + c] / sw; };
        const double xx = m(3) - m(1) * m(1), yy = m(4) - m(2) * m(2);
        const double pxx = m(7) - m(6) * m(6), xpx = m(8) - m(1) * m(6);
        out << lo + (b + 0.5) * db << " " << q * sw << " " << m(1) << " " << m(2) << " "
            << std::sqrt(std::max(0.0, xx)) << " " << std::sqrt(std::max(0.0, yy)) << " " << m(5) << " "
            << std::sqrt(std::max(0.0, xx * pxx - xpx * xpx)) << "\n";
    }
}

// live particles as 7 doubles each: x y px py pz xi w
std::vector<double> Beam::packed(const Kokkos::View<int*, HostSpace>* sel) const {
    auto hx = Kokkos::create_mirror_view_and_copy(HostSpace(), x_);
    auto hy = Kokkos::create_mirror_view_and_copy(HostSpace(), y_);
    auto hpx = Kokkos::create_mirror_view_and_copy(HostSpace(), px_);
    auto hpy = Kokkos::create_mirror_view_and_copy(HostSpace(), py_);
    auto hpz = Kokkos::create_mirror_view_and_copy(HostSpace(), pz_);
    auto hxi = Kokkos::create_mirror_view_and_copy(HostSpace(), xi_);
    auto hw = Kokkos::create_mirror_view_and_copy(HostSpace(), w_);
    Kokkos::View<double*, HostSpace> hs[3];
    if (spin_) { hs[0] = Kokkos::create_mirror_view_and_copy(HostSpace(), sx_);
                 hs[1] = Kokkos::create_mirror_view_and_copy(HostSpace(), sy_);
                 hs[2] = Kokkos::create_mirror_view_and_copy(HostSpace(), sz_); }
    const bool sub = substeps();
    Kokkos::View<double*, HostSpace> hh, hl;
    if (sub) { hh = Kokkos::create_mirror_view_and_copy(HostSpace(), h_); hl = Kokkos::create_mirror_view_and_copy(HostSpace(), lag_); }
    std::vector<double> out;
    for (int i = 0; i < Np_; ++i) {
        if (hw(i) == 0) continue;
        if (sel && !(*sel)(i)) continue;
        out.insert(out.end(), {hx(i), hy(i), hpx(i), hpy(i), hpz(i), hxi(i), hw(i)});
        if (spin_) out.insert(out.end(), {hs[0](i), hs[1](i), hs[2](i)});
        if (sub) out.insert(out.end(), {hh(i), hl(i)});
    }
    return out;
}

std::vector<double> Beam::packed_out() const {
    std::vector<double> p = packed();
    const size_t nc = static_cast<size_t>(nc_), no = static_cast<size_t>(ncomp_out());
    if (nc == no) return p;
    const size_t n = p.size() / nc;
    for (size_t i = 0; i < n; ++i)
        for (size_t c = 0; c < no; ++c) p[no * i + c] = p[nc * i + c];
    p.resize(no * n);
    return p;
}

void Beam::keep_weights() {
    if (!record_lost()) return;
    if (static_cast<int>(wkeep_.extent(0)) != Np_) wkeep_ = View1D(name_ + ".wkeep", Np_);
    Kokkos::deep_copy(wkeep_, Kokkos::subview(w_, std::make_pair(0, Np_)));
}

std::vector<double> Beam::lost_particles() {
    if (!record_lost() || Np_ == 0) return {};
    auto w = w_; auto wk = wkeep_; auto x = x_; auto y = y_; auto px = px_; auto py = py_; auto pz = pz_; auto xi = xi_;
    IView1D pos(Kokkos::view_alloc(Kokkos::WithoutInitializing, name_ + ".lostpos"), Np_);
    int n = 0;
    Kokkos::parallel_scan("beam.lost_scan", Range(0, Np_), KOKKOS_LAMBDA(int i, int& a, bool fin) {
        if (fin) pos(i) = a;
        a += (wk(i) != Real(0) && w(i) == Real(0)) ? 1 : 0;
    }, n);
    if (n == 0) return {};
    const Real R = grid_.R, R0 = grid_.d.R0, xmin = bg_.xi_min, xmax = bg_.xi_min + (bg_.nxi - 1) * bg_.dxi;
    const bool planar = grid_.planar;
    Kokkos::View<double**, Kokkos::LayoutRight, MemSpace> buf(name_ + ".lostbuf", n, 8);
    Kokkos::parallel_for("beam.lost_take", Range(0, Np_), KOKKOS_LAMBDA(int i) {
        if (!(wk(i) != Real(0) && w(i) == Real(0))) return;
        const int k = pos(i);
        const bool wall = planar ? (x(i) >= R || x(i) < R0) : x(i) * x(i) + y(i) * y(i) >= R * R;
        buf(k, 0) = wall ? 1 : (xi(i) > xmax ? 2 : (xi(i) < xmin ? 3 : 4));
        buf(k, 1) = x(i); buf(k, 2) = y(i); buf(k, 3) = px(i); buf(k, 4) = py(i); buf(k, 5) = pz(i);
        buf(k, 6) = xi(i); buf(k, 7) = wk(i);
    });
    auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), buf);
    std::vector<double> out(static_cast<size_t>(kLostCols) * n);
    for (int k = 0; k < n; ++k)
        for (int c = 0; c < kLostCols; ++c) out[static_cast<size_t>(kLostCols) * k + c] = h(k, c);
    return out;
}

std::vector<View1D*> Beam::comps() {
    std::vector<View1D*> v = {&x_, &y_, &px_, &py_, &pz_, &xi_, &w_};
    if (spin_) { v.push_back(&sx_); v.push_back(&sy_); v.push_back(&sz_); }
    if (substeps()) { v.push_back(&h_); v.push_back(&lag_); }
    return v;
}
std::vector<const View1D*> Beam::comps() const {
    std::vector<const View1D*> v = {&x_, &y_, &px_, &py_, &pz_, &xi_, &w_};
    if (spin_) { v.push_back(&sx_); v.push_back(&sy_); v.push_back(&sz_); }
    if (substeps()) { v.push_back(&h_); v.push_back(&lag_); }
    return v;
}

std::array<double, 4> Beam::spin_sums() const {
    std::array<double, 4> S{0, 0, 0, 0};
    if (!spin_ || Np_ == 0) return S;
    auto hw = Kokkos::create_mirror_view_and_copy(HostSpace(), w_);
    auto a = Kokkos::create_mirror_view_and_copy(HostSpace(), sx_);
    auto b = Kokkos::create_mirror_view_and_copy(HostSpace(), sy_);
    auto c = Kokkos::create_mirror_view_and_copy(HostSpace(), sz_);
    for (int i = 0; i < Np_; ++i) {
        const double w = hw(i);
        if (w == 0) continue;
        S[0] += w; S[1] += w * a(i); S[2] += w * b(i); S[3] += w * c(i);
    }
    return S;
}

std::vector<double> Beam::packed_all() const {
    const auto v = comps();
    const size_t nc = static_cast<size_t>(nc_);
    std::vector<double> out(nc * static_cast<size_t>(Np_));
    for (size_t c = 0; c < nc; ++c) {
        auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), *v[c]);
        for (int i = 0; i < Np_; ++i) out[nc * static_cast<size_t>(i) + c] = h(i);
    }
    return out;
}

void Beam::dump(const std::string& filename, int stride) const {
    const int no = ncomp_out();
    std::vector<double> p = packed_out();
    if (stride > 1) {
        std::vector<double> q;
        const size_t nc = static_cast<size_t>(no);
        for (size_t i = 0; i < p.size() / nc; i += static_cast<size_t>(stride))
            q.insert(q.end(), p.begin() + nc * i, p.begin() + nc * i + nc);
        p.swap(q);
    }
    for (size_t i = 5; i < p.size(); i += static_cast<size_t>(no)) p[i] = xi_to_user(p[i]);   // user xi
    // header (Beam.hpp), then n records of 7 doubles (10 with spin: + s_x s_y s_z)
    std::ofstream out(filename, std::ios::binary);
    write_dump_header(out, no, static_cast<long long>(p.size() / static_cast<size_t>(no)));
    out.write(reinterpret_cast<const char*>(p.data()), sizeof(double) * p.size());
}

void Beam::write_dump_header(std::ostream& out, int ncols, long long n) {
    const int32_t v[2] = {kDumpVersion, static_cast<int32_t>(ncols)};
    const int64_t nn = static_cast<int64_t>(n);
    out.write(kDumpMagic, 8);
    out.write(reinterpret_cast<const char*>(v), sizeof(v));
    out.write(reinterpret_cast<const char*>(&nn), sizeof(nn));
}

// replace the particle arrays by the packed list (host -> device)
void Beam::set_particles(const std::vector<double>& p) {
    const size_t nc = static_cast<size_t>(nc_);
    if (p.size() % nc != 0) throw std::runtime_error(name_ + ": particle data with a wrong number of components (spin?)");
    Np_ = static_cast<int>(p.size() / nc);
    const auto views = comps();
    const char* nm[12] = {".x", ".y", ".px", ".py", ".pz", ".xi", ".w", ".c7", ".c8", ".c9", ".c10", ".c11"};
    for (size_t c = 0; c < nc; ++c) {
        *views[c] = View1D(name_ + nm[c], Np_);
        auto h = Kokkos::create_mirror_view(*views[c]);
        for (int i = 0; i < Np_; ++i) h(i) = p[nc * static_cast<size_t>(i) + c];
        Kokkos::deep_copy(*views[c], h);
    }
}

std::array<double, 2> Beam::scale_slices(const std::vector<double>& f) {
    const int n = bg_.nloc, k0 = bg_.k0;
    View1D fd(name_ + ".load_factor", n);
    auto h = Kokkos::create_mirror_view(fd);
    for (int k = 0; k < n; ++k) h(k) = f[k];
    Kokkos::deep_copy(fd, h);
    auto w = w_; auto xi = xi_;
    const Real xmin = bg_.xi_min, idxi = Real(1) / bg_.dxi;
    const bool ngp = bg_.ngp;
    double a = 0, b = 0;
    Kokkos::parallel_reduce("beam.scale", Range(0, Np_), KOKKOS_LAMBDA(int i, double& s0, double& s1) {
        if (w(i) == Real(0)) return;
        s0 += w(i);
        const Real sx = (xi(i) - xmin) * idxi - k0;
        const int k = static_cast<int>(ngp ? Kokkos::floor(sx + Real(0.5)) : Kokkos::floor(sx));
        const Real t = ngp ? Real(0) : sx - k;
        const Real f0 = k >= 0 && k < n ? fd(k) : Real(0), f1 = k + 1 >= 0 && k + 1 < n ? fd(k + 1) : Real(0);
        w(i) *= (Real(1) - t) * f0 + t * f1;
        s1 += w(i);
    }, a, b);
    return {a, b};
}

int Beam::slice_of(double xi) const {
    return static_cast<int>(std::floor((xi - bg_.xi_min) / bg_.dxi + 0.5));
}

// keep only the particles whose (nearest) slice belongs to this rank
void Beam::restrict_to_local() {
    if (analytic_) return;
    const std::vector<double> all = packed();
    std::vector<double> keep;
    // particles outside the box stay with the first / last rank (as in a serial run)
    const int lo = bg_.k0 == 0 ? std::numeric_limits<int>::min() : bg_.k0;
    const int hi = bg_.k0 + bg_.nloc == bg_.nxi ? std::numeric_limits<int>::max() : bg_.k0 + bg_.nloc;
    const size_t nc = static_cast<size_t>(nc_);
    for (size_t i = 0; i < all.size(); i += nc) {
        const int k = slice_of(all[i + 5]);
        if (k >= lo && k < hi) keep.insert(keep.end(), all.begin() + i, all.begin() + i + nc);
    }
    set_particles(keep);
}

// particles that slipped behind the local slices (xi grows: dxi/dt = 1 - v_z >= 0) are removed
// and returned for the downstream rank; dead particles are dropped at the same time
std::vector<double> Beam::extract_outgoing() {
    if (analytic_ || Np_ == 0) return {};
    auto xi = xi_; auto w = w_;
    const Real xmin = bg_.xi_min, idxi = Real(1) / bg_.dxi;
    const int kend = bg_.k0 + bg_.nloc;
    int nout = 0, ndead = 0;
    Kokkos::parallel_reduce("beam.count_out", Range(0, Np_), KOKKOS_LAMBDA(int i, int& a, int& d) {
        if (w(i) == Real(0)) { ++d; return; }
        if (static_cast<int>(Kokkos::floor((xi(i) - xmin) * idxi + Real(0.5))) >= kend) ++a;
    }, nout, ndead);
    if (nout == 0 && ndead < Np_ / 4 + 1) return {};     // nothing to send; compact only occasionally
    const std::vector<double> all = packed();
    std::vector<double> keep, out;
    const size_t nc = static_cast<size_t>(nc_);
    for (size_t i = 0; i < all.size(); i += nc) {
        auto& dst = (slice_of(all[i + 5]) >= kend) ? out : keep;
        dst.insert(dst.end(), all.begin() + i, all.begin() + i + nc);
    }
    set_particles(keep);
    return out;
}

void Beam::append(const double* p, size_t n) {
    if (n == 0) return;
    std::vector<double> all = packed();
    all.insert(all.end(), p, p + static_cast<size_t>(nc_) * n);
    set_particles(all);
}

} // namespace quarz
