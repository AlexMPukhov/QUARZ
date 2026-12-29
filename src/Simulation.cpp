#ifndef QUARZ_VERSION
#define QUARZ_VERSION "unknown"
#endif
#include "Simulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace quarz {

namespace {
const char* const kDecayHeader =
    "# decay products made by the push of each step (beams with decay_products); t = time or plane reached by the push\n"
    "# beam step t  n_made q_made  n_slow q_slow  n_box q_box  n_gone q_gone\n"
    "#   made: decayed macro-particles that became a product in the daughter beam (number, charge in the units of beams.txt)\n"
    "#   slow: products removed at birth because v_z < time.vz_min (backward or too slow for the window)\n"
    "#   box:  products that left the box in the step of their birth;  gone: products that decayed in that step themselves\n"
    "#   (chain: these decays and their products are counted in the row of the daughter beam, made / slow / box)\n";
const char* const ION_LOG_NOTE =
    "\n# born_weight: sum of the weights of the electrons created in the sweep (n0 (c/omega_p)^2 per c/omega_p)"
    "\n# born_per_m: the same as electrons per metre of plasma; born_p2: mean p_perp^2 at birth (m_e c)^2"
    "\n# z_tail: mean charge state at the end of the box\n";
void ion_line(std::ostream& o, int n, double t, const std::vector<std::array<double, 4>>& A, double perm) {
    o << n << " " << std::setprecision(10) << t;
    for (const auto& a : A)
        o << " " << a[0] << " " << a[0] * perm << " " << (a[0] > 0 ? a[1] / a[0] : 0.0) << " " << (a[3] > 0 ? a[2] / a[3] : 0.0);
    o << "\n";
}
} // namespace

Simulation::Simulation(const Config& cfg) : cfg_(cfg), comm_(Comm::world()) {
    // v2.0.0 changed the longitudinal convention from xi = t - z (v1) to xi = z - t. A v1 deck would run without
    // error but describe a different box and beam, so for a transition period every deck must state the convention.
    if (!cfg.has("xi.convention"))
        throw std::runtime_error(
            "xi.convention is missing. Since v2.0.0 QUARZ uses xi = z - t (the beam moves towards +xi, the head of "
            "the box is at xi.max); v1 decks used xi = t - z. Convert a v1 deck with tools/convert_deck.py, which "
            "adds the key, or add xi.convention = z-t to a deck written for v2");
    const std::string conv = cfg.get_string("xi.convention");
    if (conv != "z-t")
        throw std::runtime_error("xi.convention = " + conv + ": only z-t is supported" +
                                 (conv == "t-z" ? " (xi = t - z was the v1 convention: convert the deck with "
                                                  "tools/convert_deck.py)" : ""));
    // azimuthal modes m = 0 .. m_max (grid.m_max; the older key 'modes' is the same number)
    const int modes = cfg.get_int("modes", 0);
    if (modes < 0 || modes > MAX_MODES)
        throw std::runtime_error("grid.m_max (modes) must be between 0 (axisymmetric) and " + std::to_string(MAX_MODES));
    nm_ = modes;
    Ms_ = std::max(nm_, 1);
    m1_ = (modes >= 1);
    picard_ = cfg.get_int("solver.picard", m1_ ? 3 : 1);
    max_cells_ = cfg.get_double("pusher.max_cells_per_step", 0.0);
    substep_max_ = cfg.get_int("pusher.substep_max", 64);
    if (max_cells_ < 0 || substep_max_ < 1)
        throw std::runtime_error("pusher.max_cells_per_step must be >= 0 and pusher.substep_max >= 1");

    grid_ = std::make_unique<RadialGrid>(cfg);
    const std::string tm = cfg.get_string("solver.tridiag", "auto");
    TridiagMethod method = TridiagMethod::Auto;
    if (tm == "thomas") method = TridiagMethod::Thomas;
    else if (tm == "pcr") method = TridiagMethod::PCR;
    else if (tm == "partition") method = TridiagMethod::Partition;
    else if (tm != "auto") throw std::runtime_error("solver.tridiag must be auto|thomas|pcr|partition");
    solver_ = std::make_unique<FieldSolver>(*grid_, method, nm_ + 1);
    planar_ = grid_->planar;
    periodic_ = grid_->periodic();
    if (grid_->xyz()) {   // x: the planar grid, y: Fourier modes; what is not implemented there
        if (cfg.has("plasma.smooth_length") && cfg.get_double("plasma.smooth_length") > 0)
            throw std::runtime_error("plasma.smooth_length: not with grid.geometry = xyz");
        if (cfg.has("boundary.read") || cfg.has("boundary.write"))
            throw std::runtime_error("boundary.read / boundary.write (two-stage runs): not with grid.geometry = xyz");
        const double tol = cfg.get_double("solver.tolerance", 1e-6);
        const int mx = cfg.get_int("solver.max_iter", 50);
        if (!(tol > 0) || mx < 1) throw std::runtime_error("solver.tolerance must be > 0 and solver.max_iter >= 1");
        slab_ = std::make_unique<SlabSolver>(*grid_, *solver_, tol, mx);
    } else
        for (const char* k : {"grid.Ly", "grid.ny", "grid.ky_modes", "solver.tolerance", "solver.max_iter"})
            if (cfg.has(k)) throw std::runtime_error(std::string(k) + ": only with grid.geometry = xyz");
    if (planar_) {   // planar (x, xi): what the geometry does not have, or is not implemented for it
        if (m1_) throw std::runtime_error("grid.geometry = planar: grid.m_max must be 0 (no azimuthal modes in planar geometry)");
        if (cfg.get_int("laser.l", 0) != 0) throw std::runtime_error("laser.l (vortex): RZ only");
        if (cfg.get_int("laser.m_max", 0) != 0) throw std::runtime_error("laser.m_max: RZ only (planar geometry has no azimuthal modes)");
        if (cfg.has("laser.file") && !slab_) throw std::runtime_error("laser.file (LASY input): not in the geometry planar (RZ and xyz)");
        if (periodic_ && (cfg.has("boundary.read") || cfg.has("boundary.write")))
            throw std::runtime_error("boundary.read / boundary.write (two-stage runs): not with a periodic planar box");
    }
    // radial smoothing of the plasma sources (regularizes the axis caustic at the bubble back)
    smooth_a_ = cfg.get_double("plasma.smooth_length", 0.0);
    if (smooth_a_ < 0) throw std::runtime_error("plasma.smooth_length must be >= 0");
    if (smooth_a_ > 0) solver_->set_filter(std::vector<Real>(grid_->N, smooth_a_ * smooth_a_));

    // deck: xi.min (tail) .. xi.max (head) in the user convention xi_user = z - t; the internal
    // box starts at the head: internal xi_min = -xi.max (see Types.hpp)
    const Real xu_max = cfg.get_double("xi.max", 0.0);
    const Real xu_min = cfg.get_double("xi.min");
    box_.xi_min = xi_from_user(xu_max);
    box_.dxi = cfg.get_double("xi.step");
    if (!(xu_max > xu_min) || !(box_.dxi > 0)) throw std::runtime_error("xi: need xi.min < xi.max and xi.step > 0");
    box_.nxi = static_cast<int>(std::lround((xu_max - xu_min) / box_.dxi)) + 1;
    xi_head_ = box_.xi_min;
    bwrite_path_ = cfg.get_string("boundary.write", "");
    bread_path_ = cfg.get_string("boundary.read", "");
    dt_ = cfg.get_double("time.dt", 0.0);
    nsteps_ = cfg.get_int("time.steps", 0);
    t_ = cfg.get_double("time.start", 0.0);
    zstep_ = time_variable_is_z(cfg);
    (void)cfg.get_double("time.vz_min", 1e-3);
    if (zstep_ && (cfg.has("laser.a0") || cfg.has("laser.file") || cfg.has("laser.comb_a")))
        throw std::runtime_error("time.variable = z is not available with a laser (the envelope solver steps in time)");
    // ---- end of the run and adaptive time step
    t_end_ = cfg.get_double("time.t_end", -1.0);
    if (t_end_ >= 0 && !cfg.has("time.steps")) nsteps_ = 1 << 28;   // the run ends at t_end
    adaptive_ = cfg.get_bool("time.adaptive", false);
    if (adaptive_) {
        nbeta_ = cfg.get_double("time.nt_per_betatron", 20.0);
        dt_max_ = cfg.get_double("time.dt_max", dt_ > 0 ? dt_ : 1e300);
        dt_min_ = cfg.get_double("time.dt_min", 0.0);
        gthr_ = cfg.get_double("time.adaptive_gamma_min", 2.0);
        adens_ = cfg.get_double("time.adaptive_density", 0.0);
        const int P0 = comm_.size();
        lag_ = cfg.get_int("time.adaptive_lag", P0 > 1 ? P0 + 1 : 1);
        if (nbeta_ <= 0 || dt_max_ <= 0 || dt_min_ < 0 || dt_min_ > dt_max_)
            throw std::runtime_error("time.adaptive: need time.nt_per_betatron > 0 and 0 <= time.dt_min <= time.dt_max");
        if (lag_ < P0) throw std::runtime_error("time.adaptive_lag must be >= the number of MPI ranks");
        if (cfg.has("laser.a0") || cfg.has("laser.file") || cfg.has("laser.comb_a")) throw std::runtime_error("time.adaptive is not available with a laser (fixed dt of the envelope solver)");
    } else if (dt_ <= 0 && nsteps_ > 0) throw std::runtime_error("time.dt must be > 0 (or set time.adaptive = 1)");
    out_every_ = cfg.get_int("output.every", 1);
    slice_bins_ = cfg.get_int("output.beam_slices", 0);
    {
        const auto rg = cfg.get_list("output.beam_slices_range");
        // user convention (xi_user = z - t), like the slices_* files
        slice_lo_ = rg.size() == 2 ? std::stod(rg[0]) : xu_min;
        slice_hi_ = rg.size() == 2 ? std::stod(rg[1]) : xu_max;
    }
    outdir_ = cfg.get_string("output.dir", "out");
    seed_ = cfg.get_int("plasma.seed", 1);

    // ---- decomposition along xi: contiguous blocks of slices, rank 0 at the head
    const int P = comm_.size(), r = comm_.rank(), K = box_.nxi;
    if (P > K) throw std::runtime_error("more MPI ranks than xi slices");
    box_.k0 = static_cast<int>((static_cast<long long>(K) * r) / P);
    box_.nloc = static_cast<int>((static_cast<long long>(K) * (r + 1)) / P) - box_.k0;
    if (box_.nloc < 2 && P > 1) throw std::runtime_error("each rank needs at least 2 xi slices");
    const std::string shape = cfg.get_string("beams.xi_shape", P > 1 ? "ngp" : "linear");
    if (shape == "ngp") box_.ngp = true;
    else if (shape == "linear") {
        if (P > 1) throw std::runtime_error("beams.xi_shape = linear is not possible with the xi decomposition; use ngp");
        box_.ngp = false;
    } else throw std::runtime_error("beams.xi_shape must be linear or ngp");

    profile_ = DensityProfile(cfg, "plasma");
    auto names = cfg.get_list("plasma.species");
    if (names.empty()) names.push_back("electrons");
    bool has_positive = false;
    for (const auto& n : names) {
        species_.push_back(std::make_unique<PlasmaSpecies>(cfg, n, *grid_, profile_, nm_));
        const auto& sp = *species_.back();   // (neutral gas does not count as a positive species)
        if (sp.charge() > 0 && (!sp.ionizable() || sp.ion_info().P.z0 > 0)) has_positive = true;
        if (sp.declustering() && slab_) throw std::runtime_error("plasma declustering: not with grid.geometry = xyz");
        if (sp.declustering()) { decl_any_ = true; ++decl_n_; }
    }
    neutralize_ = cfg.get_bool("plasma.neutralize", !has_positive);
    bool any_impact = false, any_delta = false;
    for (size_t i = 0; i < species_.size(); ++i) {
        if (!species_[i]->ionizable()) continue;
        const std::string pn = species_[i]->ion_info().product;
        int pi = -1;
        for (size_t j = 0; j < species_.size(); ++j) if (species_[j]->name() == pn) pi = static_cast<int>(j);
        if (pi < 0) throw std::runtime_error(species_[i]->name() + ".ionization.product: no plasma species '" + pn +
                                             "' (add it to plasma.species; '" + pn + ".ppc = 0' gives an initially empty species)");
        if (species_[pi]->ionizable() || species_[pi]->charge() >= 0 || !species_[pi]->mobile())
            throw std::runtime_error(species_[i]->name() + ".ionization.product '" + pn + "' must be a mobile negative species");
        ion_sp_.push_back(static_cast<int>(i));
        ion_prod_.push_back(pi);
        any_impact = any_impact || species_[i]->ion_info().P.impact;
        any_delta = any_delta || species_[i]->ion_info().P.delta;
    }
    ion_acc_.assign(ion_sp_.size(), {0, 0, 0, 0});

    std::vector<long> nglobal;
    for (const auto& n : cfg.get_list("beams")) {
        beams_.push_back(std::make_unique<Beam>(cfg, n, *grid_, box_, nm_));
        nglobal.push_back(beams_.back()->num_global());   // the generators keep only the local particles
    }
    // beams of trapped plasma particles (<species>.trap = 1): initially empty
    trap_beam_.assign(species_.size(), -1);
    for (size_t i = 0; i < species_.size(); ++i) {
        if (!species_[i]->trap()) continue;
        const std::string bn = species_[i]->trap_beam();
        for (const auto& b : beams_)
            if (b->name() == bn)
                throw std::runtime_error(species_[i]->name() + ".trap_beam '" + bn + "' is created automatically: do not list it in 'beams'");
        const double qm[2] = {species_[i]->charge(), species_[i]->mass()};
        beams_.push_back(std::make_unique<Beam>(cfg, bn, *grid_, box_, nm_, qm));
        nglobal.push_back(0);
        trap_beam_[i] = static_cast<int>(beams_.size()) - 1;
    }
    // beams of decay products (<beam>.decay_products, pi -> mu nu): initially empty
    // Order: the muon beams of the pion beams, then the electron beams of all muon beams (<name>_mu, <name>_e,
    // <name>_mu_e), each in the order of the beams.
    decay_beam_.assign(beams_.size(), -1);
    for (int pass = 1; pass <= 2; ++pass)
    for (size_t i = 0, nb = beams_.size(); i < nb; ++i) {
        if (!beams_[i]->decay_products() || beams_[i]->decay_model() != pass) continue;
        decay_beam_.resize(beams_.size() + 1, -1);
        const std::string bn = beams_[i]->decay_beam();
        for (const auto& b : beams_)
            if (b->name() == bn)
                throw std::runtime_error(beams_[i]->name() + ".decay_beam '" + bn + "' is created automatically: do not list it in 'beams'");
        const double qm[2] = {beams_[i]->charge(), beams_[i]->daughter_mass()};
        beams_.push_back(std::make_unique<Beam>(cfg, bn, *grid_, box_, nm_, qm, beams_[i]->daughter_lifetime_s()));
        if (!cfg.has(bn + ".passive")) beams_.back()->set_passive(beams_[i]->passive());
        // the products inherit `passive` and a switched-off Coulomb scattering from their parent unless set for them
        if (!cfg.has(bn + ".scattering") && !beams_[i]->scattering()) beams_.back()->set_scattering_off();
        beams_[i]->set_daughter_decay(beams_.back()->decay(), beams_.back()->lifetime());
        nglobal.push_back(0);
        decay_beam_[i] = static_cast<int>(beams_.size()) - 1;
    }
    decay_beam_.resize(beams_.size(), -1);
    // chain pi -> mu -> e: a muon that decays in the rest of the step of its birth leaves its electron
    for (size_t i = 0; i < beams_.size(); ++i) {
        const int d = decay_beam_[i];
        if (d >= 0 && decay_beam_[d] >= 0 && beams_[d]->decay_model() == 2) beams_[i]->set_granddaughter(beams_[d]->product_u());
    }
    outbox_.resize(beams_.size());
    for (size_t i = 0; i < beams_.size(); ++i) {   // <beam>.optimal_loading
        if (!beams_[i]->optimal_loading()) continue;
        const std::string bn = beams_[i]->name(), key = bn + ".optimal_loading: ";
        if (load_.beam >= 0) throw std::runtime_error(key + "only one beam can have this key");
        if (grid_->xyz() || periodic_) throw std::runtime_error(key + "not available with grid.geometry = xyz or a periodic box");
        if (beams_[i]->analytic() || beams_[i]->passive()) throw std::runtime_error(key + "needs macro-particles (no analytic or passive beam)");
        for (const auto& s : species_)
            if (s->ionizable()) throw std::runtime_error(key + "not available together with ionization");
        if (cfg.has("boundary.read")) throw std::runtime_error(key + "not available with boundary.read");
        load_.beam = static_cast<int>(i);
        if (!read_function(cfg, bn + ".optimal_loading_target", 3, load_.target, {"xi", "xi0", "Ez0"}, true))
            load_.target = Parser("Ez0", {"xi", "xi0", "Ez0"});
    }

    const int M = grid_->N + 1, Mn = nodes();
    const int KL = box_.nloc;
    src_ = SliceSources(M, Ms_);
    fld_ = SliceFields(M, Ms_);
    fld_.nm = nm_;
    bg_rhot_ = MScalar("bg.rhot", M, Ms_);
    bg_rho_ = MScalar("bg.rho", M, Ms_);
    gz_ = MVector("gz", M, Ms_);
    if (slab_) {
        src_.s3 = View2D("src.s3", Mn, S3_N);
        src_.sc3 = decltype(src_.sc3)(src_.s3);
        fld_.g3 = View2D("fld.g3", Mn, G3_N);
        bgx_ = View2D("bg.xyz", Mn, 2);
        psix_ = View1D("psi.xyz", Mn);
    }
    fld = View3D("fld", KL, Mn, f_ncomp(nm_));
    bsrc = View3D("bsrc", KL, Mn, b_ncomp(nm_));
    diag_base_ = d_ncomp(nm_);
    diag = View3D("diag", KL, Mn, diag_base_ + static_cast<int>(ion_sp_.size()));
    if (any_impact) imp_ = View3D("impact", KL, slab_ ? Mn : M, any_delta ? 5 : 3);   // delta electrons: + W_max, kappa sums
    {   // electron-impact ionization by the plasma electrons
        std::vector<IonSpeciesInfo*> ions;
        for (int s : ion_sp_) ions.push_back(&species_[s]->ion_info_mut());
        eit_ = make_ei_targets(ions, cfg.get_double("units.n0_cm3", 0.0));
        if (eit_.T > 0) {
            const std::string el = cfg.get_string("ionization.electron_loss", "discrete");
            if (el != "discrete" && el != "continuous")
                throw std::runtime_error("ionization.electron_loss must be discrete or continuous");
            ei_discrete_ = el == "discrete";
            eimp_ = View3D("eimp", eit_.T, 2 * EI_NB, slab_ ? Mn : M);
            ntg_ = View2D("ei.targets", eit_.T, slab_ ? Mn : M);
            for (size_t s = 0; s < species_.size(); ++s) {
                const auto& sp = *species_[s];
                if (sp.mobile() && !sp.ionizable() && sp.charge() == -1 && sp.mass() == 1 &&
                    cfg.get_bool(sp.name() + ".electron_impact_projectile", true))
                    ei_proj_.push_back(static_cast<int>(s));
            }
        }
    }
    bguard = View2D("bguard", Mn, b_guard(nm_));

    if (comm_.root()) {
        std::cout << "QUARZ " QUARZ_VERSION " - Quasistatic Arbitrary-resolution RZ code, Kokkos execution space: " << ExecSpace::name() << "\n";
        if (zstep_) std::cout << "Steps along z (time.variable = z): a step is the plane z = s; beams advance by ds = time.dt, each particle by its own time ds / v_z; plasma density of the layer at z = s\n";
        if (P > 1)
            std::cout << "MPI: " << P << " ranks, xi decomposition with time pipelining, " << K / P
                      << "-" << (K + P - 1) / P << " slices per rank\n";
        if (slab_) std::cout << "Fields B_x, B_y (and the laser): preconditioned conjugate gradients, solver.tolerance = " << slab_->tolerance()
                             << ", at most " << slab_->max_iter() << " iterations\n";
        else
        std::cout << "Azimuthal modes: " << (nm_ == 0 ? std::string("m = 0 (axisymmetric)")
                                             : nm_ == 1 ? std::string("m = 0 and 1") : "m = 0 .. " + std::to_string(nm_));
        if (m1_) std::cout << ",  Picard iterations for the chi_m coupling: " << picard_;
        std::cout << "\n";
        grid_->print_summary(std::cout);
        std::cout << "Box: xi in [" << xi_to_user(box_.xi_min + (K - 1) * box_.dxi) << ", " << xi_to_user(box_.xi_min)
                  << "] (head at " << xi_to_user(box_.xi_min) << "), dxi = "
                  << box_.dxi << ", " << K << " slices;  beam shape in xi: " << (box_.ngp ? "nearest slice" : "linear")
                  << "\n";
        for (const auto& s : species_)
            std::cout << "Plasma species '" << s->name() << "': q = " << s->charge() << ", m = " << s->mass()
                      << (s->frozen() ? ", immobile" : (s->mobile() ? ", mobile" : ", immobile")) << ", "
                      << "up to " << s->num_particles() << " macro-particles per slice (rings without plasma are skipped)\n";
        for (int i : ion_sp_) std::cout << "Species '" << species_[i]->name() << "'" << species_[i]->ion_info().description() << "\n";
        for (const auto& s : species_)
            if (s->declustering()) std::cout << s->decl_description(box_.dxi) << "\n";
        std::cout << "Neutralising immobile background: " << (neutralize_ ? "yes" : "no") << "\n";
        if (smooth_a_ > 0) {
            std::cout << "Radial smoothing of the plasma sources: a = " << smooth_a_ << "\n";
        }
        for (size_t b = 0; b < beams_.size(); ++b) {
            std::cout << "Beam '" << beams_[b]->name() << "': " << nglobal[b] << " macro-particles"
                      << (beams_[b]->rigid() ? " (rigid)" : "") << "\n";
            if (!beams_[b]->analytic()) std::cout << "  " << beams_[b]->particle_description() << "\n";
            if (beams_[b]->scattering()) std::cout << "  " << beams_[b]->scattering_description() << "\n";
        }
        std::filesystem::create_directories(outdir_);
        grid_->write(outdir_ + "/grid.txt");
    }
    comm_.barrier();   // output directory exists
    // ---- restart: the checkpoint gives the first step; the logs keep their lines of earlier steps
    {
        const std::string rs = cfg.get_string("restart.from", "");
        chk_dir_ = cfg.get_string("checkpoint.dir", outdir_ + "/checkpoints");
        if (!rs.empty()) {
            restart_path_ = resolve_restart(rs);
            restarted_ = true;
            std::ifstream meta(restart_path_ + "/checkpoint.txt");
            std::string key;
            while (meta >> key)
                if (key == "step") meta >> start_step_;
            if (comm_.root()) truncate_logs(start_step_);
            comm_.barrier();
        }
    }
    const auto log_mode = restarted_ ? std::ios::app : std::ios::trunc;
    // a header is written unless the run continues an existing log (restart into the same directory)
    auto fresh = [&](const std::string& f) { return !restarted_ || !std::filesystem::exists(outdir_ + "/" + f); };
    const bool fresh_beams = fresh("beams.txt"), fresh_laser = fresh("laser.txt"), fresh_ion = fresh("ionization.txt");
    if (P == 1) beamlog_.open(outdir_ + "/beams.txt", std::ios::out | log_mode);
    else beamlog_.open(outdir_ + "/beams.part" + std::to_string(r));
    if (P == 1 && fresh_beams)
        beamlog_ << "# beam step t alive npart charge gamma_mean gamma_rms xi_mean xi_rms r_rms emit_nx"
                    " x_mean y_mean emit_ny sigma_x sigma_y\n";
    trajfile_.resize(species_.size());
    setup_diagnostics();
    bool any_products = false;
    for (int d : decay_beam_) any_products = any_products || d >= 0;
    if (any_products) {
        const bool fresh_dec = fresh("decays.txt");
        if (P == 1) decaylog_.open(outdir_ + "/decays.txt", std::ios::out | log_mode);
        else decaylog_.open(outdir_ + "/decays.part" + std::to_string(r));
        if (P == 1 && fresh_dec) decaylog_ << kDecayHeader;
    }
    bool any_spin = false;
    for (const auto& b : beams_) any_spin = any_spin || b->spin();
    if (any_spin) {
        const bool fresh_spin = fresh("spin.txt");
        if (P == 1) spinlog_.open(outdir_ + "/spin.txt", std::ios::out | log_mode);
        else spinlog_.open(outdir_ + "/spin.part" + std::to_string(r));
        if (P == 1 && fresh_spin) spinlog_ << "# beam step t <s_x> <s_y> <s_z> P = |<s>| (weighted means over live particles)\n";
    }

    // ---- laser envelope
    if (cfg.has("laser.a0") || cfg.has("laser.file") || cfg.has("laser.comb_a")) {
        laser_ = std::make_unique<Laser>(cfg, *grid_, *solver_, box_, t_, dt_, nm_, slab_.get());
        fld_.laser = true;
        if (laser_->modes() > 0) {   // <a^2> as a mode field for the particles
            const int rows = 2 * laser_->pmodes() + 1;
            fld_.lp = View2D("f.lp", rows, M);
            fld_.dlp = View2D("f.dlp", rows, M);
            fld_.lpr = View2D("f.lpr", rows, M);
            fld_.nlp = laser_->pmodes();
        }
        if (comm_.root()) std::cout << laser_->description() << "\n";
        if (P == 1) laserlog_.open(outdir_ + "/laser.txt", std::ios::out | log_mode);
        else laserlog_.open(outdir_ + "/laser.part" + std::to_string(r));
        if (P == 1 && fresh_laser)
            laserlog_ << "# step t a_max w_rms xi_centroid L_rms energy (int |a|^2 dV)"
                      << (laser_->modes() > 0 ? " x_centroid y_centroid" : (slab_ ? " y_centroid w_y_rms" : "")) << "\n";
        for (int i : ion_sp_) species_[i]->set_laser(laser_->k0(), laser_->circular(), laser_->pol_angle());
    }
    if (!ion_sp_.empty()) {
        if (P == 1) ionlog_.open(outdir_ + "/ionization.txt", std::ios::out | log_mode);
        else ionlog_.open(outdir_ + "/ionization.part" + std::to_string(r));
        if (P == 1 && fresh_ion) {
            ionlog_ << "# step t";
            for (int i : ion_sp_) {
                const std::string& nm = species_[i]->name();
                ionlog_ << "  " << nm << ":born_weight " << nm << ":born_per_m " << nm << ":born_p2 " << nm << ":z_tail";
            }
            ionlog_ << ION_LOG_NOTE;
        }
    }

    // ---- output groups (main output and diag.names), checkpoints, restart
    setup_output();
    if (restarted_) read_checkpoint(restart_path_);
    if (!bwrite_path_.empty() && comm_.rank() == P - 1) open_boundary_write();
    if (!bread_path_.empty()) open_boundary_read();   // every rank: xi_head_
    // ---- time step bookkeeping
    if (adaptive_ && restarted_) read_adapt_state(restart_path_);
    else {
        thist_[start_step_] = t_;
        if (adaptive_) {
            double g = local_gamma_eff();
            gmin_init_ = comm_.allreduce_min(g);
            grec_[start_step_ - 1] = gmin_init_;   // gamma_eff at t_start
        }
    }
    next_rec_ = start_step_;
    if (adaptive_ && comm_.root()) {
        dtlog_.open(outdir_ + "/timestep.txt", std::ios::out | (restarted_ ? std::ios::app : std::ios::trunc));
        if (!restarted_ || dtlog_.tellp() == 0)
            dtlog_ << "# step t dt gamma_eff n_max   (adaptive: dt = 2 pi / (" << nbeta_
                   << " omega_beta), omega_beta^2 = n_max / (2 gamma_eff), gamma_eff = gamma m/|q| of the slowest beam particle)\n";
        std::cout << "Adaptive time step: " << nbeta_ << " steps per betatron period, dt in [" << dt_min_ << ", " << dt_max_
                  << "], gamma >= " << gthr_ << ", lag " << lag_ << " steps\n";
    }
}

// ---------------------------------------------------------------------------
// time step
double Simulation::local_gamma_eff() const {
    double g = 1e300;
    for (const auto& b : beams_) g = std::min(g, b->min_gamma_eff(gthr_));
    return std::min(g, 1e300);
}

double Simulation::plasma_density_max(double z0, double z1) const {
    if (adens_ > 0) return adens_;
    double ne = 0, np = 0;
    for (const auto& s : species_) {
        const double n = std::abs(s->charge()) * s->max_density(z0, z1, grid_->R);
        if (s->charge() < 0) ne += n; else np += n;
    }
    return ne > 0 ? ne : np;   // electrons; a pure ion channel: its charge density
}

void Simulation::collect_records(int m) {
    const int P = comm_.size();
    for (; next_rec_ <= m; ++next_rec_) {
        const int k = next_rec_;
        double g = lrec_.count(k) ? lrec_[k] : 1e300;
        for (int r = 1; r < P; ++r) {
            const auto v = comm_.recv(r, 31000 + k % 1500);
            if (v.size() != 2 || static_cast<int>(v[0]) != k) throw std::runtime_error("adaptive time step: record out of order");
            g = std::min(g, v[1]);
        }
        grec_[k] = g;
    }
}

double Simulation::choose_dt(int n, bool& last) {
    last = (n >= nsteps_) || (t_end_ >= 0 && t_ >= t_end_ - 1e-9 * std::max(1.0, std::abs(t_end_)));
    double dt = dt_;
    if (adaptive_) {
        const int first = grec_.begin()->first;          // start_step - 1 (gamma at t_start)
        const int m = std::max(n - lag_, first);
        if (m >= next_rec_) collect_records(m);
        const double G = grec_.at(m);
        double gam = G;
        if (G < 1e299) {
            // extrapolate a decreasing gamma_eff from t_{m+1} to t_{n+1}
            if (grec_.count(m - 1) && thist_.count(m + 1) && thist_.count(m)) {
                const double rate = (G - grec_.at(m - 1)) / (thist_.at(m + 1) - thist_.at(m));
                const double tau = t_ + (have_prev_ ? dt_prev_ : 0.0) - thist_.at(m + 1);
                if (rate < 0 && tau > 0) gam = std::max(0.5 * G, G + rate * tau);
            }
            // the plasma of the whole box has the density at the box head, z = t - xi_min (see
            // step_fields); the maximum over the head positions of this step, [t_n, t_n + dt]:
            // first with dt = dt_{n-1}, then once more with the dt found
            const double zh = zstep_ ? double(t_) : t_ - xi_head_, cnst = 6.283185307179586 / nbeta_;
            auto dt_of = [&](double nm) { return nm > 0 ? cnst * std::sqrt(2 * gam / nm) : dt_max_; };
            double nmax = plasma_density_max(zh, zh + std::min(have_prev_ ? dt_prev_ : 0.0, dt_max_));
            dt = std::min(dt_max_, dt_of(nmax));
            const double n2 = plasma_density_max(zh, zh + dt);
            if (n2 > nmax) { nmax = n2; dt = std::min(dt, dt_of(nmax)); }
            last_dens_ = nmax;
        } else dt = dt_max_;
        last_gamma_ = gam;
        dt = std::min(dt_max_, std::max(dt_min_, dt));
        if (!(dt > 0) || dt >= 1e299) throw std::runtime_error("adaptive time step: no finite dt (no beam and no time.dt_max?)");
    }
    if (t_end_ >= 0 && !last) {   // land exactly on t_end, without a tiny last step
        const double rem = t_end_ - t_;
        if (dt >= rem * (1 - 1e-12)) dt = rem;
        else if (dt > 0.5 * rem) dt = 0.5 * rem;
    }
    return dt;
}

Simulation::~Simulation() = default;

// ---------------------------------------------------------------------------
void Simulation::zero_sources() {
    if (slab_) { Kokkos::deep_copy(src_.s3, 0.0); return; }
    const int M = grid_->N + 1;
    SliceSources s = src_;
    const int ns = static_cast<int>(s.rhot.c.extent(0)), nv = static_cast<int>(s.jp.c.extent(0));
    Kokkos::parallel_for("zero_src", Range(0, M), KOKKOS_LAMBDA(int j) {
        const MScalar* sc[7] = {&s.rhot, &s.drho, &s.jz, &s.chi, &s.rho, &s.ne, &s.ni};
        for (int c = 0; c < 7; ++c)
            for (int n = 0; n < ns; ++n) sc[c]->c(n, j) = 0;
        const MVector* vc[2] = {&s.jp, &s.S};
        for (int c = 0; c < 2; ++c)
            for (int n = 0; n < nv; ++n) vc[c]->c(n, j) = 0;
    });
}

void Simulation::combine_sources(int kl, Real ds) {
    if (slab_) { combine_sources_xyz(kl, ds); return; }
    const int M = grid_->N + 1;
    const int KL = box_.nloc;
    const int k = kl;
    SliceSources s = src_;
    MScalar bgt = bg_rhot_, bgr = bg_rho_;
    auto b = bsrc;
    auto gd = bguard;
    const Real idxi = Real(1) / box_.dxi;
    const int nm = nm_, Ms = Ms_;
    const bool ngp = box_.ngp;
    const bool sub = ds != Real(0);
    Kokkos::parallel_for("combine", Range(0, M), KOKKOS_LAMBDA(int j) {
        // d(beam source)/dxi.  linear: central difference (serial only);
        // ngp: backward difference, the slice upstream of this rank comes from the guard row
        auto dxi_b = [&](int comp) {
            if (ngp) {
                const Real prev = (k > 0) ? b(k - 1, j, comp) : gd(j, comp);
                return (b(k, j, comp) - prev) * idxi;
            }
            if (KL == 1) return Real(0);
            if (k == 0) return (b(1, j, comp) - b(0, j, comp)) * idxi;
            if (k == KL - 1) return (b(KL - 1, j, comp) - b(KL - 2, j, comp)) * idxi;
            return Real(0.5) * (b(k + 1, j, comp) - b(k - 1, j, comp)) * idxi;
        };
        // beam source at xi_k (+ ds in a sub-slice: linear extrapolation with the same xi-derivative)
        auto bv = [&](int comp) { return sub ? b(k, j, comp) + ds * dxi_b(comp) : b(k, j, comp); };
        s.rhot.c(0, j) += bgt.c(0, j) + bv(B_RT0);
        s.drho.c(0, j) += dxi_b(B_RT0);
        s.jz.c(0, j) += bv(B_JZ0);
        s.jp.c(vrow_re(1, Ms), j) += bv(B_JP1R);
        s.jp.c(vrow_im(1, Ms), j) += bv(B_JP1I);
        s.rho.c(0, j) += bgr.c(0, j) + bv(B_RHO0);
        if (bgr.c(0, j) > Real(0)) s.ni.c(0, j) += bgr.c(0, j);
        for (int m = 1; m <= nm; ++m)
            for (int ri = 0; ri < 2; ++ri) {
                const int sr = srow_re(m) + ri;
                s.rhot.c(sr, j) += bgt.c(sr, j) + bv(b_rt(m, ri));
                s.drho.c(sr, j) += dxi_b(b_rt(m, ri));
                s.jz.c(sr, j) += bv(b_jz(m, ri));
                s.jp.c(vrow_re(1 - m, Ms) + ri, j) += bv(b_jp(1 - m, ri));
                s.jp.c(vrow_re(1 + m, Ms) + ri, j) += bv(b_jp(1 + m, ri));
                s.rho.c(sr, j) += bgr.c(sr, j) + bv(b_rho(m, ri));
            }
    });
    if (periodic_) {   // periodic box: node N is the image of node 0 (particles deposit into node 0 only)
        const int N = grid_->N;
        Kokkos::parallel_for("periodic_image", Range(0, 1), KOKKOS_LAMBDA(int) {
            const MScalar* sc[7] = {&s.rhot, &s.drho, &s.jz, &s.chi, &s.rho, &s.ne, &s.ni};
            for (int c = 0; c < 7; ++c) sc[c]->a0(N) = sc[c]->a0(0);
            s.jp.r1(N) = s.jp.r1(0); s.jp.i1(N) = s.jp.i1(0);
        });
    }
}

void Simulation::set_guard(const double* p) {
    const int M = nodes();
    const int nc = b_guard(nm_);
    auto h = Kokkos::create_mirror_view(bguard);
    for (int j = 0; j < M; ++j)
        for (int c = 0; c < nc; ++c) h(j, c) = p[static_cast<size_t>(nc) * j + c];
    Kokkos::deep_copy(bguard, h);
}

void Simulation::get_last_rhot(std::vector<double>& buf) const {
    const int M = nodes();
    auto B = Kokkos::create_mirror_view_and_copy(HostSpace(), bsrc);
    const int k = box_.nloc - 1;
    const int nc = static_cast<int>(B.extent(2)), ng = b_guard(nm_);
    for (int j = 0; j < M; ++j)
        for (int c = 0; c < ng; ++c) buf.push_back(c < nc ? B(k, j, c) : 0.0);
}

// W+ = -(d_x + i d_y) psi:  (d_x + i d_y)(g e^{i n th}) = (dg/dr - n g/r) e^{i (n+1) th}, so
//   w_1 = -dpsi0/dr,   w_{1+m} = -(dpsi_m/dr - m psi_m/r),   w_{1-m} = -(d conj(psi_m)/dr + m conj(psi_m)/r)
void Simulation::compute_wplus() {
    const int M = grid_->N + 1;
    const int Ms = Ms_;
    SliceFields f = fld_;
    solver_->gradient(f.psi.a0, f.t1);
    Kokkos::parallel_for("wplus0", Range(0, M), KOKKOS_LAMBDA(int j) {
        f.wp.c(vrow_re(1, Ms), j) = -f.t1(j);
        f.wp.c(vrow_im(1, Ms), j) = Real(0);
    });
    for (int m = 1; m <= nm_; ++m) {
        solver_->gradient_n(m, f.psi.re(m), f.t2);
        solver_->over_r_n(m, f.psi.re(m), f.t3);
        solver_->gradient_n(m, f.psi.im(m), f.t4);
        solver_->over_r_n(m, f.psi.im(m), f.rhs);
        const Real rm = Real(m);
        const int up_r = vrow_re(1 + m, Ms), up_i = vrow_im(1 + m, Ms);
        const int dn_r = vrow_re(1 - m, Ms), dn_i = vrow_im(1 - m, Ms);
        Kokkos::parallel_for("wplus", Range(0, M), KOKKOS_LAMBDA(int j) {
            f.wp.c(up_r, j) = -(f.t2(j) - rm * f.t3(j));
            f.wp.c(up_i, j) = -(f.t4(j) - rm * f.rhs(j));
            f.wp.c(dn_r, j) = -(f.t2(j) + rm * f.t3(j));
            f.wp.c(dn_i, j) = (f.t4(j) + rm * f.rhs(j));
        });
    }
}

// L_m B_z,m = -(curl_z J_perp)_m;  curl_z = Im[(d_x - i d_y) J+],  (d_x - i d_y)(j_k e^{ik th}) = D_k e^{i(k-1) th},
// D_k = dj_k/dr + k j_k/r;  mode m of Im[...]:  c_m = (D_{1+m} - conj(D_{1-m})) / (2i)   (m = 0: Im D_1)
void Simulation::compute_bz() {
    const int M = grid_->N + 1;
    SliceFields f = fld_;
    SliceSources s = src_;
    // planar: J_y is even at the symmetry plane (its derivative odd); no 1/r term (over_r gives 0)
    if (planar_) solver_->gradient(s.jp.i1, f.t1);
    else solver_->gradient_odd(s.jp.i1, f.t1);
    solver_->over_r(s.jp.i1, f.t2);
    Kokkos::parallel_for("bz_rhs0", Range(0, M), KOKKOS_LAMBDA(int j) {
        f.t3(j) = -(f.t1(j) + f.t2(j));                         // -curl_z, mode 0
    });
    solver_->solve(planar_ ? OpKind::L1D : OpKind::L0, f.t3, f.bz.a0);   // planar: B_z odd at the symmetry plane
    // scratch: the rows of gz_ (recomputed in solve_bplus)
    const View1D g0 = detail::row_alias(gz_.c, 0), g1 = detail::row_alias(gz_.c, 1), g2 = detail::row_alias(gz_.c, 2),
                 g3 = detail::row_alias(gz_.c, 3), g4 = detail::row_alias(gz_.c, 4), g5 = detail::row_alias(gz_.c, 5);
    for (int m = 1; m <= nm_; ++m) {
        const int kp = 1 + m, km = 1 - m, akm = km < 0 ? -km : km;
        solver_->gradient_n(kp, s.jp.re(kp), g0);
        solver_->over_r_n(kp, s.jp.re(kp), g1);
        solver_->gradient_n(kp, s.jp.im(kp), g2);
        solver_->over_r_n(kp, s.jp.im(kp), g3);
        solver_->gradient_n(akm, s.jp.re(km), g4);
        solver_->gradient_n(akm, s.jp.im(km), g5);
        if (km != 0) {
            solver_->over_r_n(akm, s.jp.re(km), f.t1);
            solver_->over_r_n(akm, s.jp.im(km), f.t2);
        }
        const Real rkp = Real(kp), rkm = Real(km);
        const bool k0 = km == 0;
        Kokkos::parallel_for("bz_rhs", Range(0, M), KOKKOS_LAMBDA(int j) {
            const Real Dpr = g0(j) + rkp * g1(j), Dpi = g2(j) + rkp * g3(j);
            const Real Dmr = k0 ? g4(j) : g4(j) + rkm * f.t1(j), Dmi = k0 ? g5(j) : g5(j) + rkm * f.t2(j);
            f.t4(j) = -Real(0.5) * (Dpi + Dmi);                 // -Re c_m
            f.rhs(j) = Real(0.5) * (Dpr - Dmr);                 // -Im c_m
        });
        solver_->solve_n(m, f.t4, f.bz.re(m));
        solver_->solve_n(m, f.rhs, f.bz.im(m));
    }
}

// (L_|k| - chi0) b_k = i [ ((d_x + i d_y) J_z)_k + S_k ] + sum_{m >= 1} ( chi_m b_{k-m} + conj(chi_m) b_{k+m} )
// (Picard iteration over the coupling by chi_m, m >= 1)
void Simulation::solve_bplus(int /*k*/) {
    const int M = grid_->N + 1;
    const int nm = nm_, Ms = Ms_;
    SliceFields f = fld_;
    SliceSources s = src_;
    MVector g = gz_;
    // G_k = ((d_x + i d_y) J_z)_k + S_k:  k = 1: dJ0/dr ;  k = 1+m: dJ_m/dr - m J_m/r ;
    //                                     k = 1-m: d conj(J_m)/dr + m conj(J_m)/r
    solver_->gradient(s.jz.a0, f.t1);
    Kokkos::parallel_for("gz0", Range(0, M), KOKKOS_LAMBDA(int j) {
        g.c(vrow_re(1, Ms), j) = f.t1(j) + s.S.c(vrow_re(1, Ms), j);
        g.c(vrow_im(1, Ms), j) = s.S.c(vrow_im(1, Ms), j);
    });
    for (int m = 1; m <= nm; ++m) {
        solver_->gradient_n(m, s.jz.re(m), f.t2);
        solver_->over_r_n(m, s.jz.re(m), f.t3);
        solver_->gradient_n(m, s.jz.im(m), f.t4);
        solver_->over_r_n(m, s.jz.im(m), f.rhs);
        const Real rm = Real(m);
        const int up_r = vrow_re(1 + m, Ms), up_i = vrow_im(1 + m, Ms);
        const int dn_r = vrow_re(1 - m, Ms), dn_i = vrow_im(1 - m, Ms);
        Kokkos::parallel_for("gz", Range(0, M), KOKKOS_LAMBDA(int j) {
            g.c(up_r, j) = (f.t2(j) - rm * f.t3(j)) + s.S.c(up_r, j);
            g.c(up_i, j) = (f.t4(j) - rm * f.rhs(j)) + s.S.c(up_i, j);
            g.c(dn_r, j) = (f.t2(j) + rm * f.t3(j)) + s.S.c(dn_r, j);
            g.c(dn_i, j) = -(f.t4(j) + rm * f.rhs(j)) + s.S.c(dn_i, j);
        });
    }
    // right-hand sides in f.bprev
    MVector rb = f.bprev;
    const int niter = nm >= 1 ? picard_ : 1;
    // device loops over the V+ modes run over a counter from 0: nvcc 13.0 dropped the bound of
    // "for (int k = 1 - nm; k <= 1 + nm; ++k)" in device code (the loop ran past k = 1 + nm)
    const int nk = 2 * nm + 1;
    for (int it = 0; it < niter; ++it) {
        Kokkos::parallel_for("bplus_rhs", Range(0, M), KOKKOS_LAMBDA(int j) {
            for (int ik = 0; ik < nk; ++ik) {
                const int k = 1 - nm + ik;
                const int kr = vrow_re(k, Ms), ki = vrow_im(k, Ms);
                // i G = (-G_i, G_r)
                Real r = -g.c(ki, j), i = g.c(kr, j);
                if (nm >= 1) {
                    Real ar = 0, ai = 0;
                    for (int m = 1; m <= nm; ++m) {
                        const Real cr = s.chi.c(srow_re(m), j), ci = s.chi.c(srow_im(m), j);
                        if (k - m >= 1 - nm) {   // chi_m b_{k-m}
                            const Real br = f.bp.c(vrow_re(k - m, Ms), j), bi = f.bp.c(vrow_im(k - m, Ms), j);
                            ar += cr * br; ar -= ci * bi;
                            ai += cr * bi; ai += ci * br;
                        }
                        if (k + m <= 1 + nm) {   // conj(chi_m) b_{k+m}
                            const Real br = f.bp.c(vrow_re(k + m, Ms), j), bi = f.bp.c(vrow_im(k + m, Ms), j);
                            ar += cr * br; ar += ci * bi;
                            ai += cr * bi; ai -= ci * br;
                        }
                    }
                    r += ar;
                    i += ai;
                }
                rb.c(kr, j) = r;
                rb.c(ki, j) = i;
            }
        });
        solver_->solve(planar_ ? OpKind::L0 : OpKind::L1D, rb.r1, f.bp.r1, s.chi.a0);   // B_r0 (planar: B_x, even)
        solver_->solve(OpKind::L1F, rb.i1, f.bp.i1, s.chi.a0, s.jz.a0);       // B_theta0, flux wall
        for (int k = 1 - nm; k <= 1 + nm; ++k) {
            if (k == 1) continue;
            const int n = k < 0 ? -k : k;
            solver_->solve_n(n, rb.re(k), f.bp.re(k), s.chi.a0);
            solver_->solve_n(n, rb.im(k), f.bp.im(k), s.chi.a0);
        }
    }
}

// E+ = W+ - i B+
void Simulation::store_slice(int kl) {
    if (slab_) { store_slice_xyz(kl); return; }
    const int k = kl;
    const int M = grid_->N + 1;
    const int nm = nm_, Ms = Ms_;
    SliceFields f = fld_;
    SliceSources s = src_;
    auto F = fld;
    auto D = diag;
    // V+ modes q = 1 - nm .. 1 + nm: one kernel per mode with the indices computed on the host (a device loop
    // over q here ran past q = 1 + nm in the CUDA build of nvcc 13.0, sm_120)
    const View2D wpc = f.wp.c, bpc = f.bp.c;
    for (int q = 1 - nm; q <= 1 + nm; ++q) {
        const int vr = vrow_re(q, Ms), vi = vrow_im(q, Ms);
        const int e0 = f_ep(q, 0), e1 = f_ep(q, 1), b0 = f_bp(q, 0), b1 = f_bp(q, 1);
        Kokkos::parallel_for("store_v", Range(0, M), KOKKOS_LAMBDA(int j) {
            F(k, j, e0) = wpc(vr, j) + bpc(vi, j);
            F(k, j, e1) = wpc(vi, j) - bpc(vr, j);
            F(k, j, b0) = bpc(vr, j);
            F(k, j, b1) = bpc(vi, j);
        });
    }
    Kokkos::parallel_for("store", Range(0, M), KOKKOS_LAMBDA(int j) {
        F(k, j, F_EZ0) = f.ez.c(0, j);
        F(k, j, F_BZ0) = f.bz.c(0, j);
        D(k, j, D_PSI0) = f.psi.c(0, j);
        D(k, j, D_NE0) = s.ne.c(0, j);
        D(k, j, D_NI0) = s.ni.c(0, j);
        for (int m = 1; m <= nm; ++m)
            for (int ri = 0; ri < 2; ++ri) {
                const int sr = srow_re(m) + ri;
                F(k, j, f_ez(m, ri)) = f.ez.c(sr, j);
                F(k, j, f_bz(m, ri)) = f.bz.c(sr, j);
                D(k, j, d_psi(m, ri)) = f.psi.c(sr, j);
                D(k, j, d_ne(m, ri)) = s.ne.c(sr, j);
                D(k, j, d_ni(m, ri)) = s.ni.c(sr, j);
            }
    });
}

// msg: message from the upstream rank (empty on rank 0), already positioned after the beam part
void Simulation::step_fields(const std::vector<double>& msg, size_t& off) {
    const int K = box_.nxi, k0 = box_.k0, KL = box_.nloc;
    const int M = grid_->N + 1;

    if (laser_) laser_->begin_step();
    // ---- beams -> (local xi, r) arrays
    Kokkos::deep_copy(bsrc, 0.0);
    load_.on = load_.beam >= 0 && !restarted_ && step_ == start_step_;
    for (size_t b = 0; b < beams_.size(); ++b)
        if (!(load_.on && static_cast<int>(b) == load_.beam)) beams_[b]->deposit(bsrc);
    if (load_.on) {   // the witness of <beam>.optimal_loading enters slice by slice (load_slice)
        load_.src = View3D("load.src", bsrc.extent(0), bsrc.extent(1), bsrc.extent(2));
        beams_[load_.beam]->deposit(load_.src);
        load_.f.assign(KL, 0.0);
    }
    if (periodic_) {   // node N = node 0 (output of the beam density)
        auto b = bsrc;
        const int N = grid_->N, nc = static_cast<int>(bsrc.extent(2));
        Kokkos::parallel_for("periodic_bsrc", Range(0, box_.nloc), KOKKOS_LAMBDA(int k) {
            for (int c = 0; c < nc; ++c) b(k, N, c) = b(k, 0, c);
        });
    }
    if (imp_.extent(0) > 0) {
        Kokkos::deep_copy(imp_, 0.0);
        for (const auto& b : beams_) b->deposit_impact(imp_);
    }
    if (!ion_sp_.empty()) {
        Kokkos::deep_copy(diag, 0.0);
        for (auto& a : ion_acc_) a = {0, 0, 0, 0};
    }

    // ---- fresh plasma at the front of the box, background (every rank: the background is the same)
    // plasma density of the box: at the head of the box (snapshot at the time t), or of the layer at the plane
    // z = s (time.variable = z: all slices are this layer at different times)
    const Real z_front = zstep_ ? Real(t_) : t_ - xi_head_;
    Kokkos::deep_copy(bg_rhot_.c, 0.0);
    Kokkos::deep_copy(bg_rho_.c, 0.0);
    unsigned long long sd = seed_;
    for (auto& s : species_) s->load(z_front, sd++);
    if (!long_box_note_ && comm_.root()) {
        // Heuristic note, once: clustering plasma macro-particles make field noise that grows with the radial cell
        // size; in a long box cells above 0.03 inside the plasma spoil the wake far behind the head (README section 5).
        long_box_note_ = true;
        double hp = 0, rp = 0;
        for (const auto& s : species_)
            if (s->mobile() && !s->frozen() && !s->ionizable()) { hp = std::max(hp, s->loaded_hmax()); rp = std::max(rp, s->loaded_rmax()); }
        const double len = (box_.nxi - 1) * box_.dxi;
        if (len > 300 && hp > 0.03)
            std::cout << "Note: the box is " << len << " c/omega_p long and the radial cells inside the plasma (r < " << rp
                      << ") reach h = " << hp << ". In boxes longer than about 300 the field noise of clustering plasma\n"
                      << "      macro-particles grows with the cell size: keep the cells inside the plasma at 0.02-0.03 or below\n"
                      << "      (grid.regions; coarsen only outside the plasma) and check the wake of the first step along xi.\n";
    }
    if (slab_) background_xyz();
    else
    for (auto& s : species_)
        if (!s->mobile()) s->deposit_rho(bg_rhot_, bg_rho_);
    if (neutralize_ && !slab_) {
        MScalar a = src_.rhot, b = src_.rho;
        Kokkos::deep_copy(a.c, 0.0);
        Kokkos::deep_copy(b.c, 0.0);
        for (auto& s : species_)
            if (s->mobile()) s->deposit_rho(a, b);
        MScalar bgt = bg_rhot_, bgr = bg_rho_;
        const int ns = static_cast<int>(a.c.extent(0));
        Kokkos::parallel_for("neutralize", Range(0, grid_->N + 1), KOKKOS_LAMBDA(int j) {
            for (int n = 0; n < ns; ++n) { bgt.c(n, j) -= a.c(n, j); bgr.c(n, j) -= b.c(n, j); }
        });
    }
    if (solver_->filter_on())   // the background is smoothed like the plasma (neutral plasma edge)
        for (int c = 0; c < 2; ++c) {
            MScalar& m = c == 0 ? bg_rhot_ : bg_rho_;
            solver_->filter(0, m.a0);
            for (int q = 1; q <= nm_; ++q) { solver_->filter(q, m.re(q)); solver_->filter(q, m.im(q)); }
        }

    if (comm_.rank() == 0 && !bread_path_.empty()) {
        // stage 2: the plasma state leaving the stage-1 box, interpolated to this t; no beam upstream
        boundary_state(t_);
        size_t o = 0;
        for (auto& sp : species_)
            if (sp->mobile()) o += sp->unpack_state(bbuf_.data() + o);
        {   // B+ (all vector modes; the layout of m_max <= 1 is that of QUARZ 2.0)
            auto h = Kokkos::create_mirror_view(fld_.bp.c);
            for (size_t n = 0; n < h.extent(0); ++n, o += M)
                for (int j = 0; j < M; ++j) h(n, j) = bbuf_[o + j];
            Kokkos::deep_copy(fld_.bp.c, h);
        }
        Kokkos::deep_copy(bguard, 0.0);
    } else if (comm_.rank() == 0) {
        ezm_ = jzm_ = psim_ = h_pend_ = 0;   // periodic box: means of E_z, J_z, psi at the head of the box
        // B+ initial guess for the Picard iteration: zero at the head; no beam upstream of the box
        Kokkos::deep_copy(fld_.bp.c, 0.0);
        if (slab_) slab_->reset_b();
        Kokkos::deep_copy(bguard, 0.0);
    } else {
        // plasma state entering the first local slice, B+ warm start, upstream beam guard slice
        for (auto& sp : species_)
            if (sp->mobile()) off += sp->unpack_state(msg.data() + off);
        if (slab_) {   // warm start of the iteration: the modes of B_x, B_y
            auto h = Kokkos::create_mirror_view(slab_->b_modes());
            for (size_t n = 0; n < h.size(); ++n) h.data()[n] = msg[off + n];
            off += h.size();
            Kokkos::deep_copy(slab_->b_modes(), h);
        } else {
            auto h = Kokkos::create_mirror_view(fld_.bp.c);
            for (size_t n = 0; n < h.extent(0); ++n, off += M)
                for (int j = 0; j < M; ++j) h(n, j) = msg[off + j];
            Kokkos::deep_copy(fld_.bp.c, h);
        }
        set_guard(msg.data() + off);
        off += static_cast<size_t>(b_guard(nm_)) * nodes();
        if (laser_) {
            laser_->set_guard(msg.data() + off);
            off += laser_->guard_size();
        }
        if (periodic_) { ezm_ = msg[off]; jzm_ = msg[off + 1]; psim_ = msg[off + 2]; h_pend_ = msg[off + 3]; off += 4; }
        if (load_.on) load_.unpack(msg.data(), off);
    }

    const Real dxi = box_.dxi;
    for (int kl = 0; kl < KL; ++kl) {
        const int k = k0 + kl;   // global slice
        zero_sources();
        if (laser_) laser_->prepare_slice(kl, fld_);   // <a^2> of this slice (time n)
        if (load_.on) { load_slice(kl); zero_sources(); }   // charge of this slice of the witness
        for (auto& sp : species_)
            if (sp->mobile()) sp->deposit(src_, fld_);
        filter_plasma_sources();
        if (laser_) { if (slab_) laser_->advance_slice_xyz(kl, src_.s3); else laser_->advance_slice(kl, src_.chi); }   // envelope of this slice -> time n+1
        combine_sources(kl);
        solve_slice_fields();
        store_slice(kl);
        slice_diagnostics(kl);
        if (eit_.T > 0) {   // electron impact: rates of the projectile electrons of this slice
            Kokkos::deep_copy(eimp_, 0.0);
            for (int s : ei_proj_) species_[s]->deposit_eimpact(eimp_, eit_);
        }
        for (size_t s = 0; s < ion_sp_.size(); ++s) {   // ionization with the fields of this slice
            PlasmaSpecies& ion = *species_[ion_sp_[s]];
            const IonizeResult r = ion.ionize(fld_, imp_, kl, dxi, k, step_, *species_[ion_prod_[s]], eimp_, eit_,
                                              laser_ && laser_->losses() ? laser_->loss() : View1D());
            ion_acc_[s][0] += r.born_w;
            ion_acc_[s][1] += r.born_wp2;
            ion.deposit_charge_state(diag, kl, diag_base_ + static_cast<int>(s));
        }
        if (eit_.T > 0) {   // electron impact: densities of the target levels for the energy loss of the projectiles
            Kokkos::deep_copy(ntg_, 0.0);
            for (int s : ion_sp_) species_[s]->deposit_targets(ntg_);
        }
        if (k < K - 1 || !bwrite_path_.empty()) {   // the last local push produces the state entering the next rank
            // (and, with boundary.write, the state leaving the box)
            // adaptive sub-slicing: if plasma particles would cross more than max_cells_ radial cells
            // in this step, it is split into nsub sub-slices, each with its own deposit and field
            // solve (beam rho - J_z extrapolated from this slice, laser <a^2> and ionization of this
            // slice); only the regular slices are stored
            push_plasma(kl, k);
            if (decl_any_) {   // max |D| / h of every declustering species at this slice (declust_<step>.txt)
                decl_rec_.push_back(double(k));
                for (auto& sp : species_)
                    if (sp->declustering()) { decl_rec_.push_back(sp->decl_dmax()); decl_rec_.push_back(sp->decl_newton()); }
            }
        }
    }
    if (laser_) laser_->end_sweep();
    if (load_.on) finish_loading();
    end_step_diagnostics();
    if (k0 + KL == K) {   // the last rank: plasma state at the end of the box
        for (size_t s = 0; s < ion_sp_.size(); ++s) species_[ion_sp_[s]]->charge_sums(ion_acc_[s][2], ion_acc_[s][3]);
        for (auto& sp : species_)
            if (sp->tail_dump()) {
                char st[16];
                std::snprintf(st, sizeof(st), "%06d", step_);
                sp->write_state(outdir_ + "/tail_" + sp->name() + "_" + st + ".txt");
            }
    }
    Kokkos::fence();
}

// the plasma from slice k to slice k + 1: adaptive sub-slicing (pusher.max_cells_per_step), see step_fields
void Simulation::push_plasma(int kl, int k) {
    const Real dxi = box_.dxi;
    const int nsub = subslices(dxi);
    const Real h = dxi / nsub;
    for (int ss = 0; ss < nsub; ++ss) {
        if (ss > 0) {
            plasma_sources();
            combine_sources(kl, ss * h);
            solve_slice_fields();
        }
        for (auto& sp : species_)
            if (sp->mobile()) { sp->push(fld_, h); sp->decluster(h); }
        h_pend_ = h;   // distance to the next field solve (periodic box: <E_z> integration)
        for (int s : ei_proj_) species_[s]->eloss(ntg_, eit_, h, ei_discrete_, k, step_, ss);
    }
    nsub_step_ += nsub - 1;
}

void Simulation::plasma_sources() {
    zero_sources();
    for (auto& sp : species_)
        if (sp->mobile()) sp->deposit(src_, fld_);
    filter_plasma_sources();
}

// ---------------------------------------------------------------------------- <beam>.optimal_loading
// The witness is built slice by slice while the sweep passes through it (the idea of the SALAME algorithm of
// HiPACE++: S. Diederichs et al., Phys. Rev. Accel. Beams 23, 121301 (2020)). The current of slice k acts on the
// plasma electrons in the push from k to k + 1 and so on E_z at k + 1: the charge of slice k is chosen such that E_z
// at k + 1 has the wanted value, by default the one found at the head of the witness. The particles of the deck give
// the radial profile, the momenta and the range in xi; only their weights change, once, in the first step.
// E_z is that of the plasma. The beams' own contribution d(rho - J_z)/dxi ~ 1/gamma^2 is left out of the search.
void Simulation::add_load(int kl, double df) {
    auto a = bsrc, b = load_.src;
    const int nc = static_cast<int>(bsrc.extent(2));
    const Real c = df;
    Kokkos::parallel_for("load.add", Range(0, nodes()), KOKKOS_LAMBDA(int j) {
        for (int n = 0; n < nc; ++n) a(kl, j, n) += c * b(kl, j, n);
    });
}

double Simulation::load_line(int kl) const {
    auto b = load_.src;
    const View1D iV = grid_->d.inv_V;
    double s = 0;
    Kokkos::parallel_reduce("load.line", Range(0, nodes()), KOKKOS_LAMBDA(int j, double& a) {
        if (iV(j) > Real(0)) a += b(kl, j, B_JZ0) / iV(j);
    }, s);
    return s;
}

double Simulation::load_ez(int kl) {
    const View1D ez = fld_.t4;
    solver_->solve(OpKind::L0, src_.drho.a0, ez, View1D(), View1D(), -1.0);
    auto b = load_.src;
    const View1D iV = grid_->d.inv_V;
    double s = 0, e = 0;
    Kokkos::parallel_reduce("load.ez", Range(0, nodes()), KOKKOS_LAMBDA(int j, double& a, double& c) {
        if (!(iV(j) > Real(0))) return;
        const Real q = b(kl, j, B_JZ0) / iV(j);
        a += q;
        c += q * ez(j);
    }, s, e);
    return e / s;
}

void Simulation::load_slice(int kl) {
    Loading& L = load_;
    if (L.phase == 2) return;
    const int k = box_.k0 + kl;
    const double line = load_line(kl);
    if (line == 0) { if (L.phase == 1) L.phase = 2; return; }
    if (L.phase == 0) {
        // linear shape in xi: a first slice that is less than half filled stays empty
        if (!box_.ngp && kl + 1 < box_.nloc && std::abs(line) < 0.5 * std::abs(load_line(kl + 1))) return;
        plasma_sources();
        L.phase = 1;
        L.xi0 = xi_to_user(box_.xi_min + k * box_.dxi);
        L.ez0 = load_ez(kl);
    }
    if (k == box_.nxi - 1) { L.phase = 2; return; }   // nothing behind the last slice
    const double want = L.target(xi_to_user(box_.xi_min + (k + 1) * box_.dxi), L.xi0, L.ez0);
    const double tol = 1e-7 * std::max({std::abs(want), std::abs(L.ez0), 1e-6});

    L.state.resize(species_.size());
    for (size_t s = 0; s < species_.size(); ++s)
        if (species_[s]->mobile()) species_[s]->save(L.state[s]);
    Kokkos::View<Real**, Kokkos::LayoutRight, MemSpace> bp("load.bp", fld_.bp.c.extent(0), fld_.bp.c.extent(1));
    Kokkos::deep_copy(bp, fld_.bp.c);
    const double nsub0 = nsub_step_;
    const Real hp0 = h_pend_;
    double cur = 0;   // factor of the witness now in bsrc
    auto trial = [&](double f) {
        add_load(kl, f - cur);
        cur = f;
        plasma_sources();
        combine_sources(kl);
        solve_slice_fields();
        push_plasma(kl, k);
        plasma_sources();
        const double e = load_ez(kl);
        for (size_t s = 0; s < species_.size(); ++s)
            if (species_[s]->mobile()) species_[s]->restore(L.state[s]);
        Kokkos::deep_copy(fld_.bp.c, bp);
        nsub_step_ = nsub0;
        h_pend_ = hp0;
        return e;
    };
    double fa = 0, ea = trial(0), f = 0, e = ea;
    const double e0 = ea;
    if (std::abs(e0 - want) > tol) {
        double fb = L.line != 0 ? L.line / line : 1.0, eb = trial(fb);
        for (int it = 0; it < 12; ++it) {
            f = fb; e = eb;
            if (std::abs(eb - want) <= tol || eb == ea) break;
            double fn = fb + (want - eb) * (fb - fa) / (eb - ea);
            if (it == 0 && !(fn > 0)) { f = 0; e = e0; break; }   // the wanted field needs no charge here
            fn = std::min(std::max(fn, 0.01 * fb), 100 * fb);
            fa = fb; ea = eb;
            fb = fn; eb = trial(fb);
        }
        if (eb == ea && std::abs(eb - want) > tol) { f = 0; e = e0; }   // the slice does not act on the field
    }
    L.zeros = f > 0 ? 0 : L.zeros + 1;
    if (L.zeros >= 3) L.phase = 2;       // the field stays behind the wanted one without charge: end of the witness
    if (f > 0) L.line = f * line;
    L.f[kl] = f;
    L.rows.insert(L.rows.end(), {xi_to_user(box_.xi_min + k * box_.dxi), f, f * line, e, want});
    add_load(kl, f - cur);
}

void Simulation::finish_loading() {
    Loading& L = load_;
    const auto w = beams_[L.beam]->scale_slices(L.f);
    L.w0 += w[0];
    L.w1 += w[1];
    L.src = View3D();
    L.state.clear();
    if (box_.k0 + box_.nloc != box_.nxi) return;   // the last rank has the whole witness
    const std::string& name = beams_[L.beam]->name();
    while (L.rows.size() >= 5 && L.rows[L.rows.size() - 4] == 0) L.rows.resize(L.rows.size() - 5);
    if (L.rows.empty()) {
        std::cout << "WARNING: " << name << ".optimal_loading: no charge at the head of the beam (xi = " << L.xi0
                  << ", E_z = " << L.ez0 << ") brings the field behind it to the wanted value; the beam is empty now.\n"
                  << "         Put the head where the field grows towards the tail.\n";
        return;
    }
    double dev = 0;
    for (size_t i = 0; i < L.rows.size(); i += 5) dev = std::max(dev, std::abs(L.rows[i + 3] - L.rows[i + 4]));
    std::cout << "Beam '" << name << "': optimal loading from xi = " << L.rows[0] << " to " << L.rows[L.rows.size() - 5]
              << ": E_z at the head " << L.ez0 << ", largest deviation from the wanted field " << dev
              << ", charge = " << L.w1 / L.w0 << " x that of the deck\n";
    std::ofstream o(outdir_ + "/loading_" + name + ".txt");
    o << "# " << name << ".optimal_loading, first step: charge of the slices (weights of the particles times factor)\n"
      << "# xi factor charge_per_length Ez_one_slice_behind Ez_wanted;  charge_per_length in e n0 (c/omega_p)^2\n"
      << std::setprecision(12);
    for (size_t i = 0; i < L.rows.size(); i += 5)
        o << L.rows[i] << " " << L.rows[i + 1] << " " << L.rows[i + 2] << " " << L.rows[i + 3] << " " << L.rows[i + 4] << "\n";
}

void Simulation::Loading::pack(std::vector<double>& m) const {
    m.insert(m.end(), {double(phase), double(zeros), xi0, ez0, line, w0, w1, double(rows.size())});
    m.insert(m.end(), rows.begin(), rows.end());
}

void Simulation::Loading::unpack(const double* m, size_t& off) {
    phase = static_cast<int>(m[off]); zeros = static_cast<int>(m[off + 1]);
    xi0 = m[off + 2]; ez0 = m[off + 3]; line = m[off + 4]; w0 = m[off + 5]; w1 = m[off + 6];
    const size_t n = static_cast<size_t>(m[off + 7]);
    off += 8;
    rows.assign(m + off, m + off + n);
    off += n;
}

void Simulation::solve_slice_fields() {
    if (slab_) { solve_slice_fields_xyz(); return; }
    solver_->solve(OpKind::L0, src_.rhot.a0, fld_.psi.a0, View1D(), View1D(), -1.0);
    solver_->solve(OpKind::L0, src_.drho.a0, fld_.ez.a0, View1D(), View1D(), -1.0);
    if (periodic_) {
        // periodic planar box: the transverse equations fix psi and E_z only up to their means over x. The mean of
        // E_z follows from Ampere's law averaged over the period ((curl B)_z = dB_y/dx has zero mean):
        // d<E_z>/dxi = -<J_z> (internal xi = t - z), integrated with the trapezoid rule over the step h_pend_ since
        // the last solve; <psi> = int <E_z> dxi (E_z = dpsi/dxi). Without this the 1D (k_x = 0) wake would be lost.
        const Real jm = solver_->mean(src_.jz.a0);
        const Real h = h_pend_;
        const Real ez = ezm_ - h * Real(0.5) * (jzm_ + jm);
        psim_ += h * Real(0.5) * (ezm_ + ez);
        ezm_ = ez; jzm_ = jm; h_pend_ = 0;
        auto pe = fld_.ez.a0, pp = fld_.psi.a0;
        const Real em = ezm_, pm = psim_;
        Kokkos::parallel_for("periodic_mean", Range(0, grid_->N + 1), KOKKOS_LAMBDA(int j) { pe(j) += em; pp(j) += pm; });
    }
    for (int m = 1; m <= nm_; ++m) {   // L_m psi_m = -(rho - J_z)_m,  E_z,m = d psi_m / d xi
        solver_->solve_n(m, src_.rhot.re(m), fld_.psi.re(m), View1D(), -1.0);
        solver_->solve_n(m, src_.rhot.im(m), fld_.psi.im(m), View1D(), -1.0);
        solver_->solve_n(m, src_.drho.re(m), fld_.ez.re(m), View1D(), -1.0);
        solver_->solve_n(m, src_.drho.im(m), fld_.ez.im(m), View1D(), -1.0);
    }
    compute_wplus();
    compute_bz();
    for (auto& sp : species_)
        if (sp->mobile()) sp->deposit_S(fld_, src_.S);
    if (solver_->filter_on()) {
        const MVector& S = src_.S;
        solver_->filter(1, S.r1); solver_->filter(planar_ ? 0 : 1, S.i1);
        for (int m = 1; m <= nm_; ++m)
            for (int k : {1 - m, 1 + m}) {
                const int n = k < 0 ? -k : k;
                solver_->filter(n, S.re(k)); solver_->filter(n, S.im(k));
            }
    }
    solve_bplus(0);
}

// ---------------------------------------------------------------------------- geometry xyz (Slab.hpp)
void Simulation::background_xyz() {
    Kokkos::deep_copy(bgx_, 0.0);
    if (neutralize_) {
        for (auto& s : species_)
            if (s->mobile()) s->deposit_rho_xyz(bgx_);
        auto b = bgx_;
        Kokkos::parallel_for("neutralize_xyz", Range(0, nodes()), KOKKOS_LAMBDA(int n) { b(n, 0) = -b(n, 0); b(n, 1) = -b(n, 1); });
    }
    for (auto& s : species_)
        if (!s->mobile()) s->deposit_rho_xyz(bgx_);
}

void Simulation::combine_sources_xyz(int kl, Real ds) {
    const int KL = box_.nloc, k = kl;
    auto s = src_.s3; auto bg = bgx_; auto b = bsrc; auto gd = bguard;
    const Real idxi = Real(1) / box_.dxi;
    const bool ngp = box_.ngp;
    Kokkos::parallel_for("combine_xyz", Range(0, nodes()), KOKKOS_LAMBDA(int n) {
        auto dxi_b = [&](int c) {      // as in combine_sources
            if (ngp) return (b(k, n, c) - (k > 0 ? b(k - 1, n, c) : gd(n, c))) * idxi;
            if (KL == 1) return Real(0);
            if (k == 0) return (b(1, n, c) - b(0, n, c)) * idxi;
            if (k == KL - 1) return (b(KL - 1, n, c) - b(KL - 2, n, c)) * idxi;
            return Real(0.5) * (b(k + 1, n, c) - b(k - 1, n, c)) * idxi;
        };
        auto bv = [&](int c) { return ds != Real(0) ? b(k, n, c) + ds * dxi_b(c) : b(k, n, c); };
        s(n, S3_RT) += bg(n, 0) + bv(B_RT0);
        s(n, S3_DRT) += dxi_b(B_RT0);
        s(n, S3_JZ) += bv(B_JZ0);
        s(n, S3_JX) += bv(B_JP1R);
        s(n, S3_JY) += bv(B_JP1I);
        s(n, S3_RHO) += bg(n, 1) + bv(B_RHO0);
        if (bg(n, 1) > Real(0)) s(n, S3_NI) += bg(n, 1);
    });
}

void Simulation::solve_slice_fields_xyz() {
    slab_->solve_explicit(src_.s3, fld_.g3, psix_);
    for (auto& sp : species_)
        if (sp->mobile()) sp->deposit_S_xyz(fld_, src_);
    slab_->solve_b(src_.s3, fld_.g3);
}

// E+ = W+ - i B+:  E_x = W_x + B_y,  E_y = W_y - B_x
void Simulation::store_slice_xyz(int kl) {
    const int k = kl;
    auto F = fld; auto D = diag; auto g = fld_.g3; auto s = src_.s3; auto psi = psix_;
    Kokkos::parallel_for("store_xyz", Range(0, nodes()), KOKKOS_LAMBDA(int n) {
        F(k, n, F_EP1R) = g(n, G3_WX) + g(n, G3_BY);
        F(k, n, F_EP1I) = g(n, G3_WY) - g(n, G3_BX);
        F(k, n, F_BP1R) = g(n, G3_BX);
        F(k, n, F_BP1I) = g(n, G3_BY);
        F(k, n, F_EZ0) = g(n, G3_EZ);
        F(k, n, F_BZ0) = g(n, G3_BZ);
        D(k, n, D_PSI0) = psi(n);
        D(k, n, D_NE0) = s(n, S3_NE);
        D(k, n, D_NI0) = s(n, S3_NI);
    });
}

// plasma deposit only (beams and the background are added later in combine_sources; the background
// is filtered once per step). Linear and xi-independent, so E_z = d psi / d xi stays exact.
void Simulation::filter_plasma_sources() {
    if (!solver_->filter_on()) return;
    const SliceSources& s = src_;
    for (const MScalar* m : {&s.rhot, &s.drho, &s.jz, &s.chi, &s.rho, &s.ne, &s.ni}) {
        solver_->filter(0, m->a0);
        for (int q = 1; q <= nm_; ++q) { solver_->filter(q, m->re(q)); solver_->filter(q, m->im(q)); }
    }
    solver_->filter(1, s.jp.r1); solver_->filter(planar_ ? 0 : 1, s.jp.i1);
    for (int q = 1; q <= nm_; ++q)
        for (int k : {1 - q, 1 + q}) {
            const int n = k < 0 ? -k : k;
            solver_->filter(n, s.jp.re(k)); solver_->filter(n, s.jp.im(k));
        }
}

int Simulation::subslices(Real dxi) const {
    if (!(max_cells_ > 0)) return 1;
    Real c = 0;
    double hlast = 0;
    for (const auto& sp : species_)
        if (sp->mobile()) { c = std::max(c, sp->max_cells(dxi)); hlast = std::max(hlast, sp->last_step()); }
    int n = c <= max_cells_ ? 1 : static_cast<int>(std::ceil(c / max_cells_));
    // the step may at most double: at least ceil(dxi / (2 h_last)) sub-slices after finer steps
    if (hlast > 0) n = std::max(n, static_cast<int>(std::ceil(dxi / (2 * hlast) - 1e-9)));
    return std::min(substep_max_, n);
}

// message to the downstream rank for step n:
//   [mobile species states (incl. AB history positions)][B+ (2 (2 Ms + 1) M)][beam sources of the last local slice
//   (b_guard M)][beam particles]
std::vector<double> Simulation::make_message(int n) {
    std::vector<double> m;
    m.push_back(static_cast<double>(n));
    m.push_back(cur_dt_);
    m.push_back(cur_last_ ? 1.0 : 0.0);
    for (size_t b = 0; b < beams_.size(); ++b) {
        m.push_back(static_cast<double>(outbox_[b].size() / beams_[b]->ncomp()));
        m.insert(m.end(), outbox_[b].begin(), outbox_[b].end());
        outbox_[b].clear();
    }
    for (auto& sp : species_)
        if (sp->mobile()) sp->pack_state(m);
    if (slab_) {
        auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), slab_->b_modes());
        m.insert(m.end(), h.data(), h.data() + h.size());
    } else {   // B+ (all vector modes, row by row)
        auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), fld_.bp.c);
        m.insert(m.end(), h.data(), h.data() + h.size());
    }
    get_last_rhot(m);
    if (laser_) laser_->get_guard(m);
    if (periodic_) m.insert(m.end(), {double(ezm_), double(jzm_), double(psim_), double(h_pend_)});
    if (load_.on) load_.pack(m);
    return m;
}

// ---------------------------------------------------------------------------
// Output format (version 3; version 2 = QUARZ v1: xi = t - z, head first):
//   int32 version(=3), int32 M, int32 K, int32 m_max, float64 t, float64 r[M], float64 xi[K],
//   int32 ncomp, then ncomp x { char name[16], float64 data[K][M] }
// mode 0: psi ez er eth br bth bz ne ni rhob
// mode m >= 1 (if present): <name>_c, <name>_s for m = 1, <name>_c<m>, <name>_s<m> for m >= 2
//   (cos and sin amplitudes: f = f0 + sum_m f_cm cos(m th) + f_sm sin(m th); vectors in polar components)
std::shared_ptr<const FieldTable> Simulation::field_table(const OutputGroup* g) const {
    if (slab_) return field_table_xyz(g);
    auto T = std::make_shared<FieldTable>();
    T->KL = box_.nloc;
    T->M = grid_->N + 1;
    // host backends: no copy (the mirror is the array itself); GPU: one host copy
    T->F = Kokkos::create_mirror_view_and_copy(HostSpace(), fld);
    T->D = Kokkos::create_mirror_view_and_copy(HostSpace(), diag);
    T->B = Kokkos::create_mirror_view_and_copy(HostSpace(), bsrc);
    const FieldTable* t = T.get();   // the lambdas below are owned by *t
    auto add = [&](const std::string& name, std::function<double(int, int)> fun) {
        if (!g || g->wants(name)) T->comps.emplace_back(name, fun);
    };
    // W+ = E+ + i B+ ;  polar m=0: V_r0 = Re v1, V_th0 = Im v1
    add("psi", [t](int k, int j) { return t->D(k, j, D_PSI0); });
    add("ez", [t](int k, int j) { return t->F(k, j, F_EZ0); });
    add("er", [t](int k, int j) { return t->F(k, j, F_EP1R); });
    add("eth", [t](int k, int j) { return t->F(k, j, F_EP1I); });
    add("br", [t](int k, int j) { return t->F(k, j, F_BP1R); });
    add("bth", [t](int k, int j) { return t->F(k, j, F_BP1I); });
    add("bz", [t](int k, int j) { return t->F(k, j, F_BZ0); });
    add("ne", [t](int k, int j) { return t->D(k, j, D_NE0); });
    add("ni", [t](int k, int j) { return t->D(k, j, D_NI0); });
    add("rhob", [t](int k, int j) { return t->B(k, j, B_RHO0); });
    for (int m = 1; m <= nm_; ++m) {
        // scalars f_m (complex, f = f0 + 2 Re[f_m e^{i m th}]):  f_cm = 2 Re f_m,  f_sm = -2 Im f_m
        auto scalD = [&](const std::string& n, int cr, int ci) {
            add(mode_name(n, m, false), [t, cr](int k, int j) { return 2.0 * t->D(k, j, cr); });
            add(mode_name(n, m, true), [t, ci](int k, int j) { return -2.0 * t->D(k, j, ci); });
        };
        auto scalF = [&](const std::string& n, int cr, int ci) {
            add(mode_name(n, m, false), [t, cr](int k, int j) { return 2.0 * t->F(k, j, cr); });
            add(mode_name(n, m, true), [t, ci](int k, int j) { return -2.0 * t->F(k, j, ci); });
        };
        scalD("psi", d_psi(m, 0), d_psi(m, 1));
        scalF("ez", f_ez(m, 0), f_ez(m, 1));
        scalF("bz", f_bz(m, 0), f_bz(m, 1));
        scalD("ne", d_ne(m, 0), d_ne(m, 1));
        scalD("ni", d_ni(m, 0), d_ni(m, 1));
        {
            const int cr = b_rho(m, 0), ci = b_rho(m, 1);
            add(mode_name("rhob", m, false), [t, cr](int k, int j) { return 2.0 * t->B(k, j, cr); });
            add(mode_name("rhob", m, true), [t, ci](int k, int j) { return -2.0 * t->B(k, j, ci); });
        }
        // vectors: V_r + i V_th = V+ e^{-i th} = sum_k v_k e^{i(k-1) th};  with a = v_{1-m}, b = v_{1+m}:
        //   V_r,cm = Re a + Re b,  V_r,sm = Im a - Im b,  V_th,cm = Im a + Im b,  V_th,sm = Re b - Re a
        auto vec = [&](const std::string& nr, const std::string& nt, int c0r, int c0i, int c2r, int c2i) {
            add(mode_name(nr, m, false), [t, c0r, c2r](int k, int j) { return t->F(k, j, c0r) + t->F(k, j, c2r); });
            add(mode_name(nr, m, true), [t, c0i, c2i](int k, int j) { return t->F(k, j, c0i) - t->F(k, j, c2i); });
            add(mode_name(nt, m, false), [t, c0i, c2i](int k, int j) { return t->F(k, j, c0i) + t->F(k, j, c2i); });
            add(mode_name(nt, m, true), [t, c0r, c2r](int k, int j) { return t->F(k, j, c2r) - t->F(k, j, c0r); });
        };
        vec("er", "eth", f_ep(1 - m, 0), f_ep(1 - m, 1), f_ep(1 + m, 0), f_ep(1 + m, 1));
        vec("br", "bth", f_bp(1 - m, 0), f_bp(1 - m, 1), f_bp(1 + m, 0), f_bp(1 + m, 1));
    }
    for (size_t s = 0; s < ion_sp_.size(); ++s) {   // ion charge density z n of the ionizable species (m = 0)
        const int c = diag_base_ + static_cast<int>(s);
        add("nz_" + species_[ion_sp_[s]]->name(), [t, c](int k, int j) { return t->D(k, j, c); });
        for (int m = 1; m <= nm_; ++m) {
            add(mode_name("nz_" + species_[ion_sp_[s]]->name(), m, false), [](int, int) { return 0.0; });
            add(mode_name("nz_" + species_[ion_sp_[s]]->name(), m, true), [](int, int) { return 0.0; });
        }
    }
    if (laser_ && (!g || g->wants("a_re"))) {   // laser envelope: Re a^ and Im a^ as real fields with modes
        const auto& env = laser_->envelope();
        T->L = Kokkos::create_mirror_view_and_copy(HostSpace(), env);
        const int nl = laser_->modes();
        // a^ = sum_{m=-L..L} a_m e^{i m theta}:  Re a^ has the cos / sin amplitudes Re(a_m + a_-m), Im(a_-m - a_m);
        // Im a^: Im(a_m + a_-m), Re(a_m - a_-m)  (L = 0: comps 0, 1 = Re, Im of a^)
        add("a_re", [t, nl](int k, int j) { return t->L(k, j, 2 * nl); });
        add("a_im", [t, nl](int k, int j) { return t->L(k, j, 2 * nl + 1); });
        for (int m = 1; m <= nm_; ++m) {
            if (m > nl) {
                for (const char* n : {"a_re", "a_im"})
                    for (bool sn : {false, true}) add(mode_name(n, m, sn), [](int, int) { return 0.0; });
                continue;
            }
            const int p = 2 * (nl + m), q = 2 * (nl - m);   // comps of a_m and a_-m
            add(mode_name("a_re", m, false), [t, p, q](int k, int j) { return t->L(k, j, p) + t->L(k, j, q); });
            add(mode_name("a_re", m, true), [t, p, q](int k, int j) { return t->L(k, j, q + 1) - t->L(k, j, p + 1); });
            add(mode_name("a_im", m, false), [t, p, q](int k, int j) { return t->L(k, j, p + 1) + t->L(k, j, q + 1); });
            add(mode_name("a_im", m, true), [t, p, q](int k, int j) { return t->L(k, j, p) - t->L(k, j, q); });
        }
    }
    return T;
}

// geometry xyz: values on the planes. The stored fields are the gather planes and the densities the particle deposit;
// both are converted to the true values of the modes 0 .. grid.ky_modes (SlabSolver::output_kernel).
std::shared_ptr<const FieldTable> Simulation::field_table_xyz(const OutputGroup* g) const {
    auto T = std::make_shared<FieldTable>();
    const int KL = box_.nloc, Mx = grid_->N + 1, ny = grid_->ny;
    T->KL = KL;
    T->M = nodes();
    const auto cf = slab_->output_kernel(true), cd = slab_->output_kernel(false);
    auto convert = [&](const View3D& a, const std::vector<double>& c) {
        auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), a);
        FieldTable::HostView3D o("out.xyz", h.extent(0), h.extent(1), h.extent(2));
        const size_t row = static_cast<size_t>(Mx) * h.extent(2);
        Kokkos::parallel_for("out.convert", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, KL), [&](int k) {
            const Real* in = &h(k, 0, 0);
            Real* out = &o(k, 0, 0);
            for (int i = 0; i < ny; ++i)
                for (int l = 0; l < ny; ++l) {
                    const Real w = c[l];
                    const Real* s = in + row * ((i - l + ny) % ny);
                    Real* d = out + row * i;
                    for (size_t j = 0; j < row; ++j) d[j] += w * s[j];
                }
        });
        return o;
    };
    T->F = convert(fld, cf);
    T->D = convert(diag, cd);
    T->B = convert(bsrc, cd);
    {   // psi is stored with its true values
        auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), diag);
        for (int k = 0; k < KL; ++k)
            for (int n = 0; n < T->M; ++n) T->D(k, n, D_PSI0) = h(k, n, D_PSI0);
    }
    const FieldTable* t = T.get();
    auto add = [&](const std::string& name, std::function<double(int, int)> fun) {
        if (!g || g->wants(name)) T->comps.emplace_back(name, fun);
    };
    add("psi", [t](int k, int n) { return t->D(k, n, D_PSI0); });
    add("ez", [t](int k, int n) { return t->F(k, n, F_EZ0); });
    add("ex", [t](int k, int n) { return t->F(k, n, F_EP1R); });
    add("ey", [t](int k, int n) { return t->F(k, n, F_EP1I); });
    add("bx", [t](int k, int n) { return t->F(k, n, F_BP1R); });
    add("by", [t](int k, int n) { return t->F(k, n, F_BP1I); });
    add("bz", [t](int k, int n) { return t->F(k, n, F_BZ0); });
    add("ne", [t](int k, int n) { return t->D(k, n, D_NE0); });
    add("ni", [t](int k, int n) { return t->D(k, n, D_NI0); });
    add("rhob", [t](int k, int n) { return t->B(k, n, B_RHO0); });
    for (size_t s = 0; s < ion_sp_.size(); ++s) {   // ion charge density of every ionizable species
        const int c = diag_base_ + static_cast<int>(s);
        add("nz_" + species_[ion_sp_[s]]->name(), [t, c](int k, int n) { return t->D(k, n, c); });
    }
    if (laser_ && (!g || g->wants("a_re"))) {
        T->L = laser_->envelope_planes();
        add("a_re", [t](int k, int n) { return t->L(k, n, 0); });
        add("a_im", [t](int k, int n) { return t->L(k, n, 1); });
    }
    return T;
}

void Simulation::write_fields(const std::string& fn, const OutputGroup* g) const {
    // written: radial nodes 0..M-1 (r <= rmax of the group), slices k = 0, s, 2s, ... (s = xi_stride)
    const int M = g ? g->Mout : grid_->N + 1;
    const int s = g ? g->xi_stride : 1;
    const int K = (box_.nxi - 1) / s + 1;
    const auto T = field_table(g);
    const auto& out = T->comps;
    // layout: header | ncomp x { name[16], data[K][M] };  every rank writes its own rows
    const int KL0 = box_.nloc, k00 = box_.k0;
    std::vector<int> rows;   // local slices that are written
    for (int kl = 0; kl < KL0; ++kl)
        if ((k00 + kl) % s == 0) rows.push_back(kl);
    const int KL = static_cast<int>(rows.size());
    const int k0 = (k00 + s - 1) / s;   // output row of the first written local slice
    // geometry xyz (version 4): {4, M, K, Ny}, t, x[M], xi[K], y[Ny], ncomp, then data[K][Ny][M]
    const int Ny = slab_ ? grid_->ny : 1, Mx = grid_->N + 1;
    const long long hbytes = 4 * 4 + 8 + 8LL * M + 8LL * K + (slab_ ? 8LL * Ny : 0) + 4;
    const long long cbytes = 16 + 8LL * K * M * Ny;
    const long long total = hbytes + static_cast<long long>(out.size()) * cbytes;
    if (comm_.root()) {
        std::vector<char> h(static_cast<size_t>(hbytes));
        char* p = h.data();
        const int32_t hdr[4] = {slab_ ? 4 : 3, M, K, slab_ ? Ny : nm_};   // version 3: xi = z - t, head last; m_max (0, 1: as QUARZ 2.0)
        std::memcpy(p, hdr, sizeof(hdr)); p += sizeof(hdr);
        std::memcpy(p, &t_, 8); p += 8;
        std::memcpy(p, grid_->r.data(), 8 * static_cast<size_t>(M)); p += 8 * static_cast<size_t>(M);
        // xi axis in the user convention, increasing (the head of the box is the last row)
        for (int k = 0; k < K; ++k) { const double x = xi_to_user(box_.xi_min + (K - 1 - k) * s * box_.dxi); std::memcpy(p, &x, 8); p += 8; }
        if (slab_) for (int i = 0; i < Ny; ++i) { const double y = grid_->y(i); std::memcpy(p, &y, 8); p += 8; }
        const int32_t nc = static_cast<int32_t>(out.size());
        std::memcpy(p, &nc, 4);
        Comm::write_at(fn, 0, h.data(), h.size(), total);
        for (size_t c = 0; c < out.size(); ++c) {
            char name[16];
            std::memset(name, 0, sizeof(name));
            std::strncpy(name, out[c].first.c_str(), 15);
            Comm::write_at(fn, hbytes + static_cast<long long>(c) * cbytes, name, 16);
        }
    }
    // written slice k (internal order, head first) is file row K-1-k: this rank's rows form the block
    // starting at row K-k0-KL, in reverse order
    const size_t MN = static_cast<size_t>(M) * Ny;   // values per slice
    std::vector<double> v(static_cast<size_t>(KL) * MN);
    const int row0 = K - k0 - KL;
    for (size_t c = 0; c < out.size(); ++c) {
        for (int k = 0; k < KL; ++k)
            for (int i = 0; i < Ny; ++i)
                for (int j = 0; j < M; ++j) v[static_cast<size_t>(KL - 1 - k) * MN + static_cast<size_t>(i) * M + j] = out[c].second(rows[k], i * Mx + j);
        if (KL > 0) Comm::write_at(fn, hbytes + static_cast<long long>(c) * cbytes + 16 + 8LL * static_cast<long long>(MN) * row0, v.data(), 8 * v.size());
    }
}

void Simulation::write_axis(const std::string& fn) const {
    // fixed-width text so that every rank can write its own lines at the right offset
    const int K = box_.nxi, k0 = box_.k0, KL = box_.nloc;
    auto F = Kokkos::create_mirror_view_and_copy(HostSpace(), fld);
    auto D = Kokkos::create_mirror_view_and_copy(HostSpace(), diag);
    auto B = Kokkos::create_mirror_view_and_copy(HostSpace(), bsrc);
    const double r1 = grid_->r[1];
    const int ncol = m1_ ? 8 : 6;
    const int lw = 18 * ncol;            // "%+.10e " = 18 characters per column, last blank -> '\n'
    const int hw = 256;
    if (comm_.root()) {
        std::string h = "# t = " + std::to_string(t_);
        h.resize(hw / 2 - 1, ' ');
        h += '\n';
        std::string h2 = slab_ ? "# xi  Ez(0)  psi(0)  ne(0)  rho_beam(0)  d(Ex-By)/dx|0   [xyz, x = 0, plane y = " + std::to_string(grid_->y(grid_->ny / 2)) + "]"
                       : grid_->planar ? "# xi  Ez(0)  psi(0)  ne(0)  rho_beam(0)  d(Ex-By)/dx|0   [planar, x = 0]"
                                       : "# xi  Ez(0)  psi(0)  ne(0)  rho_beam(0)  (Er-Bth)/r|r1";
        if (m1_) h2 += "  Wx(0)  Wy(0)  [W = E_perp + z x B_perp on the axis, from m=1]";
        h2.resize(hw / 2 - 1, ' ');
        h2 += '\n';
        h += h2;
        Comm::write_at(fn, 0, h.data(), h.size(), hw + static_cast<long long>(lw) * K);
    }
    std::vector<double> cf, cd;
    if (slab_) { cf = slab_->output_kernel(true); cd = slab_->output_kernel(false); }
    std::string buf;
    buf.reserve(static_cast<size_t>(lw) * KL);
    char cell[32];
    for (int k = KL - 1; k >= 0; --k) {   // increasing user xi: the head of the box is the last line
        // planar: the node x = 0 (the middle of a wall / periodic box); slope column dW_x/dx between it and the next node
        const int a = grid_->axis;
        double v[8] = {xi_to_user(box_.xi_min + (k0 + k) * box_.dxi), F(k, a, F_EZ0), D(k, a, D_PSI0), D(k, a, D_NE0),
                       B(k, a, B_RHO0), (F(k, a + 1, F_EP1R) - F(k, a + 1, F_BP1I)) / r1, 0, 0};
        if (slab_) {   // true values in the plane next to y = 0 (SlabSolver::output_kernel)
            const int Mx = grid_->N + 1, ny = grid_->ny, i0 = ny / 2;
            v[1] = v[3] = v[4] = v[5] = 0;
            v[2] = D(k, i0 * Mx + a, D_PSI0);
            for (int l = 0; l < ny; ++l) {
                const int n = ((i0 - l + ny) % ny) * Mx + a;
                v[1] += cf[l] * F(k, n, F_EZ0);
                v[3] += cd[l] * D(k, n, D_NE0);
                v[4] += cd[l] * B(k, n, B_RHO0);
                v[5] += cf[l] * ((F(k, n + 1, F_EP1R) - F(k, n + 1, F_BP1I)) - (F(k, n, F_EP1R) - F(k, n, F_BP1I))) /
                        (grid_->r[a + 1] - grid_->r[a]);
            }
        } else if (grid_->planar)
            v[5] = ((F(k, a + 1, F_EP1R) - F(k, a + 1, F_BP1I)) - (F(k, a, F_EP1R) - F(k, a, F_BP1I))) /
                   (grid_->r[a + 1] - grid_->r[a]);
        if (m1_) { v[6] = F(k, 0, F_EP0R) - F(k, 0, F_BP0I); v[7] = F(k, 0, F_EP0I) + F(k, 0, F_BP0R); }
        for (int c = 0; c < ncol; ++c) {
            std::snprintf(cell, sizeof(cell), "%+.10e%c", v[c], c == ncol - 1 ? '\n' : ' ');
            buf += cell;
        }
    }
    Comm::write_at(fn, hw + static_cast<long long>(lw) * (K - k0 - KL), buf.data(), buf.size());
}

// plasma particles that reached the quasi-static limit in this sweep become beam particles:
// state of the slice where the limit was reached, weight = plasma weight (particles per unit
// length) x the time this step represents; with modes = 0 at a random azimuth (nphi copies)
void Simulation::convert_trapped(int n) {
    trapped_step_ = 0;
    const double dtw = have_prev_ ? 0.5 * (dt_prev_ + cur_dt_) : cur_dt_;
    const double dtp = have_prev_ ? dt_prev_ : cur_dt_;
    for (size_t s = 0; s < species_.size(); ++s) {
        if (trap_beam_[s] < 0) continue;
        std::vector<double> rec;
        const int nt = species_[s]->collect_trapped(rec);
        if (nt == 0) continue;
        trapped_step_ += nt;
        const int nphi = species_[s]->trap_nphi();
        std::vector<double> p;
        p.reserve(static_cast<size_t>(7 * nt * nphi));
        for (int i = 0; i < nt; ++i) {
            const double* r = &rec[7 * static_cast<size_t>(i)];
            const double xi = xi_head_ + r[5], w = r[6] * dtw / nphi;
            if (m1_ || grid_->planar) { p.insert(p.end(), {r[0], r[1], r[2], r[3], r[4], xi, w * nphi}); continue; }
            // random azimuth from a hash of the state (independent of the particle index and the rank)
            union { double d; uint64_t u; } b0{r[0]}, b1{r[1]}, b2{r[2]}, b3{r[3]}, b4{r[4]}, b5{xi};
            const uint64_t key = ion_mix(0x7a3dULL ^ ion_mix(static_cast<uint64_t>(n) + 1000003ULL * (s + 1)));
            const uint64_t id = ion_mix(b0.u ^ ion_mix(b1.u ^ ion_mix(b2.u ^ ion_mix(b3.u ^ ion_mix(b4.u ^ ion_mix(b5.u))))));
            const double ph0 = 2 * PI * ion_rand(key, id, 0);
            for (int j = 0; j < nphi; ++j) {
                const double ph = ph0 + 2 * PI * j / nphi, c = std::cos(ph), sn = std::sin(ph);
                p.insert(p.end(), {c * r[0] - sn * r[1], sn * r[0] + c * r[1], c * r[2] - sn * r[3], sn * r[2] + c * r[3],
                                   r[4], xi, w});
            }
        }
        beams_[trap_beam_[s]]->add_new(p, fld, static_cast<Real>(dtp), laser_ ? laser_->ponderomotive() : View3D());
    }
}

void Simulation::write_beam_output(int n) {
    const bool par = comm_.size() > 1;
    const std::string rk = ".part" + std::to_string(comm_.rank());
    char step[16];
    std::snprintf(step, sizeof(step), "%06d", n);
    for (const auto& b : beams_) {
        const auto S = b->sums();
        if (!par) {
            const BeamDiag d = b->from_sums(S, t_);
            beamlog_ << b->name() << " " << n << " " << std::setprecision(10) << d.t << " " << d.alive << " "
                     << d.npart << " " << d.charge << " " << d.gamma_mean << " " << d.gamma_rms << " " << d.xi_mean
                     << " " << d.xi_rms << " " << d.r_rms << " " << d.emit_nx << " " << d.x_mean << " " << d.y_mean
                     << " " << d.emit_ny << " " << d.sigma_x << " " << d.sigma_y << "\n";
        } else {
            beamlog_ << b->name() << " " << n << " " << std::setprecision(17) << t_;
            for (double x : S) beamlog_ << " " << x;
            beamlog_ << "\n";
        }
        if (b->spin()) {
            const auto P4 = b->spin_sums();
            if (!par) {
                const double w = P4[0] > 0 ? P4[0] : 1;
                const double mx = P4[1] / w, my = P4[2] / w, mz = P4[3] / w;
                spinlog_ << b->name() << " " << n << " " << std::setprecision(10) << t_ << " " << std::setprecision(15)
                         << mx << " " << my << " " << mz << " " << std::sqrt(mx * mx + my * my + mz * mz) << "\n";
            } else {
                spinlog_ << b->name() << " " << n << " " << std::setprecision(17) << t_;
                for (double x : P4) spinlog_ << " " << x;
                spinlog_ << "\n";
            }
        }
        if (slice_bins_ > 0 && out_every_ > 0 && n % out_every_ == 0) {
            const auto ss = b->slice_sums(slice_lo_, slice_hi_, slice_bins_);
            const std::string fn = outdir_ + "/slices_" + b->name() + "_" + step + ".txt";
            if (!par) Beam::write_slices_file(fn, t_, b->charge(), slice_lo_, slice_hi_, slice_bins_, ss);
            else {
                std::ofstream o(fn + rk, std::ios::binary);
                o.write(reinterpret_cast<const char*>(&t_), 8);
                o.write(reinterpret_cast<const char*>(ss.data()), 8 * ss.size());
            }
        }
    }
    beamlog_.flush();
    if (decaylog_.is_open()) decaylog_.flush();
    if (spinlog_.is_open()) spinlog_.flush();
}

// combine the per-rank partial outputs of a parallel run (rank 0, after the run)
void Simulation::merge_partial_outputs() {
    const int P = comm_.size();
    namespace fs = std::filesystem;
    // laser.txt: sums over the ranks of every step
    if (laser_) {
        const size_t ns = static_cast<size_t>(laser_->log_size());
        std::map<int, std::pair<double, std::vector<double>>> acc;
        for (int r = 0; r < P; ++r) {
            const std::string fn = outdir_ + "/laser.part" + std::to_string(r);
            std::ifstream in(fn);
            int n;
            double t;
            std::vector<double> S(ns);
            while (in >> n >> t) {
                for (size_t i = 0; i < ns; ++i) in >> S[i];
                if (!in) break;
                auto it = acc.find(n);
                if (it == acc.end()) { acc[n] = {t, S}; continue; }
                auto& A = it->second.second;
                for (size_t i = 0; i < ns; ++i) A[i] = (i == 3) ? std::max(A[i], S[i]) : A[i] + S[i];
            }
            in.close();
            fs::remove(fn);
        }
        const bool hdr = !restarted_ || !fs::exists(outdir_ + "/laser.txt");
        std::ofstream o(outdir_ + "/laser.txt", restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr) o << "# step t a_max w_rms xi_centroid L_rms energy (int |a|^2 dV)" << (ns > 5 ? (slab_ ? " y_centroid w_y_rms" : " x_centroid y_centroid") : "") << "\n";
        for (const auto& e : acc) {
            const auto& S = e.second.second;
            const double E = S[0] > 0 ? S[0] : 1;
            const double xc = S[1] / E, L = std::sqrt(std::max(0.0, S[4] / E - xc * xc)), w = std::sqrt((grid_->planar ? 4 : 2) * S[2] / E);   // planar: <x^2> = w^2/4
            o << e.first << " " << std::setprecision(10) << e.second.first << " " << S[3] << " " << w << " " << xc << " "
              << L << " " << S[0];
            if (ns > 5) o << " " << S[5] / E << " " << (slab_ ? 2 * std::sqrt(std::max(0.0, S[6] / E - S[5] / E * S[5] / E)) : S[6] / E);
            o << "\n";
        }
    }
    // ionization.txt: sums over the ranks
    if (!ion_sp_.empty()) {
        const size_t ns = ion_sp_.size();
        std::map<int, std::pair<double, std::vector<std::array<double, 4>>>> acc;
        for (int r = 0; r < P; ++r) {
            const std::string fn = outdir_ + "/ionization.part" + std::to_string(r);
            std::ifstream in(fn);
            int n;
            double t;
            while (in >> n >> t) {
                std::vector<std::array<double, 4>> A(ns);
                for (auto& a : A) for (double& x : a) in >> x;
                auto it = acc.find(n);
                if (it == acc.end()) { acc[n] = {t, A}; continue; }
                for (size_t s = 0; s < ns; ++s) for (int c = 0; c < 4; ++c) it->second.second[s][c] += A[s][c];
            }
            in.close();
            fs::remove(fn);
        }
        const bool hdr = !restarted_ || !fs::exists(outdir_ + "/ionization.txt");
        std::ofstream o(outdir_ + "/ionization.txt", restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr) {
            o << "# step t";
            for (int i : ion_sp_) {
                const std::string& nm = species_[i]->name();
                o << "  " << nm << ":born_weight " << nm << ":born_per_m " << nm << ":born_p2 " << nm << ":z_tail";
            }
            o << ION_LOG_NOTE;
        }
        const double n0 = cfg_.get_double("units.n0_cm3") * 1e6;
        const double kpi = 2.99792458e8 / (5.64146e4 * std::sqrt(n0 * 1e-6));
        for (const auto& e : acc) ion_line(o, e.first, e.second.first, e.second.second, n0 * kpi * kpi);
    }
    // beams.txt: sum the partial moments of every (beam, step)
    {
        std::map<std::pair<std::string, int>, std::pair<double, std::array<double, 17>>> acc;
        std::vector<std::pair<std::string, int>> order;
        for (int r = 0; r < P; ++r) {
            std::ifstream in(outdir_ + "/beams.part" + std::to_string(r));
            std::string name;
            int n;
            double t;
            while (in >> name >> n >> t) {
                std::array<double, 17> S;
                for (auto& x : S) in >> x;
                auto key = std::make_pair(name, n);
                auto it = acc.find(key);
                if (it == acc.end()) { acc[key] = {t, S}; order.push_back(key); }
                else for (int c = 0; c < 17; ++c) it->second.second[c] += S[c];
            }
            fs::remove(outdir_ + "/beams.part" + std::to_string(r));
        }
        // by step, then in the order of the beams (as the serial log)
        std::map<std::string, int> bidx;
        for (size_t b = 0; b < beams_.size(); ++b) bidx[beams_[b]->name()] = static_cast<int>(b);
        std::sort(order.begin(), order.end(), [&bidx](const auto& a, const auto& b) {
            return a.second != b.second ? a.second < b.second : bidx[a.first] < bidx[b.first]; });
        const bool hdr = !restarted_ || !fs::exists(outdir_ + "/beams.txt");
        std::ofstream o(outdir_ + "/beams.txt", restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr)
            o << "# beam step t alive npart charge gamma_mean gamma_rms xi_mean xi_rms r_rms emit_nx"
                 " x_mean y_mean emit_ny sigma_x sigma_y\n";
        std::map<std::string, const Beam*> beam;
        for (const auto& b : beams_) beam[b->name()] = b.get();
        for (const auto& key : order) {
            const auto& e = acc[key];
            const BeamDiag d = beam[key.first]->from_sums(e.second, e.first);
            o << key.first << " " << key.second << " " << std::setprecision(10) << d.t << " " << d.alive << " "
              << d.npart << " " << d.charge << " " << d.gamma_mean << " " << d.gamma_rms << " " << d.xi_mean << " "
              << d.xi_rms << " " << d.r_rms << " " << d.emit_nx << " " << d.x_mean << " " << d.y_mean << " "
              << d.emit_ny << " " << d.sigma_x << " " << d.sigma_y << "\n";
        }
    }
    // decays.txt: sums over the ranks
    if (fs::exists(outdir_ + "/decays.part0")) {
        std::map<std::pair<int, int>, std::pair<double, std::array<double, 8>>> acc;   // (step, beam) -> t, sums
        std::map<std::string, int> bidx;
        for (size_t b = 0; b < beams_.size(); ++b) bidx[beams_[b]->name()] = static_cast<int>(b);
        for (int r = 0; r < P; ++r) {
            std::ifstream in(outdir_ + "/decays.part" + std::to_string(r));
            std::string name;
            int n;
            double t;
            while (in >> name >> n >> t) {
                std::array<double, 8> S;
                for (auto& x : S) in >> x;
                const auto key = std::make_pair(n, bidx[name]);
                auto it = acc.find(key);
                if (it == acc.end()) acc[key] = {t, S};
                else for (int c = 0; c < 8; ++c) it->second.second[c] += S[c];
            }
            fs::remove(outdir_ + "/decays.part" + std::to_string(r));
        }
        const bool hdr = !restarted_ || !fs::exists(outdir_ + "/decays.txt");
        std::ofstream o(outdir_ + "/decays.txt", restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr) o << kDecayHeader;
        for (const auto& e : acc) {
            o << beams_[e.first.second]->name() << " " << e.first.first << " " << std::setprecision(17) << e.second.first;
            for (double x : e.second.second) o << " " << x;
            o << "\n";
        }
    }
    // spin.txt: sum the partial spin sums
    if (fs::exists(outdir_ + "/spin.part0")) {
        std::map<std::pair<std::string, int>, std::pair<double, std::array<double, 4>>> acc;
        for (int r = 0; r < P; ++r) {
            std::ifstream in(outdir_ + "/spin.part" + std::to_string(r));
            std::string name;
            int n;
            double t;
            while (in >> name >> n >> t) {
                std::array<double, 4> S;
                for (auto& x : S) in >> x;
                auto key = std::make_pair(name, n);
                auto it = acc.find(key);
                if (it == acc.end()) acc[key] = {t, S};
                else for (int c = 0; c < 4; ++c) it->second.second[c] += S[c];
            }
            fs::remove(outdir_ + "/spin.part" + std::to_string(r));
        }
        std::vector<std::pair<std::string, int>> order;
        for (const auto& e : acc) order.push_back(e.first);
        // by step, then in the order of the beams (as the serial log)
        std::map<std::string, int> bidx;
        for (size_t b = 0; b < beams_.size(); ++b) bidx[beams_[b]->name()] = static_cast<int>(b);
        std::sort(order.begin(), order.end(), [&bidx](const auto& a, const auto& b) {
            return a.second != b.second ? a.second < b.second : bidx[a.first] < bidx[b.first]; });
        const bool hdr = !restarted_ || !fs::exists(outdir_ + "/spin.txt");
        std::ofstream o(outdir_ + "/spin.txt", restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr) o << "# beam step t <s_x> <s_y> <s_z> P = |<s>| (weighted means over live particles)\n";
        for (const auto& key : order) {
            const auto& e = acc[key];
            const double w = e.second[0] > 0 ? e.second[0] : 1;
            const double mx = e.second[1] / w, my = e.second[2] / w, mz = e.second[3] / w;
            o << key.first << " " << key.second << " " << std::setprecision(10) << e.first << " " << std::setprecision(15)
              << mx << " " << my << " " << mz << " " << std::sqrt(mx * mx + my * my + mz * mz) << "\n";
        }
    }
    // slices and particle dumps (main output directory and the diagnostic groups)
    std::vector<std::string> dirs;
    for (const auto& g : groups_)
        if (std::find(dirs.begin(), dirs.end(), g.dir) == dirs.end()) dirs.push_back(g.dir);
    for (const auto& d : dirs)
    for (const auto& entry : fs::directory_iterator(d)) {
        const std::string fn = entry.path().string();
        if (fn.size() < 7 || fn.substr(fn.size() - 6) != ".part0") continue;
        const std::string base = fn.substr(0, fn.size() - 6);
        const std::string leaf = entry.path().filename().string();
        if (leaf.rfind("slices_", 0) == 0) {
            std::vector<double> sum;
            double t = 0;
            for (int r = 0; r < P; ++r) {
                std::ifstream in(base + ".part" + std::to_string(r), std::ios::binary);
                in.seekg(0, std::ios::end);
                const size_t nb = static_cast<size_t>(in.tellg());
                in.seekg(0);
                std::vector<double> v(nb / 8);
                in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(nb));
                t = v[0];
                if (sum.empty()) sum.assign(v.begin() + 1, v.end());
                else for (size_t i = 1; i < v.size(); ++i) sum[i - 1] += v[i];
                fs::remove(base + ".part" + std::to_string(r));
            }
            std::string bname = leaf.substr(7);
            bname = bname.substr(0, bname.rfind('_'));
            Real q = -1;
            for (const auto& b : beams_) if (b->name() == bname) q = b->charge();
            Beam::write_slices_file(base, t, q, slice_lo_, slice_hi_, slice_bins_, sum);
        } else if (leaf.rfind("beam_", 0) == 0) {
            std::string bname = leaf.substr(5);
            bname = bname.substr(0, bname.rfind('_'));
            size_t nc = 7;
            for (const auto& b : beams_) if (b->name() == bname) nc = static_cast<size_t>(b->ncomp_out());
            std::vector<double> all;
            for (int r = 0; r < P; ++r) {
                std::ifstream in(base + ".part" + std::to_string(r), std::ios::binary);
                int64_t n = 0;
                in.seekg(16);   // header: magic[8], version, columns (as nc), n
                in.read(reinterpret_cast<char*>(&n), 8);
                std::vector<double> v(nc * static_cast<size_t>(n));
                in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(8 * v.size()));
                all.insert(all.end(), v.begin(), v.end());
                fs::remove(base + ".part" + std::to_string(r));
            }
            std::ofstream o(base, std::ios::binary);
            Beam::write_dump_header(o, static_cast<int>(nc), static_cast<long long>(all.size() / nc));
            o.write(reinterpret_cast<const char*>(all.data()), static_cast<std::streamsize>(8 * all.size()));
        }
    }
}

void Simulation::write_laser_diag(int n) {
    const auto S = laser_->sums();
    if (comm_.size() == 1) {
        const double e = S[0] > 0 ? S[0] : 1;
        const double xc = S[1] / e, L = std::sqrt(std::max(0.0, S[4] / e - xc * xc)), w = std::sqrt((grid_->planar ? 4 : 2) * S[2] / e);   // planar: <x^2> = w^2/4
        laserlog_ << n << " " << std::setprecision(10) << t_ << " " << S[3] << " " << w << " " << xc << " " << L << " "
                  << S[0];
        if (S.size() > 5) laserlog_ << " " << S[5] / e << " " << (slab_ ? 2 * std::sqrt(std::max(0.0, S[6] / e - S[5] / e * S[5] / e)) : S[6] / e);
        laserlog_ << "\n";
    } else {
        laserlog_ << n << " " << std::setprecision(17) << t_;
        for (double x : S) laserlog_ << " " << x;
        laserlog_ << "\n";
    }
    laserlog_.flush();
}

void Simulation::write_ion_diag(int n) {
    if (comm_.size() == 1) {
        const double n0 = cfg_.get_double("units.n0_cm3") * 1e6;                 // m^-3
        const double kpi = 2.99792458e8 / (5.64146e4 * std::sqrt(n0 * 1e-6));    // c/omega_p, m
        ion_line(ionlog_, n, t_, ion_acc_, n0 * kpi * kpi);
    } else {
        ionlog_ << n << " " << std::setprecision(17) << t_;
        for (const auto& a : ion_acc_) for (double x : a) ionlog_ << " " << x;
        ionlog_ << "\n";
    }
    ionlog_.flush();
    // <species>.ionization.born_dump: the electrons born in this sweep (a debugging / validation aid;
    // one file per step and rank, not merged)
    for (int s : ion_sp_) {
        auto& rec = species_[s]->born_records();
        if (!species_[s]->ion_info().born_dump) continue;
        char st[16];
        std::snprintf(st, sizeof(st), "%06d", n);
        std::string fn = outdir_ + "/born_" + species_[s]->name() + "_" + st + ".txt";
        if (comm_.size() > 1) fn += ".part" + std::to_string(comm_.rank());
        std::ofstream o(fn);
        o << "# slice x y px py Delta w impact_born (electrons born in the sweep of step " << n << ")\n"
          << std::setprecision(17);
        for (size_t i = 0; i + 8 <= rec.size(); i += 8) {
            o << static_cast<long>(rec[i]);
            for (int c = 1; c < 7; ++c) o << " " << rec[i + c];
            o << " " << static_cast<int>(rec[i + 7]) << "\n";
        }
        rec.clear();
    }
}

// plasma.declustering: max |D| / h of every declustering species per slice of the sweep (one file per step and rank)
void Simulation::write_decl_diag(int n) {
    if (decl_any_ && !decl_rec_.empty()) {
        char st[16];
        std::snprintf(st, sizeof(st), "%06d", n);
        std::string fn = outdir_ + "/declust_" + st + ".txt";
        if (comm_.size() > 1) fn += ".part" + std::to_string(comm_.rank());
        std::ofstream o(fn);
        o << "# xi";
        for (auto& sp : species_) if (sp->declustering()) o << "  " << sp->name() << ":max|D|/h " << sp->name() << ":newton";
        o << "   (noise displacement of the loaded rings after the push of the slice, step " << n << ")\n"
          << std::setprecision(8);
        const size_t nc = 1 + 2 * static_cast<size_t>(decl_n_);
        for (size_t i = 0; i + nc <= decl_rec_.size(); i += nc) {
            o << xi_to_user(box_.xi_min + decl_rec_[i] * box_.dxi);
            for (size_t c = 1; c < nc; ++c) o << " " << decl_rec_[i + c];
            o << "\n";
        }
        decl_rec_.clear();
    }
}

void Simulation::run() {
    Kokkos::Timer total;
    const int P = comm_.size(), rank = comm_.rank();
    if (start_step_ > nsteps_ && comm_.root())
        std::cout << "restart at step " << start_step_ << " > time.steps = " << nsteps_ << ": nothing to do\n";
    int n_last = start_step_ - 1;
    for (int n = start_step_; n <= nsteps_; ++n) {
        Kokkos::Timer timer;
        if (rank == 0) cur_dt_ = choose_dt(n, cur_last_);
        // ---- message from the upstream rank: beam particles, plasma state, B+, guard
        std::vector<double> msg;
        size_t off = 0;
        if (rank > 0) {
            msg = comm_.recv(rank - 1, n % 30000);
            if (static_cast<int>(msg[0]) != n) throw std::runtime_error("pipeline message out of order");
            cur_dt_ = msg[1];
            cur_last_ = msg[2] != 0;
            off = 3;
            for (auto& b : beams_) {
                const size_t np = static_cast<size_t>(msg[off]);
                ++off;
                b->append(msg.data() + off, np);
                off += static_cast<size_t>(b->ncomp()) * np;
            }
        }
        step_ = n;
        step_fields(msg, off);
        if (bwf_) write_boundary(n);
        convert_trapped(n);
        const double tf = timer.seconds();
        if (rank < P - 1) comm_.isend(rank + 1, n % 30000, make_message(n));

        long lost = 0;
        for (auto& s : species_) if (s->mobile()) { lost += s->lost_count(); s->reset_lost(); }
        const long trapped = trapped_step_;
        lost -= trapped;
        const double nsub = nsub_step_;
        nsub_step_ = 0;
        lost_total_ += lost;

        write_beam_output(n);
        write_energy_diag(n);
        write_extrema(n);
        if (laser_) write_laser_diag(n);
        if (!ion_sp_.empty()) write_ion_diag(n);
        write_decl_diag(n);
        write_group_outputs(n);

        if (comm_.root()) {
            std::cout << "step " << std::setw(6) << n << "  t = " << std::setw(10) << t_;
            if (adaptive_ && !cur_last_) std::cout << "  dt = " << std::setw(10) << cur_dt_;
            std::cout << "   sweep " << std::fixed << std::setprecision(3) << tf << " s" << std::defaultfloat;
            if (P > 1) std::cout << " (rank 0 of " << P << ", pipelined)";
            if (lost) std::cout << "   (" << lost << " plasma particles removed as trapped)";
            if (trapped) std::cout << "   (" << trapped << " trapped plasma particles -> beam)";
            if (nsub > 0) std::cout << "   (" << static_cast<long>(nsub) << " extra sub-slices)";
            if (slab_) {
                const auto s = slab_->take_stats();
                std::cout << "   CG " << (s.solves ? double(s.iterations) / s.solves : 0.0) << " it. (max " << s.worst << ")";
                if (s.unconverged) std::cout << ", " << s.unconverged << " solves above solver.tolerance (largest residual " << s.residual << ")";
                if (laser_) {
                    const auto q = laser_->take_stats();
                    std::cout << ", laser " << (q.solves ? double(q.iterations) / q.solves : 0.0) << " (max " << q.worst << ")";
                    if (q.unconverged) std::cout << ", " << q.unconverged << " not converged (" << q.residual << ")";
                }
            }
            std::cout << std::endl;
        } else if (lost || trapped) {
            std::cout << "rank " << rank << " step " << n << ": ";
            if (lost) std::cout << lost << " plasma particles removed as trapped ";
            if (trapped) std::cout << trapped << " trapped plasma particles -> beam";
            std::cout << std::endl;
        }

        if (adaptive_ && comm_.root() && !cur_last_)
            dtlog_ << n << " " << std::setprecision(12) << t_ << " " << cur_dt_ << " " << last_gamma_ << " " << last_dens_ << std::endl;

        // the last step pushes the beams only for a final checkpoint (the state of step n + 1)
        const bool last = cur_last_;
        const bool chk = (chk_every_ > 0 && (n + 1) % chk_every_ == 0 && !last) || (last && chk_at_end_);
        if (!have_prev_) { dt_prev_ = cur_dt_; have_prev_ = true; }
        if (!last || chk) {
            const Real dkick = Real(0.5) * (dt_prev_ + cur_dt_), ddrift = cur_dt_;
            if (any_sub_) {   // density for the betatron frequency: that of the adaptive time step
                const double zh = zstep_ ? double(t_) : t_ - xi_head_;
                const double dens = plasma_density_max(zh, zh + cur_dt_);
                for (auto& b : beams_) {
                    b->set_substep_density(dens);
                    b->set_previous_fields(have_fprev_ ? fprev_ : View3D(), dt_prev_);
                }
            }
            std::vector<std::vector<double>> born(beams_.size());   // decay products of this step, per daughter beam
            std::vector<std::array<double, 6>> sec(beams_.size(), std::array<double, 6>{});   // decays of daughters in their birth step
            for (size_t b = 0; b < beams_.size(); ++b) {
                beams_[b]->keep_weights();
                beams_[b]->push(fld, dkick, ddrift, laser_ ? laser_->ponderomotive() : View3D(), diag, n);
                after_push(b, n);
                if (decay_beam_[b] >= 0) {
                    const int db = decay_beam_[b];
                    {
                        const auto nb = beams_[b]->take_converted();
                        born[db].insert(born[db].end(), nb.begin(), nb.end());
                    }
                    if (decay_beam_[db] >= 0) {   // products of daughters that decayed in the step of their birth
                        const auto ng = beams_[b]->take_secondary();
                        born[decay_beam_[db]].insert(born[decay_beam_[db]].end(), ng.begin(), ng.end());
                        const auto& S2 = beams_[b]->secondary_stats();
                        for (int c = 0; c < 6; ++c) sec[db][c] += S2[c];
                    }
                    // decays.txt: products of this step (the plane / time reached by the push), see the header
                    // (the row of a daughter beam includes the decays of its particles in the step of their birth,
                    //  which happened in the push of the parent beam and are its n_gone)
                    auto S = beams_[b]->decay_stats();
                    for (int c = 0; c < 6; ++c) S[c] += sec[b][c];
                    const double q = beams_[b]->charge();
                    decaylog_ << beams_[b]->name() << " " << n << " " << std::setprecision(17) << t_ + cur_dt_;
                    for (int c = 0; c < 8; c += 2) decaylog_ << " " << S[c] << " " << q * S[c + 1] + 0.0;   // (+ 0.0: no "-0")
                    decaylog_ << "\n";
                }
            }
            if (any_sub_) {
                if (fprev_.extent(0) == 0) fprev_ = View3D("fld_prev", fld.extent(0), fld.extent(1), fld.extent(2));
                Kokkos::deep_copy(fprev_, fld);
                have_fprev_ = true;
            }
            for (size_t b = 0; b < beams_.size(); ++b) {
                beams_[b]->append_new(born[b]);   // after the push of the daughter beam: they are already at t_{n+1}
                if (P > 1) {
                    auto out = beams_[b]->extract_outgoing();
                    if (rank < P - 1) outbox_[b].insert(outbox_[b].end(), out.begin(), out.end());
                }
            }
            t_ += cur_dt_;
            dt_prev_ = cur_dt_;
            thist_[n + 1] = t_;
            if (adaptive_ && !last) {   // record for the adaptive time step of later steps
                const double g = local_gamma_eff();
                lrec_[n] = g;
                if (rank > 0) comm_.isend_small(0, 31000 + n % 1500, std::vector<double>{double(n), g});
            }
        }
        if (chk) write_checkpoint(n + 1);
        n_last = n;
        if (last) break;
    }
    // rank 0 collects the records it did not need, so that all small sends complete
    if (adaptive_ && rank == 0) {
        if (n_last - 1 >= next_rec_) collect_records(n_last - 1);
        // the global gamma_eff after every push (for checking the step choice afterwards)
        std::ofstream g(outdir_ + "/gamma_records.txt", std::ios::out | (restarted_ ? std::ios::app : std::ios::trunc));
        if (!restarted_) g << "# step m, t_{m+1}, min gamma_eff over all beams after the push of step m\n";
        for (const auto& [m, v] : grec_)
            if (m >= start_step_ && thist_.count(m + 1)) g << m << " " << std::setprecision(12) << thist_.at(m + 1) << " " << v << "\n";
    }
    comm_.wait_send();
    if (bwf_) { std::fclose(bwf_); bwf_ = nullptr; }
    if (brf_) { std::fclose(brf_); brf_ = nullptr; }
    Kokkos::fence();
    for (auto& g : groups_)
        if (g.opmd) g.opmd->close();
    beamlog_.close();
    if (decaylog_.is_open()) decaylog_.close();
    if (spinlog_.is_open()) spinlog_.close();
    laserlog_.close();
    ionlog_.close();
    finish_diagnostics();
    const double tmax = comm_.allreduce_max(total.seconds());
    if (P > 1 && comm_.root()) { merge_partial_outputs(); merge_diagnostics(); }
    comm_.barrier();
    if (comm_.root() && (chk_every_ > 0 || chk_at_end_)) prune_checkpoints();
    if (comm_.root()) std::cout << "Total run time " << tmax << " s\n";
}

} // namespace quarz
