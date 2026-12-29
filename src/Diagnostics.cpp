// Diagnostics along the box:
//   output.energy            energy_NNNNNN.txt: energy flux through every slice and the work of the beams and the laser
//   <species>.trajectories   traj_<species>_NNNNNN.txt: every n-th plasma macro-particle at every slice
//   output.extrema           extrema.txt: smallest and largest E_z and psi on the axis, per step
//   <beam>.lost_particles    lost_<beam>.txt: the particles that left the beam
//
// Energy balance (K. V. Lotov, Phys. Rev. E 69, 046405 (2004)). In the window the wake depends on t and z only through
// xi = t - z (internal xi), so d/dt = d/dxi, d/dz = -d/dxi and Poynting's theorem for plasma and fields becomes
//     d Psi / dxi = - int j_b . E dA + (work of the laser),    Psi = int (U - S_z) dA,
// U energy density, S_z energy flux along z of fields and plasma particles. For the fields
//     U - S_z = (E_z^2 + B_z^2 + |W|^2) / 2,   W = (E_x - B_y, E_y + B_x) = -grad psi,
// and the particles give  n m (gamma - 1) (1 - v_z), i.e. the sum of w m (gamma - 1) over the macro-particles, because
// their weight w is the conserved flux n (1 - v_z) dA. The wall is a perfect conductor and reflects the particles: no
// loss there. Work of the laser on the plasma: (1/2) int chi d<a^2>/dxi dA, chi = sum q^2 n / (m gamma).
// Units: Psi in n0 m c^2 (c/omega_p)^2 (energy per unit length), its derivative in n0 m c^2 c/omega_p.
#include "Laser.hpp"
#include "Simulation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace quarz {

namespace {
std::string step_name(int n) {
    char s[16];
    std::snprintf(s, sizeof(s), "%06d", n);
    return s;
}
const char* const kLostHeader =
    "# beam particles that left the beam: step and time reached by the push, reason (1 radial wall, 2 behind the box,\n"
    "# 3 ahead of the box, 4 removed inside the box: decay, v_z < time.vz_min), state after the push, weight before it\n"
    "# step t reason x y p_x p_y p_z xi w\n";
const char* const kExtremaHeader =
    "# fields on the axis: smallest and largest E_z and psi in the box and their places xi\n"
    "# step t Ez_min xi Ez_max xi psi_min xi psi_max xi\n";
} // namespace

void Simulation::setup_diagnostics() {
    energy_on_ = cfg_.get_bool("output.energy", false);
    extrema_on_ = cfg_.get_bool("output.extrema", false);
    if (slab_ && (energy_on_ || extrema_on_))
        throw std::runtime_error("output.energy and output.extrema are not available with grid.geometry = xyz");
    const int P = comm_.size(), r = comm_.rank();
    const std::string rk = ".part" + std::to_string(r);
    auto open = [&](std::ofstream& o, const std::string& f, const char* header) {
        const std::string fn = outdir_ + "/" + f;
        if (P > 1) { o.open(fn + rk); return; }
        const bool hdr = !restarted_ || !std::filesystem::exists(fn);
        o.open(fn, std::ios::out | (restarted_ ? std::ios::app : std::ios::trunc));
        if (hdr) o << header;
    };
    if (extrema_on_) open(extlog_, "extrema.txt", kExtremaHeader);
    lostlog_.resize(beams_.size());
    for (size_t b = 0; b < beams_.size(); ++b)
        if (beams_[b]->record_lost()) open(lostlog_[b], "lost_" + beams_[b]->name() + ".txt", kLostHeader);
    for (const auto& b : beams_) any_sub_ = any_sub_ || b->substeps();
    sub_sum_.assign(beams_.size(), {0.0, 0.0});
}

// after the fields of slice kl: plasma energy, work of the laser, trajectories
void Simulation::slice_diagnostics(int kl) {
    const bool now = out_every_ > 0 && step_ % out_every_ == 0;
    if (!now) return;
    if (energy_on_) {
        double e = 0;
        for (auto& s : species_) if (s->mobile()) e += s->energy_flux(fld_);
        en_plasma_.push_back(e);
        en_laser_.push_back(laser_ ? laser_work(kl) : 0.0);
    }
    const double xi = xi_to_user(box_.xi_min + (box_.k0 + kl) * box_.dxi);
    for (size_t s = 0; s < species_.size(); ++s) {
        if (!species_[s]->trajectories() || !species_[s]->mobile()) continue;
        if (!trajfile_[s].is_open()) {
            std::string fn = outdir_ + "/traj_" + species_[s]->name() + "_" + step_name(step_) + ".txt";
            if (comm_.size() > 1) fn += ".part" + std::to_string(comm_.rank());
            trajfile_[s].open(fn);
            if (comm_.root())
                trajfile_[s] << "# t = " << t_ << ", every " << species_[s]->trajectories() << "th macro-particle of '" << species_[s]->name()
                             << "'; momenta in m c of the species\n# id xi x y p_x p_y p_z w\n";
        }
        species_[s]->write_trajectories(trajfile_[s], xi, fld_);
    }
}

double Simulation::laser_work(int kl) const {
    const GridD g = grid_->d;
    const int N = g.N, M = g.periodic ? N : N + 1;
    const auto pond = laser_->ponderomotive();
    const View2D chi = src_.chi.c;
    const int np = pond.extent(2) == 3 ? 0 : static_cast<int>(pond.extent(2) / 4 - 1) / 2;
    double sum = 0;
    for (int row = 0; row <= 2 * std::min(np, nm_); ++row) {   // mean of f g = f0 g0 + 2 sum_m Re(f_m g_m*)
        const int c = row == 0 ? 2 : 4 * row + 2;
        const Real f = row == 0 ? Real(0.5) : Real(1);
        double s = 0;
        Kokkos::parallel_reduce("diag.laser_work", Range(0, M), KOKKOS_LAMBDA(int j, double& a) {
            if (g.inv_V(j) > Real(0)) a += f * chi(row, j) * pond(kl, j, c) / g.inv_V(j);
        }, s);
        sum += s;
    }
    return sum;
}

// e(k) += f * sum_j V_j A(k, j, ca) B(k, j, cb)
void Simulation::add_product(const View1D& e, Real f, const View3D& A, int ca, const View3D& B, int cb) const {
    const GridD g = grid_->d;
    const int M = g.periodic ? g.N : g.N + 1;
    Kokkos::parallel_for("diag.product", Range(0, static_cast<int>(e.extent(0))), KOKKOS_LAMBDA(int k) {
        Real s = Real(0);
        for (int j = 0; j < M; ++j)
            if (g.inv_V(j) > Real(0)) s += A(k, j, ca) * B(k, j, cb) / g.inv_V(j);
        e(k) += f * s;
    });
}

// e(k) += f * sum_j V_j (F(k, j, c0) + sgn F(k, j, c1))^2
void Simulation::add_square(const View1D& e, Real f, int c0, int c1, Real sgn) const {
    const GridD g = grid_->d;
    const int M = g.periodic ? g.N : g.N + 1;
    auto F = fld;
    Kokkos::parallel_for("diag.square", Range(0, static_cast<int>(e.extent(0))), KOKKOS_LAMBDA(int k) {
        Real s = Real(0);
        for (int j = 0; j < M; ++j) {
            const Real v = F(k, j, c0) + sgn * F(k, j, c1);
            if (g.inv_V(j) > Real(0)) s += v * v / g.inv_V(j);
        }
        e(k) += f * s;
    });
}

void Simulation::write_energy_diag(int n) {
    if (!energy_on_ || out_every_ <= 0 || n % out_every_ != 0) return;
    const int KL = box_.nloc, nb = static_cast<int>(beams_.size()), nc = 4 + nb;
    std::vector<double> rows(static_cast<size_t>(nc) * KL);
    auto put = [&](const View1D& e, int c) {
        auto h = Kokkos::create_mirror_view_and_copy(HostSpace(), e);
        for (int k = 0; k < KL; ++k) rows[static_cast<size_t>(nc) * k + c] = h(k);
    };
    View1D e("diag.e", KL);
    add_product(e, 0.5, fld, F_EZ0, fld, F_EZ0);
    add_product(e, 0.5, fld, F_BZ0, fld, F_BZ0);
    for (int m = 1; m <= nm_; ++m)
        for (int ri = 0; ri < 2; ++ri) {
            add_product(e, 1.0, fld, f_ez(m, ri), fld, f_ez(m, ri));
            add_product(e, 1.0, fld, f_bz(m, ri), fld, f_bz(m, ri));
        }
    for (int q = 1 - nm_; q <= 1 + nm_; ++q) {   // W+ = E+ + i B+ taken apart (see store_slice)
        add_square(e, 0.5, f_ep(q, 0), f_bp(q, 1), -1.0);
        add_square(e, 0.5, f_ep(q, 1), f_bp(q, 0), 1.0);
    }
    put(e, 1);
    for (int k = 0; k < KL; ++k) {
        rows[static_cast<size_t>(nc) * k] = xi_to_user(box_.xi_min + (box_.k0 + k) * box_.dxi);
        rows[static_cast<size_t>(nc) * k + 2] = en_plasma_[k];
        rows[static_cast<size_t>(nc) * k + 3] = en_laser_[k];
    }
    en_plasma_.clear();
    en_laser_.clear();
    View3D J("diag.jb", bsrc.extent(0), bsrc.extent(1), bsrc.extent(2));
    for (int b = 0; b < nb; ++b) {
        Kokkos::deep_copy(J, 0.0);
        Kokkos::deep_copy(e, 0.0);
        beams_[b]->deposit(J);
        add_product(e, -1.0, J, B_JZ0, fld, F_EZ0);
        for (int m = 1; m <= nm_; ++m)
            for (int ri = 0; ri < 2; ++ri) add_product(e, -2.0, J, b_jz(m, ri), fld, f_ez(m, ri));
        for (int q = 1 - nm_; q <= 1 + nm_; ++q)
            for (int ri = 0; ri < 2; ++ri) add_product(e, -1.0, J, b_jp(q, ri), fld, f_ep(q, ri));
        put(e, 4 + b);
    }
    const std::string fn = outdir_ + "/energy_" + step_name(n) + ".txt";
    if (comm_.size() == 1) { write_energy_file(fn, t_, rows); return; }
    std::ofstream o(fn + ".part" + std::to_string(comm_.rank()), std::ios::binary);
    const double t = t_;
    o.write(reinterpret_cast<const char*>(&t), 8);
    o.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(8 * rows.size()));
}

void Simulation::write_energy_file(const std::string& fn, double t, const std::vector<double>& rows) const {
    const size_t nb = beams_.size(), nc = 4 + nb, K = rows.size() / nc;
    std::vector<double> total(nb + 1, 0.0), gain(K, 0.0);
    double given = 0, taken = 0;
    for (size_t k = 1; k < K; ++k) {   // trapezoidal rule from the head of the box
        const double* a = &rows[nc * (k - 1)];
        const double* b = &rows[nc * k];
        double s = 0;
        for (size_t c = 3; c < nc; ++c) {
            const double d = 0.5 * box_.dxi * (a[c] + b[c]);
            total[c - 3] += d;
            s += d;
        }
        gain[k] = gain[k - 1] + s;
    }
    for (double x : total) { if (x > 0) given += x; else taken -= x; }
    double dev = 0, top = 0;
    for (size_t k = 0; k < K; ++k) {
        const double P = rows[nc * k + 1] + rows[nc * k + 2], P0 = rows[1] + rows[2];
        dev = std::max(dev, std::abs(P - P0 - gain[k]));
        top = std::max(top, std::abs(P - P0));
    }
    std::ofstream o(fn);
    o << std::setprecision(10) << "# energy balance along the box, t = " << t << "; energies per unit length in n0 m c^2 (c/omega_p)^2\n"
      << "# given to the plasma per unit propagation length: laser " << total[0];
    for (size_t b = 0; b < nb; ++b) o << ", " << beams_[b]->name() << " " << total[b + 1];
    o << "\n# given in total " << given << ", taken by the accelerated beams " << taken << ", efficiency " << (given > 0 ? taken / given : 0.0)
      << "\n# largest |flux - flux(head) - work| = " << dev << ", largest flux " << top
      << "\n# xi  flux  flux_fields  flux_plasma  work  power_laser";
    for (size_t b = 0; b < nb; ++b) o << "  power_" << beams_[b]->name();
    o << "\n#   work: integral of the powers from the head to this slice (flux - flux(head) without numerical errors)\n";
    for (size_t k = 0; k < K; ++k) {
        const double* a = &rows[nc * k];
        o << a[0] << " " << a[1] + a[2] << " " << a[1] << " " << a[2] << " " << gain[k];
        for (size_t c = 3; c < nc; ++c) o << " " << a[c];
        o << "\n";
    }
}

void Simulation::copy_axis(const View1D& e, const View3D& A, int j, int c) const {
    Kokkos::parallel_for("diag.axis", Range(0, static_cast<int>(e.extent(0))), KOKKOS_LAMBDA(int k) { e(k) = A(k, j, c); });
}

void Simulation::write_extrema(int n) {
    if (!extrema_on_) return;
    const int a = grid_->axis;
    View1D e("diag.ez_axis", box_.nloc), q("diag.psi_axis", box_.nloc);
    copy_axis(e, fld, a, F_EZ0);
    copy_axis(q, diag, a, D_PSI0);
    auto he = Kokkos::create_mirror_view_and_copy(HostSpace(), e);
    auto hp = Kokkos::create_mirror_view_and_copy(HostSpace(), q);
    double v[8] = {1e300, 0, -1e300, 0, 1e300, 0, -1e300, 0};
    for (int k = 0; k < box_.nloc; ++k) {
        const double xi = xi_to_user(box_.xi_min + (box_.k0 + k) * box_.dxi), E = he(k), p = hp(k);
        if (E < v[0]) { v[0] = E; v[1] = xi; }
        if (E > v[2]) { v[2] = E; v[3] = xi; }
        if (p < v[4]) { v[4] = p; v[5] = xi; }
        if (p > v[6]) { v[6] = p; v[7] = xi; }
    }
    extlog_ << n << " " << std::setprecision(comm_.size() > 1 ? 17 : 10) << t_;
    for (double x : v) extlog_ << " " << x;
    extlog_ << std::endl;
}

// after the push of step n: the particles that lost their weight; sub-step statistics
void Simulation::after_push(size_t b, int n) {
    if (beams_[b]->substeps()) {
        sub_sum_[b][0] += beams_[b]->substep_particles();
        sub_sum_[b][1] += beams_[b]->substep_total();
    }
    if (!beams_[b]->record_lost()) return;
    const auto p = beams_[b]->lost_particles();
    auto& o = lostlog_[b];
    for (size_t i = 0; i + Beam::kLostCols <= p.size(); i += Beam::kLostCols) {
        o << n << " " << std::setprecision(10) << t_ + cur_dt_ << " " << static_cast<int>(p[i]);
        for (int c = 1; c < 6; ++c) o << " " << p[i + c];
        o << " " << xi_to_user(p[i + 6]) << " " << p[i + 7] << "\n";
    }
    if (!p.empty()) o.flush();
}

void Simulation::end_step_diagnostics() {
    for (auto& f : trajfile_) if (f.is_open()) f.close();
}

void Simulation::finish_diagnostics() {
    if (extlog_.is_open()) extlog_.close();
    for (auto& o : lostlog_) if (o.is_open()) o.close();
    if (any_sub_)
        for (size_t b = 0; b < beams_.size(); ++b) {
            if (!beams_[b]->substeps()) continue;
            const double a = comm_.allreduce_sum(sub_sum_[b][0]), s = comm_.allreduce_sum(sub_sum_[b][1]);
            if (comm_.root())
                std::cout << "Beam '" << beams_[b]->name() << "': " << s << " sub-steps in the run; " << a
                          << " particle pushes were divided\n";
        }
}

// rank 0 after a parallel run: the files of the ranks -> the files of a serial run
void Simulation::merge_diagnostics() {
    namespace fs = std::filesystem;
    const int P = comm_.size();
    if (extrema_on_) {
        std::map<int, std::array<double, 9>> acc;
        for (int r = 0; r < P; ++r) {
            const std::string fn = outdir_ + "/extrema.txt.part" + std::to_string(r);
            std::ifstream in(fn);
            int n;
            std::array<double, 9> a;
            while (in >> n) {
                for (double& x : a) in >> x;
                if (!in) break;
                auto it = acc.find(n);
                if (it == acc.end()) { acc[n] = a; continue; }
                auto& v = it->second;
                for (int c = 1; c < 9; c += 2)
                    if ((c % 4 == 1) ? a[c] < v[c] : a[c] > v[c]) { v[c] = a[c]; v[c + 1] = a[c + 1]; }
            }
            in.close();
            fs::remove(fn);
        }
        const std::string fn = outdir_ + "/extrema.txt";
        const bool hdr = !restarted_ || !fs::exists(fn);
        std::ofstream o(fn, restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr) o << kExtremaHeader;
        for (const auto& e : acc) {
            o << e.first << std::setprecision(10);
            for (double x : e.second) o << " " << x;
            o << "\n";
        }
    }
    for (const auto& b : beams_) {
        if (!b->record_lost()) continue;
        const std::string fn = outdir_ + "/lost_" + b->name() + ".txt";
        std::map<int, std::vector<std::string>> lines;   // by step, ranks in order
        for (int r = 0; r < P; ++r) {
            std::ifstream in(fn + ".part" + std::to_string(r));
            std::string l;
            while (std::getline(in, l)) if (!l.empty()) lines[std::atoi(l.c_str())].push_back(l);
            in.close();
            fs::remove(fn + ".part" + std::to_string(r));
        }
        const bool hdr = !restarted_ || !fs::exists(fn);
        std::ofstream o(fn, restarted_ ? std::ios::app : std::ios::trunc);
        if (hdr) o << kLostHeader;
        for (const auto& s : lines) for (const auto& l : s.second) o << l << "\n";
    }
    std::vector<std::string> en, tr;
    for (const auto& entry : fs::directory_iterator(outdir_)) {
        const std::string leaf = entry.path().filename().string();
        if (leaf.size() < 7 || leaf.substr(leaf.size() - 6) != ".part0") continue;
        const std::string base = outdir_ + "/" + leaf.substr(0, leaf.size() - 6);
        if (leaf.rfind("energy_", 0) == 0) en.push_back(base);
        if (leaf.rfind("traj_", 0) == 0) tr.push_back(base);
    }
    for (const auto& base : en) {
        std::vector<double> rows;
        double t = 0;
        for (int r = 0; r < P; ++r) {
            const std::string fn = base + ".part" + std::to_string(r);
            std::ifstream in(fn, std::ios::binary | std::ios::ate);
            const size_t n = static_cast<size_t>(in.tellg()) / 8 - 1, n0 = rows.size();
            in.seekg(0);
            in.read(reinterpret_cast<char*>(&t), 8);
            rows.resize(n0 + n);
            in.read(reinterpret_cast<char*>(rows.data() + n0), static_cast<std::streamsize>(8 * n));
            in.close();
            fs::remove(fn);
        }
        write_energy_file(base, t, rows);
    }
    for (const auto& base : tr) {
        std::ofstream o(base, std::ios::binary);
        for (int r = 0; r < P; ++r) {
            const std::string fn = base + ".part" + std::to_string(r);
            {
                std::ifstream in(fn, std::ios::binary);
                if (in.peek() != std::ifstream::traits_type::eof()) o << in.rdbuf();
            }
            fs::remove(fn);
        }
    }
}

} // namespace quarz
