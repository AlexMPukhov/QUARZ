#include "RadialGrid.hpp"
#include "Config.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace quarz {

// ---------------------------------------------------------------------------
std::vector<Real> RadialGrid::make_uniform(Real R, Real dr) {
    if (R <= 0 || dr <= 0) throw std::runtime_error("grid: R and dr must be positive");
    const int n = std::max(1, static_cast<int>(std::lround(R / dr)));
    std::vector<Real> nodes(n + 1);
    for (int j = 0; j <= n; ++j) nodes[j] = R * Real(j) / Real(n);
    return nodes;
}

// Region-based grid: regions = {(r_end_0, h_0), (r_end_1, h_1), ...}
// Target spacing h_i is used for r < r_end_i. Between regions the spacing
// changes geometrically with ratio <= max_ratio per cell. If an inner region
// is coarser than a following one, the grid starts refining early enough so
// that the fine spacing is reached at the region boundary.
std::vector<Real> RadialGrid::make_regions(Real R, const std::vector<std::pair<double, double>>& regions,
                                           Real max_ratio) {
    if (regions.empty()) throw std::runtime_error("grid: grid.regions is empty");
    if (max_ratio < 1.0) throw std::runtime_error("grid: grid.max_ratio must be >= 1");
    for (size_t i = 0; i < regions.size(); ++i) {
        if (regions[i].second <= 0) throw std::runtime_error("grid: region spacing must be > 0");
        if (i > 0 && regions[i].first <= regions[i - 1].first)
            throw std::runtime_error("grid: region end radii must increase");
    }
    const Real g = max_ratio - 1.0;

    auto target = [&](Real x) {
        Real ht = regions.back().second;
        for (const auto& reg : regions)
            if (x < reg.first) { ht = reg.second; break; }
        // look ahead: do not arrive at a finer region with too coarse a spacing
        Real start = 0;
        for (const auto& reg : regions) {
            if (start > x && g > 0) ht = std::min(ht, Real(reg.second + g * (start - x)));
            if (start > x && g == 0) ht = std::min(ht, Real(reg.second));
            start = reg.first;
        }
        return ht;
    };

    std::vector<Real> nodes{0.0};
    Real x = 0, hprev = target(0);
    while (x < R * (1 - 1e-12)) {
        Real ht = target(x + 0.5 * hprev);
        Real hnew = std::clamp(ht, hprev / max_ratio, hprev * max_ratio);
        if (nodes.size() == 1) hnew = target(0);
        x += hnew;
        nodes.push_back(x);
        hprev = hnew;
        if (nodes.size() > 10000000) throw std::runtime_error("grid: too many nodes");
    }
    // end exactly at R: keep the node closest to R and rescale the whole grid by the
    // (tiny) factor R/r_last; this preserves all neighbour ratios.
    const size_t n = nodes.size();
    if (n >= 3 && (nodes[n - 1] - R) > (R - nodes[n - 2])) nodes.pop_back();
    const Real scale = R / nodes.back();
    for (auto& x : nodes) x *= scale;
    nodes.back() = R;
    return nodes;
}

std::vector<Real> RadialGrid::read_file(const std::string& filename) {
    std::ifstream in(filename);
    if (!in) throw std::runtime_error("grid: cannot open grid file '" + filename + "'");
    std::vector<Real> nodes;
    std::string line;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        nodes.push_back(std::stod(line));
    }
    return nodes;
}

// ---------------------------------------------------------------------------
RadialGrid::RadialGrid(const Config& cfg) {
    const std::string geo = cfg.get_string("grid.geometry", "rz");
    if (geo == "planar") planar = true;
    else if (geo == "xyz") {   // planar grid in x, Fourier modes on ny planes in y
        planar = true;
        Ly = cfg.get_double("grid.Ly");
        ny = cfg.get_int("grid.ny");
        if (!(Ly > 0) || ny < 4) throw std::runtime_error("grid.geometry = xyz: grid.Ly > 0 and grid.ny >= 4 required");
        ky_modes = cfg.get_int("grid.ky_modes", (ny - 1) / 3);
        if (ky_modes < 0 || 3 * ky_modes + 1 > ny)
            throw std::runtime_error("grid.ky_modes: 0 <= ky_modes <= (grid.ny - 1)/3 (products of two fields must not alias into the modes)");
    } else if (geo != "rz") throw std::runtime_error("grid.geometry must be rz, planar or xyz");
    if (planar) {
        const std::string xb_s = cfg.get_string("grid.x_boundary", "symmetric");
        if (xb_s == "symmetric") xb = XBoundary::Symmetric;
        else if (xb_s == "wall") xb = XBoundary::Wall;
        else if (xb_s == "periodic") xb = XBoundary::Periodic;
        else throw std::runtime_error("grid.x_boundary must be symmetric, wall or periodic");
    } else if (cfg.has("grid.x_boundary")) {
        throw std::runtime_error("grid.x_boundary: only with grid.geometry = planar or xyz");
    }
    if (ny > 0 && xb == XBoundary::Periodic)
        throw std::runtime_error("grid.geometry = xyz: grid.x_boundary = symmetric or wall (periodic in x is not implemented)");
    const std::string type = cfg.get_string("grid.type", "uniform");
    std::vector<Real> nodes;
    if (type == "uniform") {
        nodes = make_uniform(cfg.get_double("grid.rmax"), cfg.get_double("grid.dr"));
    } else if (type == "regions" || type == "stretched") {   // "stretched": alias
        nodes = make_regions(cfg.get_double("grid.rmax"), cfg.get_pairs("grid.regions"),
                             cfg.get_double("grid.max_ratio", 1.05));
    } else if (type == "file") {
        nodes = read_file(cfg.get_string("grid.file"));
    } else {
        throw std::runtime_error("grid: unknown grid.type '" + type + "' (uniform|regions|file)");
    }
    // planar box over [-X, X] (wall, periodic): the generated half grid [0, X] mirrored (a node file may also give
    // the whole box, starting at a negative x)
    if (planar && xb != XBoundary::Symmetric && !(nodes.size() > 0 && nodes[0] < 0)) nodes = mirror(nodes);
    if (planar && xb == XBoundary::Symmetric && !(nodes.size() > 0 && nodes[0] == 0))
        throw std::runtime_error("grid: the symmetric planar box starts at x = 0");
    finalize(nodes);
}

RadialGrid::RadialGrid(const std::vector<Real>& nodes) { finalize(nodes); }

std::vector<Real> RadialGrid::mirror(const std::vector<Real>& half) {
    if (half.empty() || half[0] != 0) throw std::runtime_error("grid: the half grid must start at 0");
    std::vector<Real> full;
    for (size_t i = half.size() - 1; i >= 1; --i) full.push_back(-half[i]);
    full.insert(full.end(), half.begin(), half.end());
    return full;
}

std::string RadialGrid::geometry_name() const {
    if (!planar) return "rz";
    return xb == XBoundary::Symmetric ? "planar, symmetric (x >= 0, symmetry plane x = 0)"
         : xb == XBoundary::Wall      ? "planar, conducting walls at both ends"
                                      : "planar, periodic in x";
}

void RadialGrid::finalize(const std::vector<Real>& nodes) {
    if (nodes.size() < 3) throw std::runtime_error("grid: need at least 2 cells");
    if (!planar && std::abs(nodes[0]) > 0) throw std::runtime_error("grid: first node must be r=0");
    for (size_t j = 1; j < nodes.size(); ++j)
        if (!(nodes[j] > nodes[j - 1])) throw std::runtime_error("grid: nodes must be strictly increasing");

    r = nodes;
    N = static_cast<int>(r.size()) - 1;
    R = r[N];
    h.resize(N);
    rmid.resize(N);
    for (int j = 0; j < N; ++j) {
        h[j] = r[j + 1] - r[j];
        rmid[j] = 0.5 * (r[j + 1] + r[j]);
    }
    // hat-function volumes: left part  Int_{r_{j-1}}^{r_j} (r-r_{j-1})/h r dr = r_{j-1} h/2 + h^2/3
    //                       right part Int_{r_j}^{r_{j+1}} (r_{j+1}-r)/h r dr = r_j h/2 + h^2/6
    V.assign(N + 1, 0.0);
    for (int j = 0; j <= N; ++j) {
        Real v = 0;
        if (j > 0)  v += r[j - 1] * h[j - 1] / 2 + h[j - 1] * h[j - 1] / 3;
        if (j < N)  v += r[j] * h[j] / 2 + h[j] * h[j] / 6;
        V[j] = 2 * PI * v;
    }
    if (planar) {   // V_j = Int W_j dx per unit length in y; periodic: nodes 0 and N are one node
        for (int j = 0; j <= N; ++j) V[j] = 0.5 * ((j > 0 ? h[j - 1] : 0.0) + (j < N ? h[j] : 0.0));
        if (periodic()) V[0] = V[N] = 0.5 * (h[0] + h[N - 1]);
    }

    axis = 0;
    for (int j = 1; j <= N; ++j)
        if (std::abs(r[j]) < std::abs(r[axis])) axis = j;
    if (axis == N) axis = N - 1;
    // device copies
    d.N = N;
    d.R = R;
    d.R0 = r[0];
    d.planar = planar;
    d.periodic = periodic();
    d.ny = ny;
    if (ny > 0) { d.Ly = Ly; d.y0 = -0.5 * Ly; d.dy = Ly / ny; d.idy = ny / Ly; }
    d.r = View1D("grid.r", N + 1);
    d.h = View1D("grid.h", N);
    d.inv_h = View1D("grid.inv_h", N);
    d.inv_V = View1D("grid.inv_V", N + 1);
    auto hr = Kokkos::create_mirror_view(d.r);
    auto hh = Kokkos::create_mirror_view(d.h);
    auto hih = Kokkos::create_mirror_view(d.inv_h);
    auto hiv = Kokkos::create_mirror_view(d.inv_V);
    for (int j = 0; j <= N; ++j) { hr(j) = r[j]; hiv(j) = 1.0 / V[j]; }
    for (int j = 0; j < N; ++j) { hh(j) = h[j]; hih(j) = 1.0 / h[j]; }
    Kokkos::deep_copy(d.r, hr);
    Kokkos::deep_copy(d.h, hh);
    Kokkos::deep_copy(d.inv_h, hih);
    Kokkos::deep_copy(d.inv_V, hiv);
}

Real RadialGrid::hmin() const { return *std::min_element(h.begin(), h.end()); }
Real RadialGrid::hmax() const { return *std::max_element(h.begin(), h.end()); }
Real RadialGrid::max_ratio() const {
    Real m = 1;
    for (int j = 1; j < N; ++j) m = std::max(m, std::max(h[j] / h[j - 1], h[j - 1] / h[j]));
    return m;
}

void RadialGrid::print_summary(std::ostream& os) const {
    if (planar) os << "Planar geometry (x, xi): " << geometry_name() << ", x in [" << r[0] << ", " << R << "]\n";
    if (ny > 0) os << "Geometry xyz: periodic in y, Ly = " << Ly << ", " << ny << " planes (dy = " << Ly / ny << "), Fourier modes k = 0 .. "
                   << ky_modes << " of 2 pi / Ly (shortest wavelength " << (ky_modes > 0 ? Ly / ky_modes : 0.0) << ")\n";
    os << (planar ? "Transverse grid: N = " : "Radial grid: N = ") << N << " cells, R = " << R << ", h_min = " << hmin() << " (at axis h_0 = "
       << h[0] << "), h_max = " << hmax() << ", max neighbour ratio = " << max_ratio() << "\n";
    if (max_ratio() > 1.25)
        os << "  WARNING: neighbouring cells differ by more than 25%; accuracy degrades to first order "
              "at such jumps. Use grid.max_ratio <= 1.1.\n";
}

void RadialGrid::write(const std::string& filename) const {
    std::ofstream out(filename);
    out << "# j  r_j  h_j  V_j\n" << std::setprecision(16);
    for (int j = 0; j <= N; ++j)
        out << j << " " << r[j] << " " << (j < N ? h[j] : 0.0) << " " << V[j] << "\n";
}

} // namespace quarz
