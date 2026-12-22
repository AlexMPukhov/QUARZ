// LASY laser files (src/LaserFile.*): the test writes LASY files (layout of lasy 0.6 / 0.7: openPMD 1.1, mesh
// laserEnvelope, complex compound (r, i) as h5py writes complex128) and compares the snapshot a^(r, xi) at t = 0 with an
// independent reference: the spectrally resolved paraxial beam, every frequency omega of the pulse with its own
// q(omega) = dz - i z_R(omega), z_R = omega w0^2 / 2, propagated over dz(xi) = -(file_z + xi - xi0) from its focus at the
// file plane (Gaussian: q0/q e^{i omega r^2 / (2q)}; LG_01: (q0/q)^2 r e^{i omega r^2 / (2q)}), summed numerically.
// Paraxial error ~ 1/(k0 w0)^2 = 1e-3.
#include "LaserFile.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#ifdef QUARZ_USE_HDF5
#include <hdf5.h>
#endif

using namespace quarz;
using cd = std::complex<double>;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

#ifdef QUARZ_USE_HDF5
namespace {
const double n0 = 1e17, wp = 5.64146e4 * std::sqrt(n0), c_si = 299792458.0, kp = wp / c_si;
const double Ep = 9.1093837015e-31 * c_si * wp / 1.602176634e-19;
const double PI_ = 3.14159265358979323846;

void attr_str(hid_t o, const char* n, const std::string& v) {
    const hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, v.size());
    H5Tset_strpad(t, H5T_STR_NULLPAD);   // as h5py (numpy S)
    const hid_t s = H5Screate(H5S_SCALAR);
    const hid_t a = H5Acreate2(o, n, t, s, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, t, v.data());
    H5Aclose(a); H5Sclose(s); H5Tclose(t);
}
void attr_strs(hid_t o, const char* n, const std::vector<std::string>& v) {   // fixed-length array, as numpy S2
    size_t sz = 1;
    for (auto& x : v) sz = std::max(sz, x.size());
    std::vector<char> buf(sz * v.size(), 0);
    for (size_t k = 0; k < v.size(); ++k) std::copy(v[k].begin(), v[k].end(), buf.begin() + long(k * sz));
    const hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, sz);
    H5Tset_strpad(t, H5T_STR_NULLPAD);
    const hsize_t d = v.size();
    const hid_t s = H5Screate_simple(1, &d, nullptr);
    const hid_t a = H5Acreate2(o, n, t, s, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, t, buf.data());
    H5Aclose(a); H5Sclose(s); H5Tclose(t);
}
void attr_dbl(hid_t o, const char* n, const std::vector<double>& v) {
    const hsize_t d = v.size();
    const hid_t s = d == 1 ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &d, nullptr);
    const hid_t a = H5Acreate2(o, n, H5T_NATIVE_DOUBLE, s, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, H5T_NATIVE_DOUBLE, v.data());
    H5Aclose(a); H5Sclose(s);
}

// env(comp or 0, u, a, b) in QUARZ units: E [m c omega_p / e] or a; thetaMode: (comp, u, r = b); cartesian: (u, y = a, x = b)
struct LasyFile {
    std::string path, geometry = "thetaMode", field = "normalized_vector_potential";
    double omega = 10;                       // omega_L / omega_p
    std::vector<double> pol = {1, 0, 0, 0};  // (re, im) of p_x, p_y
    int nt = 161, n1 = 1, n2 = 121, ncomp = 1;
    double t0 = -8, dt = 0.1, a0 = 0, da = 1, b0 = 0, db = 0.1;
    std::function<cd(int, double, double, double)> f;
    void write() const {
        const hid_t file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        attr_str(file, "openPMD", "1.1.0"); attr_str(file, "basePath", "/data/%T/"); attr_str(file, "meshesPath", "meshes/");
        attr_str(file, "software", "lasy"); attr_str(file, "softwareVersion", "0.6.2");
        const hid_t lc = H5Pcreate(H5P_LINK_CREATE);
        H5Pset_create_intermediate_group(lc, 1);
        const hid_t g = H5Gcreate2(file, "data/0/meshes", lc, H5P_DEFAULT, H5P_DEFAULT);
        const bool cart = geometry == "cartesian";
        const hsize_t dims[3] = {hsize_t(cart ? nt : ncomp), hsize_t(cart ? n1 : nt), hsize_t(n2)};
        std::vector<double> v;
        const double unit = field == "electric_field" ? Ep : 1.0;
        for (hsize_t x = 0; x < dims[0]; ++x)
            for (hsize_t y = 0; y < dims[1]; ++y)
                for (hsize_t z = 0; z < dims[2]; ++z) {
                    const cd e = cart ? unit * f(0, t0 + x * dt, a0 + y * da, b0 + z * db) : unit * f(int(x), t0 + y * dt, 0, b0 + z * db);
                    v.push_back(e.real()); v.push_back(e.imag());
                }
        const hid_t ct = H5Tcreate(H5T_COMPOUND, 16);
        H5Tinsert(ct, "r", 0, H5T_NATIVE_DOUBLE);
        H5Tinsert(ct, "i", 8, H5T_NATIVE_DOUBLE);
        const hid_t sp = H5Screate_simple(3, dims, nullptr);
        const hid_t ds = H5Dcreate2(g, "laserEnvelope", ct, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Dwrite(ds, ct, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        attr_str(ds, "geometry", geometry); attr_str(ds, "dataOrder", "C"); attr_str(ds, "envelopeField", field);
        attr_strs(ds, "axisLabels", cart ? std::vector<std::string>{"t", "y", "x"} : std::vector<std::string>{"t", "r"});
        const double T = 1 / wp, L = 1 / kp;
        attr_dbl(ds, "gridSpacing", cart ? std::vector<double>{dt * T, da * L, db * L} : std::vector<double>{dt * T, db * L});
        attr_dbl(ds, "gridGlobalOffset", cart ? std::vector<double>{t0 * T, a0 * L, b0 * L} : std::vector<double>{t0 * T, b0 * L});
        attr_dbl(ds, "position", cart ? std::vector<double>{0, 0, 0} : std::vector<double>{0, 0});
        attr_dbl(ds, "gridUnitSI", {1.0}); attr_dbl(ds, "unitSI", {1.0});
        attr_dbl(ds, "angularFrequency", {omega * wp});
        if (pol[1] == 0 && pol[3] == 0) attr_dbl(ds, "polarization", {pol[0], pol[2]});
        else {
            const hsize_t two = 2;
            const hid_t as = H5Screate_simple(1, &two, nullptr);
            const hid_t a = H5Acreate2(ds, "polarization", ct, as, H5P_DEFAULT, H5P_DEFAULT);
            H5Awrite(a, ct, pol.data());
            H5Aclose(a); H5Sclose(as);
        }
        H5Dclose(ds); H5Sclose(sp); H5Tclose(ct); H5Gclose(g); H5Pclose(lc); H5Fclose(file);
    }
};

const double W = 3, Lp = 2, k0 = 10, xi0 = 10, zR = 0.5 * k0 * W * W;
double env_t(double u) { return std::exp(-u * u / (Lp * Lp)); }

// the spectral paraxial reference a^(r, xi) (l = 0 or 1, at its focus at the file plane, file_z ahead of the centre)
cd reference(int l, double fz, double r, double xi) {
    const double dz = -(fz + xi - xi0), u = xi - xi0;
    // e^{-u^2/L^2} e^{-i k0 u} = int dw/2pi G(w) e^{-i w u}, G = sqrt(pi) L e^{-(w - k0)^2 L^2 / 4}
    const int nw = 601;
    const double sw = 2 / Lp, wlo = k0 - 7 * sw, dw = 14 * sw / (nw - 1);
    cd s = 0;
    for (int q = 0; q < nw; ++q) {
        const double w = wlo + q * dw, zr = 0.5 * w * W * W;
        const cd q0(0, -zr), qq(dz, -zr), g = q0 / qq;
        const cd mono = (l ? g * g * (std::sqrt(2.0) * r / W) : g) * std::exp(cd(0, w * r * r) / (2.0 * qq));
        s += std::sqrt(PI_) * Lp * std::exp(-(w - k0) * (w - k0) * Lp * Lp / 4) * mono * std::polar(1.0, -w * u) * dw / (2 * PI_);
    }
    return std::polar(1.0, k0 * xi) * s;
}
} // namespace

static void run() {
    std::vector<double> r, xi;
    for (int j = 0; j <= 150; ++j) r.push_back(0.04 * j + 0.0004 * j * j);   // non-uniform, up to 15
    for (int k = 0; k <= 200; ++k) xi.push_back(0.1 * k);                    // xi0 +- 10
    LasyFile A;                                                             // Gaussian at its focus, vector potential
    A.path = "test_laser_file_a.h5";
    A.f = [](int, double u, double, double b) { return cd(env_t(u) * std::exp(-b * b / (W * W)), 0); };
    A.write();
    LasyFile E = A;                                                         // the same pulse as an electric field
    E.path = "test_laser_file_e.h5"; E.field = "electric_field";
    E.f = [](int, double u, double, double b) {
        const double a = env_t(u) * std::exp(-b * b / (W * W)), dadu = -2 * u / (Lp * Lp) * a;
        return cd(0, k0) * a - dadu;                                        // E = i omega_L a - da/du
    };
    E.write();
    LasyFile V = A;                                                         // LG_01 e^{+i theta}: C_1 = f, S_1 = i f
    V.path = "test_laser_file_lg.h5"; V.ncomp = 3;
    V.f = [](int c, double u, double, double b) {
        const double f = env_t(u) * std::sqrt(2.0) * b / W * std::exp(-b * b / (W * W));
        return c == 1 ? cd(f, 0) : (c == 2 ? cd(0, f) : cd(0));
    };
    V.write();
    LasyFile C;                                                             // cartesian, circular (1, i)/sqrt 2, at the focus
    C.path = "test_laser_file_c.h5"; C.geometry = "cartesian"; C.pol = {std::sqrt(0.5), 0, 0, std::sqrt(0.5)};
    C.n1 = C.n2 = 121; C.a0 = C.b0 = -12; C.da = C.db = 0.2;
    C.f = [](int, double u, double a, double b) { return cd(env_t(u) * std::exp(-(a * a + b * b) / (W * W)), 0); };
    C.write();

    std::mt19937 rng(3);
    std::uniform_int_distribution<int> pj(0, int(r.size()) - 1), pk(0, int(xi.size()) - 1);
    auto compare = [&](const LaserFileResult& R, int l, double fz, double scale) {
        double worst = 0, peak = 0;
        for (int n = 0; n < 1500; ++n) {
            const int j = pj(rng), k = pk(rng);
            const cd ref = scale * reference(l, fz, r[size_t(j)], xi[size_t(k)]);
            peak = std::max(peak, std::abs(ref));
            const double er = std::abs(R.a[size_t(k) * r.size() + j] - ref);
            if (er > worst && std::getenv("QUARZ_TEST_VERBOSE")) std::printf("    worst so far %.3e at xi %.2f r %.3f: code %.5f%+.5fi ref %.5f%+.5fi\n", er, xi[size_t(k)], r[size_t(j)], R.a[size_t(k) * r.size() + j].real(), R.a[size_t(k) * r.size() + j].imag(), ref.real(), ref.imag());
            worst = std::max(worst, er);
        }
        return worst / peak;
    };
    LaserFileInput in;
    in.n0_cm3 = n0; in.xi0 = xi0; in.t_center = 0;
    char b[200];
    for (double fz : {0.0, zR}) {
        in.path = A.path; in.file_z = fz;
        const LaserFileResult Ra = laser_from_file(in, r, xi);
        const double ea = compare(Ra, 0, fz, 1);
        in.path = E.path;
        const LaserFileResult Re = laser_from_file(in, r, xi);
        const double ee = compare(Re, 0, fz, 1);
        std::snprintf(b, sizeof b, "Gaussian, file plane %g ahead (z_R = %g): vector-potential file %.1e, E-field file %.1e of the peak",
                      fz, zR, ea, ee);
        check(ea < 3e-3 && ee < 3e-3 && std::abs(Ra.k0 - k0) < 1e-9 && !Ra.circular, b);
    }
    in.path = V.path; in.file_z = zR; in.l = 1;
    const LaserFileResult Rv = laser_from_file(in, r, xi);
    const double ev = compare(Rv, 1, zR, 1);
    std::snprintf(b, sizeof b, "LG_01 vortex (laser.l = 1), file plane z_R ahead: %.1e of the peak, other modes %.1e", ev, Rv.mode_loss);
    check(ev < 3e-3 && Rv.mode_loss < 1e-12, b);
    in.path = C.path; in.l = 0;
    const LaserFileResult Rc = laser_from_file(in, r, xi);
    const double ec = compare(Rc, 0, zR, std::sqrt(0.5));
    std::snprintf(b, sizeof b, "cartesian file, circular polarization (a^ = a_x amplitude = |a| / sqrt 2): %.1e of the peak", ec);
    check(ec < 5e-3 && Rc.circular, b);
    in.path = A.path; in.l = 0; in.file_z = 0; in.a0 = 2.5;
    const LaserFileResult Rs = laser_from_file(in, r, xi);
    std::snprintf(b, sizeof b, "laser.file_a0 = 2.5 rescales the peak at the file plane: %.6f", Rs.peak_file);
    check(std::abs(Rs.peak_file - 2.5) < 1e-9, b);
}

// geometry xyz: the snapshot as Fourier modes in y, summed on the planes
static void run_xyz() {
    const double Ly = 32, X = 15;
    const int K = 32, ny = 24;
    std::vector<double> x, xi;
    for (int j = 0; j <= 80; ++j) { const double t = -1 + j / 40.0; x.push_back(X * t * (0.6 + 0.4 * t * t)); }   // non-uniform, both signs
    for (int k = 0; k <= 40; ++k) xi.push_back(2 + 0.4 * k);
    auto plane_y = [&](int i) { return -0.5 * Ly + (i + 0.3) * Ly / ny; };
    auto value = [&](const LaserFileResult& R, size_t k, double y, size_t j) {
        const cd* a = &R.a[k * (2 * K + 1) * x.size()];
        const double p = 2 * PI_ / Ly * (y + 0.5 * Ly);
        cd s = a[j];
        for (int m = 1; m <= K; ++m) s += a[size_t(2 * m - 1) * x.size() + j] * std::cos(m * p) + a[size_t(2 * m) * x.size() + j] * std::sin(m * p);
        return s;
    };
    auto worst = [&](const LaserFileResult& R, const std::function<cd(double, double, size_t)>& ref) {
        double w = 0, pk = 0;
        for (size_t k = 0; k < xi.size(); k += 4)
            for (int i = 0; i < ny; ++i)
                for (size_t j = 0; j < x.size(); j += 3) {
                    const cd q = ref(x[j], plane_y(i), k);
                    w = std::max(w, std::abs(value(R, k, plane_y(i), j) - q)); pk = std::max(pk, std::abs(q));
                }
        return w / pk;
    };
    LaserFileInput in;
    in.n0_cm3 = n0; in.xi0 = xi0; in.t_center = 0;
    LaserFileBox bx;
    bx.Ly = Ly; bx.K = K;
    char b[240];
    // 1. a round pulse (thetaMode file) one Rayleigh length before its focus: xyz against the RZ reader at r = (x^2 + y^2)^(1/2)
    in.path = "test_laser_file_e.h5"; in.file_z = zR;
    const LaserFileResult T = laser_from_file_xyz(in, bx, x, xi);
    std::vector<double> rr;
    for (int i = 0; i < ny; ++i) for (size_t j = 0; j < x.size(); j += 3) rr.push_back(std::hypot(x[j], plane_y(i)));
    const LaserFileResult Rz = laser_from_file(in, rr, xi);
    double e = 0, pk = 0;                      // r < 12, the radius of the file: the radial sum of the RZ reader leaves a background growing
                                               // with r (1e-6 on the axis, 2e-5 here, 1e-4 at r = 24); xyz follows the Gaussian down to 1e-7
    for (size_t k = 0; k < xi.size(); k += 4)
        for (int i = 0, q = 0; i < ny; ++i)
            for (size_t j = 0; j < x.size(); j += 3, ++q) {
                const cd v = Rz.a[k * rr.size() + size_t(q)];
                if (rr[size_t(q)] < 12) e = std::max(e, std::abs(value(T, k, plane_y(i), j) - v));
                pk = std::max(pk, std::abs(v));
            }
    std::snprintf(b, sizeof b, "xyz, thetaMode file of a round pulse, z_R before its focus, against the RZ reader: %.1e of the peak", e / pk);
    check(e / pk < 5e-5, b);
    // 2. LG_01 (thetaMode) against the paraxial reference
    in.path = "test_laser_file_lg.h5";
    const LaserFileResult L = laser_from_file_xyz(in, bx, x, xi);
    e = worst(L, [&](double X1, double Y1, size_t k) { return reference(1, zR, std::hypot(X1, Y1), xi[k]) * std::polar(1.0, std::atan2(Y1, X1)); });
    std::snprintf(b, sizeof b, "xyz, LG_01 vortex, z_R before its focus, against the paraxial beam: %.1e of the peak", e);
    check(e < 4e-3, b);
    // 3. an elliptic pulse (w_x = 3, w_y = 2) in a cartesian E-field file, off centre in x, linear polarization at 30 degrees, laser.y0
    const double wy = 2, xc = 1.5, yc = -2;
    LasyFile C;
    C.path = "test_laser_file_c3.h5"; C.geometry = "cartesian"; C.field = "electric_field";
    C.pol = {-std::cos(PI_ / 6), 0, -std::sin(PI_ / 6), 0};
    C.nt = 121; C.n1 = 81; C.n2 = 91; C.t0 = -9; C.dt = 0.15; C.a0 = -8; C.da = 0.2; C.b0 = -11; C.db = 0.25;
    C.f = [=](int, double u, double a, double q) {
        const double v = env_t(u) * std::exp(-a * a / (wy * wy) - (q - xc) * (q - xc) / (W * W));
        return cd(0, k0) * v + 2 * u / (Lp * Lp) * v;
    };
    C.write();
    in.path = C.path; in.file_z = 20; bx.y0 = yc;
    const LaserFileResult A = laser_from_file_xyz(in, bx, x, xi);
    auto elliptic = [&](double X1, double Y1, size_t k) {
        const double dz = -(in.file_z + xi[k] - xi0), u = xi[k] - xi0, dx = X1 - xc, dy = Y1 - yc;
        const int nw = 201;
        const double sw = 2 / Lp, wlo = k0 - 6 * sw, dw = 12 * sw / (nw - 1);
        cd s = 0;
        for (int q = 0; q < nw; ++q) {
            const double w = wlo + q * dw;
            const cd gx(1, 2 * dz / (w * W * W)), gy(1, 2 * dz / (w * wy * wy));
            s += std::sqrt(PI_) * Lp * std::exp(-(w - k0) * (w - k0) * Lp * Lp / 4) / std::sqrt(gx * gy) *
                 std::exp(-dx * dx / (W * W * gx) - dy * dy / (wy * wy * gy)) * std::polar(1.0, -w * u) * dw / (2 * PI_);
        }
        return -std::polar(1.0, k0 * xi[k]) * s;       // the dominant component p_x < 0
    };
    e = worst(A, elliptic);
    std::snprintf(b, sizeof b, "xyz, elliptic pulse off centre in a cartesian E-field file, 20 before its focus, against the paraxial beam: %.1e; polarization at %.6f rad", e, A.pol_angle);
    check(e < 6e-3 && std::abs(A.pol_angle - PI_ / 6) < 1e-9 && !A.circular, b);
    // 4. symmetric half box: the even part in x
    std::vector<double> xh;
    for (size_t j = 40; j < x.size(); ++j) xh.push_back(x[j]);
    bx.even = true;
    const LaserFileResult H = laser_from_file_xyz(in, bx, xh, xi);
    e = 0; pk = 0;
    for (size_t k = 0; k < xi.size(); ++k)
        for (size_t q = 0; q < size_t(2 * K + 1); ++q)
            for (size_t j = 0; j < xh.size(); ++j) {
                const cd* a = &A.a[(k * (2 * K + 1) + q) * x.size()];
                e = std::max(e, std::abs(H.a[(k * (2 * K + 1) + q) * xh.size() + j] - 0.5 * (a[40 + j] + a[40 - j])));
                pk = std::max(pk, std::abs(a[40 + j]));
            }
    const double odd = 0.5 * (1 - std::exp(-2 * xc * xc / (W * W)));   // share of the odd part of the shifted Gaussian
    std::snprintf(b, sizeof b, "xyz, symmetric half box: even part %.1e; energy of the odd part %.6f (exact %.6f), beyond the modes %.1e", e / pk, H.odd_loss, odd, H.ky_loss);
    check(e / pk < 1e-9 && std::abs(H.odd_loss - odd) < 1e-4 && std::abs(H.ky_loss) < 1e-6, b);
    // 5. too few modes in y: the energy beyond them, exact 1 - erf(k_c w_y / sqrt 2) with k_c between the last two harmonics
    bx.even = false; bx.K = 4;
    const LaserFileResult F = laser_from_file_xyz(in, bx, x, xi);
    double in_k = 0, all = 0;
    for (int m = -200; m <= 200; ++m) { const double ky = 2 * PI_ * m / Ly, v = std::exp(-ky * ky * wy * wy / 2); all += v; if (std::abs(m) <= 4) in_k += v; }
    std::snprintf(b, sizeof b, "xyz, 4 modes only: %.5f of the energy beyond them (exact %.5f)", F.ky_loss, 1 - in_k / all);
    check(std::abs(F.ky_loss - 1 + in_k / all) < 1e-3, b);
}
#endif

int main() {
#ifdef QUARZ_USE_HDF5
    std::printf("LASY laser files (src/LaserFile.*):\n");
    run();
    run_xyz();
#else
    std::printf("LASY laser files: skipped (built without HDF5)\n");
#endif
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
