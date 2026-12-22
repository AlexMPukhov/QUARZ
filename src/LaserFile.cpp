#include "LaserFile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

#ifdef QUARZ_USE_HDF5
#include <hdf5.h>
#endif

namespace quarz {

using cd = std::complex<double>;

namespace {
const double PI_ = 3.14159265358979323846;
const double c_si = 299792458.0, e_si = 1.602176634e-19, me_si = 9.1093837015e-31, eps0_si = 8.8541878128e-12;

std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char s[256];
    std::snprintf(s, sizeof s, f, a, b, c);
    return s;
}

// a_q <- sum_l a_l exp(sign 2 pi i q l / N), N a power of two
void fft(cd* a, size_t n, int sign) {
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2 * PI_ / double(len);
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < len / 2; ++k) {
                const cd w = std::polar(1.0, ang * double(k));
                const cd u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
    }
}

// The first n zeros of J_nu (integer nu >= 0): bracketed by steps of 0.5 (the zeros are > 3 apart, the first is > nu), then Newton
std::vector<double> bessel_zeros(int nu, int n) {
    std::vector<double> z;
    auto f = [&](double x) { return std::cyl_bessel_j(double(nu), x); };
    double a = std::max(0.5, double(nu)), fa = f(a);
    while (int(z.size()) < n) {
        const double b = a + 0.5, fb = f(b);
        if ((fa > 0) != (fb > 0)) {
            double x = a + 0.5 * fa / (fa - fb);
            for (int it = 0; it < 20; ++it) {
                const double d = f(x) / (nu / x * f(x) - std::cyl_bessel_j(nu + 1.0, x));   // J' = nu J / x - J_(nu+1)
                x -= d;
                if (std::abs(d) < 1e-14 * x) break;
            }
            z.push_back(x);
        }
        a = b; fa = fb;
    }
    return z;
}

// Weights W_j of F(kappa) = int f(r) J_nu(kappa r) r dr = sum_j W_j f_j on the uniform nodes r_j = j dr, exact for
// f = r^nu g(r^2) with g linear in r^2 between the nodes (regular at the axis; GEM-PIC-RZ src/laser_file.cpp)
std::vector<double> hankel_weights(int nu, double kap, double dr, int nr) {
    std::vector<double> W(static_cast<size_t>(nr), 0.0);
    auto rr = [&](int j) { return j * dr; };
    auto B1 = [&](double r) {
        if (kap == 0.0) return nu == 0 ? 0.5 * r * r : 0.0;
        return std::pow(r, nu + 1) * std::cyl_bessel_j(nu + 1.0, kap * r) / kap;
    };
    auto B3 = [&](double r) {
        if (kap == 0.0) return nu == 0 ? 0.25 * r * r * r * r : 0.0;
        return std::pow(r, nu + 3) * std::cyl_bessel_j(nu + 1.0, kap * r) / kap -
               2.0 * std::pow(r, nu + 2) * std::cyl_bessel_j(nu + 2.0, kap * r) / (kap * kap);
    };
    auto addG = [&](int j, double c) {
        const double r = rr(j);
        if (r > 0.0 || nu == 0) { W[size_t(j)] += c / std::pow(r, nu); return; }
        if (nr < 3) { W[1] += c / std::pow(rr(1), nu); return; }
        const double ua = rr(1) * rr(1), ub = rr(2) * rr(2), x = ua / (ub - ua);
        W[1] += c * (1.0 + x) / std::pow(rr(1), nu);
        W[2] -= c * x / std::pow(rr(2), nu);
    };
    double b1a = B1(0), b3a = B3(0);
    for (int j = 0; j < nr - 1; ++j) {
        const double b1b = B1(rr(j + 1)), b3b = B3(rr(j + 1)), I1 = b1b - b1a;
        const double ua = rr(j) * rr(j), du = rr(j + 1) * rr(j + 1) - ua, Iu = (b3b - b3a) - ua * I1;
        addG(j, I1 - Iu / du);
        addG(j + 1, Iu / du);
        b1a = b1b; b3a = b3b;
    }
    return W;
}

// The file's mode e^{i l theta} of the scalar envelope (times the dominant polarization component) on t (u0 + n du) x r (j dr)
struct FileMode {
    int nu = 0, nr = 0;
    double u0 = 0, du = 1, dr = 1;
    std::vector<cd> e;                      // [n * nr + j]
    cd& at(int n, int j) { return e[size_t(n) * nr + j]; }
};

#ifdef QUARZ_USE_HDF5
struct H {                                  // owns an HDF5 id
    hid_t id = -1;
    explicit H(hid_t i) : id(i) {}
    ~H() {
        if (id < 0) return;
        switch (H5Iget_type(id)) {
            case H5I_FILE: H5Fclose(id); break;
            case H5I_GROUP: H5Gclose(id); break;
            case H5I_DATASET: H5Dclose(id); break;
            case H5I_ATTR: H5Aclose(id); break;
            case H5I_DATATYPE: H5Tclose(id); break;
            case H5I_DATASPACE: H5Sclose(id); break;
            default: break;
        }
    }
    H(const H&) = delete;
    H& operator=(const H&) = delete;
};

bool has_attr(hid_t o, const char* n) { return H5Aexists(o, n) > 0; }

std::vector<std::string> attr_strings(hid_t o, const char* n) {
    H a(H5Aopen(o, n, H5P_DEFAULT)), t(H5Aget_type(a.id)), s(H5Aget_space(a.id));
    if (H5Tget_class(t.id) != H5T_STRING) throw std::runtime_error(std::string("attribute ") + n + " is not a string");
    const hssize_t cnt = std::max<hssize_t>(1, H5Sget_simple_extent_npoints(s.id));
    std::vector<std::string> out;
    if (H5Tis_variable_str(t.id) > 0) {
        std::vector<char*> p(static_cast<size_t>(cnt), nullptr);
        H mt(H5Tcopy(H5T_C_S1));
        H5Tset_size(mt.id, H5T_VARIABLE);
        H5Aread(a.id, mt.id, p.data());
        for (char* c : p) { out.push_back(c ? c : ""); }
        H5Dvlen_reclaim(mt.id, s.id, H5P_DEFAULT, p.data());
    } else {
        const size_t sz = H5Tget_size(t.id);
        std::vector<char> buf(sz * size_t(cnt) + 1, 0);
        H mt(H5Tcopy(H5T_C_S1));
        H5Tset_size(mt.id, sz);
        H5Tset_strpad(mt.id, H5T_STR_NULLPAD);   // h5py writes fixed strings without a terminator (numpy S)
        H5Aread(a.id, mt.id, buf.data());
        for (hssize_t k = 0; k < cnt; ++k) {
            std::string v(buf.data() + size_t(k) * sz, sz);
            v.erase(std::find(v.begin(), v.end(), '\0'), v.end());
            out.push_back(v);
        }
    }
    return out;
}
std::string attr_string(hid_t o, const char* n) { return attr_strings(o, n).at(0); }

// numbers (real) or a compound (r, i): (re, im) pairs
std::vector<double> attr_reim(hid_t o, const char* n) {
    H a(H5Aopen(o, n, H5P_DEFAULT)), t(H5Aget_type(a.id)), s(H5Aget_space(a.id));
    const hssize_t cnt = std::max<hssize_t>(1, H5Sget_simple_extent_npoints(s.id));
    std::vector<double> v(2 * size_t(cnt), 0.0);
    if (H5Tget_class(t.id) == H5T_COMPOUND) {
        H ct(H5Tcreate(H5T_COMPOUND, 16));
        H5Tinsert(ct.id, "r", 0, H5T_NATIVE_DOUBLE);
        H5Tinsert(ct.id, "i", 8, H5T_NATIVE_DOUBLE);
        H5Aread(a.id, ct.id, v.data());
    } else {
        std::vector<double> r(static_cast<size_t>(cnt));
        H5Aread(a.id, H5T_NATIVE_DOUBLE, r.data());
        for (size_t k = 0; k < r.size(); ++k) v[2 * k] = r[k];
    }
    return v;
}
std::vector<double> attr_vec(hid_t o, const char* n) {
    const std::vector<double> v = attr_reim(o, n);
    std::vector<double> r;
    for (size_t k = 0; k < v.size(); k += 2) r.push_back(v[k]);
    return r;
}
double attr_num(hid_t o, const char* n) { return attr_vec(o, n).at(0); }

herr_t collect(hid_t, const char* name, const H5L_info2_t*, void* op) {
    static_cast<std::vector<std::string>*>(op)->push_back(name);
    return 0;
}

// the mesh laserEnvelope of a LASY file: header in QUARZ units
struct LasyMesh {
    std::unique_ptr<H> file, ds;
    std::string where;
    bool cart = false, vecpot = true;
    double omegaL = 0, unit = 1;                 // omega_L / omega_p; file values -> a or E / (m c omega_p / e)
    cd px = 1, py = 0;                           // normalized polarization
    std::vector<std::string> lab;
    std::vector<double> d, x0;                   // spacing and first node of the axes (1/omega_p, 1/k_p)
    hsize_t dims[3] = {0, 0, 0};
    size_t axis(const char* n) const {
        for (size_t k = 0; k < lab.size(); ++k)
            if (lab[k] == n) return k;
        throw std::runtime_error(where + "no axis " + n);
    }
    // a block of the data set (complex: re, im pairs)
    void read(const hsize_t* start, const hsize_t* count, std::vector<cd>& v) const {
        v.resize(size_t(count[0]) * count[1] * count[2]);
        H fs(H5Dget_space(ds->id)), ms(H5Screate_simple(3, count, nullptr)), ct(H5Tcreate(H5T_COMPOUND, 16));
        H5Tinsert(ct.id, "r", 0, H5T_NATIVE_DOUBLE);
        H5Tinsert(ct.id, "i", 8, H5T_NATIVE_DOUBLE);
        H5Sselect_hyperslab(fs.id, H5S_SELECT_SET, start, nullptr, count, nullptr);
        if (H5Dread(ds->id, ct.id, ms.id, fs.id, H5P_DEFAULT, v.data()) < 0)
            throw std::runtime_error(where + "cannot read the envelope (a complex compound r, i expected)");
    }
};

LasyMesh open_lasy(const LaserFileInput& in) {
    LasyMesh o;
    const double wp = 5.64146e4 * std::sqrt(in.n0_cm3), kp = wp / c_si, Ep = me_si * c_si * wp / e_si;
    (void)eps0_si;
    const std::string& where = o.where = in.path + ": ";
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    o.file = std::make_unique<H>(H5Fopen(in.path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
    const H& f = *o.file;
    if (f.id < 0) throw std::runtime_error(where + "cannot open the file");
    if (!has_attr(f.id, "openPMD")) throw std::runtime_error(where + "not an openPMD file");
    H data(H5Gopen2(f.id, "data", H5P_DEFAULT));
    if (data.id < 0) throw std::runtime_error(where + "no group data");
    long it = in.iteration;
    if (it < 0) {
        std::vector<std::string> names;
        H5Literate2(data.id, H5_INDEX_NAME, H5_ITER_INC, nullptr, collect, &names);
        for (const std::string& n : names) it = std::max(it, std::atol(n.c_str()));
    }
    std::string mp = has_attr(f.id, "meshesPath") ? attr_string(f.id, "meshesPath") : "meshes/";
    if (mp.empty() || mp.back() != '/') mp += '/';
    const std::string path = std::to_string(it) + "/" + mp + "laserEnvelope";
    if (H5Lexists(data.id, std::to_string(it).c_str(), H5P_DEFAULT) <= 0)
        throw std::runtime_error(where + "no iteration " + std::to_string(it));
    o.ds = std::make_unique<H>(H5Dopen2(data.id, path.c_str(), H5P_DEFAULT));
    const H& ds = *o.ds;
    if (ds.id < 0) throw std::runtime_error(where + "no mesh laserEnvelope in iteration " + std::to_string(it));
    const std::string geo = attr_string(ds.id, "geometry");
    const bool cart = o.cart = geo == "cartesian";
    if (!cart && geo != "thetaMode") throw std::runtime_error(where + "geometry " + geo + " (cartesian or thetaMode)");
    std::vector<std::string> lab = attr_strings(ds.id, "axisLabels");
    std::vector<double> sp = attr_vec(ds.id, "gridSpacing"), off = attr_vec(ds.id, "gridGlobalOffset");
    std::vector<double> pos = has_attr(ds.id, "position") ? attr_vec(ds.id, "position") : std::vector<double>(lab.size(), 0.0);
    if (has_attr(ds.id, "dataOrder") && attr_string(ds.id, "dataOrder") == "F") {
        std::reverse(lab.begin(), lab.end()); std::reverse(sp.begin(), sp.end());
        std::reverse(off.begin(), off.end()); std::reverse(pos.begin(), pos.end());
    }
    const size_t na = cart ? 3 : 2;
    if (lab.size() != na || sp.size() != na || off.size() != na || pos.size() != na)
        throw std::runtime_error(where + "expected " + std::to_string(na) + " axes");
    o.lab = lab;
    const double gu = has_attr(ds.id, "gridUnitSI") ? attr_num(ds.id, "gridUnitSI") : 1.0;
    const double usi = has_attr(ds.id, "unitSI") ? attr_num(ds.id, "unitSI") : 1.0;
    if (!has_attr(ds.id, "angularFrequency")) throw std::runtime_error(where + "no attribute angularFrequency");
    o.omegaL = attr_num(ds.id, "angularFrequency") / wp;
    cd &px = o.px, &py = o.py;
    if (has_attr(ds.id, "polarization")) {
        const std::vector<double> p = attr_reim(ds.id, "polarization");
        if (p.size() != 4) throw std::runtime_error(where + "polarization must have 2 entries");
        px = cd(p[0], p[1]); py = cd(p[2], p[3]);
    }
    const double pn = std::sqrt(std::norm(px) + std::norm(py));
    if (!(pn > 0)) throw std::runtime_error(where + "polarization is zero");
    px /= pn; py /= pn;
    const std::string field = has_attr(ds.id, "envelopeField") ? attr_string(ds.id, "envelopeField") : "normalized_vector_potential";
    const bool vecpot = o.vecpot = field == "normalized_vector_potential";
    if (!vecpot && field != "electric_field") throw std::runtime_error(where + "envelopeField " + field);
    H space(H5Dget_space(ds.id));
    if (H5Sget_simple_extent_ndims(space.id) != 3) throw std::runtime_error(where + "the envelope must have 3 dimensions");
    H5Sget_simple_extent_dims(space.id, o.dims, nullptr);
    o.unit = usi / (vecpot ? 1.0 : Ep);
    for (size_t k = 0; k < na; ++k) {
        const double f1 = lab[k] == "t" ? wp : kp;
        o.d.push_back(sp[k] * gu * f1);
        o.x0.push_back((off[k] + pos[k] * sp[k]) * gu * f1);
    }
    return o;
}

// reads the file's mode l (the envelope times the dominant polarization component) in QUARZ units
FileMode read_mode(const LasyMesh& o, const LaserFileInput& in, double& mode_loss, std::vector<std::string>& info) {
    const std::string& where = o.where;
    const bool cart = o.cart;
    const hsize_t* dims = o.dims;
    std::vector<cd> raw;
    { const hsize_t z[3] = {0, 0, 0}; o.read(z, dims, raw); }
    auto axis = [&](const char* n) { return o.axis(n); };
    auto R = [&](size_t q) { return raw[q]; };
    const double unit = o.unit;
    const size_t at = axis("t");
    FileMode m;
    m.du = o.d[at];
    m.u0 = o.x0[at];
    const int L = in.l;
    double all = 0, kept = 0;
    if (!cart) {
        const size_t ar = axis("r");
        const int nc = int(dims[0]), K = (nc - 1) / 2;
        m.nu = int(dims[1 + at]);
        const int nr0 = int(dims[1 + ar]);
        const double dr = o.d[ar], r0 = o.x0[ar];
        const size_t st[2] = {size_t(dims[2]), 1};
        // env = sum_k a_k e^{-i k theta}: a_0 = C_0, a_{+-k} = (C_k +- i S_k) / 2; e^{+i l theta} is a_{-l}
        auto mode = [&](int k, int n, int j) -> cd {
            auto C = [&](int comp) { return R(size_t(comp) * dims[1] * dims[2] + n * st[at] + j * st[ar]); };
            if (k == 0) return C(0);
            const int a = std::abs(k);
            if (a > K) return 0;
            return 0.5 * (C(2 * a - 1) + (k > 0 ? cd(0, 1) : cd(0, -1)) * C(2 * a));
        };
        m.dr = dr;
        m.nr = int(std::floor((r0 + (nr0 - 1) * dr) / dr + 1e-9)) + 1;   // nodes j dr from the axis
        m.e.assign(size_t(m.nu) * m.nr, cd(0));
        for (int n = 0; n < m.nu; ++n) {
            for (int j = 0; j < m.nr; ++j) {
                const double r = j * dr, y = (r - r0) / dr;
                cd v;
                if (y < 0) v = mode(-L, n, 0) * (L ? r / r0 : 1.0);
                else {
                    const int a = std::min(int(y), nr0 - 2);
                    const double w = std::min(1.0, y - a);
                    v = (1 - w) * mode(-L, n, a) + w * mode(-L, n, a + 1);
                }
                m.at(n, j) = unit * v;
            }
            for (int j = 0; j < nr0; ++j) {
                const double wr = std::max(r0 + j * dr, 0.25 * dr);
                for (int k = -K; k <= K; ++k) {
                    const double e = std::norm(mode(k, n, j)) * wr;
                    all += e;
                    if (k == -L) kept += e;
                }
            }
        }
        info.push_back(fmt("thetaMode file: %.0f modes, %.0f x %.0f (t, r)", K + 1, m.nu, nr0));
    } else {
        const size_t ax = axis("x"), ay = axis("y");
        const int nx = int(dims[ax]), ny = int(dims[ay]);
        const double dx = o.d[ax], dy = o.d[ay], x0 = o.x0[ax], y0 = o.x0[ay];
        const size_t st[3] = {size_t(dims[1] * dims[2]), size_t(dims[2]), 1};
        if (nx < 2 || ny < 2) throw std::runtime_error(where + "QUARZ needs a cartesian file with both transverse axes");
        const double Rm = std::min({x0 + (nx - 1) * dx, -x0, y0 + (ny - 1) * dy, -y0});
        m.dr = std::min(dx, dy);
        if (!(Rm > 2 * m.dr)) throw std::runtime_error(where + "the cartesian grid must contain its origin (the axis) well inside");
        m.nu = int(dims[at]);
        m.nr = int(std::floor(Rm / m.dr + 1e-9)) + 1;
        m.e.assign(size_t(m.nu) * m.nr, cd(0));
        const int nth = std::max(32, 8 * (std::abs(L) + 2));
        for (int n = 0; n < m.nu; ++n)
            for (int j = 0; j < m.nr; ++j) {
                cd s = 0;
                double e2 = 0;
                for (int q = 0; q < nth; ++q) {
                    const double ph = 2 * PI_ * q / nth, fx = (j * m.dr * std::cos(ph) - x0) / dx, fy = (j * m.dr * std::sin(ph) - y0) / dy;
                    const int ix = std::min(std::max(int(std::floor(fx)), 0), nx - 2), iy = std::min(std::max(int(std::floor(fy)), 0), ny - 2);
                    const double wx = std::min(1.0, std::max(0.0, fx - ix)), wy = std::min(1.0, std::max(0.0, fy - iy));
                    auto E = [&](int i, int k) { return R(n * st[at] + i * st[ax] + k * st[ay]); };
                    const cd e = (1 - wy) * ((1 - wx) * E(ix, iy) + wx * E(ix + 1, iy)) + wy * ((1 - wx) * E(ix, iy + 1) + wx * E(ix + 1, iy + 1));
                    s += e * std::polar(1.0, -L * ph);   // the e^{+i l theta} component
                    e2 += std::norm(e);
                }
                m.at(n, j) = unit * s / double(nth);
                const double wr = std::max(j * m.dr, 0.25 * m.dr);
                all += e2 / nth * wr; kept += std::norm(s / double(nth)) * wr;
            }
        info.push_back(fmt("cartesian file: %.0f x %.0f x %.0f (t, y, x), resampled on polar nodes around its origin", m.nu, ny, nx));
    }
    mode_loss = all > 0 ? std::max(0.0, 1 - kept / all) : 0.0;
    return m;
}
#endif
} // namespace

#ifndef QUARZ_USE_HDF5
bool laser_file_available() { return false; }
LaserFileResult laser_from_file(const LaserFileInput& in, const std::vector<double>&, const std::vector<double>&) {
    throw std::runtime_error("laser.file = " + in.path + ": this build has no HDF5 (configure with HDF5 to read LASY files)");
}
LaserFileResult laser_from_file_xyz(const LaserFileInput& in, const LaserFileBox&, const std::vector<double>&, const std::vector<double>&) {
    throw std::runtime_error("laser.file = " + in.path + ": this build has no HDF5 (configure with HDF5 to read LASY files)");
}
#else
bool laser_file_available() { return true; }

namespace {
// polarization: a linear (real up to a phase) or circular (|p_x| = |p_y|, 90 degrees) vector; the scalar envelope of
// QUARZ is the dominant component (circular: a_x = Re[a^ e^{...}], <a^2> = |a^|^2). Returns the factor of the envelope.
cd polarization(const LasyMesh& lm, const std::string& path, LaserFileResult& out) {
    const cd px = lm.px, py = lm.py;
    const double cross = std::abs((std::conj(px) * py).imag()), lin = std::abs((std::conj(px) * py).real());
    out.circular = std::abs(std::abs(px) - std::abs(py)) < 1e-6 && cross > 0.5 - 1e-6;
    if (!out.circular && cross > 1e-6 * (lin + 1e-300) && cross > 1e-9)
        throw std::runtime_error(path + ": elliptical polarization (QUARZ: linear or circular)");
    const cd pd = std::abs(px) >= std::abs(py) ? px : py;
    if (!out.circular) out.pol_angle = std::atan2((std::conj(pd) * py).real(), (std::conj(pd) * px).real());
    return out.circular ? pd : pd / std::abs(pd);
}
} // namespace

LaserFileResult laser_from_file(const LaserFileInput& in, const std::vector<double>& r, const std::vector<double>& xi) {
    if (!(in.n0_cm3 > 0)) throw std::runtime_error("laser.file needs the plasma density units.n0_cm3 (SI units of the file)");
    LaserFileResult out;
    const LasyMesh lm = open_lasy(in);
    const bool vecpot = lm.vecpot;
    out.omegaL = lm.omegaL;
    FileMode m = read_mode(lm, in, out.mode_loss, out.info);
    const cd pf = polarization(lm, in.path, out);
    for (cd& v : m.e) v *= pf;
    out.k0 = in.k0 > 0 ? in.k0 : out.omegaL;
    // peak and centroid at the file plane (the vector potential ~ E / omega_L for the report)
    double peak = 0, w = 0, wt = 0;
    for (int n = 0; n < m.nu; ++n)
        for (int j = 0; j < m.nr; ++j) {
            const double a = std::norm(m.at(n, j));
            peak = std::max(peak, std::sqrt(a));
            const double wr = std::max(j * m.dr, 0.25 * m.dr);
            w += a * wr; wt += a * wr * (m.u0 + n * m.du);
        }
    if (!(peak > 0)) throw std::runtime_error(in.path + ": the envelope (mode l = " + std::to_string(in.l) + ") is zero");
    const double tc = in.t_center < 1e299 ? in.t_center : wt / w;
    // spectrum: F[j][q] = sum_n f_n e^{+i Omega_q (u_n - Us)}, the full field (1/N) sum_q F e^{i Omega_q Us} e^{-i omega_q u}
    const int nt2 = [&] { int p = 1; while (p < 2 * m.nu) p <<= 1; return p; }(), offn = (nt2 - m.nu) / 2;
    const double Us = m.u0 - offn * m.du, dOm = 2 * PI_ / (nt2 * m.du);
    std::vector<cd> F(size_t(m.nr) * nt2, cd(0));
    for (int j = 0; j < m.nr; ++j) {
        cd* s = &F[size_t(j) * nt2];
        for (int n = 0; n < m.nu; ++n) s[offn + n] = m.at(n, j);
        fft(s, size_t(nt2), +1);
    }
    std::vector<double> pw(static_cast<size_t>(nt2), 0.0);
    for (int j = 0; j < m.nr; ++j)
        for (int q = 0; q < nt2; ++q) pw[size_t(q)] += std::norm(F[size_t(j) * nt2 + q]) * std::max(j * m.dr, 0.25 * m.dr);
    const double pmax = *std::max_element(pw.begin(), pw.end());
    int qlo = nt2, qhi = -nt2;
    for (int q = 0; q < nt2; ++q) {
        const int qs = q < nt2 / 2 ? q : q - nt2;
        if (pw[size_t(q)] > 1e-12 * pmax && out.omegaL + qs * dOm > 0) { qlo = std::min(qlo, qs); qhi = std::max(qhi, qs); }
    }
    if (qhi < qlo) throw std::runtime_error(in.path + ": no propagating frequency in the spectrum");
    const int nq = qhi - qlo + 1;
    // the vector potential per frequency: A = E / (i omega) (E-field files); rescale to a0 at the file plane
    std::vector<cd> A(size_t(m.nr) * nq);
    for (int j = 0; j < m.nr; ++j)
        for (int q = 0; q < nq; ++q) {
            const int qi = ((qlo + q) % nt2 + nt2) % nt2;
            const double om = out.omegaL + (qlo + q) * dOm;
            A[size_t(j) * nq + q] = F[size_t(j) * nt2 + qi] * std::polar(1.0, (qlo + q) * dOm * Us) / double(nt2) *
                                    (vecpot ? cd(1) : cd(0, -1) / om);
        }
    // peak |a^| at the file plane from the spectrum (inverse transform on the file's times)
    double apk = 0;
    for (int j = 0; j < m.nr; ++j)
        for (int n = 0; n < m.nu; n += 1) {
            const double u = m.u0 + n * m.du;
            cd s = 0;
            for (int q = 0; q < nq; ++q) s += A[size_t(j) * nq + q] * std::polar(1.0, -(out.omegaL + (qlo + q) * dOm) * u);
            apk = std::max(apk, std::abs(s));
        }
    const double scale = in.a0 > 0 ? in.a0 / apk : 1.0;
    out.peak_file = apk * scale;
    // Hankel transform of order nu = |l| and the inverse as a Fourier-Bessel series in a disk of radius Rb:
    // a(r) = sum_p w_p F(kappa_p) J_nu(kappa_p r), kappa_p = j_(nu,p) / Rb, w_p = 2 / (Rb J_(nu+1)(j_(nu,p)))^2. It is exact for a
    // pulse inside Rb = 2 (R_file + R_box); a sum on uniform kappa has an end-point error at kappa = 0 that grows with r.
    const int ord = std::abs(in.l);
    double rmax = 0;
    for (double x : r) rmax = std::max(rmax, x);
    const double Rf = (m.nr - 1) * m.dr, Rn = std::max(Rf, rmax), Rb = 2 * (Rf + Rn);
    const double wmax = out.omegaL + qhi * dOm, kmax = std::min(PI_ / m.dr, wmax);
    std::vector<double> kapv = bessel_zeros(ord, std::max(2, int(kmax * Rb / PI_) + 1)), wp(kapv.size());
    while (kapv.size() > 2 && kapv.back() > kmax * Rb) kapv.pop_back();
    const int nk = int(kapv.size());
    for (int p = 0; p < nk; ++p) {
        const double q = Rb * std::cyl_bessel_j(ord + 1.0, kapv[size_t(p)]);
        wp[size_t(p)] = 2 / (q * q);
        kapv[size_t(p)] /= Rb;
    }
    std::vector<cd> G(size_t(nq) * nk, cd(0));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int p = 0; p < nk; ++p) {
        const std::vector<double> W = hankel_weights(ord, kapv[size_t(p)], m.dr, m.nr);
        for (int q = 0; q < nq; ++q) {
            cd s = 0;
            for (int j = 0; j < m.nr; ++j) s += A[size_t(j) * nq + q] * W[size_t(j)];
            G[size_t(q) * nk + p] = s * wp[size_t(p)] * scale;
        }
    }
    std::vector<double> beta(size_t(nq) * nk, 0.0);
    std::vector<char> prop(size_t(nq) * nk, 0);
    double e_all = 0, e_kept = 0;
    for (int q = 0; q < nq; ++q) {
        const double om = out.omegaL + (qlo + q) * dOm;
        for (int p = 0; p < nk; ++p) {
            const double kz2 = om * om - kapv[size_t(p)] * kapv[size_t(p)];
            const double e = std::norm(G[size_t(q) * nk + p]) / wp[size_t(p)];
            e_all += e;
            if (kz2 > 0) { beta[size_t(q) * nk + p] = std::sqrt(kz2) - om; prop[size_t(q) * nk + p] = 1; e_kept += e; }
        }
    }
    // the snapshot: S(xi, kappa) = sum_q G e^{i beta dz(xi)} e^{-i omega_q u(xi)}, a^(r, xi) = e^{i k0 xi} sum_p S J(kappa r)
    const int nx = int(xi.size()), nrq = int(r.size());
    out.a.assign(size_t(nx) * nrq, cd(0));
    std::vector<double> J(size_t(nrq) * nk);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int j = 0; j < nrq; ++j)
        for (int p = 0; p < nk; ++p) J[size_t(j) * nk + p] = std::cyl_bessel_j(double(ord), kapv[size_t(p)] * r[size_t(j)]);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int k = 0; k < nx; ++k) {
        const double dz = -(in.file_z + xi[size_t(k)] - in.xi0), u = xi[size_t(k)] - in.xi0 + tc;
        std::vector<cd> S(static_cast<size_t>(nk), cd(0));
        for (int q = 0; q < nq; ++q) {
            const double om = out.omegaL + (qlo + q) * dOm;
            const cd ph = std::polar(1.0, -om * u);
            for (int p = 0; p < nk; ++p)
                if (prop[size_t(q) * nk + p]) S[size_t(p)] += G[size_t(q) * nk + p] * ph * std::polar(1.0, beta[size_t(q) * nk + p] * dz);
        }
        const cd car = std::polar(1.0, out.k0 * xi[size_t(k)]);
        for (int j = 0; j < nrq; ++j) {
            cd s = 0;
            const double* Jj = &J[size_t(j) * nk];
            for (int p = 0; p < nk; ++p) s += S[size_t(p)] * Jj[p];
            out.a[size_t(k) * nrq + j] = car * s;
        }
    }
    out.info.push_back(fmt("omega_L / omega_p = %.6g, ", out.omegaL) + (vecpot ? "vector potential, " : "electric field, ") +
                       std::string(out.circular ? "circular" : "linear") +
                       " polarization" + fmt(", mode e^{i %.0f theta} (other modes: %.2g of the energy, dropped)", in.l, out.mode_loss));
    out.info.push_back(fmt("peak |a^| at the file plane %.4g, t_center %.6g (1/omega_p) of the file at xi0", out.peak_file, tc) +
                       fmt(", file plane %.6g (1/k_p) ahead of the pulse centre", in.file_z));
    out.info.push_back(fmt("exact vacuum propagation per (omega, kappa): FFT %.0f (%.0f frequencies), %.0f radial wavenumbers", nt2, nq, nk) +
                       fmt(", %.2g of the energy evanescent, dropped", e_all > 0 ? 1 - e_kept / e_all : 0.0));
    return out;
}

// Geometry xyz: the whole transverse structure of the file. Per frequency the envelope is transformed to plane waves
// (k_x, k_y), propagated exactly from the file plane to the slice and summed on the x nodes:
//   a(x, y) = 1/L_y sum_{k_y = 2 pi m/L_y} e^{i k_y y} int dk_x/(2 pi) e^{i k_x x} F(k_x, k_y),   F = int int a e^{-i k x} dx dy.
// The sum over the harmonics of the box is the pulse plus its periodic images in y (Poisson), as the box has it. The k_x
// integral is a sum with a step dk that keeps the images 4 (R_file + R_box) away.
// cartesian files: F from the sum over the file's nodes (exact for a band-limited pulse), read in blocks of rows y;
// thetaMode files: every mode e^{i m theta} gives 2 pi (-i)^|m| e^{i m phi} H_|m|(kappa) (Hankel transform as in RZ).
LaserFileResult laser_from_file_xyz(const LaserFileInput& in, const LaserFileBox& box, const std::vector<double>& x,
                                    const std::vector<double>& xi) {
    if (!(in.n0_cm3 > 0)) throw std::runtime_error("laser.file needs the plasma density units.n0_cm3 (SI units of the file)");
    LaserFileResult out;
    const LasyMesh lm = open_lasy(in);
    out.omegaL = lm.omegaL;
    const cd pf = polarization(lm, in.path, out) * lm.unit;
    out.k0 = in.k0 > 0 ? in.k0 : out.omegaL;
    const bool vecpot = lm.vecpot;
    const double wL = out.omegaL;
    const int K = box.K, nky = 2 * K + 1, M = int(x.size()), nxi = int(xi.size());
    double Rn = 0;
    for (double v : x) Rn = std::max(Rn, std::abs(v));

    const size_t at = lm.axis("t");
    const double du = lm.d[at], u0 = lm.x0[at];
    int nt, nx = 0, ny = 0;
    double dx, dy = 0, fx0 = 0, fy0 = 0, Rf;
    std::vector<FileMode> modes;      // thetaMode: m = -Km .. Km
    int Km = 0;
    size_t ax = 0, ay = 0;
    if (lm.cart) {
        ax = lm.axis("x"); ay = lm.axis("y");
        nt = int(lm.dims[at]); nx = int(lm.dims[ax]); ny = int(lm.dims[ay]);
        dx = lm.d[ax]; dy = lm.d[ay]; fx0 = lm.x0[ax]; fy0 = lm.x0[ay];
        if (nx < 2 || ny < 2) throw std::runtime_error(lm.where + "QUARZ needs a cartesian file with both transverse axes");
        Rf = std::max(std::abs(fx0), std::abs(fx0 + (nx - 1) * dx));
        out.info.push_back(fmt("cartesian file: %.0f x %.0f x %.0f (t, y, x)", nt, ny, nx));
    } else {
        Km = (int(lm.dims[0]) - 1) / 2;
        std::vector<std::string> dum;
        double loss = 0;
        for (int m = -Km; m <= Km; ++m) {
            LaserFileInput q = in;
            q.l = m;
            modes.push_back(read_mode(lm, q, loss, dum));
            for (cd& v : modes.back().e) v *= pf / lm.unit;    // (read_mode applies the unit)
        }
        nt = modes[0].nu; dx = modes[0].dr; Rf = (modes[0].nr - 1) * dx;
        out.info.push_back(fmt("thetaMode file: %.0f modes, %.0f x %.0f (t, r)", Km + 1, nt, modes[0].nr));
    }
    const int nt2 = [&] { int p = 1; while (p < 2 * nt) p <<= 1; return p; }(), offn = (nt2 - nt) / 2;
    const double Us = u0 - offn * du, dOm = 2 * PI_ / (nt2 * du);
    const double dkx = 2 * PI_ / (4 * (Rf + Rn)), dky = 2 * PI_ / box.Ly;
    const int kxm = std::max(2, int(std::floor(PI_ / dx / dkx)));      // k_x = p dkx, |p| <= kxm: the band of the file

    // blocks of rows y of a cartesian file: b[(n * rows + i) * nx + j] = envelope at (t_n, y_(i0 + i), x_j)
    const int ry = lm.cart ? std::max(1, std::min(ny, int((size_t(1) << 22) / (size_t(nt) * nx)) + 1)) : 0;
    auto block = [&](int i0, int rows, std::vector<cd>& b) {
        hsize_t st[3], ct[3];
        st[at] = 0; ct[at] = nt; st[ax] = 0; ct[ax] = nx; st[ay] = i0; ct[ay] = rows;
        std::vector<cd> raw;
        lm.read(st, ct, raw);
        size_t s[3] = {size_t(ct[1]) * ct[2], size_t(ct[2]), 1};
        b.resize(raw.size());
        for (int n = 0; n < nt; ++n)
            for (int i = 0; i < rows; ++i)
                for (int j = 0; j < nx; ++j) b[(size_t(n) * rows + i) * nx + j] = pf * raw[n * s[at] + i * s[ay] + j * s[ax]];
    };
    // one time series -> its spectrum F_q = sum_n f_n e^{i Omega_q (u_n - Us)}
    auto spectrum = [&](const cd* f, size_t stride, std::vector<cd>& w) {
        w.assign(size_t(nt2), cd(0));
        for (int n = 0; n < nt; ++n) w[size_t(offn + n)] = f[size_t(n) * stride];
        fft(w.data(), size_t(nt2), +1);
    };

    // ---- pass 1: energy, centroid, power per frequency (and per k_x for a cartesian file)
    double e0 = 0, et = 0;
    std::vector<double> pw(size_t(nt2), 0.0), pk(size_t(kxm) + 1, 0.0);
    std::vector<cd> ex;                // e^{-i k_x x_j}
    if (lm.cart) {
        ex.resize(size_t(2 * kxm + 1) * nx);
        for (int p = -kxm; p <= kxm; ++p)
            for (int j = 0; j < nx; ++j) ex[size_t(p + kxm) * nx + j] = std::polar(1.0, -p * dkx * (fx0 + j * dx));
        std::vector<cd> b;
        for (int i0 = 0; i0 < ny; i0 += ry) {
            const int rows = std::min(ry, ny - i0);
            block(i0, rows, b);
            for (int n = 0; n < nt; ++n)
                for (size_t q = 0; q < size_t(rows) * nx; ++q) { const double a = std::norm(b[size_t(n) * rows * nx + q]); e0 += a; et += a * (u0 + n * du); }
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<double> pl(size_t(nt2), 0.0), kl(size_t(kxm) + 1, 0.0);
                std::vector<cd> w;
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
                for (int ij = 0; ij < rows * nx; ++ij) {
                    spectrum(&b[size_t(ij)], size_t(rows) * nx, w);
                    for (int q = 0; q < nt2; ++q) pl[size_t(q)] += std::norm(w[size_t(q)]);
                }
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
                for (int ni = 0; ni < nt * rows; ++ni)
                    for (int p = -kxm; p <= kxm; ++p) {
                        cd s = 0;
                        const cd *f = &b[size_t(ni) * nx], *e = &ex[size_t(p + kxm) * nx];
                        for (int j = 0; j < nx; ++j) s += f[j] * e[j];
                        kl[size_t(std::abs(p))] += std::norm(s);
                    }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    for (int q = 0; q < nt2; ++q) pw[size_t(q)] += pl[size_t(q)];
                    for (int p = 0; p <= kxm; ++p) pk[size_t(p)] += kl[size_t(p)];
                }
            }
        }
        e0 *= dx * dy; et *= dx * dy;
    } else {
        for (const FileMode& m : modes)
            for (int j = 0; j < m.nr; ++j) {
                const double wr = 2 * PI_ * dx * (j ? j * dx : 0.125 * dx);
                std::vector<cd> w;
                for (int n = 0; n < nt; ++n) { const double a = std::norm(m.e[size_t(n) * m.nr + j]) * wr; e0 += a; et += a * (u0 + n * du); }
                spectrum(&m.e[size_t(j)], size_t(m.nr), w);
                for (int q = 0; q < nt2; ++q) pw[size_t(q)] += std::norm(w[size_t(q)]) * wr;
            }
    }
    if (!(e0 > 0)) throw std::runtime_error(in.path + ": the envelope is zero");
    const double tc = in.t_center < 1e299 ? in.t_center : et / e0;
    const double pmax = *std::max_element(pw.begin(), pw.end());
    int qlo = nt2, qhi = -nt2;
    for (int q = 0; q < nt2; ++q) {
        const int qs = q < nt2 / 2 ? q : q - nt2;
        if (pw[size_t(q)] > 1e-12 * pmax && wL + qs * dOm > 0) { qlo = std::min(qlo, qs); qhi = std::max(qhi, qs); }
    }
    if (qhi < qlo) throw std::runtime_error(in.path + ": no propagating frequency in the spectrum");
    const int nq = qhi - qlo + 1;
    int P = kxm;                       // k_x cut: above it less than 1e-13 of the largest power
    if (lm.cart) {
        const double km = *std::max_element(pk.begin(), pk.end());
        while (P > 2 && pk[size_t(P)] < 1e-13 * km) --P;
    }
    // spectrum of A at the file plane: a(u) = sum_q A_q e^{-i omega_q u}; E-field files: A = E / (i omega)
    std::vector<cd> cq(static_cast<size_t>(nq));
    std::vector<int> qi(static_cast<size_t>(nq));
    for (int q = 0; q < nq; ++q) {
        const double om = wL + (qlo + q) * dOm;
        qi[size_t(q)] = ((qlo + q) % nt2 + nt2) % nt2;
        cq[size_t(q)] = std::polar(1.0, (qlo + q) * dOm * Us) / double(nt2) * (vecpot ? cd(1) : cd(0, -1) / om);
    }
    // largest |a| of one time series from its spectrum
    auto series_peak = [&](const std::vector<cd>& A) {
        std::vector<cd> w(size_t(nt2), cd(0));
        for (int q = 0; q < nq; ++q) w[size_t(qi[size_t(q)])] = A[size_t(q)] * std::polar(1.0, -(qlo + q) * dOm * Us);
        fft(w.data(), size_t(nt2), -1);
        double s = 0;
        for (int n = 0; n < nt; ++n) s = std::max(s, std::abs(w[size_t(offn + n)]));
        return s;
    };

    // ---- pass 2: G[q][m][p] = F(k_x = p dkx, k_y = m dky) at omega_q
    double apk = 0, ea = 0;            // peak |a| and energy (sum over omega) at the file plane
    int nkx = 2 * P + 1;
    std::vector<cd> G;
    if (lm.cart) {
        G.assign(size_t(nq) * nky * nkx, cd(0));
        std::vector<cd> b, X;
        for (int i0 = 0; i0 < ny; i0 += ry) {
            const int rows = std::min(ry, ny - i0);
            block(i0, rows, b);
            X.assign(size_t(nq) * rows * nkx, cd(0));
            std::vector<cd> S(size_t(nq) * rows * nx);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(max : apk) reduction(+ : ea)
#endif
            for (int ij = 0; ij < rows * nx; ++ij) {
                std::vector<cd> w, A(static_cast<size_t>(nq));
                spectrum(&b[size_t(ij)], size_t(rows) * nx, w);
                for (int q = 0; q < nq; ++q) {
                    A[size_t(q)] = w[size_t(qi[size_t(q)])] * cq[size_t(q)];
                    S[size_t(q) * rows * nx + ij] = A[size_t(q)];
                    ea += std::norm(A[size_t(q)]) * dx * dy;
                }
                apk = std::max(apk, series_peak(A));
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
            for (int q = 0; q < nq; ++q) {
                for (int i = 0; i < rows; ++i)
                    for (int p = 0; p < nkx; ++p) {
                        cd s = 0;
                        const cd *f = &S[(size_t(q) * rows + i) * nx], *e = &ex[size_t(p - P + kxm) * nx];
                        for (int j = 0; j < nx; ++j) s += f[j] * e[j];
                        X[(size_t(q) * rows + i) * nkx + p] = s * dx * dy;
                    }
                for (int m = -K; m <= K; ++m)
                    for (int i = 0; i < rows; ++i) {
                        const cd ph = std::polar(1.0, -m * dky * (fy0 + (i0 + i) * dy + box.y0));
                        cd* g = &G[(size_t(q) * nky + (m + K)) * nkx];
                        const cd* v = &X[(size_t(q) * rows + i) * nkx];
                        for (int p = 0; p < nkx; ++p) g[p] += ph * v[p];
                    }
            }
        }
    } else {
        const int nr = modes[0].nr, nm = 2 * Km + 1;
        std::vector<cd> A(size_t(nm) * nq * nr);       // [mode][q][r]
        for (int l = 0; l < nm; ++l)
            for (int j = 0; j < nr; ++j) {
                std::vector<cd> w;
                spectrum(&modes[size_t(l)].e[size_t(j)], size_t(nr), w);
                for (int q = 0; q < nq; ++q) {
                    const cd v = w[size_t(qi[size_t(q)])] * cq[size_t(q)];
                    A[(size_t(l) * nq + q) * nr + j] = v;
                    ea += std::norm(v) * 2 * PI_ * dx * (j ? j * dx : 0.125 * dx);
                }
            }
        const int nth = Km ? 8 * (Km + 1) : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(max : apk)
#endif
        for (int j = 0; j < nr; ++j)
            for (int h = 0; h < nth; ++h) {
                std::vector<cd> v(size_t(nq), cd(0));
                for (int l = 0; l < nm; ++l)
                    for (int q = 0; q < nq; ++q) v[size_t(q)] += A[(size_t(l) * nq + q) * nr + j] * std::polar(1.0, (l - Km) * 2 * PI_ * h / nth);
                apk = std::max(apk, series_peak(v));
            }
        // k_x cut from the radial spectrum at k_y = 0
        auto transform = [&](double kap, std::vector<cd>& Hq) {       // Hq[l][q] = H_|m|(kappa)
            Hq.assign(size_t(nm) * nq, cd(0));
            for (int a = 0; a <= Km; ++a) {
                const std::vector<double> W = hankel_weights(a, kap, dx, nr);
                for (int sg = 0; sg < (a ? 2 : 1); ++sg) {
                    const int l = Km + (sg ? -a : a);
                    for (int q = 0; q < nq; ++q) {
                        cd s = 0;
                        const cd* f = &A[(size_t(l) * nq + q) * nr];
                        for (int j = 0; j < nr; ++j) s += f[j] * W[size_t(j)];
                        Hq[size_t(l) * nq + q] = s;
                    }
                }
            }
        };
        std::vector<double> pr(size_t(kxm) + 1, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for (int p = 0; p <= kxm; ++p) {
            std::vector<cd> Hq;
            transform(p * dkx, Hq);
            for (const cd& v : Hq) pr[size_t(p)] += std::norm(v);
        }
        const double km = *std::max_element(pr.begin(), pr.end());
        while (P > 2 && pr[size_t(P)] < 1e-13 * km) --P;
        nkx = 2 * P + 1;
        G.assign(size_t(nq) * nky * nkx, cd(0));
        const double kc2 = (P * dkx) * (P * dkx) * (1 + 1e-12);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(dynamic)
#endif
        for (int m = 0; m <= K; ++m)
            for (int p = 0; p <= P; ++p) {
                const double kx = p * dkx, ky = m * dky, k2 = kx * kx + ky * ky;
                if (k2 > kc2) continue;
                std::vector<cd> Hq;
                transform(std::sqrt(k2), Hq);
                for (int sx = -1; sx <= 1; sx += 2)
                    for (int sy = -1; sy <= 1; sy += 2) {
                        if ((p == 0 && sx > 0) || (m == 0 && sy > 0)) continue;
                        const double phi = std::atan2(sy * ky, sx * kx);
                        const cd sh = std::polar(2 * PI_, -sy * ky * box.y0);
                        for (int l = 0; l < nm; ++l) {
                            const int mm = l - Km;
                            const cd f = sh * std::polar(1.0, mm * phi - 0.5 * PI_ * std::abs(mm));
                            for (int q = 0; q < nq; ++q)
                                G[(size_t(q) * nky + (sy * m + K)) * nkx + (sx * p + P)] += f * Hq[size_t(l) * nq + q];
                        }
                    }
            }
    }
    const double scale = in.a0 > 0 ? in.a0 / apk : 1.0;
    out.peak_file = apk * scale;

    // ---- weights of the inverse transform, energies, evanescent waves
    double ek = 0, ev = 0, eo = 0;
    const double wk = dkx / (2 * PI_) / box.Ly;
    for (int q = 0; q < nq; ++q) {
        const double om = wL + (qlo + q) * dOm;
        for (int m = -K; m <= K; ++m)
            for (int p = -P; p <= P; ++p) {
                cd& g = G[(size_t(q) * nky + (m + K)) * nkx + (p + P)];
                const double e = std::norm(g) * wk;
                ek += e;
                eo += 0.25 * std::norm(g - G[(size_t(q) * nky + (m + K)) * nkx + (-p + P)]) * wk;   // (before the weight, see below)
                if (!(om * om - p * p * dkx * dkx - m * m * dky * dky > 0)) ev += e;
            }
        for (int m = -K; m <= K; ++m)
            for (int p = -P; p <= P; ++p) {
                cd& g = G[(size_t(q) * nky + (m + K)) * nkx + (p + P)];
                g *= om * om - p * p * dkx * dkx - m * m * dky * dky > 0 ? wk * scale : 0.0;
            }
    }
    out.ky_loss = 1 - ek / ea;
    out.odd_loss = box.even ? eo / ek : 0.0;

    // ---- the snapshot, in blocks of slices (the phases of a uniform step in xi by multiplication)
    std::vector<cd> cx(size_t(M) * nkx);
    for (int j = 0; j < M; ++j)
        for (int p = -P; p <= P; ++p) {
            const double ph = p * dkx * x[size_t(j)];
            cx[size_t(j) * nkx + (p + P)] = box.even ? cd(std::cos(ph)) : std::polar(1.0, ph);
        }
    out.a.assign(size_t(nxi) * nky * M, cd(0));
    const double dxi = nxi > 1 ? xi[1] - xi[0] : 0.0;
    const int nb = 16;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int k0 = 0; k0 < nxi; k0 += nb) {
        const int k1 = std::min(nxi, k0 + nb), nk = k1 - k0;
        const size_t nG = size_t(nky) * nkx;
        std::vector<cd> S(size_t(nk) * nG, cd(0));
        const double dz = -(in.file_z + xi[size_t(k0)] - in.xi0), u = xi[size_t(k0)] - in.xi0 + tc;
        for (int q = 0; q < nq; ++q) {
            const double om = wL + (qlo + q) * dOm;
            for (int m = -K; m <= K; ++m)
                for (int p = -P; p <= P; ++p) {
                    const size_t g = size_t(m + K) * nkx + (p + P);
                    cd v = G[size_t(q) * nG + g];
                    if (v == cd(0)) continue;
                    const double beta = std::sqrt(om * om - p * p * dkx * dkx - m * m * dky * dky) - om;
                    v *= std::polar(1.0, beta * dz - om * u);
                    const cd st = std::polar(1.0, -(beta + om) * dxi);
                    for (int k = 0; k < nk; ++k) { S[size_t(k) * nG + g] += v; v *= st; }
                }
        }
        std::vector<cd> c(static_cast<size_t>(nky));
        for (int k = 0; k < nk; ++k) {
            const cd car = std::polar(1.0, out.k0 * xi[size_t(k0 + k)]);
            cd* o = &out.a[size_t(k0 + k) * nky * M];
            for (int j = 0; j < M; ++j) {
                for (int m = 0; m < nky; ++m) {
                    cd s = 0;
                    const cd *f = &S[size_t(k) * nG + size_t(m) * nkx], *e = &cx[size_t(j) * nkx];
                    for (int p = 0; p < nkx; ++p) s += f[p] * e[p];
                    c[size_t(m)] = car * s;
                }
                // e^{i k_y y} = (-1)^m e^{i m K_0 y'}, y' = y + Ly/2: rows 1, cos(m K_0 y'), sin(m K_0 y')
                o[j] = c[size_t(K)];
                for (int m = 1; m <= K; ++m) {
                    const double sg = m % 2 ? -1.0 : 1.0;
                    const cd cp = sg * c[size_t(K + m)], cm = sg * c[size_t(K - m)];
                    o[size_t(2 * m - 1) * M + j] = cp + cm;
                    o[size_t(2 * m) * M + j] = cd(0, 1) * (cp - cm);
                }
            }
        }
    }
    out.info.push_back(fmt("omega_L / omega_p = %.6g, ", wL) + (vecpot ? "vector potential, " : "electric field, ") +
                       (out.circular ? std::string("circular polarization") : fmt("linear polarization at %.4g rad to x", out.pol_angle)));
    out.info.push_back(fmt("peak |a^| at the file plane %.4g, t_center %.6g (1/omega_p) of the file at xi0", out.peak_file, tc) +
                       fmt(", file plane %.6g (1/k_p) ahead of the pulse centre", in.file_z));
    out.info.push_back(fmt("exact vacuum propagation per plane wave: %.0f frequencies, %.0f k_x, %.0f k_y (the modes of the box)", nq, nkx, nky) +
                       fmt("; %.2g of the energy beyond grid.ky_modes, %.2g evanescent, dropped", std::max(0.0, out.ky_loss), ev / ek));
    return out;
}
#endif

} // namespace quarz
