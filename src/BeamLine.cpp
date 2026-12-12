#include "BeamLine.hpp"

#include "Config.hpp"
#include "Ionization.hpp"   // ion_mix, ion_rand (counter-based random numbers)
#include "Particles.hpp"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace quarz {

namespace {

const double kPi = 3.14159265358979323846;

// "<number> <unit>" with one of the units of the table; a plain number is in normalized units (returns false)
bool unit_value(const std::string& text, const char* const* names, const double* factors, int n, double& value,
                const std::string& what) {
    size_t pos = 0;
    double x = 0;
    try { x = std::stod(text, &pos); } catch (...) { pos = 0; }
    if (pos == 0) throw std::runtime_error(what + " is not a number: " + text);
    std::string u = text.substr(pos);
    while (!u.empty() && (u.front() == ' ' || u.front() == '\t')) u.erase(u.begin());
    while (!u.empty() && (u.back() == ' ' || u.back() == '\t')) u.pop_back();
    value = x;
    if (u.empty()) return false;
    for (int i = 0; i < n; ++i)
        if (u == names[i]) { value = x * factors[i]; return true; }
    std::string all;
    for (int i = 0; i < n; ++i) all += std::string(i ? " " : "") + names[i];
    throw std::runtime_error(what + " = " + text + ": unknown unit '" + u + "' (" + all + "; no unit: normalized)");
}

double omega_p(const Config& cfg, const std::string& what) {
    const double n0 = cfg.n0_cm3();
    if (!(n0 > 0)) throw std::runtime_error(what + " with a unit needs the reference density units.n0");
    return 5.64146e4 * std::sqrt(n0);
}

// magnetic field: T mT kG G -> e B / (m_e omega_p)
double read_field(const Config& cfg, const std::string& key) {
    static const char* const names[] = {"T", "mT", "kG", "G"};
    static const double fac[] = {1.0, 1e-3, 0.1, 1e-4};
    double v;
    if (!unit_value(cfg.get_string(key), names, fac, 4, v, key)) return v;
    return v * 1.75882001076e11 / omega_p(cfg, key);
}

// gradient: T/m T/mm kT/m -> normalized field per c/omega_p
double read_gradient(const Config& cfg, const std::string& key) {
    static const char* const names[] = {"T/m", "T/mm", "kT/m", "T/cm"};
    static const double fac[] = {1.0, 1e3, 1e3, 1e2};
    double v;
    if (!unit_value(cfg.get_string(key), names, fac, 4, v, key)) return v;
    const double wp = omega_p(cfg, key);
    return v * 1.75882001076e11 / wp * 2.99792458e8 / wp;
}

// sextupole strength s = d^2 B_y / dx^2: T/m^2 T/cm^2 T/mm^2 kT/m^2 -> normalized field per (c/omega_p)^2
double read_strength(const Config& cfg, const std::string& key) {
    static const char* const names[] = {"T/m^2", "T/cm^2", "T/mm^2", "kT/m^2"};
    static const double fac[] = {1.0, 1e4, 1e6, 1e3};
    double v;
    if (!unit_value(cfg.get_string(key), names, fac, 4, v, key)) return v;
    const double wp = omega_p(cfg, key), d = 2.99792458e8 / wp;
    return v * 1.75882001076e11 / wp * d * d;
}

// momentum: eV/c ... TeV/c -> p / (m c) of a particle of mass m (m_e); plain number: already p / (m c)
double read_momentum(const Config& cfg, const std::string& key, double m) {
    static const char* const names[] = {"eV/c", "keV/c", "MeV/c", "GeV/c", "TeV/c"};
    static const double fac[] = {1e-6, 1e-3, 1.0, 1e3, 1e6};
    double v;
    if (!unit_value(cfg.get_string(key), names, fac, 5, v, key)) return v;
    return v / (m * kElectronMassMeV);
}

std::string kind_of(const Config& cfg, const std::string& name, const std::string& user) {
    if (!cfg.has(name + ".element"))
        throw std::runtime_error(user + ": there is no beam-line element '" + name + "' (blocks quadrupole, sextupole, plasma_lens, "
                                 "solenoid, dipole, drift, slit, aperture, each '<kind> <name> { ... }')");
    return cfg.get_string(name + ".element");
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// elements on the axis of the run
// ---------------------------------------------------------------------------------------------------------------
std::vector<BoxElement> read_box_elements(const Config& cfg) {
    std::vector<BoxElement> out;
    // the elements that belong to a line are placed by the line, not on the axis of the run
    std::vector<std::string> in_line;
    for (const auto& ln : cfg.get_list("lines"))
        for (const auto& e : cfg.get_list(ln + ".elements")) in_line.push_back(e);
    for (const auto& n : cfg.get_list("elements")) {
        const std::string kind = cfg.get_string(n + ".element");
        bool lined = false;
        for (const auto& e : in_line) lined = lined || e == n;
        if (lined) {
            if (cfg.has(n + ".z_start"))
                throw std::runtime_error("element '" + n + "' belongs to a line: it is placed by the order of the line, not by " +
                                         n + ".z_start");
            continue;
        }
        if (kind != "quadrupole" && kind != "plasma_lens" && kind != "solenoid")
            throw std::runtime_error("element '" + n + "' (" + kind + ") is not part of a line. On the axis of the run only "
                                     "quadrupole, plasma_lens and solenoid act (with z_start); dipole, sextupole, drift, slit and aperture "
                                     "belong to a line (line <name> { elements = ... })");
        BoxElement e;
        e.name = n;
        e.kind = kind == "quadrupole" ? EXT_QUAD : (kind == "plasma_lens" ? EXT_LENS : EXT_SOLENOID);
        e.z0 = cfg.get_double(n + ".z_start");
        const double L = cfg.get_double(n + ".length");
        if (!(L > 0)) throw std::runtime_error(n + ".length must be positive");
        e.z1 = e.z0 + L;
        e.g = e.kind == EXT_SOLENOID ? read_field(cfg, n + ".field") : read_gradient(cfg, n + ".gradient");
        e.R2 = 0; e.ramp = 0;
        if (e.kind == EXT_LENS && cfg.has(n + ".radius")) { const double R = cfg.get_double(n + ".radius"); e.R2 = R * R; }
        if (e.kind == EXT_SOLENOID) {
            e.ramp = cfg.get_double(n + ".ramp", 0.0);
            if (e.ramp < 0 || 2 * e.ramp > L) throw std::runtime_error(n + ".ramp: need 0 <= 2 ramp <= length");
        }
        out.push_back(e);
    }
    return out;
}

std::string describe_box_elements(const std::vector<BoxElement>& el) {
    std::ostringstream o;
    for (const auto& e : el) {
        o << "  " << (e.kind == EXT_QUAD ? "quadrupole" : (e.kind == EXT_LENS ? "plasma lens" : "solenoid")) << " '" << e.name
          << "': z = " << e.z0 << " ... " << e.z1 << ", " << (e.kind == EXT_SOLENOID ? "field " : "gradient ") << e.g
          << " (normalized)";
        if (e.kind == EXT_LENS && e.R2 > 0) o << ", radius " << std::sqrt(e.R2);
        if (e.kind == EXT_SOLENOID && e.ramp > 0) o << ", ramp " << e.ramp;
        o << "\n";
    }
    return o.str();
}

// ---------------------------------------------------------------------------------------------------------------
// lines
// ---------------------------------------------------------------------------------------------------------------
BeamLine::BeamLine(const Config& cfg, const std::string& name, double q, double m) : name_(name), q0_(q), m0_(m), qb_(q), mb_(m) {
    bool known = false;
    for (const auto& l : cfg.get_list("lines")) known = known || l == name;
    if (!known) throw std::runtime_error("there is no line '" + name + "' (block: line " + name + " { momentum = ...; elements = ... })");
    // reference particle: that of the beam unless the line names its own
    if (cfg.has(name + ".species")) {
        const NamedParticle* np = find_particle(cfg.get_string(name + ".species"));
        if (!np) throw std::runtime_error(name + ".species: unknown particle (" + particle_list() + ")");
        q0_ = np->charge;
        m0_ = np->mass_MeV / kElectronMassMeV;
    }
    q0_ = cfg.get_double(name + ".charge", q0_);
    m0_ = cfg.get_double(name + ".mass", m0_);
    u0_ = read_momentum(cfg, name + ".momentum", m0_);
    if (!(u0_ > 0)) throw std::runtime_error(name + ".momentum must be positive");
    const int nsub = cfg.get_int(name + ".substeps", 64);
    if (nsub < 1) throw std::runtime_error(name + ".substeps must be >= 1");
    const auto names = cfg.get_list(name + ".elements");
    if (names.empty()) throw std::runtime_error(name + ".elements: give the elements of the line in their order");
    double X = 0, Z = 0, phi = 0;   // reference orbit in the plane of the bends: position and direction angle
    for (const auto& n : names) {
        const std::string kind = kind_of(cfg, n, name + ".elements");
        Element e;
        e.name = n;
        e.nsub = cfg.get_int(n + ".substeps", nsub);
        if (kind == "drift") {
            e.kind = Drift;
            e.L = cfg.get_double(n + ".length");
            if (e.L < 0) throw std::runtime_error(n + ".length must be >= 0");
        } else if (kind == "dipole") {
            e.kind = Dipole;
            const double L = cfg.get_double(n + ".length");
            if (!(L > 0)) throw std::runtime_error(n + ".length must be positive");
            const std::string shape = cfg.get_string(n + ".shape", "sector");
            if (shape != "sector" && shape != "rectangular") throw std::runtime_error(n + ".shape must be sector | rectangular");
            e.rect = shape == "rectangular";
            const bool hf = cfg.has(n + ".field"), ha = cfg.has(n + ".angle");
            if (hf == ha) throw std::runtime_error("dipole '" + n + "': give either " + n + ".field or " + n + ".angle");
            if (hf) {
                e.B = read_field(cfg, n + ".field");
                if (e.B == 0) throw std::runtime_error(n + ".field must not be zero (use a drift)");
                e.rho0 = u0_ * m0_ / (q0_ * e.B);
                if (e.rect) {
                    if (!(L < 2 * std::abs(e.rho0)))
                        throw std::runtime_error("dipole '" + n + "': the reference particle does not pass (length >= 2 rho)");
                    e.ae = -2 * std::asin(L / (2 * e.rho0));
                } else e.ae = -L / e.rho0;
            } else {
                // angle > 0: the reference orbit turns towards +x
                e.ae = cfg.get_double(n + ".angle");
                if (e.ae == 0) throw std::runtime_error(n + ".angle must not be zero (use a drift)");
                e.rho0 = e.rect ? -L / (2 * std::sin(0.5 * e.ae)) : -L / e.ae;
                e.B = u0_ * m0_ / (q0_ * e.rho0);
            }
            e.L = std::abs(e.rho0 * e.ae);                 // arc of the reference orbit
            e.Px = e.rho0 * (std::cos(e.ae) - 1);
            e.Ps = -e.rho0 * std::sin(e.ae);
            // pole faces: e1, e2 = angles between the reference orbit and the normals of the entrance and exit faces
            // (positive: focusing across the bend plane; sector 0, 0; rectangular magnet half the bend angle each;
            // a magnet with faces normal to the incoming axis, as in a chicane: 0 and the bend angle)
            double e1 = cfg.get_double(n + ".e1", 0.0), e2 = cfg.get_double(n + ".e2", 0.0);
            if (e.rect) {
                if (cfg.has(n + ".e1") || cfg.has(n + ".e2"))
                    throw std::runtime_error("dipole '" + n + "': shape = rectangular sets the pole-face angles (e1 = e2 = half the bend)");
                e1 = e2 = 0.5 * std::abs(e.ae);
            }
            if (!(std::abs(e1) < 1.5) || !(std::abs(e2) < 1.5)) throw std::runtime_error("dipole '" + n + "': pole-face angles e1, e2 must be below 1.5 rad");
            const double sg0 = e.rho0 >= 0 ? 1.0 : -1.0;
            e.bin = -sg0 * e1;
            e.bout = e.ae + sg0 * e2;
            e.e1 = e1; e.e2 = e2;
        } else if (kind == "quadrupole" || kind == "plasma_lens" || kind == "solenoid") {
            e.kind = kind == "quadrupole" ? Quad : (kind == "plasma_lens" ? Lens : Solenoid);
            if (cfg.has(n + ".z_start"))
                throw std::runtime_error("element '" + n + "' belongs to line '" + name + "': it is placed by the order of the "
                                         "line, not by " + n + ".z_start");
            e.L = cfg.get_double(n + ".length");
            if (!(e.L > 0)) throw std::runtime_error(n + ".length must be positive");
            e.B = e.kind == Solenoid ? read_field(cfg, n + ".field") : read_gradient(cfg, n + ".gradient");
            if (e.kind == Lens && cfg.has(n + ".radius")) { const double R = cfg.get_double(n + ".radius"); e.R2 = R * R; }
            if (e.kind == Solenoid) {
                e.ramp = cfg.get_double(n + ".ramp", 0.0);
                if (e.ramp < 0 || 2 * e.ramp > e.L) throw std::runtime_error(n + ".ramp: need 0 <= 2 ramp <= length");
            }
        } else if (kind == "sextupole") {
            e.kind = Sext;
            e.L = cfg.get_double(n + ".length");
            if (!(e.L > 0)) throw std::runtime_error(n + ".length must be positive");
            e.B = read_strength(cfg, n + ".strength");
        } else if (kind == "slit") {
            e.kind = Slit;
            const bool hx = cfg.has(n + ".x_min") || cfg.has(n + ".x_max"), hy = cfg.has(n + ".y_min") || cfg.has(n + ".y_max");
            if (!hx && !hy) throw std::runtime_error("slit '" + n + "': give " + n + ".x_min, .x_max and / or .y_min, .y_max");
            e.xlo = cfg.get_double(n + ".x_min", -1e300); e.xhi = cfg.get_double(n + ".x_max", 1e300);
            e.ylo = cfg.get_double(n + ".y_min", -1e300); e.yhi = cfg.get_double(n + ".y_max", 1e300);
            if (!(e.xlo < e.xhi) || !(e.ylo < e.yhi)) throw std::runtime_error("slit '" + n + "': need lo < hi");
        } else {   // aperture
            e.kind = Aperture;
            const double R = cfg.get_double(n + ".radius");
            if (!(R > 0)) throw std::runtime_error(n + ".radius must be positive");
            e.rad2 = R * R;
        }
        // the reference orbit
        if (e.kind == Dipole) {
            X += e.Px * std::cos(phi) + e.Ps * std::sin(phi);
            Z += -e.Px * std::sin(phi) + e.Ps * std::cos(phi);
            phi += e.ae;
        } else {
            X += e.L * std::sin(phi);
            Z += e.L * std::cos(phi);
        }
        orbit_ += e.L;
        el_.push_back(e);
    }
    axis_ = cfg.get_double(name + ".axis_length", std::hypot(X, Z));
    t0_ = orbit_ * std::sqrt(1 + u0_ * u0_) / u0_;
    end_x_ = X; end_z_ = Z; end_phi_ = phi;
}

void BeamLine::set_decay(int model, double tau, uint64_t seed, int pmodel, double dm, double du, double dg, int dmodel,
                         double dtau) {
    decay_ = model;
    itau_ = model != 0 ? 1.0 / tau : 0.0;
    seed_ = ion_mix(seed ^ 0x6c696e65ULL);
    pmodel_ = model == 1 ? pmodel : 0;
    dm_ = dm; du_ = du; dg_ = dg;
    dmodel_ = dmodel;
    ditau_ = dmodel != 0 ? 1.0 / dtau : 0.0;
}

// the part [f0, f1] of the element (fractions of its length along the reference orbit); false: the particle is lost
bool BeamLine::through(LineParticle& s, Element& e, double f0, double f1) const {
    if (!(s.us > 0)) return false;
    const double g = std::sqrt(1 + s.ux * s.ux + s.uy * s.uy + s.us * s.us);
    switch (e.kind) {
    case Drift: {
        const double d = (f1 - f0) * e.L;
        s.x += s.ux / s.us * d;
        s.y += s.uy / s.us * d;
        s.t += d * g / s.us;
        return true;
    }
    case Slit:
        return f1 < 1 || (s.x > e.xlo && s.x < e.xhi && s.y > e.ylo && s.y < e.yhi);
    case Aperture:
        return f1 < 1 || s.x * s.x + s.y * s.y < e.rad2;
    case Quad: case Lens: case Solenoid: case Sext: {
        const int kind = e.kind == Quad ? EXT_QUAD : (e.kind == Lens ? EXT_LENS : EXT_SOLENOID);
        const int i0 = static_cast<int>(std::lround(f0 * e.nsub)), i1 = static_cast<int>(std::lround(f1 * e.nsub));
        const double h = e.L / e.nsub, qm = s.q / s.m;
        for (int i = i0; i < i1; ++i) {
            if (!(s.us > 0)) return false;
            double gg = std::sqrt(1 + s.ux * s.ux + s.uy * s.uy + s.us * s.us);
            double dt = 0.5 * h * gg / s.us;
            s.x += s.ux / gg * dt; s.y += s.uy / gg * dt; s.t += dt;
            Real Bx = 0, By = 0, Bz = 0;
            if (e.kind == Sext) {
                Bx = Real(-e.B * s.x * s.y);
                By = Real(-0.5 * e.B * (s.x * s.x - s.y * s.y));
            } else
                ext_field(kind, Real(0), Real(e.L), Real(e.B), Real(e.R2), Real(e.ramp), Real(i * h), Real((i + 1) * h),
                          Real(s.x), Real(s.y), Bx, By, Bz);
            // Boris rotation over the time of the sub-step
            const double tk = h * gg / s.us;
            const double tx = 0.5 * qm * Bx * tk / gg, ty = 0.5 * qm * By * tk / gg, tz = 0.5 * qm * Bz * tk / gg;
            const double t2 = tx * tx + ty * ty + tz * tz;
            const double ax = s.ux + (s.uy * tz - s.us * ty), ay = s.uy + (s.us * tx - s.ux * tz), az = s.us + (s.ux * ty - s.uy * tx);
            const double f = 2 / (1 + t2);
            s.ux += f * (ay * tz - az * ty);
            s.uy += f * (az * tx - ax * tz);
            s.us += f * (ax * ty - ay * tx);
            if (!(s.us > 0)) return false;
            gg = std::sqrt(1 + s.ux * s.ux + s.uy * s.uy + s.us * s.us);
            dt = 0.5 * h * gg / s.us;
            s.x += s.ux / gg * dt; s.y += s.uy / gg * dt; s.t += dt;
        }
        return true;
    }
    case Dipole: {
        // In the plane of the bend (x, s; y along the field): the direction angle alpha, (u_x, u_s) = u (sin, cos),
        // turns at the rate -Omega, Omega = q B / (gamma m); the orbit is the circle
        //   x = C_x + rho cos(alpha),  s = C_s - rho sin(alpha),   rho = u m / (q B)  (signed).
        const double up = std::hypot(s.ux, s.us);
        double al = std::atan2(s.ux, s.us);
        const double qB = s.q * e.B;
        const bool straight = qB == 0;
        const double rho = straight ? 0.0 : up * s.m / qB;
        const double sg = rho >= 0 ? 1.0 : -1.0;
        double gd = g, vp = up / gd;                                 // speed in the plane
        if (f0 == 0) {
            // to the entrance face (rectangular magnet: the face is inclined against the entrance plane)
            s.sl = 0;
            if (e.bin != 0) {
                const double c = std::cos(al - e.bin);
                if (!(c > 0)) return false;
                const double l = -s.x * std::sin(e.bin) / c;
                s.x += l * std::sin(al); s.sl += l * std::cos(al);
                s.t += l / vp; s.y += s.uy / gd * l / vp;
            }
            // edge focusing across the field (thin kick of the fringe field): angle psi between orbit and face normal
            if (!straight) s.uy -= up * std::tan((al - e.bin) * sg) / std::abs(rho) * s.y;
            gd = std::sqrt(1 + up * up + s.uy * s.uy); vp = up / gd;   // (the kick changes the energy slightly)
        }
        if (f1 < 1) {
            // inside the field over the path (f1 - f0) L
            const double d = (f1 - f0) * e.L;
            if (straight) { s.x += d * std::sin(al); s.sl += d * std::cos(al); }
            else {
                const double a1 = al - d / rho;
                s.x += rho * (std::cos(a1) - std::cos(al));
                s.sl += rho * (std::sin(al) - std::sin(a1));
                al = a1;
            }
            s.t += d / vp; s.y += s.uy / gd * d / vp;
            s.ux = up * std::sin(al); s.us = up * std::cos(al);
            return true;
        }
        // to the exit face: the line through P with the normal direction beta
        const double nx = std::sin(e.bout), ns = std::cos(e.bout);
        double xf, sf, a1, tt;
        if (straight) {
            const double c = std::cos(al - e.bout);
            if (!(c > 0)) return false;
            const double l = ((e.Px - s.x) * nx + (e.Ps - s.sl) * ns) / c;
            xf = s.x + l * std::sin(al); sf = s.sl + l * std::cos(al); a1 = al; tt = l / vp;
        } else {
            const double Cx = s.x - rho * std::cos(al), Cs = s.sl + rho * std::sin(al);
            const double d = ((e.Px - Cx) * nx + (e.Ps - Cs) * ns) / rho;      // = sin(beta - alpha)
            if (!(std::abs(d) < 1)) return false;                                // turned back inside the magnet
            a1 = e.bout - std::asin(d);
            xf = Cx + rho * std::cos(a1); sf = Cs - rho * std::sin(a1);
            tt = rho * (al - a1) / vp;
        }
        s.t += tt; s.y += s.uy / gd * tt;
        if (!straight) s.uy -= up * std::tan((e.bout - a1) * sg) / std::abs(rho) * s.y;
        gd = std::sqrt(1 + up * up + s.uy * s.uy); vp = up / gd;
        // into the frame of the reference orbit at the exit, and along a straight line to its plane
        const double rx = xf - e.Px, rs = sf - e.Ps;
        const double ca = std::cos(e.ae), sa = std::sin(e.ae);
        double x1 = rx * ca - rs * sa, s1 = rx * sa + rs * ca;
        const double a2 = a1 - e.ae;
        const double c2 = std::cos(a2);
        if (!(c2 > 0)) return false;
        const double l = -s1 / c2;
        x1 += l * std::sin(a2);
        s.t += l / vp; s.y += s.uy / gd * l / vp;
        s.x = x1; s.sl = 0;
        s.ux = up * std::sin(a2); s.us = up * c2;
        return true;
    }
    }
    return true;
}

int BeamLine::transport(double* p) {
    LineParticle s{p[0], p[1], p[2], p[3], p[4], 0.0, p[6], qb_, mb_, 0.0};
    union { double d; uint64_t u; } b0{p[0]}, b1{p[1]}, b2{p[5]}, b3{p[4]};
    const uint64_t id = ion_mix(b0.u ^ ion_mix(b1.u ^ ion_mix(b2.u ^ ion_mix(b3.u + 0x51ed270bULL))));
    ++n_in_; w_in_ += s.w;
    bool daughter = false;
    for (size_t i = 0; i < el_.size(); ++i) {
        Element& e = el_[i];
        bool ok = true;
        if (!(s.us > 0)) ok = false;
        const double a = ok ? e.L / s.us * (daughter ? ditau_ : itau_) : 0.0;   // path / (gamma v) / tau
        const int model = daughter ? dmodel_ : decay_;
        if (ok && model == 2) s.w *= std::exp(-a);
        if (ok && model == 1 && a > 0) {
            const double P = -std::expm1(-a);
            if (static_cast<double>(ion_rand(seed_, id, 16 * i)) < P) {
                if (daughter || pmodel_ == 0) { ++n_dec_; w_dec_ += s.w; return 0; }
                // the decay point from the exponential law within the element; the product goes on from there
                const double r1 = static_cast<double>(ion_rand(seed_, id, 16 * i + 1));
                const double f = a > 1e-6 ? -std::log1p(-r1 * P) / a : r1;
                ok = through(s, e, 0.0, f);
                if (ok) {
                    const double g = std::sqrt(1 + s.ux * s.ux + s.uy * s.uy + s.us * s.us);
                    const double ct = 1 - 2 * static_cast<double>(ion_rand(seed_, id, 16 * i + 2));
                    const double st = std::sqrt(std::max(0.0, 1 - ct * ct));
                    const double ph = 2 * kPi * static_cast<double>(ion_rand(seed_, id, 16 * i + 3));
                    const double n[3] = {st * std::cos(ph), st * std::sin(ph), ct};
                    double us = du_, gs = dg_;
                    if (pmodel_ == 2) {   // Michel spectrum, x^3 (2 - x) = r
                        const double r5 = static_cast<double>(ion_rand(seed_, id, 16 * i + 5));
                        double xa = 0, xb = 1;
                        for (int it = 0; it < 50; ++it) {
                            const double xm = 0.5 * (xa + xb);
                            if (xm * xm * xm * (2 - xm) < r5) xa = xm; else xb = xm;
                        }
                        us = du_ * 0.5 * (xa + xb);
                        gs = std::sqrt(1 + us * us);
                    }
                    const double un = s.ux * n[0] + s.uy * n[1] + s.us * n[2];
                    const double c = un * us / (g + 1) + gs;
                    s.ux = us * n[0] + c * s.ux; s.uy = us * n[1] + c * s.uy; s.us = us * n[2] + c * s.us;
                    s.m = dm_;
                    daughter = true;
                    ok = through(s, e, f, 1.0);
                }
            } else ok = through(s, e, 0.0, 1.0);
        } else if (ok) ok = through(s, e, 0.0, 1.0);
        if (!ok) { ++e.n_lost; e.w_lost += s.w; return 0; }
    }
    if (!(s.us > 0)) return 0;
    p[0] = s.x; p[1] = s.y; p[2] = s.ux; p[3] = s.uy; p[4] = s.us;
    const double dxi = s.t - axis_;      // internal xi = t - z grows by the time of flight minus the axis length
    p[5] += dxi;
    p[6] = s.w;
    if (daughter) { ++n_prod_; w_prod_ += s.w; }
    else { ++n_out_; w_out_ += s.w; s_dxi_ += s.w * dxi; s_dxi2_ += s.w * dxi * dxi; }
    return daughter ? 2 : 1;
}

std::string BeamLine::describe() const {
    std::ostringstream o;
    o << std::setprecision(8);
    o << "line '" << name_ << "': reference particle charge " << q0_ << " e, mass " << m0_ << " m_e, p = " << u0_
      << " m c; " << el_.size() << " elements\n";
    static const char* const kn[] = {"drift", "dipole", "quadrupole", "plasma lens", "solenoid", "slit", "aperture", "sextupole"};
    for (const auto& e : el_) {
        o << "    " << std::setw(11) << kn[e.kind] << " '" << e.name << "': length " << e.L;
        if (e.kind == Dipole)
            o << " (arc), field " << e.B << ", radius " << e.rho0 << ", bend " << e.ae << " rad"
              << ", pole-face angles " << e.e1 << ", " << e.e2 << " rad";
        if (e.kind == Quad || e.kind == Lens) o << ", gradient " << e.B;
        if (e.kind == Solenoid) o << ", field " << e.B;
        o << "\n";
    }
    o << "    reference orbit: length " << orbit_ << ", end point (x, z) = (" << end_x_ << ", " << end_z_ << "), direction "
      << end_phi_ << " rad; axis length " << axis_ << "; delay of the reference particle against light on the axis "
      << t0_ - axis_ << "\n";
    return o.str();
}

std::string BeamLine::report(const std::string& beam) const {
    std::ostringstream o;
    o << std::setprecision(8);
    o << "line '" << name_ << "', beam '" << beam << "': " << n_in_ << " macro-particles in (weight " << w_in_ << "), "
      << n_out_ << " out (weight " << w_out_ << ")";
    if (n_prod_ > 0 || pmodel_ != 0) o << ", " << n_prod_ << " decay products out (weight " << w_prod_ << ")";
    if (n_dec_ > 0) o << ", " << n_dec_ << " decayed and removed (weight " << w_dec_ << ")";
    o << "\n";
    for (const auto& e : el_)
        if (e.n_lost > 0) o << "    lost in '" << e.name << "': " << e.n_lost << " (weight " << e.w_lost << ")\n";
    if (w_out_ > 0) {
        const double m = s_dxi_ / w_out_;
        o << "    delay (xi = z - t moves by -delay): mean " << m << ", rms " << std::sqrt(std::max(0.0, s_dxi2_ / w_out_ - m * m))
          << "\n";
    }
    return o.str();
}

} // namespace quarz
