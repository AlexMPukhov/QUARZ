// Beam transport outside the plasma: static magnetic elements and transport lines.
//
// (1) Elements on the axis of the run (blocks quadrupole, plasma_lens, solenoid with z_start, length, gradient /
//     field; the blocks, keys and field conventions of GEM-PIC-RZ): static fields added to the fields that the
//     beam push gathers. The field solver does not see them. The field of an element is averaged over the z-interval
//     of each kick, so the integrated kick of an element is exact wherever its edges are.
// (2) Lines (block "line <name> { momentum = ...; elements = ... }"): the transport of a beam from its source plane
//     to the plane where it enters the box, particle by particle and before the run, in the frame of the reference
//     orbit of the line. For beam lines that leave the axis of the run (dipoles: doglegs, chicanes, spectrometers).
//     Elements of a line follow each other along the reference orbit (their order in `elements`, their `length`):
//     drift, dipole (hard edge, exact arcs of a circle for every momentum, mass and charge), quadrupole, plasma_lens,
//     solenoid, sextupole (thick, integrated in sub-steps; sextupole: B_x = -s x y, B_y = -(s / 2) (x^2 - y^2), the
//     quadrupole of gradient s x0 at the offset x0), slit and aperture (thin). Decay in flight and the decay products
//     are followed along the line.
#pragma once

#include "Types.hpp"

#include <array>
#include <string>
#include <vector>

namespace quarz {

class Config;

enum ExtKind { EXT_QUAD = 0, EXT_LENS = 1, EXT_SOLENOID = 2 };

// integral of the solenoid profile f (0 outside [0, L], linear fringes of length ramp inside) from -inf to z
KOKKOS_INLINE_FUNCTION Real ext_sol_int(Real z, Real L, Real ramp) {
    const Real t = z < Real(0) ? Real(0) : (z > L ? L : z);
    if (!(ramp > Real(0))) return t;
    const Real a = t < ramp ? t : ramp;
    Real flat = (t < L - ramp ? t : L - ramp) - ramp;
    if (flat < Real(0)) flat = Real(0);
    Real b = t - (L - ramp);
    if (b < Real(0)) b = Real(0);
    return a * a / (Real(2) * ramp) + flat + b - b * b / (Real(2) * ramp);
}
KOKKOS_INLINE_FUNCTION Real ext_sol_f(Real z, Real L, Real ramp) {
    if (z < Real(0) || z > L) return Real(0);
    if (!(ramp > Real(0))) return Real(1);
    if (z < ramp) return z / ramp;
    if (z > L - ramp) return (L - z) / ramp;
    return Real(1);
}

// Field of one element (kind, start z0, end z1, strength g, radius^2 R2 of a plasma lens (<= 0: none), ramp of a
// solenoid) at the transverse position (X, Y), averaged over the interval [za, zb] of a kick; added to (Bx, By, Bz).
//   quadrupole:   B_x = -g y, B_y = -g x      (g > 0 focuses negative particles in x)
//   plasma lens:  B_phi = -g r inside the radius, -g R^2 / r outside   (g > 0 focuses negative particles)
//   solenoid:     B_z = g f(z), B_r = -(r/2) g f'(z)
KOKKOS_INLINE_FUNCTION void ext_field(int kind, Real z0, Real z1, Real g, Real R2, Real ramp, Real za, Real zb,
                                      Real X, Real Y, Real& Bx, Real& By, Real& Bz) {
    if (!(zb > za)) return;
    const Real lo = za > z0 ? za : z0, hi = zb < z1 ? zb : z1;
    if (kind == EXT_SOLENOID) {
        if (zb < z0 || za > z1) return;
        const Real L = z1 - z0, h = zb - za;
        const Real fm = (ext_sol_int(zb - z0, L, ramp) - ext_sol_int(za - z0, L, ramp)) / h;
        // (the profile at the open ends of the interval: a hard edge inside it counts with its full step)
        const Real fa = (za <= z0) ? Real(0) : ext_sol_f(za - z0, L, ramp);
        const Real fb = (zb >= z1) ? Real(0) : ext_sol_f(zb - z0, L, ramp);
        const Real dfm = (fb - fa) / h;
        Bz += g * fm;
        Bx -= Real(0.5) * X * g * dfm;
        By -= Real(0.5) * Y * g * dfm;
        return;
    }
    if (!(hi > lo)) return;
    const Real w = (hi - lo) / (zb - za);
    if (kind == EXT_QUAD) {
        Bx -= w * g * Y;
        By -= w * g * X;
    } else {
        Real s = g;
        const Real r2 = X * X + Y * Y;
        if (R2 > Real(0) && r2 > R2) s = g * R2 / r2;
        Bx += w * s * Y;
        By -= w * s * X;
    }
}

// elements on the axis of the run: rows of (kind, z0, z1, g, R2, ramp) in normalized units
struct BoxElement { int kind; double z0, z1, g, R2, ramp; std::string name; };
std::vector<BoxElement> read_box_elements(const Config& cfg);
std::string describe_box_elements(const std::vector<BoxElement>& e);

// ---- transport lines ------------------------------------------------------------------------------------------
struct LineParticle {      // in the frame of the reference orbit: x, y across it, momenta in units of (mass c)
    double x, y, ux, uy, us, t, w;   // us along the orbit; t = time of flight so far
    double q, m;                     // charge (e), mass (m_e)
    double sl;                       // inside a dipole: position along the entrance direction
};

class BeamLine {
public:
    BeamLine() = default;
    // name of the line block; q, m: charge and mass of the beam (the reference particle of the line has them unless
    // the line gives its own species / charge / mass)
    BeamLine(const Config& cfg, const std::string& name, double q, double m);
    bool empty() const { return el_.empty(); }
    const std::string& name() const { return name_; }
    // decay of the beam in the line: model (0 none, 1 removal, 2 weight), proper lifetime (1/omega_p), seed; products:
    // pmodel (0 none, 1 two-body, 2 Michel), daughter mass (m_e), u* (two-body) or largest u*, gamma*; decay of the
    // daughter on the rest of the line (model, lifetime)
    void set_decay(int model, double tau, uint64_t seed, int pmodel, double dm, double du, double dg, int dmodel,
                   double dtau);
    // transports one particle (p: x y u_x u_y u_z xi_internal w at the source plane). Returns 0: lost, 1: it arrives
    // as itself, 2: it decayed and its product arrives (p then holds the product, momenta in units of its mass).
    int transport(double* p);
    double axis_length() const { return axis_; }
    double orbit_length() const { return orbit_; }
    // counts for the report (accumulated by transport): see report()
    std::string report(const std::string& beam) const;
    std::string describe() const;

private:
    enum Kind { Drift, Dipole, Quad, Lens, Solenoid, Slit, Aperture, Sext };
    struct Element {
        Kind kind = Drift;
        std::string name;
        double L = 0;          // length along the reference orbit
        double B = 0;          // dipole: field (normalized); others: gradient / field / sextupole strength
        bool rect = false;     // dipole: rectangular magnet (parallel faces), else sector
        double rho0 = 0;       // dipole: signed radius of the reference orbit
        double ae = 0;         // dipole: direction angle of the reference orbit at the exit (entrance: 0)
        double Px = 0, Ps = 0; // dipole: exit point of the reference orbit in the entrance frame
        double bin = 0, bout = 0;   // dipole: direction angles of the normals of the entrance and exit faces
        double e1 = 0, e2 = 0;      // dipole: pole-face angles
        double R2 = 0, ramp = 0;
        double xlo = -1e300, xhi = 1e300, ylo = -1e300, yhi = 1e300, rad2 = 1e300;   // slit / aperture
        int nsub = 1;
        // statistics
        double w_lost = 0; long n_lost = 0;
    };
    bool through(LineParticle& s, Element& e, double f0, double f1) const;   // part [f0, f1] of the element
    std::string name_;
    std::vector<Element> el_;
    double q0_ = -1, m0_ = 1, u0_ = 0;      // reference particle
    double qb_ = -1, mb_ = 1;               // particles of the beam
    double end_x_ = 0, end_z_ = 0, end_phi_ = 0;   // end of the reference orbit (entrance: origin, direction z)
    double axis_ = 0, orbit_ = 0, t0_ = 0;   // straight distance entrance -> exit, orbit length, time of the reference
    int decay_ = 0, pmodel_ = 0, dmodel_ = 0;
    double itau_ = 0, dm_ = 0, du_ = 0, dg_ = 0, ditau_ = 0;
    uint64_t seed_ = 1;
    // statistics: in, out as itself, out as a product, decayed without a product
    double w_in_ = 0, w_out_ = 0, w_prod_ = 0, w_dec_ = 0, s_dxi_ = 0, s_dxi2_ = 0;
    long n_in_ = 0, n_out_ = 0, n_prod_ = 0, n_dec_ = 0;
};

} // namespace quarz
