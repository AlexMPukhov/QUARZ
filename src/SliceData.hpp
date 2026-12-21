// Per-slice source and field arrays on the N+1 radial nodes, decomposed in
// azimuthal modes m = 0 .. m_max (grid.m_max).
//
// Real scalars (rho, psi, E_z, B_z, ...):
//     f(r,theta) = f0(r) + sum_{m>=1} 2 Re[ f_m(r) e^{i m theta} ],   f_m = <f e^{-i m theta}>
//     f_m = (f_mc - i f_ms)/2   (f_mc, f_ms: cos and sin amplitudes)
// Transverse vectors (J_perp, B_perp, E_perp, W_perp) are stored through the complex
// combination V+ = V_x + i V_y :
//     V+(r,theta) = sum_k v_k(r) e^{i k theta},  k = 1 - m_max .. 1 + m_max,   v_k = < V+ e^{-ik theta} >
// v_1 = V_r0 + i V_theta0 is the axisymmetric (m = 0) part; the Cartesian mode m >= 1 lives in v_{1-m} and v_{1+m}.
// Each v_k obeys a scalar equation with the operator L_|k| = (1/r)(r f')' - k^2 f / r^2, each scalar mode m with L_m.
//
// Storage: one 2D array per quantity, c(n, j) on the radial node j.  At least the modes m = 0, 1 (vectors
// k = 0, 1, 2) are always allocated (Ms = max(m_max, 1)), so that the m = 0 code and the MPI messages keep their
// layout.  The views a0/ar/ai (scalars) and r0/i0/r1/i1/r2/i2 (vectors) are aliases of the first rows.
#pragma once

#include <Kokkos_ScatterView.hpp>
#include <type_traits>

#include "Types.hpp"
#include <string>

namespace quarz {

// Clears the private copies of a reused ScatterView. Without copies (GPU: atomics; Serial backend) it writes straight
// into the target array, and reset() would erase what the other species and the beams have deposited there.
template <class DT, class L, class D, class O, class Dup, class C>
void clear_copies(const Kokkos::Experimental::ScatterView<DT, L, D, O, Dup, C>& sv) {
    if constexpr (std::is_same_v<Dup, Kokkos::Experimental::ScatterDuplicated>) { auto s = sv; s.reset(); }
}


// largest m_max supported by the fixed-size mode tables in the kernels
constexpr int MAX_MODES = 16;

// scalar mode m: row 0 = f0;  rows 2m-1, 2m = Re f_m, Im f_m
KOKKOS_INLINE_FUNCTION constexpr int srow_re(int m) { return 2 * m - 1; }
KOKKOS_INLINE_FUNCTION constexpr int srow_im(int m) { return 2 * m; }
// vector mode k (k = 1 - Ms .. 1 + Ms): rows 2 (k + Ms - 1), +1
KOKKOS_INLINE_FUNCTION constexpr int vrow_re(int k, int Ms) { return 2 * (k + Ms - 1); }
KOKKOS_INLINE_FUNCTION constexpr int vrow_im(int k, int Ms) { return 2 * (k + Ms - 1) + 1; }

namespace detail {
// row n of a LayoutRight 2D array as an (unmanaged) 1D view; the 2D array owns the memory
inline View1D row_alias(const View2D& c, int n) { return View1D(c.data() + static_cast<size_t>(n) * c.extent(1), c.extent(1)); }
inline int at_least_one(int m) { return m < 1 ? 1 : m; }
} // namespace detail

struct MScalar {
    View2D c;            // c(n, j), n = 0 .. 2 Ms
    int Ms = 1;
    View1D a0, ar, ai;   // aliases: mode 0; mode 1 real/imag parts of f1
    MScalar() = default;
    MScalar(const std::string& n, int M, int ms = 1)
        : c(n, 2 * detail::at_least_one(ms) + 1, M), Ms(detail::at_least_one(ms)) {
        a0 = detail::row_alias(c, 0); ar = detail::row_alias(c, 1); ai = detail::row_alias(c, 2);
    }
    View1D re(int m) const { return detail::row_alias(c, m == 0 ? 0 : srow_re(m)); }
    View1D im(int m) const { return detail::row_alias(c, srow_im(m)); }
};

struct MVector {
    View2D c;                        // c(n, j), n = 0 .. 4 Ms + 1
    int Ms = 1;
    View1D r0, i0, r1, i1, r2, i2;   // aliases: v_k = r_k + i i_k , k = 0, 1, 2
    MVector() = default;
    MVector(const std::string& n, int M, int ms = 1)
        : c(n, 2 * (2 * detail::at_least_one(ms) + 1), M), Ms(detail::at_least_one(ms)) {
        r0 = re(0); i0 = im(0); r1 = re(1); i1 = im(1); r2 = re(2); i2 = im(2);
    }
    View1D re(int k) const { return detail::row_alias(c, vrow_re(k, Ms)); }
    View1D im(int k) const { return detail::row_alias(c, vrow_im(k, Ms)); }
    int kmin() const { return 1 - Ms; }
    int kmax() const { return 1 + Ms; }
};

struct SliceSources {
    MScalar rhot;   // rho - J_z   (plasma: q w per particle, conserved)
    MScalar drho;   // d(rho - J_z)/dxi   (exact xi-derivative of the deposit)
    MScalar jz;     // J_z
    MScalar chi;    // sum q^2 w / (m (gamma - p_z)) / V    (implicit part of dJ_perp/dxi)
    MScalar rho;    // charge density
    MScalar ne;     // density of negative plasma species
    MScalar ni;     // density of positive plasma species (incl. immobile background)
    MVector jp;     // J+ = J_x + i J_y
    MVector S;      // dJ+/dxi + i chi B+   (explicit remainder)
    View2D s3;      // geometry xyz: the sources on the y planes, s3(node, comp) (Slab.hpp); empty otherwise
    Kokkos::Experimental::ScatterView<Real**, Kokkos::LayoutRight, ExecSpace> sc3;   // its deposit buffers

    SliceSources() = default;
    explicit SliceSources(int M, int ms = 1)
        : rhot("src.rhot", M, ms), drho("src.drho", M, ms), jz("src.jz", M, ms), chi("src.chi", M, ms),
          rho("src.rho", M, ms), ne("src.ne", M, ms), ni("src.ni", M, ms), jp("src.jp", M, ms), S("src.S", M, ms) {}
};

struct SliceFields {
    MScalar psi;    // psi = phi - A_z
    MScalar ez;     // E_z = d psi / d xi
    MScalar bz;     // B_z
    MVector wp;     // W+ = (E_x - B_y) + i (E_y + B_x) = -(d_x + i d_y) psi
    MVector bp;     // B+ = B_x + i B_y
    MVector bprev;  // right-hand sides of the B+ solve (Picard iteration)
    View1D aa, daa; // laser: <a^2> (time-averaged, m = 0) and d<a^2>/dr; used when laser = true and nlp = 0
    // laser with azimuthal modes (laser.m_max >= 1): <a^2>, d<a^2>/dr and <a^2>/r as scalar mode rows
    // (row 0, rows 2k-1, 2k = Re, Im of mode k, k = 1 .. nlp); allocated by the simulation
    View2D lp, dlp, lpr;
    int nlp = 0;
    bool laser = false;
    View2D g3;      // geometry xyz: the fields at the particles, g3(node, comp) (Slab.hpp); empty otherwise
    int nm = 0;     // m_max: the modes evaluated at the particles
    // scratch
    View1D t1, t2, t3, t4, rhs;

    SliceFields() = default;
    explicit SliceFields(int M, int ms = 1)
        : psi("f.psi", M, ms), ez("f.ez", M, ms), bz("f.bz", M, ms), wp("f.wp", M, ms), bp("f.bp", M, ms),
          bprev("f.bprev", M, ms), aa("f.aa", M), daa("f.daa", M),
          t1("f.t1", M), t2("f.t2", M), t3("f.t3", M), t4("f.t4", M), rhs("f.rhs", M) {}
};

// ---------------------------------------------------------------------------
// cos(n theta), sin(n theta) for n = 0 .. nmax by the recurrence (c, s: cos, sin of theta)
KOKKOS_INLINE_FUNCTION void harmonics(Real c, Real s, int nmax, Real* C, Real* S) {
    C[0] = Real(1); S[0] = Real(0);
    if (nmax >= 1) { C[1] = c; S[1] = s; }
    if (nmax >= 2) { C[2] = c * c - s * s; S[2] = Real(2) * c * s; }
    for (int n = 3; n <= nmax; ++n) {
        C[n] = C[n - 1] * c - S[n - 1] * s;
        S[n] = S[n - 1] * c + C[n - 1] * s;
    }
}

// evaluation of mode sums at a particle (cos, sin of its azimuth given), m_max <= 1
KOKKOS_INLINE_FUNCTION Real eval_scalar(Real f0, Real fr, Real fi, Real c, Real s, bool m1) {
    return m1 ? f0 + Real(2) * (fr * c - fi * s) : f0;
}
// V+ = v0 + v1 e^{i th} + v2 e^{2 i th}
KOKKOS_INLINE_FUNCTION void eval_vector(Real r0, Real i0, Real r1, Real i1, Real r2, Real i2, Real c, Real s,
                                        bool m1, Real& vx, Real& vy) {
    vx = r1 * c - i1 * s;
    vy = r1 * s + i1 * c;
    if (m1) {
        const Real c2 = c * c - s * s, s2 = Real(2) * c * s;
        vx += r0 + r2 * c2 - i2 * s2;
        vy += i0 + r2 * s2 + i2 * c2;
    }
}

// general m_max = nm.  C, S: harmonics of the azimuth up to nm (scalars) or nm + 1 (vectors).
// Scalars: get(m, ri) returns Re (ri = 0) or Im (ri = 1) of mode m at the particle (m = 0: ri = 0 only).
// Vectors: get(k, ri) returns Re / Im of the V+ mode k.
// For nm <= 1 the operations and their order are those of eval_scalar / eval_vector above (bit-identical results).
template <class Get>
KOKKOS_INLINE_FUNCTION Real eval_scalar_m(int nm, const Real* C, const Real* S, const Get& get) {
    Real f = get(0, 0);
    for (int m = 1; m <= nm; ++m) f = f + Real(2) * (get(m, 0) * C[m] - get(m, 1) * S[m]);
    return f;
}
template <class Get>
KOKKOS_INLINE_FUNCTION void eval_vector_m(int nm, const Real* C, const Real* S, const Get& get, Real& vx, Real& vy) {
    const Real r1 = get(1, 0), i1 = get(1, 1);
    vx = r1 * C[1] - i1 * S[1];
    vy = r1 * S[1] + i1 * C[1];
    for (int m = 1; m <= nm; ++m) {
        // k = 1 - m: e^{i(1-m)th} = C[m-1] - i S[m-1];   k = 1 + m: C[m+1] + i S[m+1]
        const Real ra = get(1 - m, 0), ia = get(1 - m, 1);
        const Real rb = get(1 + m, 0), ib = get(1 + m, 1);
        vx += ((ra * C[m - 1] + ia * S[m - 1]) + rb * C[m + 1]) - ib * S[m + 1];
        vy += ((ia * C[m - 1] - ra * S[m - 1]) + rb * S[m + 1]) + ib * C[m + 1];
    }
}

} // namespace quarz
