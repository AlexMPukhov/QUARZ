// Layout of the (xi, r, component) arrays that hold the fields seen by the
// beams and the beam sources seen by the plasma.  Components of the modes
// m >= 1 are only present when they are enabled (grid.m_max); the layout of
// m = 0 and m = 1 is the one of QUARZ <= 2.0 (checkpoints, boundary files).
#pragma once

#include "Types.hpp"

namespace quarz {

// fields for the beam push:  E+ = E_x + i E_y and B+ in V+ modes, E_z and B_z in scalar modes
//   m = 0:  E+_1, B+_1, E_z0, B_z0  (6)
//   m >= 1: E+_{1-m}, E+_{1+m}, B+_{1-m}, B+_{1+m}, E_zm, B_zm  (12 per mode, after the previous modes)
enum FieldComp : int {
    F_EP1R = 0, F_EP1I, F_BP1R, F_BP1I, F_EZ0, F_BZ0,                    // mode 0
    F_EP0R, F_EP0I, F_EP2R, F_EP2I, F_BP0R, F_BP0I, F_BP2R, F_BP2I,      // mode 1 (vectors)
    F_EZ1R, F_EZ1I, F_BZ1R, F_BZ1I,                                      // mode 1 (scalars)
    F_NC0 = 6, F_NC1 = 18
};

// beam sources: rho - J_z, J_z, J+, rho
//   m = 0:  rt0, jz0, J+_1, rho0  (5)
//   m >= 1: rt_m, jz_m, J+_{1-m}, J+_{1+m}, rho_m  (10 per mode)
enum BeamComp : int {
    B_RT0 = 0, B_JZ0, B_JP1R, B_JP1I, B_RHO0,
    B_RT1R, B_RT1I, B_JZ1R, B_JZ1I, B_JP0R, B_JP0I, B_JP2R, B_JP2I, B_RHO1R, B_RHO1I,
    B_NC0 = 5, B_NC1 = 15
};

// number of components for m_max = nm
KOKKOS_INLINE_FUNCTION constexpr int f_ncomp(int nm) { return 6 + 12 * nm; }
KOKKOS_INLINE_FUNCTION constexpr int b_ncomp(int nm) { return 5 + 10 * nm; }
// width of the beam-source guard row in the MPI messages (at least the m <= 1 width of QUARZ <= 2.0)
KOKKOS_INLINE_FUNCTION constexpr int b_guard(int nm) { return b_ncomp(nm) > int(B_NC1) ? b_ncomp(nm) : int(B_NC1); }

// field components; ri = 0 real, 1 imaginary part.  Vector mode k, scalar mode m.
KOKKOS_INLINE_FUNCTION constexpr int f_ep(int k, int ri) {
    return k == 1 ? ri : 6 + 12 * ((k < 1 ? 1 - k : k - 1) - 1) + (k < 1 ? 0 : 2) + ri;
}
KOKKOS_INLINE_FUNCTION constexpr int f_bp(int k, int ri) {
    return k == 1 ? 2 + ri : 6 + 12 * ((k < 1 ? 1 - k : k - 1) - 1) + 4 + (k < 1 ? 0 : 2) + ri;
}
KOKKOS_INLINE_FUNCTION constexpr int f_ez(int m, int ri) { return m == 0 ? int(F_EZ0) : 6 + 12 * (m - 1) + 8 + ri; }
KOKKOS_INLINE_FUNCTION constexpr int f_bz(int m, int ri) { return m == 0 ? int(F_BZ0) : 6 + 12 * (m - 1) + 10 + ri; }

KOKKOS_INLINE_FUNCTION constexpr int b_rt(int m, int ri) { return m == 0 ? int(B_RT0) : 5 + 10 * (m - 1) + ri; }
KOKKOS_INLINE_FUNCTION constexpr int b_jz(int m, int ri) { return m == 0 ? int(B_JZ0) : 5 + 10 * (m - 1) + 2 + ri; }
KOKKOS_INLINE_FUNCTION constexpr int b_jp(int k, int ri) {
    return k == 1 ? 2 + ri : 5 + 10 * ((k < 1 ? 1 - k : k - 1) - 1) + 4 + (k < 1 ? 0 : 2) + ri;
}
KOKKOS_INLINE_FUNCTION constexpr int b_rho(int m, int ri) { return m == 0 ? int(B_RHO0) : 5 + 10 * (m - 1) + 8 + ri; }

static_assert(f_ep(0, 0) == F_EP0R && f_ep(2, 1) == F_EP2I && f_bp(0, 1) == F_BP0I && f_bp(2, 0) == F_BP2R &&
              f_ez(1, 1) == F_EZ1I && f_bz(1, 0) == F_BZ1R && f_bp(1, 1) == F_BP1I && f_ncomp(1) == F_NC1,
              "field layout of m <= 1 must stay the one of QUARZ 2.0");
static_assert(b_rt(1, 1) == B_RT1I && b_jz(1, 0) == B_JZ1R && b_jp(0, 1) == B_JP0I && b_jp(2, 0) == B_JP2R &&
              b_rho(1, 1) == B_RHO1I && b_jp(1, 1) == B_JP1I && b_ncomp(1) == B_NC1,
              "beam-source layout of m <= 1 must stay the one of QUARZ 2.0");

} // namespace quarz
