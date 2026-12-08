// Named beam particles: charge (e), mass (MeV, PDG 2024) and proper lifetime (s, 0 = stable).
// `<beam>.species = <name>` sets `<beam>.charge`, `<beam>.mass` and, for the unstable ones,
// `<beam>.lifetime` (Config::apply_standard_names). Any other particle: give `charge` and `mass`
// (and, if it decays, `lifetime`) as numbers.
#pragma once

#include <cmath>
#include <string>

namespace quarz {

constexpr double kElectronMassMeV = 0.51099895;

struct NamedParticle {
    const char* name;      // canonical name
    const char* alias;     // second spelling (or "")
    const char* alias2;    // third spelling (or "")
    double charge;         // e
    double mass_MeV;
    double lifetime_s;     // proper (rest-frame) mean lifetime, 0 = stable
};

inline const NamedParticle* named_particles(int& n) {
    static const NamedParticle table[] = {
        {"electron", "e-", "", -1, kElectronMassMeV, 0.0},
        {"positron", "e+", "", +1, kElectronMassMeV, 0.0},
        {"proton", "p", "", +1, 1836.15267343 * kElectronMassMeV, 0.0},
        {"antiproton", "pbar", "", -1, 1836.15267343 * kElectronMassMeV, 0.0},
        {"muon-", "mu-", "muon", -1, 105.6583755, 2.1969811e-6},
        {"muon+", "mu+", "antimuon", +1, 105.6583755, 2.1969811e-6},
        {"pion-", "pi-", "", -1, 139.57039, 2.6033e-8},
        {"pion+", "pi+", "", +1, 139.57039, 2.6033e-8},
        {"kaon-", "K-", "", -1, 493.677, 1.2380e-8},
        {"kaon+", "K+", "", +1, 493.677, 1.2380e-8},
    };
    n = static_cast<int>(sizeof(table) / sizeof(table[0]));
    return table;
}

inline const NamedParticle* find_particle(const std::string& s) {
    int n;
    const NamedParticle* t = named_particles(n);
    for (int i = 0; i < n; ++i)
        if (s == t[i].name || (t[i].alias[0] && s == t[i].alias) || (t[i].alias2[0] && s == t[i].alias2)) return &t[i];
    return nullptr;
}

// name of the particle with this charge (e) and mass (m_e), "" if it is none of the table
inline std::string particle_name(double charge, double mass_me) {
    int n;
    const NamedParticle* t = named_particles(n);
    for (int i = 0; i < n; ++i)
        if (charge == t[i].charge && std::abs(mass_me * kElectronMassMeV - t[i].mass_MeV) < 1e-5 * t[i].mass_MeV)
            return t[i].name;
    return "";
}

inline std::string particle_list() {
    int n;
    const NamedParticle* t = named_particles(n);
    std::string s;
    for (int i = 0; i < n; ++i) s += std::string(i ? ", " : "") + t[i].name;
    return s;
}

} // namespace quarz
