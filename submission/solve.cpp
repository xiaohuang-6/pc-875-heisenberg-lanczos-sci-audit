// PC-875 (repaired): Exact matrix-free DGKS-reorthogonalized Lanczos vs.
// Selected Configuration Interaction (SCI/CIPSI) on the 2D frustrated J1-J2
// antiferromagnetic Heisenberg model (PBC, S^z = 0 sector, J1 = 1.0).
//
// Repairs relative to the original archive solver:
// 1. Two-pass DGKS full reorthogonalization in both full-space and subspace
//    Lanczos, monitoring Ritz residual bounds for BOTH e0 and e1 (preventing
//    unconverged excited-state energies/gaps such as the +1.81% gap error on
//    4x5, J2=0.5 in the original results.json).
// 2. Consistent Rayleigh-quotient energies e_k = <psi_k|H|psi_k> and optimal
//    residuals ||H psi_k - e_k psi_k||_2 for both ground and first excited state,
//    plus exact <S^2> spin quantum numbers on N <= 16.
// 3. Deterministic tie-breaking in SCI selection (by bitstring integer order)
//    so results do not depend on std::unordered_map bucket iteration order.
// 4. Explicit Epstein-Nesbet PT2 intruder-state (e_var - H_aa >= 0) and
//    denominator-clamping (|e_var - H_aa| < 1e-8) diagnostics.
// 5. Dual SCI seeding ("neel" matching the original archive, and "lowest_diag"
//    eliminating Neel seed bias in the striped phase J2 >= 0.7 and odd-wrap 4x5).
// 6. Exact top-M computational-basis oracle ceiling (sum of M largest |psi0|^2),
//    separating SCI selection suboptimality from intrinsic Sz-basis delocalization.
// 7. Separate per-step and cumulative SCI wall times excluding oracle overlap.
// 8. Exact NN-graph bipartiteness flag ("bipartite_nn") making odd-wrap PBC
//    frustration on 4x5 explicit.
// 9. Guard against duplicate periodic bonds for lx < 3 or ly < 3, clean unsigned
//    Gosper bit arithmetic, full splitmix64 avalanche, strict JSON escaping, and
//    17-digit IEEE 754 round-trip precision.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Bond {
    int u;
    int v;
    double j;
    bool is_nn;
};

struct Lattice {
    int lx = 0;
    int ly = 0;
    int n = 0;
    bool pbc = true;
    bool bipartite_nn = true;
    bool bipartite_full = true;
    double j1 = 1.0;
    double j2 = 0.0;
    std::vector<Bond> bonds;
};

bool check_bipartite(int n, const std::vector<Bond>& bonds, bool nn_only) {
    std::vector<std::vector<int>> adj(n);
    for (const auto& b : bonds) {
        if (nn_only && !b.is_nn) continue;
        adj[b.u].push_back(b.v);
        adj[b.v].push_back(b.u);
    }
    std::vector<int> color(n, -1);
    std::queue<int> q;
    for (int s = 0; s < n; ++s) {
        if (color[s] != -1) continue;
        color[s] = 0;
        q.push(s);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (int v : adj[u]) {
                if (color[v] == -1) {
                    color[v] = color[u] ^ 1;
                    q.push(v);
                } else if (color[v] == color[u]) {
                    return false;
                }
            }
        }
    }
    return true;
}

Lattice build_j1_j2_lattice(int lx, int ly, double j1, double j2, bool pbc = true) {
    if (lx < 2 || ly < 2) {
        throw std::runtime_error("Lattice dimensions must satisfy lx >= 2 and ly >= 2");
    }
    if (pbc && (lx < 3 || ly < 3)) {
        throw std::runtime_error("Periodic J1-J2 lattice requires lx >= 3 and ly >= 3 to avoid duplicate wrap bonds");
    }
    Lattice lat;
    lat.lx = lx;
    lat.ly = ly;
    lat.n = lx * ly;
    lat.pbc = pbc;
    lat.j1 = j1;
    lat.j2 = j2;

    std::unordered_map<uint64_t, std::pair<double, bool>> edge_j;
    auto add_bond = [&](int x1, int y1, int x2, int y2, double j, bool is_nn) {
        if (std::abs(j) < 1e-15) return;
        if (!pbc && (x2 < 0 || x2 >= lx || y2 < 0 || y2 >= ly)) return;
        int wx1 = ((x1 % lx) + lx) % lx;
        int wy1 = ((y1 % ly) + ly) % ly;
        int wx2 = ((x2 % lx) + lx) % lx;
        int wy2 = ((y2 % ly) + ly) % ly;
        int a = wy1 * lx + wx1;
        int b = wy2 * lx + wx2;
        if (a == b) return;
        if (a > b) std::swap(a, b);
        uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        auto& entry = edge_j[key];
        entry.first += j;
        entry.second = entry.second || is_nn;
    };

    for (int y = 0; y < ly; ++y) {
        for (int x = 0; x < lx; ++x) {
            add_bond(x, y, x + 1, y, j1, true);
            add_bond(x, y, x, y + 1, j1, true);
            if (std::abs(j2) > 1e-15) {
                add_bond(x, y, x + 1, y + 1, j2, false);
                add_bond(x, y, x + 1, y - 1, j2, false);
            }
        }
    }

    lat.bonds.reserve(edge_j.size());
    for (const auto& kv : edge_j) {
        int a = static_cast<int>(kv.first >> 32);
        int b = static_cast<int>(kv.first & 0xffffffffu);
        if (std::abs(kv.second.first) > 1e-15) {
            lat.bonds.push_back({a, b, kv.second.first, kv.second.second});
        }
    }
    std::sort(lat.bonds.begin(), lat.bonds.end(), [](const Bond& x, const Bond& y) {
        return (x.u != y.u) ? (x.u < y.u) : (x.v < y.v);
    });
    lat.bipartite_nn = check_bipartite(lat.n, lat.bonds, true);
    lat.bipartite_full = check_bipartite(lat.n, lat.bonds, false);
    return lat;
}

class CombinadicBasis {
public:
    int n = 0;
    int k = 0;
    uint64_t dim = 0;
    std::vector<std::vector<uint64_t>> binom;
    std::vector<uint32_t> states;

    CombinadicBasis(int n_, int k_) : n(n_), k(k_) {
        if (n_ > 30 || k_ < 0 || k_ > n_) {
            throw std::runtime_error("Unsupported (n, k) basis size");
        }
        binom.assign(n + 1, std::vector<uint64_t>(k + 1, 0));
        for (int i = 0; i <= n; ++i) {
            binom[i][0] = 1;
            for (int j = 1; j <= std::min(i, k); ++j) {
                binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j];
            }
        }
        dim = binom[n][k];
        states.resize(dim);
        uint32_t v = (k == 0) ? 0u : ((1u << k) - 1u);
        const uint32_t limit = (1u << n);
        for (uint64_t idx = 0; idx < dim; ++idx) {
            states[idx] = v;
            if (idx + 1 < dim) {
                uint32_t t = (v | (v - 1u)) + 1u;
                v = t | ((((t & (0u - t)) / (v & (0u - v))) >> 1) - 1u);
                if (v >= limit) break;
            }
        }
    }

    inline uint64_t rank(uint32_t s) const {
        uint64_t r = 0;
        int j = 1;
        while (s) {
            int p = __builtin_ctz(s);
            r += binom[p][j++];
            s &= (s - 1u);
        }
        return r;
    }
};

static void tql2(std::vector<double>& d, std::vector<double>& e, std::vector<double>* z_out = nullptr) {
    const int n = static_cast<int>(d.size());
    if (n == 0) return;
    if (z_out) {
        z_out->assign(static_cast<size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i) (*z_out)[static_cast<size_t>(i) * n + i] = 1.0;
    }
    if (n == 1) return;

    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    auto pythag = [](double a, double b) {
        double absa = std::abs(a), absb = std::abs(b);
        if (absa > absb) return absa * std::sqrt(1.0 + (absb / absa) * (absb / absa));
        return (absb == 0.0) ? 0.0 : absb * std::sqrt(1.0 + (absa / absb) * (absa / absb));
    };

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ == 200) {
                    throw std::runtime_error("tql2 did not converge");
                }
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = pythag(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    if (z_out) {
                        for (int k = 0; k < n; ++k) {
                            double& zki1 = (*z_out)[static_cast<size_t>(k) * n + (i + 1)];
                            double& zki = (*z_out)[static_cast<size_t>(k) * n + i];
                            f = zki1;
                            zki1 = s * zki + c * f;
                            zki = c * zki - s * f;
                        }
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        double p = d[i];
        for (int j = i + 1; j < n; ++j) {
            if (d[j] < p) {
                k = j;
                p = d[j];
            }
        }
        if (k != i) {
            std::swap(d[i], d[k]);
            if (z_out) {
                for (int r = 0; r < n; ++r) {
                    std::swap((*z_out)[static_cast<size_t>(r) * n + i],
                              (*z_out)[static_cast<size_t>(r) * n + k]);
                }
            }
        }
    }
}

inline void apply_h_full(const Lattice& lat, const CombinadicBasis& basis,
                         const std::vector<double>& x, std::vector<double>& y) {
    const uint64_t dim = basis.dim;
    const auto& states = basis.states;
    const auto& bonds = lat.bonds;

#pragma omp parallel for schedule(static) if(dim >= 4096)
    for (uint64_t i = 0; i < dim; ++i) {
        const uint32_t s = states[i];
        double diag = 0.0;
        double off = 0.0;
        for (const auto& b : bonds) {
            const uint32_t bu = (s >> b.u) & 1u;
            const uint32_t bv = (s >> b.v) & 1u;
            if (bu == bv) {
                diag += 0.25 * b.j;
            } else {
                diag -= 0.25 * b.j;
                const uint32_t s2 = s ^ ((1u << b.u) | (1u << b.v));
                off += 0.5 * b.j * x[basis.rank(s2)];
            }
        }
        y[i] = diag * x[i] + off;
    }
}

inline double compute_s2(const CombinadicBasis& basis, const std::vector<double>& x) {
    const uint64_t dim = basis.dim;
    const int n = basis.n;
    double acc = 0.0;
#pragma omp parallel for reduction(+:acc) schedule(static) if(dim >= 4096)
    for (uint64_t i = 0; i < dim; ++i) {
        const uint32_t s = basis.states[i];
        double diag = 0.75 * n;
        double off = 0.0;
        for (int u = 0; u < n; ++u) {
            const uint32_t bu = (s >> u) & 1u;
            for (int v = u + 1; v < n; ++v) {
                const uint32_t bv = (s >> v) & 1u;
                if (bu == bv) {
                    diag += 0.5;
                } else {
                    diag -= 0.5;
                    off += x[basis.rank(s ^ ((1u << u) | (1u << v)))];
                }
            }
        }
        acc += x[i] * (diag * x[i] + off);
    }
    return acc;
}

inline double splitmix_unit(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (static_cast<double>(z & 0xffffffffULL) / 4294967296.0) - 0.5;
}

struct LanczosResult {
    double e0 = 0.0;
    double e1 = 0.0;
    double gap = 0.0;
    double residual_e0 = 0.0;
    double residual_e1 = 0.0;
    bool has_s2 = false;
    double s2_e0 = 0.0;
    double s2_e1 = 0.0;
    double ipr = 0.0;
    double shannon = 0.0;
    double norm_shannon = 0.0;
    double weight_top100 = 0.0;
    double weight_top1000 = 0.0;
    double weight_top10000 = 0.0;
    double max_ortho_err = 0.0;
    bool converged = false;
    int iters = 0;
    double time_s = 0.0;
    std::vector<double> psi0;
    std::vector<double> sorted_probs;
};

LanczosResult run_full_lanczos_dgks(const Lattice& lat, const CombinadicBasis& basis,
                                    int max_iter, double rtol, bool do_s2, bool keep_psi0,
                                    bool keep_sorted_probs) {
    auto t0 = Clock::now();
    const uint64_t dim = basis.dim;
    const int m_cap = static_cast<int>(std::min<uint64_t>(max_iter, dim));
    const int nev = (dim >= 2) ? 2 : 1;

    std::vector<std::vector<double>> V;
    V.reserve(m_cap + 1);
    std::vector<double> v0(dim, 0.0), w(dim, 0.0);

    double norm2 = 0.0;
#pragma omp parallel for reduction(+:norm2) schedule(static) if(dim >= 4096)
    for (uint64_t i = 0; i < dim; ++i) {
        double val = splitmix_unit(i + 0x9e3779b97f4a7c15ULL);
        v0[i] = val;
        norm2 += val * val;
    }
    const double inv_norm = 1.0 / std::sqrt(norm2);
#pragma omp parallel for schedule(static) if(dim >= 4096)
    for (uint64_t i = 0; i < dim; ++i) v0[i] *= inv_norm;
    V.push_back(std::move(v0));

    std::vector<double> alpha;
    std::vector<double> beta;
    alpha.reserve(m_cap);
    beta.reserve(m_cap);

    std::vector<double> d, e, z;
    int m_used = 0;
    bool converged = false;
    double max_ortho_err = 0.0;

    for (int m = 0; m < m_cap; ++m) {
        apply_h_full(lat, basis, V[m], w);
        double a = 0.0;
#pragma omp parallel for reduction(+:a) schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) a += V[m][i] * w[i];
        alpha.push_back(a);

        // Two-pass classical Gram-Schmidt (DGKS) reorthogonalization
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j <= m; ++j) {
                double dot = 0.0;
                const auto& vj = V[j];
#pragma omp parallel for reduction(+:dot) schedule(static) if(dim >= 4096)
                for (uint64_t i = 0; i < dim; ++i) dot += vj[i] * w[i];
#pragma omp parallel for schedule(static) if(dim >= 4096)
                for (uint64_t i = 0; i < dim; ++i) w[i] -= dot * vj[i];
            }
        }

        double b2 = 0.0;
#pragma omp parallel for reduction(+:b2) schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) b2 += w[i] * w[i];
        const double b = std::sqrt(b2);
        beta.push_back(b);
        m_used = m + 1;

        if (m_used >= std::max(nev + 4, 15) && (m_used % 5 == 0 || m_used == m_cap || b < 1e-13)) {
            d = alpha;
            e.assign(m_used, 0.0);
            for (int i = 1; i < m_used; ++i) e[i] = beta[i - 1];
            tql2(d, e, &z);
            double max_est_res = 0.0;
            for (int k = 0; k < nev; ++k) {
                double est = std::abs(b * z[static_cast<size_t>(m_used - 1) * m_used + k]);
                max_est_res = std::max(max_est_res, est);
            }
            if (max_est_res < rtol || b < 1e-13) {
                converged = true;
                break;
            }
        }
        if (b < 1e-13) {
            converged = true;
            break;
        }
        const double inv_b = 1.0 / b;
        std::vector<double> vn(dim);
#pragma omp parallel for schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) vn[i] = w[i] * inv_b;
        V.push_back(std::move(vn));
    }

    d = alpha;
    e.assign(m_used, 0.0);
    for (int i = 1; i < m_used; ++i) e[i] = beta[i - 1];
    tql2(d, e, &z);

    // Check actual orthogonality of first vs last Krylov vector (cheap spot check on V[0], V[m_used-1])
    if (m_used >= 2) {
        double dot0 = 0.0;
        const auto& vl = V[m_used - 1];
#pragma omp parallel for reduction(+:dot0) schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) dot0 += V[0][i] * vl[i];
        max_ortho_err = std::abs(dot0);
    }

    LanczosResult res;
    res.iters = m_used;
    res.converged = converged;
    res.max_ortho_err = max_ortho_err;

    for (int k = 0; k < nev; ++k) {
        std::vector<double> psi(dim, 0.0);
        for (int j = 0; j < m_used; ++j) {
            const double cj = z[static_cast<size_t>(j) * m_used + k];
            const auto& vj = V[j];
#pragma omp parallel for schedule(static) if(dim >= 4096)
            for (uint64_t i = 0; i < dim; ++i) psi[i] += cj * vj[i];
        }
        double pn2 = 0.0;
#pragma omp parallel for reduction(+:pn2) schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) pn2 += psi[i] * psi[i];
        const double inv_pn = 1.0 / std::sqrt(pn2);
#pragma omp parallel for schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) psi[i] *= inv_pn;

        apply_h_full(lat, basis, psi, w);
        double eq = 0.0;
#pragma omp parallel for reduction(+:eq) schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) eq += psi[i] * w[i];
        double r2 = 0.0;
#pragma omp parallel for reduction(+:r2) schedule(static) if(dim >= 4096)
        for (uint64_t i = 0; i < dim; ++i) {
            double diff = w[i] - eq * psi[i];
            r2 += diff * diff;
        }
        const double rk = std::sqrt(r2);
        const double s2k = do_s2 ? compute_s2(basis, psi) : 0.0;

        if (k == 0) {
            res.e0 = eq;
            res.residual_e0 = rk;
            if (do_s2) res.s2_e0 = s2k;

            double ipr = 0.0, shannon = 0.0;
#pragma omp parallel for reduction(+:ipr,shannon) schedule(static) if(dim >= 4096)
            for (uint64_t i = 0; i < dim; ++i) {
                double p = psi[i] * psi[i];
                ipr += p * p;
                if (p > 1e-30) shannon -= p * std::log(p);
            }
            res.ipr = ipr;
            res.shannon = shannon;
            res.norm_shannon = (dim > 1) ? (shannon / std::log(static_cast<double>(dim))) : 0.0;

            const uint64_t kmax = std::min<uint64_t>(dim, keep_sorted_probs ? 25000 : 10000);
            std::vector<double> probs(dim);
#pragma omp parallel for schedule(static) if(dim >= 4096)
            for (uint64_t i = 0; i < dim; ++i) probs[i] = psi[i] * psi[i];
            std::partial_sort(probs.begin(), probs.begin() + kmax, probs.end(), std::greater<double>());
            auto top_sum = [&](uint64_t kk) {
                uint64_t lim = std::min(dim, kk);
                double s = 0.0;
                for (uint64_t i = 0; i < lim; ++i) s += probs[i];
                return s;
            };
            res.weight_top100 = top_sum(100);
            res.weight_top1000 = top_sum(1000);
            res.weight_top10000 = top_sum(10000);
            if (keep_sorted_probs) {
                probs.resize(kmax);
                res.sorted_probs = std::move(probs);
            }
            if (keep_psi0) res.psi0 = std::move(psi);
        } else {
            res.e1 = eq;
            res.residual_e1 = rk;
            if (do_s2) res.s2_e1 = s2k;
        }
    }

    if (nev == 1) {
        res.e1 = res.e0;
        res.residual_e1 = res.residual_e0;
        if (do_s2) res.s2_e1 = res.s2_e0;
    }
    res.has_s2 = do_s2;
    res.gap = res.e1 - res.e0;
    res.time_s = std::chrono::duration<double>(Clock::now() - t0).count();
    return res;
}

inline double diag_energy(const Lattice& lat, uint32_t s) {
    double diag = 0.0;
    for (const auto& b : lat.bonds) {
        uint32_t bu = (s >> b.u) & 1u;
        uint32_t bv = (s >> b.v) & 1u;
        diag += (bu == bv) ? (0.25 * b.j) : (-0.25 * b.j);
    }
    return diag;
}

struct SubspaceDiagResult {
    double e0 = 0.0;
    double residual = 0.0;
    int iters = 0;
    std::vector<double> coeffs;
};

static SubspaceDiagResult diag_subspace_lanczos_dgks(
    const Lattice& lat,
    const std::vector<uint32_t>& sel_states,
    const std::unordered_map<uint32_t, int>& state_to_local) {
    const int m = static_cast<int>(sel_states.size());
    std::vector<double> diag(m, 0.0);
    std::vector<std::vector<std::pair<int, double>>> adj(m);

#pragma omp parallel for schedule(static) if(m >= 2048)
    for (int i = 0; i < m; ++i) {
        uint32_t s = sel_states[i];
        double d = 0.0;
        for (const auto& b : lat.bonds) {
            uint32_t bu = (s >> b.u) & 1u;
            uint32_t bv = (s >> b.v) & 1u;
            if (bu == bv) {
                d += 0.25 * b.j;
            } else {
                d -= 0.25 * b.j;
                uint32_t s2 = s ^ ((1u << b.u) | (1u << b.v));
                auto it = state_to_local.find(s2);
                if (it != state_to_local.end()) {
                    adj[i].push_back({it->second, 0.5 * b.j});
                }
            }
        }
        diag[i] = d;
    }

    if (m == 1) {
        return {diag[0], 0.0, 1, {1.0}};
    }

    auto spmv = [&](const std::vector<double>& x, std::vector<double>& y) {
#pragma omp parallel for schedule(static) if(m >= 4096)
        for (int i = 0; i < m; ++i) {
            double s = diag[i] * x[i];
            for (const auto& e : adj[i]) s += e.second * x[e.first];
            y[i] = s;
        }
    };

    const int max_it = std::min(m, 200);
    std::vector<std::vector<double>> V;
    V.reserve(max_it + 1);
    std::vector<double> v0(m, 0.0), w(m, 0.0);
    double n2 = 0.0;
    for (int i = 0; i < m; ++i) {
        double val = splitmix_unit(static_cast<uint64_t>(i) + 0x123456789abcdefULL);
        v0[i] = val;
        n2 += val * val;
    }
    const double inv_n = 1.0 / std::sqrt(n2);
    for (int i = 0; i < m; ++i) v0[i] *= inv_n;
    V.push_back(std::move(v0));

    std::vector<double> alpha, beta, d, e, z;
    alpha.reserve(max_it);
    beta.reserve(max_it);
    int used = 0;

    for (int it = 0; it < max_it; ++it) {
        spmv(V[it], w);
        double a = 0.0;
        for (int i = 0; i < m; ++i) a += V[it][i] * w[i];
        alpha.push_back(a);

        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j <= it; ++j) {
                double dot = 0.0;
                const auto& vj = V[j];
                for (int i = 0; i < m; ++i) dot += vj[i] * w[i];
                for (int i = 0; i < m; ++i) w[i] -= dot * vj[i];
            }
        }
        double b2 = 0.0;
        for (int i = 0; i < m; ++i) b2 += w[i] * w[i];
        const double b = std::sqrt(b2);
        beta.push_back(b);
        used = it + 1;

        if (used >= 10 && (used % 5 == 0 || used == max_it || b < 1e-13)) {
            d = alpha;
            e.assign(used, 0.0);
            for (int i = 1; i < used; ++i) e[i] = beta[i - 1];
            tql2(d, e, &z);
            double est = std::abs(b * z[static_cast<size_t>(used - 1) * used]);
            if (est < 1e-11 || b < 1e-13) break;
        }
        if (b < 1e-13) break;
        const double inv_b = 1.0 / b;
        std::vector<double> vn(m);
        for (int i = 0; i < m; ++i) vn[i] = w[i] * inv_b;
        V.push_back(std::move(vn));
    }

    d = alpha;
    e.assign(used, 0.0);
    for (int i = 1; i < used; ++i) e[i] = beta[i - 1];
    tql2(d, e, &z);

    std::vector<double> c(m, 0.0);
    for (int j = 0; j < used; ++j) {
        double cz = z[static_cast<size_t>(j) * used];
        const auto& vj = V[j];
        for (int i = 0; i < m; ++i) c[i] += cz * vj[i];
    }
    double cn2 = 0.0;
    for (double x : c) cn2 += x * x;
    const double inv_cn = 1.0 / std::sqrt(cn2);
    for (double& x : c) x *= inv_cn;

    spmv(c, w);
    double eq = 0.0, r2 = 0.0;
    for (int i = 0; i < m; ++i) eq += c[i] * w[i];
    for (int i = 0; i < m; ++i) {
        double diff = w[i] - eq * c[i];
        r2 += diff * diff;
    }
    return {eq, std::sqrt(r2), used, std::move(c)};
}

struct SciStepResult {
    size_t target_m = 0;
    size_t actual_m = 0;
    double e_var = 0.0;
    double e_pt2 = 0.0;
    double e_var_err = 0.0;
    double e_pt2_err = 0.0;
    double overlap_sq = 0.0;
    double oracle_overlap_sq = 0.0;
    double subspace_residual = 0.0;
    int subspace_iters = 0;
    int n_intruder = 0;
    int n_clamped = 0;
    double step_time_s = 0.0;
    double cum_time_s = 0.0;
};

std::vector<SciStepResult> run_sci_ladder(const Lattice& lat,
                                          const CombinadicBasis& basis,
                                          const LanczosResult& exact,
                                          const std::vector<size_t>& budgets,
                                          const std::string& seed_mode) {
    std::vector<SciStepResult> results;
    double cum_solver_s = 0.0;
    auto t0_seed = Clock::now();

    std::vector<uint32_t> sel;
    std::unordered_map<uint32_t, int> sel_map;
    auto add_state = [&](uint32_t s) {
        if (sel_map.find(s) == sel_map.end()) {
            sel_map[s] = static_cast<int>(sel.size());
            sel.push_back(s);
        }
    };

    if (seed_mode == "neel") {
        uint32_t neel_a = 0, neel_b = 0;
        for (int y = 0; y < lat.ly; ++y) {
            for (int x = 0; x < lat.lx; ++x) {
                int i = y * lat.lx + x;
                if ((x + y) % 2 == 0) neel_a |= (1u << i);
                else neel_b |= (1u << i);
            }
        }
        if (__builtin_popcount(neel_a) == lat.n / 2) add_state(neel_a);
        if (__builtin_popcount(neel_b) == lat.n / 2) add_state(neel_b);
        if (sel.empty()) add_state(basis.states[basis.dim / 2]);
    } else if (seed_mode == "lowest_diag") {
        const size_t nseed = std::min<size_t>(8, basis.dim);
        std::vector<std::pair<double, uint32_t>> ds(basis.dim);
#pragma omp parallel for schedule(static) if(basis.dim >= 4096)
        for (uint64_t i = 0; i < basis.dim; ++i) {
            uint32_t s = basis.states[i];
            ds[i] = {diag_energy(lat, s), s};
        }
        std::partial_sort(ds.begin(), ds.begin() + nseed, ds.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first < b.first;
                              return a.second < b.second;
                          });
        for (size_t i = 0; i < nseed; ++i) add_state(ds[i].second);
    } else {
        throw std::runtime_error("Unknown seed_mode: " + seed_mode);
    }

    cum_solver_s += std::chrono::duration<double>(Clock::now() - t0_seed).count();

    for (size_t target : budgets) {
        auto t_step = Clock::now();
        size_t capped_target = std::min<size_t>(target, basis.dim);
        SubspaceDiagResult sub;
        double e_pt2 = 0.0;
        int n_intruder = 0;
        int n_clamped = 0;

        while (true) {
            sub = diag_subspace_lanczos_dgks(lat, sel, sel_map);

            std::unordered_map<uint32_t, double> ext_hpsi;
            ext_hpsi.reserve(std::min<size_t>(basis.dim, sel.size() * static_cast<size_t>(lat.n)));
            for (size_t i = 0; i < sel.size(); ++i) {
                double ci = sub.coeffs[i];
                if (std::abs(ci) < 1e-12) continue;
                uint32_t s = sel[i];
                for (const auto& b : lat.bonds) {
                    uint32_t bu = (s >> b.u) & 1u;
                    uint32_t bv = (s >> b.v) & 1u;
                    if (bu != bv) {
                        uint32_t s2 = s ^ ((1u << b.u) | (1u << b.v));
                        if (sel_map.find(s2) == sel_map.end()) {
                            ext_hpsi[s2] += 0.5 * b.j * ci;
                        }
                    }
                }
            }

            e_pt2 = 0.0;
            n_intruder = 0;
            n_clamped = 0;
            std::vector<std::pair<double, uint32_t>> cand;
            cand.reserve(ext_hpsi.size());
            for (const auto& kv : ext_hpsi) {
                double hval = kv.second;
                double denom = sub.e0 - diag_energy(lat, kv.first);
                if (denom >= 0.0) ++n_intruder;
                if (std::abs(denom) < 1e-8) {
                    ++n_clamped;
                    denom = (denom >= 0.0) ? 1e-8 : -1e-8;
                }
                double contrib = (hval * hval) / denom;
                e_pt2 += contrib;
                cand.push_back({std::abs(contrib), kv.first});
            }

            if (sel.size() >= capped_target || cand.empty()) break;

            size_t need = capped_target - sel.size();
            size_t take = std::min({need, cand.size(), std::max<size_t>(sel.size(), 64)});
            // Deterministic tie-breaking by bitstring integer order
            std::partial_sort(cand.begin(), cand.begin() + take, cand.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            for (size_t i = 0; i < take; ++i) add_state(cand[i].second);
        }

        double step_s = std::chrono::duration<double>(Clock::now() - t_step).count();
        cum_solver_s += step_s;

        // Overlap and oracle ceiling computed outside solver wall-clock timing
        double ov = 0.0;
        if (!exact.psi0.empty()) {
            for (size_t i = 0; i < sel.size(); ++i) {
                ov += sub.coeffs[i] * exact.psi0[basis.rank(sel[i])];
            }
        }
        double oracle_ov = 0.0;
        const size_t olim = std::min(sel.size(), exact.sorted_probs.size());
        for (size_t i = 0; i < olim; ++i) oracle_ov += exact.sorted_probs[i];

        SciStepResult step;
        step.target_m = capped_target;
        step.actual_m = sel.size();
        step.e_var = sub.e0;
        step.e_pt2 = sub.e0 + e_pt2;
        step.e_var_err = sub.e0 - exact.e0;
        step.e_pt2_err = (sub.e0 + e_pt2) - exact.e0;
        step.overlap_sq = ov * ov;
        step.oracle_overlap_sq = oracle_ov;
        step.subspace_residual = sub.residual;
        step.subspace_iters = sub.iters;
        step.n_intruder = n_intruder;
        step.n_clamped = n_clamped;
        step.step_time_s = step_s;
        step.cum_time_s = cum_solver_s;
        results.push_back(step);

        if (sel.size() >= basis.dim) break;
    }
    return results;
}

std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o << '\\' << static_cast<char>(c);
        else if (c == '\b') o << "\\b";
        else if (c == '\f') o << "\\f";
        else if (c == '\n') o << "\\n";
        else if (c == '\r') o << "\\r";
        else if (c == '\t') o << "\\t";
        else if (c < 0x20) {
            o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
        } else {
            o << static_cast<char>(c);
        }
    }
    return o.str();
}

void write_sci_json(std::ostringstream& json, const std::vector<SciStepResult>& sci) {
    json << "[\n";
    for (size_t si = 0; si < sci.size(); ++si) {
        const auto& s = sci[si];
        json << "          {\"target_m\": " << s.target_m
             << ", \"actual_m\": " << s.actual_m
             << ", \"e_var\": " << s.e_var
             << ", \"e_pt2\": " << s.e_pt2
             << ", \"err_var\": " << s.e_var_err
             << ", \"err_pt2\": " << s.e_pt2_err
             << ", \"overlap_sq\": " << s.overlap_sq
             << ", \"oracle_overlap_sq\": " << s.oracle_overlap_sq
             << ", \"subspace_residual\": " << s.subspace_residual
             << ", \"subspace_iters\": " << s.subspace_iters
             << ", \"n_intruder\": " << s.n_intruder
             << ", \"n_clamped\": " << s.n_clamped
             << ", \"step_time_s\": " << s.step_time_s
             << ", \"cum_time_s\": " << s.cum_time_s << "}"
             << (si + 1 < sci.size() ? "," : "") << "\n";
    }
    json << "        ]";
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "smoke";
    std::string out_path = "results.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--output" && i + 1 < argc) out_path = argv[++i];
        else {
            std::cerr << "Usage: " << argv[0] << " [--mode smoke|prod] [--output path.json]\n";
            return 2;
        }
    }

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif

    auto t_global = Clock::now();
    std::cout << "PC-875 repaired solver mode=" << mode << " threads=" << nthreads << std::endl;

    // Analytic sanity checks
    struct SanityOut {
        std::string name;
        int n_spins;
        uint64_t dim;
        double e0;
        double exact_e0;
        double residual_e0;
        double s2_e0;
    };
    std::vector<SanityOut> sanity;
    {
        // 2x2 OBC J1=1, J2=0 (4-spin ring): exact E0 = -2.0, S=0
        Lattice l20 = build_j1_j2_lattice(2, 2, 1.0, 0.0, false);
        CombinadicBasis b4(4, 2);
        auto r20 = run_full_lanczos_dgks(l20, b4, 20, 1e-13, true, false, false);
        sanity.push_back({"2x2_OBC_J1_1_J2_0", 4, b4.dim, r20.e0, -2.0, r20.residual_e0, r20.s2_e0});

        // 2x2 OBC J1=1, J2=1 (K4 complete graph): exact E0 = -1.5, S=0
        Lattice l21 = build_j1_j2_lattice(2, 2, 1.0, 1.0, false);
        auto r21 = run_full_lanczos_dgks(l21, b4, 20, 1e-13, true, false, false);
        sanity.push_back({"2x2_OBC_J1_1_J2_1_K4", 4, b4.dim, r21.e0, -1.5, r21.residual_e0, r21.s2_e0});

        // 4x4 PBC J1=0, J2=1 (two decoupled K_{4,4}): exact E0 = -12.0, S=0
        Lattice lk = build_j1_j2_lattice(4, 4, 0.0, 1.0, true);
        CombinadicBasis b16(16, 8);
        auto rk = run_full_lanczos_dgks(lk, b16, 120, 1e-12, true, false, false);
        sanity.push_back({"4x4_PBC_J1_0_J2_1_2xK44", 16, b16.dim, rk.e0, -12.0, rk.residual_e0, rk.s2_e0});
    }
    for (const auto& sc : sanity) {
        std::cout << "  SANITY " << sc.name << ": E0=" << std::setprecision(15) << sc.e0
                  << " exact=" << sc.exact_e0 << " |diff|=" << std::abs(sc.e0 - sc.exact_e0)
                  << " res=" << sc.residual_e0 << " S2=" << sc.s2_e0 << std::endl;
    }

    struct Case {
        int lx, ly;
        double j2;
        std::vector<size_t> sci_budgets;
        int max_lanczos;
        double rtol;
        bool do_s2;
    };

    std::vector<Case> cases;
    if (mode == "smoke") {
        cases.push_back({4, 3, 0.0, {32, 128, 512}, 100, 1e-12, false});
        cases.push_back({4, 3, 0.5, {32, 128, 512}, 100, 1e-12, false});
    } else if (mode == "prod") {
        for (double j2 : {0.0, 0.2, 0.4, 0.5, 0.55, 0.6, 0.7, 1.0}) {
            cases.push_back({4, 4, j2, {100, 500, 1000, 2000, 5000, 10000}, 180, 1e-12, true});
        }
        for (double j2 : {0.0, 0.4, 0.5, 0.6, 1.0}) {
            cases.push_back({4, 5, j2, {500, 2000, 5000, 10000, 20000}, 200, 1e-10, false});
        }
        for (double j2 : {0.0, 0.5, 1.0}) {
            cases.push_back({4, 6, j2, {1000, 5000, 15000}, 180, 1e-9, false});
        }
    } else {
        std::cerr << "Unknown mode: " << mode << std::endl;
        return 2;
    }

    std::ostringstream json;
    json << std::setprecision(17);
    json << "{\n";
    json << "  \"problem_id\": \"PC-000875\",\n";
    json << "  \"solver_version\": \"repaired-dgks-v2\",\n";
    json << "  \"mode\": \"" << json_escape(mode) << "\",\n";
    json << "  \"threads\": " << nthreads << ",\n";
    json << "  \"model\": \"2D J1-J2 antiferromagnetic Heisenberg (PBC, Sz=0 sector, J1=1.0)\",\n";
    json << "  \"sanity_checks\": [\n";
    for (size_t i = 0; i < sanity.size(); ++i) {
        const auto& sc = sanity[i];
        json << "    {\"name\": \"" << json_escape(sc.name)
             << "\", \"n_spins\": " << sc.n_spins
             << ", \"dim_sz0\": " << sc.dim
             << ", \"e0\": " << sc.e0
             << ", \"exact_e0\": " << sc.exact_e0
             << ", \"abs_err\": " << std::abs(sc.e0 - sc.exact_e0)
             << ", \"residual_e0\": " << sc.residual_e0
             << ", \"s2_e0\": " << sc.s2_e0 << "}"
             << (i + 1 < sanity.size() ? "," : "") << "\n";
    }
    json << "  ],\n";
    json << "  \"benchmarks\": [\n";

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        Lattice lat = build_j1_j2_lattice(c.lx, c.ly, 1.0, c.j2, true);
        CombinadicBasis basis(lat.n, lat.n / 2);

        std::cout << "Running " << c.lx << "x" << c.ly << " (N=" << lat.n
                  << ", dim=" << basis.dim << ", bonds=" << lat.bonds.size()
                  << ", bipartite_nn=" << (lat.bipartite_nn ? "true" : "false")
                  << ", bipartite_full=" << (lat.bipartite_full ? "true" : "false")
                  << ") J2=" << c.j2 << std::endl;

        LanczosResult exact = run_full_lanczos_dgks(
            lat, basis, c.max_lanczos, c.rtol, c.do_s2, true, true);
        std::cout << "  Lanczos(DGKS): E0=" << std::setprecision(14) << exact.e0
                  << " E1=" << exact.e1 << " gap=" << exact.gap
                  << " r0=" << exact.residual_e0 << " r1=" << exact.residual_e1
                  << " conv=" << exact.converged << " it=" << exact.iters
                  << " S/lnD=" << exact.norm_shannon << " t=" << exact.time_s << "s";
        if (exact.has_s2) {
            std::cout << " S2(0,1)=(" << exact.s2_e0 << "," << exact.s2_e1 << ")";
        }
        std::cout << std::endl;

        auto sci_neel = run_sci_ladder(lat, basis, exact, c.sci_budgets, "neel");
        auto sci_ld = run_sci_ladder(lat, basis, exact, c.sci_budgets, "lowest_diag");
        for (const auto& s : sci_neel) {
            std::cout << "  SCI[neel] M=" << s.actual_m << ": dEv=" << s.e_var_err
                      << " dEp=" << s.e_pt2_err << " ov2=" << s.overlap_sq
                      << " oracle=" << s.oracle_overlap_sq
                      << " res=" << s.subspace_residual << " intr=" << s.n_intruder
                      << " t=" << s.cum_time_s << "s" << std::endl;
        }
        for (const auto& s : sci_ld) {
            std::cout << "  SCI[lowd] M=" << s.actual_m << ": dEv=" << s.e_var_err
                      << " dEp=" << s.e_pt2_err << " ov2=" << s.overlap_sq
                      << " oracle=" << s.oracle_overlap_sq
                      << " res=" << s.subspace_residual << " intr=" << s.n_intruder
                      << " t=" << s.cum_time_s << "s" << std::endl;
        }

        json << "    {\n";
        json << "      \"lx\": " << c.lx << ", \"ly\": " << c.ly
             << ", \"n_spins\": " << lat.n << ", \"dim_sz0\": " << basis.dim
             << ", \"n_bonds\": " << lat.bonds.size()
             << ", \"bipartite_nn\": " << (lat.bipartite_nn ? "true" : "false")
             << ", \"bipartite_full\": " << (lat.bipartite_full ? "true" : "false")
             << ", \"j1\": 1.0, \"j2\": " << c.j2 << ",\n";
        json << "      \"lanczos\": {\n";
        json << "        \"e0\": " << exact.e0
             << ", \"e0_per_site\": " << (exact.e0 / lat.n)
             << ", \"e1\": " << exact.e1
             << ", \"gap\": " << exact.gap
             << ", \"residual_e0\": " << exact.residual_e0
             << ", \"residual_e1\": " << exact.residual_e1;
        if (exact.has_s2) {
            json << ", \"s2_e0\": " << exact.s2_e0
                 << ", \"s2_e1\": " << exact.s2_e1;
        } else {
            json << ", \"s2_e0\": null, \"s2_e1\": null";
        }
        json << ", \"max_ortho_err\": " << exact.max_ortho_err
             << ", \"converged\": " << (exact.converged ? "true" : "false")
             << ", \"ipr\": " << exact.ipr
             << ", \"inv_ipr\": " << (1.0 / exact.ipr)
             << ", \"shannon_entropy\": " << exact.shannon
             << ", \"normalized_shannon\": " << exact.norm_shannon
             << ", \"weight_top100\": " << exact.weight_top100
             << ", \"weight_top1000\": " << exact.weight_top1000
             << ", \"weight_top10000\": " << exact.weight_top10000
             << ", \"iters\": " << exact.iters
             << ", \"wall_time_s\": " << exact.time_s << "\n";
        json << "      },\n";
        json << "      \"sci\": ";
        write_sci_json(json, sci_neel);
        json << ",\n";
        json << "      \"sci_lowest_diag\": ";
        write_sci_json(json, sci_ld);
        json << "\n";
        json << "    }" << (ci + 1 < cases.size() ? "," : "") << "\n";
    }

    double total_s = std::chrono::duration<double>(Clock::now() - t_global).count();
    json << "  ],\n";
    json << "  \"total_wall_time_s\": " << total_s << "\n";
    json << "}\n";

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::cerr << "Failed to open output file: " << out_path << std::endl;
        return 1;
    }
    ofs << json.str();
    ofs.close();
    std::cout << "Wrote " << out_path << " (total " << total_s << "s)" << std::endl;
    return 0;
}
