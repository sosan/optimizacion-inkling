// ik2_sealkv.cuh - SealKV host reference (Yang, Dao, Netravali, Saha, Balin; arXiv:2612.02036, Dec 2026):
// trellis-coded (CPTC) KV-cache compression - RHT rotation, block-mean subtraction (BMS), per-token scaling,
// tail-biting Viterbi coding, fused-attention reconstruction math, and the frame layout (sink / sealed middle /
// recent window).  Host-only, no CUDA: tests/ik2_sealkv_test.cpp verifies the pipeline on synthetic Gaussians
// (effective-bits measurement, the paper's own metric).  The device side - the fused Viterbi encoder and the
// fused dequantization-attention kernels for each (bK, bV) - needs a GPU and lives outside this file (the
// engine's attention kernels would dispatch through it once they exist).
//
// Hyperparameters are the paper's served backend (Appendix H): mean-sharing block B = 16, protected prefix
// (sink) P = 128, BF16 ring (recent window) W = 256 rows, trellis window L = 10, T = D = 128, payload
// (bK, bV) in {(4,4), (4,2), (2,2)}, mean bits beta_mu = 4, codebook std sigma_C = 2.0008.
//
// SealKV in one paragraph: the cache of each KV head is a frame - the first P positions and the last W stay
// BF16 (sink + recency); everything between is quantized once, in blocks of B tokens, a fixed seal distance
// Delta after the block completes ("sealing" decouples coding from the newest token).  Each block gets one
// per-channel mean record (m, u) shared by its B tokens (BMS: the offset rotation cannot remove, measured once,
// subtracted).  Residuals are scaled per token to the codebook's std and coded by a tail-biting Viterbi search
// over a circular bitstream whose L-bit window advances b bits per value (CPTC).  Attention reads the codes
// directly: reconstruction x_hat = a_t * C_L[w(c_t)] + mu_hat_j folds into the dot products (one rank-1 update
// per block for the value means), so the compressed cache never round-trips through memory.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

namespace ik2::sealkv {

// ---- parameters (paper Appendix H) ----
struct Params {
    int D       = 128;    // head dim == trellis length T
    int B       = 16;     // mean-sharing block (tokens)
    int P       = 128;    // sink: first P positions stay BF16
    int W       = 256;    // recent window: last W positions stay BF16
    int L       = 10;     // trellis window (bits); codebook 2^L entries
    int beta_mu = 4;      // mean-record codes (offset-binary)
    int bK      = 4;      // payload bits per key value
    int bV      = 2;      // payload bits per value value
    float sigma_C = 2.0008f;   // codebook std
    float pi_bits = 0.0f;      // record padding, bits per channel (Appendix H; 0 = none modeled)
    int seal_delta() const { return W; }   // seal distance Delta, B < Delta <= W (the paper seals at W)
    bool valid() const {
        return D > 0 && (D & (D - 1)) == 0    // power of two (Sylvester Hadamard)
            && B > 0 && P >= 0 && W >= B
            && L >= 2 && L <= 16
            && beta_mu >= 1 && beta_mu <= 16
            && (bK == 2 || bK == 4) && (bV == 2 || bV == 4)
            && sigma_C > 0.0f;
    }
};

// ---- frame layout ----
// Position N (cache length) partitions as: sink [0, P), sealed middle [P, N - W), recent window
// [max(P, N - W), N).  Sealing fires at length N when N - Delta - P is a multiple of B (Algorithm 1).
struct Frame {
    int64_t N   = 0;   // cache length
    int64_t p   = 0;   // sink end  = min(P, N)
    int64_t r   = 0;   // window start = max(p, N - W)
    int64_t mid = 0;   // sealed middle = [p, r)
    int64_t blocks = 0;   // complete sealable blocks in the middle
};
inline Frame frame_layout(int64_t N, const Params& p) {
    Frame f;
    f.N = N;
    f.p = std::min<int64_t>(p.P, N);
    f.r = std::max<int64_t>(f.p, N - p.W);
    f.mid = f.r - f.p;
    f.blocks = f.mid / p.B;
    return f;
}
// seal_due(j, N): block j (index into the middle) is complete and due at cache length N.
inline bool seal_due(int64_t j, int64_t N, const Params& p) {
    const int64_t due = N - p.seal_delta() - p.P;
    return j >= 0 && j * p.B <= due && (due - j * p.B) % p.B == 0;
}

// ---- RHT: R = H_D diag(s), H_D the normalized Sylvester Walsh-Hadamard, s balanced signs ----
// The sign vector: an LCG-seeded shuffle picks D/2 positions as -1, the rest +1 (paper: seed zero, exactly
// D/2 of each value).  rotate() applies R in O(D log D) (butterfly); exact for the +-1/sqrt(D) entries.
inline std::vector<int8_t> rht_signs(int D) {
    std::vector<int8_t> s(D, 1);
    uint64_t state = 0;   // seed zero (the paper)
    auto next = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t) (state >> 33);
    };
    for (int i = D - 1; i > 0; --i) {
        const int j = (int) (next() % (uint32_t) (i + 1));
        std::swap(s[i], s[j]);
    }
    for (int i = 0; i < D / 2; ++i) s[i] = -1;   // exactly D/2 of each
    return s;
}

// x' = x R  (scale by s, then Walsh-Hadamard butterfly, then normalize; H symmetric so this is x R).
inline void rht_rotate(float* x, int D, const std::vector<int8_t>& s) {
    for (int d = 0; d < D; ++d) x[d] *= (float) s[d];
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float u = x[j], v = x[j + len];
                x[j] = u + v;
                x[j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) D);
    for (int d = 0; d < D; ++d) x[d] *= inv;
}

// ---- BF16 round-to-nearest-even ----
inline float bf16_round(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t rounding = ((bits >> 16) & 1) + 0x7FFF;
    bits += rounding;
    bits &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// ---- mean record (BMS): per-channel mean of a B x D block, quantized to beta_mu-bit offset-binary codes ----
struct MeanRecord {
    float m = 0.0f;                 // scale (BF16)
    std::vector<uint8_t> u;         // D codes in [0, 2^beta_mu)
    int bits = 0;                   // beta_mu
};

inline MeanRecord mean_record(const float* X, int B, int D, int beta_mu) {
    MeanRecord r;
    r.bits = beta_mu;
    std::vector<double> mu(D, 0.0);
    for (int t = 0; t < B; ++t)
        for (int d = 0; d < D; ++d) mu[d] += X[(size_t) t * D + d];
    for (int d = 0; d < D; ++d) mu[d] /= B;
    double amax = 0.0;
    for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(mu[d]));
    // offset-binary codes [0, 2^beta): value = m * (code - 2^(beta-1)), so the representable range is
    // [-2^(beta-1) * m, (2^(beta-1) - 1) * m.  m = amax / (2^(beta-1) - 1) puts +-amax on codes 1 and 2^beta-1.
    const int levels = (1 << (beta_mu - 1)) - 1;
    const double offset = std::pow(2.0, beta_mu - 1);
    const double m = (amax > 0.0) ? amax / levels : 0.0;
    r.m = bf16_round((float) m);
    r.u.assign(D, 0);
    const int max_code = (1 << beta_mu) - 1;   // codes span [0, 2^beta)
    for (int d = 0; d < D; ++d) {
        int code = (int) offset;
        if (r.m > 0.0f) {
            const int q = (int) std::llround(mu[d] / (double) r.m + offset);
            code = std::max(0, std::min(max_code, q));
        }
        r.u[d] = (uint8_t) code;
    }
    return r;
}

// mu_hat_d = m * (u_d - 2^(beta-1)): the stored mean (residuals subtract it, absorbing its rounding).
inline void mean_reconstruct(const MeanRecord& r, int D, float* mu_hat) {
    const float offset = std::pow(2.0f, r.bits - 1);
    for (int d = 0; d < D; ++d) mu_hat[d] = r.m * ((float) r.u[d] - offset);
}

// ---- CPTC codebook: 2^L Lloyd-Max levels for N(0, sigma^2) ----
// The paper's table has 127 distinct values at L=10 (sigma_C = 2.0008); this generates the reference levels -
// the mechanism, not their exact table.  Lloyd iterations with the truncated-Gaussian conditional-mean formula
// E[z | a<=z<b] = (phi(a) - phi(b)) / (Phi(b) - Phi(a)).
inline std::vector<float> codebook_lloyd(int L, float sigma, int iters = 100) {
    const int M = 1 << L;
    std::vector<float> c(M, 0.0f);
    for (int i = 0; i < M; ++i) c[i] = -4.0f * sigma + 8.0f * sigma * (float) i / (float) (M - 1);
    // exact Gaussian: phi(x) = exp(-x^2/2)/sqrt(2pi), Phi(x) = (1 + erf(x/sqrt(2)))/2 (no grid: 1024 levels
    // span ~0.008 sigma intervals, finer than any usable quadrature step)
    auto phi = [](double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI); };
    auto Phi = [](double x) { return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0))); };
    for (int it = 0; it < iters; ++it) {
        std::vector<double> bnd(M);
        for (int i = 0; i < M - 1; ++i) bnd[i] = 0.5 * ((double) c[i] + (double) c[i + 1]);
        for (int i = 0; i < M; ++i) {
            const double a = (i == 0) ? -8.0 : bnd[i - 1] / sigma;
            const double b = (i == M - 1) ? 8.0 : bnd[i] / sigma;
            const double pb = Phi(b) - Phi(a);
            c[i] = (pb > 1e-12) ? (float) (sigma * (phi(a) - phi(b)) / pb)
                                : (float) (0.5 * (a + b) * sigma);
        }
    }
    return c;
}

// ---- CPTC tail-biting Viterbi (reference) ----
// Circular bitstream c of n = b*T bits; value d's reconstruction is C_L[w_d], w_d = sum_i 2^i c[(bd+i) mod n]
// (the paper's Eq. 1).  K = ceil(L/b) steps' bits feed one window; the state is the last S = (K-1)*b chosen
// bits; window d's cost is added at step d+K-1, when its last bit is chosen, with w = (st | (br << S)) masked
// to L bits - the state before step s holds exactly the window's first S bits.
//
// Tail-biting (the stream's last S bits ARE the initial state) needs the last K-1 windows charged too: they
// read their early bits from the wrap, so they are charged EARLY - window T-K+1+j at step j (j < K-1), with
// the same w formula (the state at step j holds the wrap bits plus the early choices).  Two encoders:
//   - viterbi_encode:        fixed-point iteration over the initial state (the wrap bits of the previous
//                            codeword become the next pass's initial state; converges in ~2 passes, keeps the
//                            best codeword by full distortion).  Fast heuristic: the fixed point can settle
//                            on a suboptimal wrap - measured within ~2x of the exact optimum on Gaussian rows.
//   - viterbi_encode_exact:  enumerates all 2^S initial states, constraining the last S/b steps' branches to
//                            reproduce the initial state (so the codeword is circularly consistent by
//                            construction) - the global optimum of Eq. 1.  Slow (2^S DP runs); the ground
//                            truth tests compare viterbi_encode against (and brute force confirms).
// Note: this reference optimizes Eq. 1 as written.  The paper's Table 1 effective-bits numbers (3.79 at
// L=10) come from CPTC's specific construction (BalIn 2026), which the SealKV paper does not fully specify;
// do not compare these numbers against Table 1.
struct ViterbiResult {
    std::vector<uint8_t> codes;    // T codes, b bits each (packed low)
    std::vector<uint8_t> stream;   // the chosen circular bitstream (n = b*T bits) - decode / kernel reads
    float distortion = 0.0f;       // sum of squared errors over T values
    bool ok = false;
};

// One DP pass with a fixed initial state.  exact: constrain the last S/b steps' branches to the initial
// state's bits (circularly consistent codeword).  Returns the codeword's full distortion (all T windows).
namespace detail {
inline double viterbi_pass(const float* z, int T, int b, int L, const std::vector<float>& codebook,
                           int init_state, bool exact, std::vector<uint8_t>& chosen) {
    const int n = b * T;
    const int K = (L + b - 1) / b;
    const int S = (K - 1) * b;
    const int nstates = 1 << S;
    const int nbranch = 1 << b;
    const int wmask = (L >= 31) ? ~0 : ((1 << L) - 1);
    const int wrap_steps = T - S / b;   // steps >= wrap_steps are constrained (exact mode)

    std::vector<std::vector<int>> back(T, std::vector<int>(nstates, -1));
    std::vector<double> cost(nstates, 1e300), ncost(nstates);
    cost[init_state] = 0.0;
    for (int step = 0; step < T; ++step) {
        std::fill(ncost.begin(), ncost.end(), 1e300);
        const int d = step - K + 1;              // window charged now (its last bit is at this step)
        const int de = T - K + 1 + step;         // early-charged tail window (step < K-1)
        const bool constrained = exact && step >= wrap_steps;
        const int forced_br = constrained ? ((init_state >> ((step - wrap_steps) * b)) & (nbranch - 1)) : -1;
        for (int st = 0; st < nstates; ++st) {
            if (cost[st] >= 1e299) continue;
            for (int br = 0; br < nbranch; ++br) {
                if (constrained && br != forced_br) continue;
                int nst = (st >> b);
                for (int i = 0; i < b; ++i) nst |= ((br >> i) & 1) << (S - b + i);
                const int w = (st | (br << S)) & wmask;
                double add = 0.0;
                if (d >= 0 && d < T) { const double e = (double) z[d] - (double) codebook[w]; add += e * e; }
                if (step < K - 1 && de >= 0 && de < T) { const double e = (double) z[de] - (double) codebook[w]; add += e * e; }
                const double nc = cost[st] + add;
                if (nc < ncost[nst]) { ncost[nst] = nc; back[step][nst] = st; }
            }
        }
        cost.swap(ncost);
    }
    int st = 0;
    for (int i = 1; i < nstates; ++i) if (cost[i] < cost[st]) st = i;
    chosen.assign(n, 0);
    int cur = st;
    for (int step = T - 1; step >= 0; --step) {
        for (int i = 0; i < b; ++i) chosen[step * b + i] = (uint8_t) ((cur >> (S - b + i)) & 1);
        cur = back[step][cur];
        if (cur < 0) return 1e300;
    }
    double dist = 0.0;
    for (int dd = 0; dd < T; ++dd) {
        int w = 0;
        for (int i = 0; i < L; ++i) w |= (int) chosen[(dd * b + i) % n] << i;
        const double e = (double) z[dd] - (double) codebook[w];
        dist += e * e;
    }
    return dist;
}
}  // namespace detail

inline ViterbiResult viterbi_make_result(const float* z, int T, int b, const std::vector<float>& codebook,
                                         std::vector<uint8_t>& chosen) {
    ViterbiResult out;
    const int L = (int) std::log2((double) codebook.size());
    const int n = b * T;
    out.codes.assign(T, 0);
    for (int d = 0; d < T; ++d) {
        int w = 0;
        for (int i = 0; i < L; ++i) w |= (int) chosen[(d * b + i) % n] << i;
        out.codes[d] = (uint8_t) (w & ((1 << b) - 1));
    }
    out.stream = chosen;
    double dist = 0.0;
    for (int dd = 0; dd < T; ++dd) {
        int w = 0;
        for (int i = 0; i < L; ++i) w |= (int) chosen[(dd * b + i) % n] << i;
        const double e = (double) z[dd] - (double) codebook[w];
        dist += e * e;
    }
    out.distortion = (float) dist;
    out.ok = true;
    return out;
}

// Fixed-point tail-biting encoder (fast, near-optimal): iterate the initial state over the previous
// codeword's wrap bits; converges in ~2 passes; keeps the best codeword by full distortion.
inline ViterbiResult viterbi_encode(const float* z, int T, int b, const std::vector<float>& codebook) {
    ViterbiResult out;
    const int L = (int) std::log2((double) codebook.size());
    if (L < 2 || L > 16 || b < 1 || b > L || T < 1) return out;
    const int n = b * T;
    const int K = (L + b - 1) / b;
    const int S = (K - 1) * b;
    if (S == 0) return out;             // L <= b: no trellis (degenerate); not our configs
    std::vector<uint8_t> best;
    double best_dist = 1e300;
    int init_state = 0;
    for (int pass = 0; pass < 8; ++pass) {
        std::vector<uint8_t> chosen;
        const double dist = detail::viterbi_pass(z, T, b, L, codebook, init_state, false, chosen);
        if (dist < best_dist) { best_dist = dist; best = chosen; }
        int nxt = 0;
        for (int j = 0; j < S; ++j) nxt |= (int) chosen[n - S + j] << j;
        if (nxt == init_state && pass > 0) break;   // fixed point reached
        init_state = nxt;
    }
    if (best.empty()) return out;
    return viterbi_make_result(z, T, b, codebook, best);
}

// Exact tail-biting encoder (global optimum of Eq. 1): enumerates all 2^S initial states with the wrap steps
// constrained to reproduce them.  Slow (2^S DP runs); ground truth for tests.
inline ViterbiResult viterbi_encode_exact(const float* z, int T, int b, const std::vector<float>& codebook) {
    ViterbiResult out;
    const int L = (int) std::log2((double) codebook.size());
    if (L < 2 || L > 16 || b < 1 || b > L || T < 1) return out;
    const int K = (L + b - 1) / b;
    const int S = (K - 1) * b;
    if (S == 0) return out;
    const int nstates = 1 << S;
    std::vector<uint8_t> best;
    double best_dist = 1e300;
    for (int I = 0; I < nstates; ++I) {
        std::vector<uint8_t> chosen;
        const double dist = detail::viterbi_pass(z, T, b, L, codebook, I, true, chosen);
        if (dist < best_dist) { best_dist = dist; best = chosen; }
    }
    if (best.empty()) return out;
    return viterbi_make_result(z, T, b, codebook, best);
}

// ---- per-token scale + encode a sealed token ----
// Seal step: residual e_t = x_t - mu_hat; rho_t = max(std(e_t), eps); a_t = BF16(rho_t / sigma_C);
// codes = Viterbi(sigma_C * e_t / rho_t) against the codebook.  Decode: x_hat[d] = a_t * C_L[w_d] + mu_hat[d].
struct SealedToken {
    std::vector<uint8_t> codes;    // T codes
    std::vector<uint8_t> stream;   // the coded circular bitstream (decode reads it)
    float a = 0.0f;                // per-token scale (BF16)
};

inline SealedToken seal_token(const float* x, const float* mu_hat, int D, int b,
                              const std::vector<float>& codebook, float sigma_C, float eps = 1e-8f) {
    SealedToken st;
    std::vector<double> e(D);
    double mean = 0.0;
    for (int d = 0; d < D; ++d) { e[d] = (double) x[d] - (double) mu_hat[d]; mean += e[d]; }
    mean /= D;
    double var = 0.0;
    for (int d = 0; d < D; ++d) var += (e[d] - mean) * (e[d] - mean);
    var /= D;
    const double rho = std::max(std::sqrt(var), (double) eps);
    st.a = bf16_round((float) (rho / (double) sigma_C));
    // normalize to the codebook's std (the paper: FP16 before search; float here is finer, same mechanism)
    std::vector<float> z(D);
    for (int d = 0; d < D; ++d) z[d] = (float) ((double) sigma_C * e[d] / rho);
    const ViterbiResult vr = viterbi_encode(z.data(), D, b, codebook);
    st.codes = vr.codes;
    st.stream = vr.stream;
    return st;
}

// Decode one sealed token: x_hat[d] = a * C_L[w_d] + mu_hat[d], w_d the circular L-bit window of the stream.
inline void decode_token(const std::vector<uint8_t>& stream, int T, int b, int L,
                         const std::vector<float>& codebook, float a, const float* mu_hat, int D,
                         float* x_hat) {
    const int n = b * T;
    for (int d = 0; d < D; ++d) {
        int w = 0;
        for (int i = 0; i < L; ++i) w |= (int) stream[(d * b + i) % n] << i;
        x_hat[d] = a * codebook[w] + mu_hat[d];
    }
}

// ---- fused-attention reconstruction (Eq. 6-7, host reference) ----
// scores:  l_t = (a_t * (q . kbar_t) + q . mu_hatK_j) / sqrt(D)
// output:  o = sum_t p_t a_t vbar_t (sealed) + sum_t p_t v'_t (dense) + sum_j (sum_{t in j} p_t) mu_hatV_j
// kbar_t / vbar_t are the unscaled codebook lookups; one online softmax over all positions; the value means
// enter as one rank-1 update per block weighted by its attention mass.
struct AttnPos {
    std::vector<float> kbar, vbar;   // unscaled lookups (D)
    float a = 1.0f;                  // token scale (1.0 for dense)
    std::vector<float> muK, muV;     // block means (D); empty for dense positions
    int block = -1;                  // sealed block index (-1 for dense)
};

struct AttnResult {
    std::vector<float> scores;   // l_t per position
    std::vector<float> out;      // o per channel
};

inline AttnResult fused_attention(const float* q, int D, const std::vector<AttnPos>& pos) {
    AttnResult r;
    r.scores.assign(pos.size(), 0.0f);
    r.out.assign(D, 0.0f);
    const float inv_sqrt = 1.0f / std::sqrt((float) D);
    for (size_t t = 0; t < pos.size(); ++t) {
        // Eq. 6: l_t = (a_t * (q . kbar_t) + q . mu_hatK_j) / sqrt(D) - a scales only the lookup term
        double s = 0.0, sm = 0.0;
        for (int d = 0; d < D; ++d) s += (double) q[d] * pos[t].kbar[d];
        if (!pos[t].muK.empty())
            for (int d = 0; d < D; ++d) sm += (double) q[d] * pos[t].muK[d];
        r.scores[t] = (float) ((pos[t].a * s + sm) * inv_sqrt);
    }
    // one online softmax over sink + sealed + window
    float m = -1e30f, l = 0.0f;
    for (float s : r.scores) { const float nm = std::max(m, s); l = l * std::exp(m - nm) + std::exp(s - nm); m = nm; }
    std::vector<double> mass;   // attention mass per sealed block
    for (size_t t = 0; t < pos.size(); ++t) {
        const float p = std::exp(r.scores[t] - m) / l;
        for (int d = 0; d < D; ++d) r.out[d] += p * pos[t].a * pos[t].vbar[d];
        if (pos[t].block >= 0) {
            if ((size_t) pos[t].block >= mass.size()) mass.resize(pos[t].block + 1, 0.0);
            mass[pos[t].block] += p;
        }
    }
    // rank-1 mean update: each sealed block contributes (its mass) * muV_j once
    for (size_t bi = 0; bi < mass.size(); ++bi) {
        for (size_t t = 0; t < pos.size(); ++t) {
            if (pos[t].block == (int) bi && !pos[t].muV.empty()) {
                for (int d = 0; d < D; ++d) r.out[d] += (float) mass[bi] * pos[t].muV[d];
                break;
            }
        }
    }
    return r;
}

// ---- bit accounting (Eq. 5) ----
// r_sealed = b + 16/D + (1/B) * (beta_mu + 16/D + pi)  bits per value (codes + per-token BF16 scale +
// the block's mean record amortized over B tokens; pi = record padding bits per channel).
inline double sealed_bits_per_value(int b, int D, int B, int beta_mu, double pi = 0.0) {
    return (double) b + 16.0 / D + (1.0 / B) * ((double) beta_mu + 16.0 / D + pi);
}

// effective bits of a quantizer on a source: b_eff = -0.5 * log2(MSE), MSE the mean squared error on a
// unit-variance source.  The paper's metric (Table 1).
inline double effective_bits(float mse) {
    if (mse <= 0.0f) return 32.0;
    return -0.5 * std::log2((double) mse);
}

}  // namespace ik2::sealkv