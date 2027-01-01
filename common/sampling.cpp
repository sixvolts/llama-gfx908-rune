#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#    define COMMON_SAMPLING_X86_AVX2 1
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static llama_token fast_argmax_avx2(const float * logits, int32_t n_vocab) {
    float max_val = -INFINITY;
    int32_t i = 0;
    if (n_vocab >= 8) {
        // Put vmax as the 2nd operand of _mm256_max_ps so x86 maxps(v, vmax) ignores NaN lanes in v.
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        for (; i + 8 <= n_vocab; i += 8) {
            vmax = _mm256_max_ps(_mm256_loadu_ps(logits + i), vmax);
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        max_val = tmp[0];
        for (int lane = 1; lane < 8; ++lane) {
            if (tmp[lane] > max_val) {
                max_val = tmp[lane];
            }
        }
    }
    for (; i < n_vocab; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    const __m256 vtarget = _mm256_set1_ps(max_val);
    int32_t j = 0;
    for (; j + 8 <= n_vocab; j += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + j), vtarget, _CMP_EQ_OQ));
        if (mask != 0) {
            return j + __builtin_ctz(mask);
        }
    }
    for (; j < n_vocab; ++j) {
        if (logits[j] == max_val) {
            return j;
        }
    }
    return 0;
}

__attribute__((target("avx2")))
static void fast_topk_avx2(const float * logits, int32_t n_vocab, int32_t k, std::vector<llama_token_data> & cur) {
    cur.resize(k);
    for (int32_t j = 0; j < k; ++j) {
        const float v = std::isnan(logits[j]) ? -INFINITY : logits[j];
        cur[j] = llama_token_data{j, v, 0.0f};
    }
    std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    float thresh = cur[k - 1].logit;
    auto insert_cand = [&](int32_t id, float val) {
        if (val > thresh || (val == thresh && id < cur[k - 1].id)) {
            int32_t pos = k - 1;
            while (pos > 0 && (val > cur[pos - 1].logit || (val == cur[pos - 1].logit && id < cur[pos - 1].id))) {
                cur[pos] = cur[pos - 1];
                --pos;
            }
            cur[pos] = llama_token_data{id, val, 0.0f};
            thresh = cur[k - 1].logit;
        }
    };
    int32_t i = k;
    __m256 v_thresh = _mm256_set1_ps(thresh);
    for (; i + 8 <= n_vocab; i += 8) {
        const __m256 v = _mm256_loadu_ps(logits + i);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v_thresh, _CMP_GE_OQ));
        if (mask != 0) {
            do {
                const int lane = __builtin_ctz(mask);
                mask &= mask - 1;
                insert_cand(i + lane, logits[i + lane]);
            } while (mask != 0);
            v_thresh = _mm256_set1_ps(thresh);
        }
    }
    for (; i < n_vocab; ++i) {
        const float val = logits[i];
        if (val >= thresh) {
            insert_cand(i, val);
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float hmax8_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

__attribute__((target("avx2,fma")))
static inline void block_exp_bounds_64_avx2(const float * __restrict__ ptr, float max_l, double & out_lo, double & out_hi, int & out_n_lo) {
    const __m256 v_max   = _mm256_set1_ps(max_l);
    const __m256 v_l2e   = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ymin  = _mm256_set1_ps(-30.0f);
    const __m256 v_xmin  = _mm256_set1_ps(-15.0f);
    const __m256 v_one   = _mm256_set1_ps(1.0f);
    const __m256 v_c1    = _mm256_set1_ps(0.69314718f);
    const __m256 v_c2    = _mm256_set1_ps(0.24022650f);
    const __m256 v_c3lo  = _mm256_set1_ps(0.0550f);
    const __m256 v_c3hi  = _mm256_set1_ps(0.0670f);
    const __m256 v_slo_s = _mm256_set1_ps(0.9999f);
    const __m256 v_shi_s = _mm256_set1_ps(1.0001f);
    const __m256i v_127  = _mm256_set1_epi32(127);

    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();
    int n_lo = 0;
    for (int i = 0; i < 64; i += 8) {
        const __m256 v    = _mm256_loadu_ps(ptr + i);
        const __m256 x    = _mm256_sub_ps(v, v_max);
        const __m256 y    = _mm256_max_ps(_mm256_mul_ps(x, v_l2e), v_ymin);
        const __m256 kf   = _mm256_floor_ps(y);
        const __m256 f    = _mm256_sub_ps(y, kf);
        const __m256i ki  = _mm256_cvtps_epi32(kf);
        const __m256 p2   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, v_127), 23));
        const __m256 base = _mm256_fmadd_ps(f, _mm256_fmadd_ps(f, v_c2, v_c1), v_one);
        const __m256 f3   = _mm256_mul_ps(_mm256_mul_ps(f, f), f);
        const __m256 mask = _mm256_cmp_ps(x, v_xmin, _CMP_GE_OQ);
        n_lo += __builtin_popcount((unsigned) _mm256_movemask_ps(mask));
        const __m256 elo  = _mm256_and_ps(mask, _mm256_mul_ps(_mm256_mul_ps(p2, _mm256_fmadd_ps(v_c3lo, f3, base)), v_slo_s));
        const __m256 ehi  = _mm256_mul_ps(_mm256_mul_ps(p2, _mm256_fmadd_ps(v_c3hi, f3, base)), v_shi_s);
        acc_lo = _mm256_add_ps(acc_lo, elo);
        acc_hi = _mm256_add_ps(acc_hi, ehi);
    }
    alignas(32) float tlo[8], thi[8];
    _mm256_store_ps(tlo, acc_lo);
    _mm256_store_ps(thi, acc_hi);
    double sl = 0.0, sh = 0.0;
    for (int j = 0; j < 8; ++j) {
        sl += (double) tlo[j];
        sh += (double) thi[j];
    }
    out_lo += sl;
    out_hi += sh;
    out_n_lo += n_lo;
}

__attribute__((target("avx2,fma")))
static bool prefilter_minp_scan_avx2(
        const float * logits,
        int n_vocab,
        float thr_minp,
        float max_l,
        bool has_topp,
        const std::vector<uint8_t> & prefilter_skip,
        const std::vector<llama_token> & prefilter_suppress_ids,
        std::vector<llama_token_data> & cur,
        double & s_mid_lo,
        double & s_mid_hi,
        int & n_mid_lo,
        int & n_tiny) {
    constexpr int B = 64;
    constexpr size_t MAX_KEEP = 4096;
    constexpr float TAIL_DROP = 20.0f;
    constexpr float LO_DROP   = 15.0f;
    const float thr_tail = max_l - TAIL_DROP;
    const float thr_lo   = max_l - LO_DROP;
    const double exp_tail = (double) expf(-TAIL_DROP);
    const bool skip = !prefilter_skip.empty();
    const int n_al = n_vocab & ~(B - 1);

    for (int t0 = 0; t0 < n_al; t0 += B) {
        __m256 m0 = _mm256_max_ps(_mm256_loadu_ps(logits + t0 +  0), _mm256_loadu_ps(logits + t0 +  8));
        __m256 m1 = _mm256_max_ps(_mm256_loadu_ps(logits + t0 + 16), _mm256_loadu_ps(logits + t0 + 24));
        __m256 m2 = _mm256_max_ps(_mm256_loadu_ps(logits + t0 + 32), _mm256_loadu_ps(logits + t0 + 40));
        __m256 m3 = _mm256_max_ps(_mm256_loadu_ps(logits + t0 + 48), _mm256_loadu_ps(logits + t0 + 56));
        const float bmax = hmax8_avx2(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
        if (!has_topp) {
            if (bmax >= thr_minp) {
                for (int u = t0; u < t0 + B; ++u) {
                    const float v = logits[u];
                    if (v >= thr_minp && !(skip && prefilter_skip[u])) {
                        if (cur.size() >= MAX_KEEP) {
                            return false;
                        }
                        cur.push_back(llama_token_data{ u, v, 0.0f });
                    }
                }
            }
            continue;
        }
        if (bmax < thr_tail && bmax < thr_minp) {
            n_tiny += B;
            continue;
        }
        if (bmax < thr_minp) {
            block_exp_bounds_64_avx2(logits + t0, max_l, s_mid_lo, s_mid_hi, n_mid_lo);
            continue;
        }
        for (int u = t0; u < t0 + B; ++u) {
            if (skip && prefilter_skip[u]) {
                continue;
            }
            const float v = logits[u];
            if (v >= thr_minp) {
                if (cur.size() >= MAX_KEEP) {
                    return false;
                }
                cur.push_back(llama_token_data{ u, v, 0.0f });
            } else if (v >= thr_tail) {
                const float e = expf(v - max_l);
                if (v >= thr_lo) {
                    s_mid_lo += (double) e;
                    ++n_mid_lo;
                }
                s_mid_hi += (double) e;
            } else {
                ++n_tiny;
            }
        }
    }
    for (int u = n_al; u < n_vocab; ++u) {
        if (skip && prefilter_skip[u]) {
            continue;
        }
        const float v = logits[u];
        if (v >= thr_minp) {
            if (cur.size() >= MAX_KEEP) {
                return false;
            }
            cur.push_back(llama_token_data{ u, v, 0.0f });
        } else if (has_topp) {
            if (v >= thr_tail) {
                const float e = expf(v - max_l);
                if (v >= thr_lo) {
                    s_mid_lo += (double) e;
                    ++n_mid_lo;
                }
                s_mid_hi += (double) e;
            } else {
                ++n_tiny;
            }
        }
    }
    if (has_topp && skip) {
        for (const llama_token id : prefilter_suppress_ids) {
            if (id < n_al) {
                const float v = logits[id];
                if (v < thr_minp) {
                    const float e = (v >= thr_tail) ? expf(v - max_l) : (float) exp_tail;
                    s_mid_lo -= (double) e * 1.01;
                }
            }
        }
        if (s_mid_lo < 0.0) {
            s_mid_lo = 0.0;
        }
    }
    return true;
}

__attribute__((target("avx2,fma")))
static bool prefilter_check_finite_and_max_avx2(const float * logits, int n_vocab, float & out_max) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256i v_bad = _mm256_setzero_si256();
    __m256  v_max0 = _mm256_set1_ps(-FLT_MAX);
    __m256  v_max1 = _mm256_set1_ps(-FLT_MAX);
    const int n_al = n_vocab & ~15;
    for (int t = 0; t < n_al; t += 16) {
        const __m256 f0 = _mm256_loadu_ps(logits + t);
        const __m256 f1 = _mm256_loadu_ps(logits + t + 8);
        const __m256i b0 = _mm256_and_si256(_mm256_castps_si256(f0), exp_mask);
        const __m256i b1 = _mm256_and_si256(_mm256_castps_si256(f1), exp_mask);
        v_bad  = _mm256_or_si256(v_bad, _mm256_cmpeq_epi32(b0, exp_mask));
        v_bad  = _mm256_or_si256(v_bad, _mm256_cmpeq_epi32(b1, exp_mask));
        v_max0 = _mm256_max_ps(v_max0, f0);
        v_max1 = _mm256_max_ps(v_max1, f1);
    }
    if (!_mm256_testz_si256(v_bad, v_bad)) {
        return false;
    }
    float max_l = hmax8_avx2(_mm256_max_ps(v_max0, v_max1));
    const uint32_t * bits = (const uint32_t *) logits;
    for (int t = n_al; t < n_vocab; ++t) {
        if ((bits[t] & 0x7F800000u) == 0x7F800000u) {
            return false;
        }
        max_l = std::max(max_l, logits[t]);
    }
    out_max = max_l;
    return true;
}
#endif

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // k of the chain's top-k when every sampler before it is a no-op, else 0
    int32_t k_first = 0;

    // Exact SIMD prefilter for min_p (and top_p immediately followed by min_p) when top_k is disabled.
    float   prefilter_minp = 0.0f;
    float   prefilter_topp = 1.0f;
    size_t  prefilter_minp_min_keep = 1;
    int32_t prefilter_minp_chain_skip = 0;
    std::vector<uint8_t>     prefilter_skip = {};
    std::vector<llama_token> prefilter_suppress_ids = {};

    bool set_logits_prefilter_minp(const float * logits, int n_vocab, bool & out_sorted) {
        constexpr int B = 64;
        constexpr size_t MAX_KEEP = 4096;
        if (n_vocab <= 4 * B) {
            return false;
        }
        float max_l = -FLT_MAX;
#ifdef COMMON_SAMPLING_X86_AVX2
        static const bool use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        if (use_avx2) {
            if (!prefilter_check_finite_and_max_avx2(logits, n_vocab, max_l)) {
                return false;
            }
        } else
#endif
        {
            const uint32_t * bits = (const uint32_t *) logits;
            uint32_t bad = 0;
            for (int t = 0; t < n_vocab; ++t) {
                bad |= (uint32_t) ((bits[t] & 0x7F800000u) == 0x7F800000u);
            }
            if (bad) {
                return false;
            }
            const int n_al = n_vocab & ~(B - 1);
            float m[8] = { -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (int t0 = 0; t0 < n_al; t0 += B) {
                for (int i = 0; i < B; i += 8) {
                    for (int j = 0; j < 8; ++j) {
                        m[j] = std::max(m[j], logits[t0 + i + j]);
                    }
                }
            }
            for (int j = 0; j < 8; ++j) {
                max_l = std::max(max_l, m[j]);
            }
            for (int t = n_al; t < n_vocab; ++t) {
                max_l = std::max(max_l, logits[t]);
            }
        }
        const bool skip = !prefilter_skip.empty();
        if (skip) {
            bool suppressed_hit = false;
            for (const llama_token id : prefilter_suppress_ids) {
                if (id >= 0 && id < n_vocab && logits[id] == max_l) {
                    suppressed_hit = true;
                    break;
                }
            }
            if (suppressed_hit) {
                max_l = -FLT_MAX;
                bool any_valid = false;
                for (int t = 0; t < n_vocab; ++t) {
                    if (!prefilter_skip[t]) {
                        max_l = std::max(max_l, logits[t]);
                        any_valid = true;
                    }
                }
                if (!any_valid) {
                    return false;
                }
            }
        }

        const float thr_minp = max_l + logf(prefilter_minp);
        cur.clear();

        const bool has_topp = prefilter_topp < 1.0f;
        constexpr float TAIL_DROP = 20.0f;
        constexpr float LO_DROP   = 15.0f;
        const double exp_tail = (double) expf(-TAIL_DROP);
        double s_mid_lo = 0.0;
        double s_mid_hi = 0.0;
        int n_mid_lo = 0;
        int n_tiny = 0;

#ifdef COMMON_SAMPLING_X86_AVX2
        if (use_avx2) {
            if (!prefilter_minp_scan_avx2(logits, n_vocab, thr_minp, max_l, has_topp,
                                          prefilter_skip, prefilter_suppress_ids,
                                          cur, s_mid_lo, s_mid_hi, n_mid_lo, n_tiny)) {
                return false;
            }
        } else
#endif
        {
            const int n_al = n_vocab & ~(B - 1);
            const float thr_tail = max_l - TAIL_DROP;
            const float thr_lo   = max_l - LO_DROP;
            const float thr_scan = has_topp ? std::min(thr_minp, thr_tail) : thr_minp;
            for (int t0 = 0; t0 < n_al; t0 += B) {
                float bmax = logits[t0];
                for (int u = t0 + 1; u < t0 + B; ++u) {
                    bmax = std::max(bmax, logits[u]);
                }
                if (bmax < thr_scan) {
                    if (has_topp) {
                        n_tiny += B;
                    }
                    continue;
                }
                for (int u = t0; u < t0 + B; ++u) {
                    if (skip && prefilter_skip[u]) {
                        continue;
                    }
                    const float v = logits[u];
                    if (v >= thr_minp) {
                        if (cur.size() >= MAX_KEEP) {
                            return false;
                        }
                        cur.push_back(llama_token_data{ u, v, 0.0f });
                    } else if (has_topp) {
                        if (v >= thr_tail) {
                            const float e = expf(v - max_l);
                            if (v >= thr_lo) {
                                s_mid_lo += (double) e;
                                ++n_mid_lo;
                            }
                            s_mid_hi += (double) e;
                        } else {
                            ++n_tiny;
                        }
                    }
                }
            }
            for (int u = n_al; u < n_vocab; ++u) {
                if (skip && prefilter_skip[u]) {
                    continue;
                }
                const float v = logits[u];
                if (v >= thr_minp) {
                    if (cur.size() >= MAX_KEEP) {
                        return false;
                    }
                    cur.push_back(llama_token_data{ u, v, 0.0f });
                } else if (has_topp) {
                    if (v >= thr_tail) {
                        const float e = expf(v - max_l);
                        if (v >= thr_lo) {
                            s_mid_lo += (double) e;
                            ++n_mid_lo;
                        }
                        s_mid_hi += (double) e;
                    } else {
                        ++n_tiny;
                    }
                }
            }
        }

        if (cur.size() < prefilter_minp_min_keep) {
            return false;
        }
        if (!has_topp) {
            out_sorted = false;
            return true;
        }

        auto greater = [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; };
        std::stable_sort(cur.begin(), cur.end(), greater);

        double s_kept = 0.0;
        for (size_t i = 0; i < cur.size(); ++i) {
            s_kept += (double) expf(cur[i].logit - max_l);
        }

        const double eps  = 1e-4 * (s_kept + s_mid_hi);
        const double z_est = s_kept + s_mid_hi + (double) n_tiny * exp_tail + eps;
        const double ulp_hi = (double) (std::nextafter((float) (z_est * 1.05), FLT_MAX) - (float) (z_est * 1.05));
        const double fp32_slack_lo = (double) (n_mid_lo + (int) cur.size()) * 0.5 * ulp_hi;
        const double fp32_slack_hi = (double) (n_vocab - n_tiny) * 0.5 * ulp_hi;
        const double z_lo = s_kept + s_mid_lo - eps - fp32_slack_lo;
        const double z_hi = z_est + fp32_slack_hi;
        if (z_lo <= 0.0 || !std::isfinite(z_hi)) {
            return false;
        }

        const double p_slack = 1e-5 + (double) cur.size() * 6e-8;
        const double p_lo = std::max(0.0, (double) prefilter_topp - p_slack);
        const double p_hi = (double) prefilter_topp + p_slack;

        auto find_top_p_cut = [&](double z, double target_p) -> size_t {
            double cum = 0.0;
            for (size_t i = 0; i < cur.size(); ++i) {
                cum += (double) expf(cur[i].logit - max_l) / z;
                if (cum >= target_p && i + 1 >= prefilter_minp_min_keep) {
                    return i + 1;
                }
            }
            return cur.size();
        };

        const size_t cut_lo = find_top_p_cut(z_lo, p_lo);
        const size_t cut_hi = find_top_p_cut(z_hi, p_hi);
        if (cut_lo != cut_hi) {
            return false;
        }
        const size_t check_end = std::min(cut_lo, cur.size() - 1);
        for (size_t i = 0; i < check_end; ++i) {
            if (!(cur[i].logit > cur[i + 1].logit)) {
                return false;
            }
        }

        cur.resize(cut_lo);
        out_sorted = true;
        return true;
    }

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    // top_k > 0: the first sampler that changes the candidates is a top-k with this k, so the logits it drops can be left out
    // allow_prefilter_minp: true when no grammar/rbudget runs before chain
    // returns number of leading chain samplers already applied by prefilter_minp (0 otherwise)
    int32_t set_logits(struct llama_context * ctx, int idx, int32_t top_k, bool allow_prefilter_minp = false) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else if (const llama_token sampled_tok = llama_get_sampled_token_ith(ctx, idx); sampled_tok != LLAMA_TOKEN_NULL) {
            // Backend already selected a token without copying raw logits (e.g. sharded Meta greedy);
            // skip scanning stale/unpopulated host logits.
            cur.resize(1);
            cur[0] = llama_token_data{sampled_tok, 0.0f, 1.0f};
            cur_p = { cur.data(), 1, 0, true };
            return 0;
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            if (allow_prefilter_minp && prefilter_minp > 0.0f && (prefilter_skip.empty() || (int) prefilter_skip.size() == n_vocab)) {
                bool is_sorted = false;
                if (set_logits_prefilter_minp(logits, n_vocab, is_sorted)) {
                    cur_p = { cur.data(), cur.size(), -1, is_sorted };
                    return prefilter_minp_chain_skip;
                }
            }
            int32_t n_suppress = 0;
            (void) llama_vocab_get_suppress_tokens(vocab, &n_suppress);
            set_raw_logits(logits, n_vocab, n_suppress, top_k);
            return 0;
        }

        cur_p = { cur.data(), cur.size(), -1, false };
        return 0;
    }

    void set_raw_logits(
            const float * logits,
            int32_t n_vocab,
            int32_t n_suppress,
            int32_t top_k,
            bool * out_used_fast_greedy = nullptr,
            bool * out_used_fast_topk   = nullptr) {
        if (out_used_fast_greedy) {
            *out_used_fast_greedy = false;
        }
        if (out_used_fast_topk) {
            *out_used_fast_topk = false;
        }

        // Fast single-pass direct scan over contiguous logits when no full-vocab pre-filter
        // (grammar, reasoning budget, logit bias, suppress tokens, penalties, DRY, top_n_sigma, infill, mirostat)
        // runs before greedy or top_k. Avoids materializing & sorting a 1.5+ MB token_data array on 131K vocabs.
        const bool clean_pre =
            grmr == nullptr && rbudget == nullptr &&
            params.logit_bias.empty() && n_suppress == 0 && params.mirostat == 0;

        bool can_fast_greedy = false;
        int32_t fast_top_k   = 0;
        if (clean_pre && !params.samplers.empty()) {
            bool pre_ok = true;
            for (const auto s : params.samplers) {
                if (s == COMMON_SAMPLER_TYPE_PENALTIES) {
                    if (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f) {
                        pre_ok = false;
                        break;
                    }
                } else if (s == COMMON_SAMPLER_TYPE_DRY) {
                    if (params.dry_multiplier != 0.0f) {
                        pre_ok = false;
                        break;
                    }
                } else if (s == COMMON_SAMPLER_TYPE_TOP_N_SIGMA) {
                    if (params.top_n_sigma > 0.0f) {
                        pre_ok = false;
                        break;
                    }
                } else if (s == COMMON_SAMPLER_TYPE_TOP_K) {
                    if (params.top_k > 0 && params.top_k <= 64 && params.top_k < n_vocab && params.n_probs <= params.top_k) {
                        fast_top_k = params.top_k;
                    }
                    break;
                } else if (s == COMMON_SAMPLER_TYPE_INFILL || s == COMMON_SAMPLER_TYPE_ADAPTIVE_P) {
                    pre_ok = false;
                    break;
                } else {
                    break;
                }
            }
            if (pre_ok && params.n_probs == 0 &&
                    params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE &&
                    params.temp <= 0.0f && params.dynatemp_range == 0.0f) {
                // Check no active sampler anywhere in the chain can alter argmax
                bool only_monotone = true;
                for (const auto s : params.samplers) {
                    if (s == COMMON_SAMPLER_TYPE_PENALTIES &&
                            (params.penalty_repeat != 1.0f || params.penalty_freq != 0.0f || params.penalty_present != 0.0f)) {
                        only_monotone = false;
                    }
                    if (s == COMMON_SAMPLER_TYPE_DRY && params.dry_multiplier != 0.0f) {
                        only_monotone = false;
                    }
                    if (s == COMMON_SAMPLER_TYPE_TOP_N_SIGMA && params.top_n_sigma > 0.0f) {
                        only_monotone = false;
                    }
                    if (s == COMMON_SAMPLER_TYPE_XTC && params.xtc_probability > 0.0f) {
                        only_monotone = false;
                    }
                    if (s == COMMON_SAMPLER_TYPE_TYPICAL_P && params.typ_p < 1.0f) {
                        only_monotone = false;
                    }
                    if (s == COMMON_SAMPLER_TYPE_INFILL || s == COMMON_SAMPLER_TYPE_ADAPTIVE_P) {
                        only_monotone = false;
                    }
                }
                can_fast_greedy = only_monotone;
            }
        }

        if (can_fast_greedy && n_vocab > 0) {
            if (out_used_fast_greedy) {
                *out_used_fast_greedy = true;
            }
            llama_token best_id = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (__builtin_cpu_supports("avx2")) {
                best_id = fast_argmax_avx2(logits, n_vocab);
            } else
#endif
            {
                float max_val = -INFINITY;
                for (int32_t i = 0; i < n_vocab; ++i) {
                    if (logits[i] > max_val) {
                        max_val = logits[i];
                        best_id = i;
                    }
                }
            }
            cur.resize(1);
            cur[0] = llama_token_data{best_id, logits[best_id], 0.0f};
            cur_p = { cur.data(), 1, -1, true };
            return;
        }

        if (fast_top_k > 0) {
            if (out_used_fast_topk) {
                *out_used_fast_topk = true;
            }
            const int32_t k = fast_top_k;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (__builtin_cpu_supports("avx2")) {
                fast_topk_avx2(logits, n_vocab, k, cur);
            } else
#endif
            {
                cur.resize(k);
                for (int32_t j = 0; j < k; ++j) {
                    const float v = std::isnan(logits[j]) ? -INFINITY : logits[j];
                    cur[j] = llama_token_data{j, v, 0.0f};
                }
                std::sort(cur.begin(), cur.end(), [](const llama_token_data & a, const llama_token_data & b) {
                    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
                });
                float thresh = cur[k - 1].logit;
                for (int32_t i = k; i < n_vocab; ++i) {
                    const float val = logits[i];
                    if (val > thresh || (val == thresh && i < cur[k - 1].id)) {
                        int32_t pos = k - 1;
                        while (pos > 0 && (val > cur[pos - 1].logit || (val == cur[pos - 1].logit && i < cur[pos - 1].id))) {
                            cur[pos] = cur[pos - 1];
                            --pos;
                        }
                        cur[pos] = llama_token_data{i, val, 0.0f};
                        thresh = cur[k - 1].logit;
                    }
                }
            }
            cur_p = { cur.data(), (size_t) k, -1, true };
            return;
        }

        if (!common_sampler_top_k_logits(logits, n_vocab, top_k, cur)) {
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;
    llama_sampler * smpl_top_k = nullptr;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    bool has_logit_bias_sampler = false;
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
            has_logit_bias_sampler = true;
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    smpl_top_k = samplers.back();
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    // "?"-named samplers come from llama_sampler_init_empty and do not change the candidates
    int32_t k_first = 0;
    if (smpl_top_k && params.top_k > 0 && !params.backend_sampling) {
        for (const auto * smpl : samplers) {
            if (smpl == smpl_top_k) {
                k_first = params.top_k;
                break;
            }
            if (llama_sampler_name(smpl)[0] != '?') {
                break;
            }
        }
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
        /* .k_first = */ k_first,
    };

    static const bool pf_env = !(getenv("COMMON_SAMPLER_PREFILTER") && atoi(getenv("COMMON_SAMPLER_PREFILTER")) == 0);
    if (pf_env && k_first == 0 && params.mirostat == 0 && !rbudget && !params.backend_sampling &&
            params.min_p > 0.0f && params.min_p < 1.0f && params.n_probs == 0) {
        bool ok_minp = true;
        for (const auto & lb : params.logit_bias) {
            ok_minp = ok_minp && lb.bias == -INFINITY;
        }
        bool seen_min_p = false;
        bool seen_active_top_p = false;
        int32_t chain_idx = has_logit_bias_sampler ? 1 : 0;
        for (const auto t : params.samplers) {
            if (!ok_minp) {
                break;
            }
            if (t == COMMON_SAMPLER_TYPE_MIN_P) {
                seen_min_p = true;
                ++chain_idx;
                break;
            }
            switch (t) {
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    ok_minp = params.penalty_last_n == 0 ||
                              (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f);
                    ++chain_idx;
                    break;
                case COMMON_SAMPLER_TYPE_DRY:
                    ok_minp = params.dry_multiplier == 0.0f;
                    ++chain_idx;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    ok_minp = params.top_n_sigma <= 0.0f;
                    ++chain_idx;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    ok_minp = params.top_k <= 0;
                    ++chain_idx;
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    ok_minp = params.typ_p >= 1.0f;
                    ++chain_idx;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    if (!(params.top_p >= 1.0f)) {
                        ok_minp = !seen_active_top_p && std::isfinite(params.top_p) && params.top_p > 0.0f;
                        seen_active_top_p = true;
                    }
                    ++chain_idx;
                    break;
                default:
                    ok_minp = false;
                    break;
            }
        }
        if (ok_minp && seen_min_p) {
            result->prefilter_minp = params.min_p;
            result->prefilter_topp = seen_active_top_p ? params.top_p : 1.0f;
            result->prefilter_minp_min_keep = std::max<size_t>(1, params.min_keep);
            result->prefilter_minp_chain_skip = chain_idx;
            const int n_vocab = llama_vocab_n_tokens(vocab);
            int32_t n_suppress = 0;
            const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
            std::vector<uint8_t> skip(n_vocab, 0);
            std::vector<llama_token> suppress_ids;
            for (int32_t i = 0; i < n_suppress; ++i) {
                if (suppress[i] >= 0 && suppress[i] < n_vocab && !skip[suppress[i]]) {
                    skip[suppress[i]] = 1;
                    suppress_ids.push_back(suppress[i]);
                }
            }
            for (const auto & lb : params.logit_bias) {
                if (lb.token >= 0 && lb.token < n_vocab && !skip[lb.token]) {
                    skip[lb.token] = 1;
                    suppress_ids.push_back(lb.token);
                }
            }
            if (!suppress_ids.empty()) {
                result->prefilter_skip = std::move(skip);
                result->prefilter_suppress_ids = std::move(suppress_ids);
            }
        }
    }

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * res = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
        /* .k_first = */ gsmpl->k_first,
    };
    res->cur_p.data = gsmpl->cur_p.data ? res->cur.data() : nullptr;
    res->prefilter_minp            = gsmpl->prefilter_minp;
    res->prefilter_topp            = gsmpl->prefilter_topp;
    res->prefilter_minp_min_keep   = gsmpl->prefilter_minp_min_keep;
    res->prefilter_minp_chain_skip = gsmpl->prefilter_minp_chain_skip;
    res->prefilter_skip            = gsmpl->prefilter_skip;
    res->prefilter_suppress_ids    = gsmpl->prefilter_suppress_ids;
    return res;
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->k_first    = src->k_first;
    dst->prefilter_minp            = src->prefilter_minp;
    dst->prefilter_topp            = src->prefilter_topp;
    dst->prefilter_minp_min_keep   = src->prefilter_minp_min_keep;
    dst->prefilter_minp_chain_skip = src->prefilter_minp_chain_skip;
    dst->prefilter_skip            = src->prefilter_skip;
    dst->prefilter_suppress_ids    = src->prefilter_suppress_ids;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // the reasoning budget changes logits only while forcing, the grammar only when applied first
    const bool use_top_k = common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING &&
                           !(grammar_first && grammar_should_apply(gsmpl));

    const int32_t skip_chain = gsmpl->set_logits(ctx, idx, use_top_k ? gsmpl->k_first : 0, use_top_k);

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    if (skip_chain > 0) {
        const int32_t n_chain = llama_sampler_chain_n(chain);
        for (int32_t i = skip_chain; i < n_chain; ++i) {
            llama_sampler_apply(llama_sampler_chain_get(chain, i), &cur_p);
        }
    } else {
        llama_sampler_apply(chain, &cur_p);
    }

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    // the grammar changes the logits before the chain, so it needs all of them
    gsmpl->set_logits(ctx, idx, 0);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

bool common_sampler_top_k_logits(const float * logits, int32_t n_vocab, int32_t k, std::vector<llama_token_data> & out) {
    constexpr int32_t k_max = 128;

    // an insertion moves up to k values, so a large k is left to llama_sampler_top_k
    if (k < 1 || k > k_max || k >= n_vocab) {
        return false;
    }

    // the k largest logits so far, in descending order
    float top[k_max];

    out.clear();

    // insert into the sorted top[0, n), top[n] is overwritten
    const auto insert = [&](int32_t n, int32_t id, float v) {
        int32_t j = n;
        for (; j > 0 && top[j - 1] < v; --j) {
            top[j] = top[j - 1];
        }
        top[j] = v;
        out.push_back({ id, v, 0.0f });
    };

    for (int32_t i = 0; i < k; ++i) {
        if (std::isnan(logits[i])) {
            return false;
        }
        insert(i, i, logits[i]);
    }

    // std::partial_sort in llama_sampler_top_k skips each logit that is not above the k-th largest before it, so leave those out
    float thr = top[k - 1];

    // most blocks have no logit above thr: check a whole block before the per-element loop
    constexpr int32_t nb = 64;

    for (int32_t i = k; i < n_vocab; i += nb) {
        const int32_t ie = std::min(i + nb, n_vocab);

        int hit = 0;
        for (int32_t j = i; j < ie; ++j) {
            hit |= !(logits[j] <= thr);
        }
        if (!hit) {
            continue;
        }

        for (int32_t j = i; j < ie; ++j) {
            const float v = logits[j];
            if (std::isnan(v)) {
                return false;
            }
            if (v > thr) {
                insert(k - 1, j, v);
                thr = top[k - 1];
            }
        }
    }

    return true;
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}

// Test hook used by tests/test-sampling.cpp to exercise NemoChonk's can_fast_greedy / fast_top_k
// raw-logit selection paths directly without requiring a loaded GGUF model.
void common_sampler_test_fast_path_nemochonk(
        const common_params_sampling & params,
        const float * logits,
        int32_t n_vocab,
        int32_t n_suppress,
        std::vector<llama_token_data> & out_cur,
        bool * out_used_fast_greedy,
        bool * out_used_fast_topk);

void common_sampler_test_fast_path_nemochonk(
        const common_params_sampling & params,
        const float * logits,
        int32_t n_vocab,
        int32_t n_suppress,
        std::vector<llama_token_data> & out_cur,
        bool * out_used_fast_greedy,
        bool * out_used_fast_topk) {
    common_sampler s {
        /* .params  = */ params,
        /* .grmr    = */ nullptr,
        /* .rbudget = */ nullptr,
        /* .chain   = */ nullptr,
        /* .prev    = */ ring_buffer<llama_token>(32),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .rng     = */ std::mt19937(42),
    };
    s.set_raw_logits(logits, n_vocab, n_suppress, 0, out_used_fast_greedy, out_used_fast_topk);
    out_cur = std::move(s.cur);
}

void common_sampler_test_prefilter_minp(
        const float * logits,
        int32_t n_vocab,
        float top_p,
        float min_p,
        size_t min_keep,
        const std::vector<llama_token> & suppress_ids,
        uint32_t seed,
        llama_token * out_tok_pf,
        llama_token * out_tok_ref,
        bool * out_pf_triggered,
        bool * out_clone_independent) {
    auto build_chain = [&](int32_t & out_minp_skip) {
        llama_sampler_chain_params lparams = llama_sampler_chain_default_params();
        lparams.no_perf = true;
        llama_sampler * chain = llama_sampler_chain_init(lparams);
        int32_t skip_cnt = 0;
        if (!suppress_ids.empty()) {
            std::vector<llama_logit_bias> biases;
            biases.reserve(suppress_ids.size());
            for (llama_token id : suppress_ids) {
                biases.push_back({ id, -INFINITY });
            }
            llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, (int32_t) biases.size(), biases.data()));
            ++skip_cnt;
        }
        if (top_p < 1.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, min_keep));
            ++skip_cnt;
        }
        if (min_p > 0.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p, min_keep));
            ++skip_cnt;
        }
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
        out_minp_skip = skip_cnt;
        return chain;
    };

    int32_t skip_pf = 0, skip_ref = 0;
    llama_sampler * chain_pf  = build_chain(skip_pf);
    llama_sampler * chain_ref = build_chain(skip_ref);

    common_sampler s_pf {
        /* .params  = */ {},
        /* .grmr    = */ nullptr,
        /* .rbudget = */ nullptr,
        /* .chain   = */ chain_pf,
        /* .prev    = */ ring_buffer<llama_token>(32),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .rng     = */ std::mt19937(seed ^ 0x9e3779b9u),
        /* .k_first = */ 0,
    };
    if (!suppress_ids.empty()) {
        s_pf.prefilter_skip.assign(n_vocab, 0);
        for (llama_token id : suppress_ids) {
            if (id >= 0 && id < n_vocab && !s_pf.prefilter_skip[id]) {
                s_pf.prefilter_skip[id] = 1;
                s_pf.prefilter_suppress_ids.push_back(id);
            }
        }
    }
    if (min_p > 0.0f && min_p < 1.0f) {
        s_pf.prefilter_minp = min_p;
        s_pf.prefilter_topp = top_p;
        s_pf.prefilter_minp_min_keep = std::max<size_t>(1, min_keep);
        s_pf.prefilter_minp_chain_skip = skip_pf;
    }

    int32_t chain_skip = 0;
    bool triggered = false;
    if (s_pf.prefilter_minp > 0.0f) {
        bool is_sorted = false;
        if (s_pf.set_logits_prefilter_minp(logits, n_vocab, is_sorted)) {
            s_pf.cur_p = { s_pf.cur.data(), s_pf.cur.size(), -1, is_sorted };
            chain_skip = s_pf.prefilter_minp_chain_skip;
            triggered = true;
        }
    }
    if (!triggered) {
        s_pf.cur.resize(n_vocab);
        for (llama_token id = 0; id < n_vocab; ++id) {
            s_pf.cur[id] = llama_token_data{ id, logits[id], 0.0f };
        }
        s_pf.cur_p = { s_pf.cur.data(), s_pf.cur.size(), -1, false };
    }

    bool clone_ok = true;
    common_sampler * cloned = common_sampler_clone(&s_pf);
    if (s_pf.cur_p.data != nullptr) {
        clone_ok = clone_ok && (cloned->cur_p.data == cloned->cur.data()) && (cloned->cur_p.data != s_pf.cur.data());
    }
    common_sampler * copied = common_sampler_clone(&s_pf);
    common_sampler_copy(&s_pf, copied);
    if (s_pf.cur_p.data != nullptr) {
        clone_ok = clone_ok && (copied->cur_p.data == copied->cur.data()) && (copied->cur_p.data != s_pf.cur.data());
    }
    common_sampler_free(cloned);
    common_sampler_free(copied);

    const int n_chain = llama_sampler_chain_n(s_pf.chain);
    for (int i = chain_skip; i < n_chain; ++i) {
        llama_sampler_apply(llama_sampler_chain_get(s_pf.chain, i), &s_pf.cur_p);
    }
    GGML_ASSERT(s_pf.cur_p.selected >= 0 && (size_t) s_pf.cur_p.selected < s_pf.cur_p.size);
    const llama_token tok_pf = s_pf.cur_p.data[s_pf.cur_p.selected].id;

    std::vector<llama_token_data> ref(n_vocab);
    for (llama_token id = 0; id < n_vocab; ++id) {
        ref[id] = llama_token_data{ id, logits[id], 0.0f };
    }
    llama_token_data_array ref_p = { ref.data(), ref.size(), -1, false };
    llama_sampler_apply(chain_ref, &ref_p);
    GGML_ASSERT(ref_p.selected >= 0 && (size_t) ref_p.selected < ref_p.size);
    const llama_token tok_ref = ref_p.data[ref_p.selected].id;

    llama_sampler_free(chain_pf);
    llama_sampler_free(chain_ref);

    if (out_tok_pf)            *out_tok_pf            = tok_pf;
    if (out_tok_ref)           *out_tok_ref           = tok_ref;
    if (out_pf_triggered)      *out_pf_triggered      = triggered;
    if (out_clone_independent) *out_clone_independent = clone_ok;
}
