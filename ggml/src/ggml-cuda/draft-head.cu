#include "draft-head.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>
#include <vector>

#if defined(GGML_USE_HIP)

namespace {

constexpr int kSignThreads = 576; // 9 wave64s x 4 rows/thread = 2304 rows/chunk -> 114 chunks for 262,144 vocab (1 wave on 120-CU MI100)
constexpr int kRowsPerThread = 4;
constexpr int kChunkRows = kSignThreads * kRowsPerThread; // 2304
constexpr int kWavesPerBlock = kSignThreads / 64; // 9
constexpr int kPerWaveTop = 64 / kWavesPerBlock; // 7 (9 * 7 = 63 items -> 1 wave64 bitonic sort)
constexpr int kMaxShortlistK = 32;
constexpr int kMaxDraftBatch = 8;

struct MtpSignConfig {
    bool enabled = false;
    int  sign_dims = 2816;
    int  k_per_chunk = 18;
};

static const MtpSignConfig & get_mtp_sign_config() {
    static const MtpSignConfig cfg = []() {
        MtpSignConfig c;
        const char * en = getenv("GGML_CUDA_MTP_SIGN_HEAD");
        c.enabled = (en != nullptr && atoi(en) != 0);
        const char * sd = getenv("GGML_CUDA_MTP_SIGN_DIMS");
        if (sd != nullptr && sd[0] != '\0') {
            c.sign_dims = atoi(sd);
        }
        const char * sk = getenv("GGML_CUDA_MTP_SIGN_K");
        if (sk != nullptr && sk[0] != '\0') {
            c.k_per_chunk = std::max(1, std::min(kMaxShortlistK, atoi(sk)));
        }
        return c;
    }();
    return cfg;
}

static int resolve_sign_dims(int req_dims, int n_embd) {
    // Snap to one of our compiled template sizes <= n_embd
    static constexpr int kSupported[] = { 1536, 2048, 2816, 4096, 5632 };
    int best = 0;
    for (int d : kSupported) {
        if (d <= n_embd && d <= req_dims) {
            best = d;
        }
    }
    if (best == 0) {
        for (int d : kSupported) {
            if (d <= n_embd) {
                best = d;
                break;
            }
        }
    }
    return best;
}

// ============================================================================
// Device helpers (wave64 CDNA)
// ============================================================================

__device__ __forceinline__ float mtp_half_bits_to_float(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ float mtp_wave64_sum(float v) {
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

__device__ __forceinline__ void mtp_wave64_bitonic_sort_desc(float & v, int & idx) {
    const int lane = threadIdx.x & 63;
#pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        const bool dir = (lane & k) == 0;
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor(v, j, 64);
            const int   oi = __shfl_xor(idx, j, 64);
            const bool  upper        = (lane & j) != 0;
            const bool  want_better  = (dir != upper);
            const bool  other_better = (ov > v) || (ov == v && oi < idx);
            const bool  swap         = want_better ? other_better : ((v > ov) || (v == ov && idx < oi));
            if (swap) {
                v   = ov;
                idx = oi;
            }
        }
    }
}

__device__ __forceinline__ float read_q8_0_elem(const block_q8_0 * row_blks, int c) {
    const block_q8_0 & b = row_blks[c >> 5];
    return __half2float(b.d) * (float) b.qs[c & 31];
}

__device__ __forceinline__ float read_q6_k_elem(const block_q6_K * row_blks, int c) {
    const block_q6_K & b = row_blks[c >> 8];
    const int rem   = c & 255;
    const int ip    = rem >> 7;
    const int r128  = rem & 127;
    const int quad  = r128 >> 5;
    const int il    = r128 & 31;
    const int is    = 8 * ip + (il >> 4);
    const uint8_t ql_b = b.ql[64 * ip + il + ((quad & 1) ? 32 : 0)];
    const int q_lo  = (quad & 2) ? (ql_b >> 4) : (ql_b & 0xF);
    const int q_hi  = (b.qh[32 * ip + il] >> (2 * quad)) & 3;
    const int q     = (q_lo | (q_hi << 4)) - 32;
    return __half2float(b.d) * (float) b.scales[is + 2 * quad] * (float) q;
}

// ============================================================================
// One-time load-time builders (column energy + 1-bit sign matrix)
// ============================================================================

template <bool kIsQ6K>
__global__ __launch_bounds__(256)
void mtp_column_energy_kernel(const void * __restrict__ w, int n_vocab, int n_embd, float * __restrict__ energy) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_embd) return;
    float e = 0.0f;
    if constexpr (kIsQ6K) {
        const block_q6_K * wb = (const block_q6_K *) w;
        const int nb = n_embd / QK_K;
        for (int row = 0; row < n_vocab; row += 16) {
            const float v = read_q6_k_elem(wb + (size_t) row * nb, c);
            e = fmaf(v, v, e);
        }
    } else {
        const block_q8_0 * wb = (const block_q8_0 *) w;
        const int nb = n_embd / QK8_0;
        for (int row = 0; row < n_vocab; row += 16) {
            const float v = read_q8_0_elem(wb + (size_t) row * nb, c);
            e = fmaf(v, v, e);
        }
    }
    energy[c] = e;
}

template <bool kIsQ6K>
__global__ __launch_bounds__(256)
void mtp_build_sign_1bit_kernel(
        const void * __restrict__ w, int n_vocab, int n_embd,
        const int32_t * __restrict__ dims, int sign_dims,
        uint32_t * __restrict__ bits, float * __restrict__ scale) {
    const int lane = threadIdx.x & 63;
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= n_vocab) return;

    const int nwords = sign_dims / 32;
    float sum = 0.0f;
    if constexpr (kIsQ6K) {
        const block_q6_K * rb = (const block_q6_K *) w + (size_t) row * (n_embd / QK_K);
        for (int wi = lane; wi < nwords; wi += 64) {
            uint32_t word = 0;
            float a = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = read_q6_k_elem(rb, dims[wi * 32 + i]);
                word |= (v >= 0.0f ? 1u : 0u) << i;
                a += fabsf(v);
            }
            bits[(size_t) wi * n_vocab + row] = word;
            sum += a;
        }
    } else {
        const block_q8_0 * rb = (const block_q8_0 *) w + (size_t) row * (n_embd / QK8_0);
        for (int wi = lane; wi < nwords; wi += 64) {
            uint32_t word = 0;
            float a = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = read_q8_0_elem(rb, dims[wi * 32 + i]);
                word |= (v >= 0.0f ? 1u : 0u) << i;
                a += fabsf(v);
            }
            bits[(size_t) wi * n_vocab + row] = word;
            sum += a;
        }
    }
    sum = mtp_wave64_sum(sum);
    if (lane == 0) {
        scale[row] = sum / (float) sign_dims;
    }
}

// ============================================================================
// Stage-1: Wave64 1-bit sign shortlist (single-row & batched 2/4-row)
// ============================================================================

template <int kSignDims, int kSliceWords>
__global__ __launch_bounds__(kSignThreads, 1)
void mtp_sign_single_wave64_kernel(
        const uint32_t * __restrict__ bits, const float * __restrict__ scale,
        const int32_t * __restrict__ dims, int n_vocab, int n_embd,
        const float * __restrict__ x, int k, int32_t * __restrict__ ids) {
    constexpr int kWords = kSignDims / 32;

    __shared__ float lut[kSliceWords * 128];
    __shared__ float s_v[64];
    __shared__ int   s_i[64];

    const int tid   = threadIdx.x;
    const int lane  = tid & 63;
    const int wave  = tid >> 6;
    const int chunk = blockIdx.x;
    const int base  = chunk * kChunkRows;
    const int r0    = base + 4 * tid;
    const bool full4 = (r0 + 3) < n_vocab;
    const bool any_v = r0 < n_vocab;
    const bool full_dims = (kSignDims == n_embd);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if constexpr (kWords <= kSliceWords) {
        for (int e = tid; e < kWords * 128; e += kSignThreads) {
            const int g = e >> 4, v = e & 15;
            float x0, x1, x2, x3;
            if (full_dims) {
                const float4 xf = reinterpret_cast<const float4 *>(x)[g];
                x0 = xf.x; x1 = xf.y; x2 = xf.z; x3 = xf.w;
            } else {
                const int4 c = reinterpret_cast<const int4 *>(dims)[g];
                x0 = x[c.x]; x1 = x[c.y]; x2 = x[c.z]; x3 = x[c.w];
            }
            float t = (v & 1) ? x0 : -x0;
            t += (v & 2) ? x1 : -x1;
            t += (v & 4) ? x2 : -x2;
            t += (v & 8) ? x3 : -x3;
            lut[e] = t;
        }
        __syncthreads();

#pragma unroll 4
        for (int w = 0; w < kWords; ++w) {
            const uint32_t * bp = bits + (size_t) w * n_vocab + r0;
            uint4 p4;
            if (full4) {
                p4 = *reinterpret_cast<const uint4 *>(bp);
            } else {
                p4.x = (r0 + 0 < n_vocab) ? bp[0] : 0u;
                p4.y = (r0 + 1 < n_vocab) ? bp[1] : 0u;
                p4.z = (r0 + 2 < n_vocab) ? bp[2] : 0u;
                p4.w = 0u;
            }
            const float * l = lut + w * 128;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int off = j * 16;
                a0 += l[off + ((p4.x >> (4 * j)) & 15u)];
                a1 += l[off + ((p4.y >> (4 * j)) & 15u)];
                a2 += l[off + ((p4.z >> (4 * j)) & 15u)];
                a3 += l[off + ((p4.w >> (4 * j)) & 15u)];
            }
        }
    } else {
        for (int w0 = 0; w0 < kWords; w0 += kSliceWords) {
            const int nw = min(kSliceWords, kWords - w0);
            __syncthreads();
            for (int e = tid; e < nw * 128; e += kSignThreads) {
                const int g = e >> 4, v = e & 15;
                float x0, x1, x2, x3;
                if (full_dims) {
                    const float4 xf = reinterpret_cast<const float4 *>(x)[w0 * 8 + g];
                    x0 = xf.x; x1 = xf.y; x2 = xf.z; x3 = xf.w;
                } else {
                    const int4 c = reinterpret_cast<const int4 *>(dims)[w0 * 8 + g];
                    x0 = x[c.x]; x1 = x[c.y]; x2 = x[c.z]; x3 = x[c.w];
                }
                float t = (v & 1) ? x0 : -x0;
                t += (v & 2) ? x1 : -x1;
                t += (v & 4) ? x2 : -x2;
                t += (v & 8) ? x3 : -x3;
                lut[e] = t;
            }
            __syncthreads();
            for (int w = 0; w < nw; ++w) {
                const uint32_t * bp = bits + (size_t) (w0 + w) * n_vocab + r0;
                uint4 p4;
                if (full4) {
                    p4 = *reinterpret_cast<const uint4 *>(bp);
                } else {
                    p4.x = (r0 + 0 < n_vocab) ? bp[0] : 0u;
                    p4.y = (r0 + 1 < n_vocab) ? bp[1] : 0u;
                    p4.z = (r0 + 2 < n_vocab) ? bp[2] : 0u;
                    p4.w = 0u;
                }
                const float * l = lut + w * 128;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int off = j * 16;
                    a0 += l[off + ((p4.x >> (4 * j)) & 15u)];
                    a1 += l[off + ((p4.y >> (4 * j)) & 15u)];
                    a2 += l[off + ((p4.z >> (4 * j)) & 15u)];
                    a3 += l[off + ((p4.w >> (4 * j)) & 15u)];
                }
            }
        }
    }

    float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
    if (full4) {
        const float4 sc = *reinterpret_cast<const float4 *>(scale + r0);
        v0 = sc.x * a0; v1 = sc.y * a1; v2 = sc.z * a2; v3 = sc.w * a3;
    } else if (any_v) {
        if (r0 + 0 < n_vocab) v0 = scale[r0 + 0] * a0;
        if (r0 + 1 < n_vocab) v1 = scale[r0 + 1] * a1;
        if (r0 + 2 < n_vocab) v2 = scale[r0 + 2] * a2;
    }
    if (v0 != v0) v0 = -INFINITY;
    if (v1 != v1) v1 = -INFINITY;
    if (v2 != v2) v2 = -INFINITY;
    if (v3 != v3) v3 = -INFINITY;

    // 1-barrier wave64 bitonic top-k
    for (int r = 0; r < kPerWaveTop; ++r) {
        float bv = v0; int bi = r0;
        if (v1 > bv) { bv = v1; bi = r0 + 1; }
        if (v2 > bv) { bv = v2; bi = r0 + 2; }
        if (v3 > bv) { bv = v3; bi = r0 + 3; }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int   oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_v[wave * kPerWaveTop + r] = bv;
            s_i[wave * kPerWaveTop + r] = bi;
        }
        if (r0 + 0 == bi) v0 = -INFINITY;
        if (r0 + 1 == bi) v1 = -INFINITY;
        if (r0 + 2 == bi) v2 = -INFINITY;
        if (r0 + 3 == bi) v3 = -INFINITY;
    }
    __syncthreads();
    if (wave == 0) {
        constexpr int kTotal = kWavesPerBlock * kPerWaveTop; // 63
        float bv = (lane < kTotal) ? s_v[lane] : -INFINITY;
        int   bi = (lane < kTotal) ? s_i[lane] : 0x7fffffff;
        mtp_wave64_bitonic_sort_desc(bv, bi);
        if (lane < k) {
            ids[chunk * k + lane] = (bi < n_vocab) ? bi : base;
        }
    }
}

// Batched multi-row Stage-1 (kR = 2 or 4): reads bits ONCE for kR streams simultaneously
// using conflict-free float2 pair-packed LDS LUT!
template <int kSignDims, int kR>
__global__ __launch_bounds__(kSignThreads, 1)
void mtp_sign_batch_wave64_kernel(
        const uint32_t * __restrict__ bits, const float * __restrict__ scale,
        const int32_t * __restrict__ dims, int n_vocab, int n_embd,
        const float * __restrict__ x, int rows, int k, int m_stride,
        int32_t * __restrict__ ids) {
    static_assert(kR == 2 || kR == 4, "kR must be 2 or 4");
    constexpr int kWords = kSignDims / 32;
    constexpr int kMaxLutWords = 88 / kR; // 44 for kR=2, 22 for kR=4 (<= 45 KiB LDS)
    constexpr int kSliceWords = (kWords < kMaxLutWords) ? kWords : kMaxLutWords;

    __shared__ __align__(16) float lut[kR * kSliceWords * 128];
    __shared__ float s_v[64];
    __shared__ int   s_i[64];

    const int tid   = threadIdx.x;
    const int lane  = tid & 63;
    const int wave  = tid >> 6;
    const int chunk = blockIdx.x;
    const int base  = chunk * kChunkRows;
    const int r0    = base + 4 * tid;
    const bool full4 = (r0 + 3) < n_vocab;
    const bool any_v = r0 < n_vocab;
    const bool full_dims = (kSignDims == n_embd);

    float a0[kR], a1[kR], a2[kR], a3[kR];
#pragma unroll
    for (int r = 0; r < kR; ++r) {
        a0[r] = 0.0f; a1[r] = 0.0f; a2[r] = 0.0f; a3[r] = 0.0f;
    }

    for (int w0 = 0; w0 < kWords; w0 += kSliceWords) {
        const int nw = min(kSliceWords, kWords - w0);
        const int plane = nw * 128; // float2 pairs per stream-pair
        __syncthreads();
        for (int e = tid; e < kR * plane; e += kSignThreads) {
            const int pair = e / (2 * plane);
            const int rem  = e % (2 * plane);
            const int r    = 2 * pair + (rem & 1);
            const int ge   = rem >> 1;
            const int g    = ge >> 4;
            const int v    = ge & 15;
            const float * xp = x + (size_t) (r < rows ? r : 0) * n_embd;
            float x0, x1, x2, x3;
            if (full_dims) {
                const float4 xf = reinterpret_cast<const float4 *>(xp)[w0 * 8 + g];
                x0 = xf.x; x1 = xf.y; x2 = xf.z; x3 = xf.w;
            } else {
                const int4 c = reinterpret_cast<const int4 *>(dims)[w0 * 8 + g];
                x0 = xp[c.x]; x1 = xp[c.y]; x2 = xp[c.z]; x3 = xp[c.w];
            }
            float t = (v & 1) ? x0 : -x0;
            t += (v & 2) ? x1 : -x1;
            t += (v & 4) ? x2 : -x2;
            t += (v & 8) ? x3 : -x3;
            lut[e] = t;
        }
        __syncthreads();
        const float2 * lut2 = reinterpret_cast<const float2 *>(lut);
        for (int w = 0; w < nw; ++w) {
            const uint32_t * bp = bits + (size_t) (w0 + w) * n_vocab + r0;
            uint4 p4;
            if (full4) {
                p4 = *reinterpret_cast<const uint4 *>(bp);
            } else {
                p4.x = (r0 + 0 < n_vocab) ? bp[0] : 0u;
                p4.y = (r0 + 1 < n_vocab) ? bp[1] : 0u;
                p4.z = (r0 + 2 < n_vocab) ? bp[2] : 0u;
                p4.w = 0u;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int idx0 = w * 128 + j * 16 + ((p4.x >> (4 * j)) & 15u);
                const int idx1 = w * 128 + j * 16 + ((p4.y >> (4 * j)) & 15u);
                const int idx2 = w * 128 + j * 16 + ((p4.z >> (4 * j)) & 15u);
                const int idx3 = w * 128 + j * 16 + ((p4.w >> (4 * j)) & 15u);
#pragma unroll
                for (int q = 0; q < kR / 2; ++q) {
                    const float2 * lp = lut2 + q * plane;
                    const float2 v0 = lp[idx0]; a0[2*q] += v0.x; a0[2*q+1] += v0.y;
                    const float2 v1 = lp[idx1]; a1[2*q] += v1.x; a1[2*q+1] += v1.y;
                    const float2 v2 = lp[idx2]; a2[2*q] += v2.x; a2[2*q+1] += v2.y;
                    const float2 v3 = lp[idx3]; a3[2*q] += v3.x; a3[2*q+1] += v3.y;
                }
            }
        }
    }

    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
    if (full4) {
        const float4 sc = *reinterpret_cast<const float4 *>(scale + r0);
        sc0 = sc.x; sc1 = sc.y; sc2 = sc.z; sc3 = sc.w;
    } else if (any_v) {
        if (r0 + 0 < n_vocab) sc0 = scale[r0 + 0];
        if (r0 + 1 < n_vocab) sc1 = scale[r0 + 1];
        if (r0 + 2 < n_vocab) sc2 = scale[r0 + 2];
    }

    for (int s = 0; s < rows; ++s) {
        float v0 = (r0 + 0 < n_vocab) ? sc0 * a0[s] : -INFINITY;
        float v1 = (r0 + 1 < n_vocab) ? sc1 * a1[s] : -INFINITY;
        float v2 = (r0 + 2 < n_vocab) ? sc2 * a2[s] : -INFINITY;
        float v3 = (r0 + 3 < n_vocab) ? sc3 * a3[s] : -INFINITY;
        if (v0 != v0) v0 = -INFINITY;
        if (v1 != v1) v1 = -INFINITY;
        if (v2 != v2) v2 = -INFINITY;
        if (v3 != v3) v3 = -INFINITY;

        if (s > 0) __syncthreads();
        for (int r = 0; r < kPerWaveTop; ++r) {
            float bv = v0; int bi = r0;
            if (v1 > bv) { bv = v1; bi = r0 + 1; }
            if (v2 > bv) { bv = v2; bi = r0 + 2; }
            if (v3 > bv) { bv = v3; bi = r0 + 3; }
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 64);
                const int   oi = __shfl_xor(bi, off, 64);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_v[wave * kPerWaveTop + r] = bv;
                s_i[wave * kPerWaveTop + r] = bi;
            }
            if (r0 + 0 == bi) v0 = -INFINITY;
            if (r0 + 1 == bi) v1 = -INFINITY;
            if (r0 + 2 == bi) v2 = -INFINITY;
            if (r0 + 3 == bi) v3 = -INFINITY;
        }
        __syncthreads();
        if (wave == 0) {
            constexpr int kTotal = kWavesPerBlock * kPerWaveTop;
            float bv = (lane < kTotal) ? s_v[lane] : -INFINITY;
            int   bi = (lane < kTotal) ? s_i[lane] : 0x7fffffff;
            mtp_wave64_bitonic_sort_desc(bv, bi);
            if (lane < k) {
                ids[(size_t) s * m_stride + chunk * k + lane] = (bi < n_vocab) ? bi : base;
            }
        }
    }
}

// ============================================================================
// Stage-2: Fill -INFINITY + Exact Q8_0 / Q6_K gather-scatter GEMV (wave64)
// ============================================================================

__global__ __launch_bounds__(256)
void mtp_fill_neginf_kernel(float * __restrict__ dst, size_t n_total) {
    const size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_total) {
        *reinterpret_cast<float4 *>(dst + i) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    } else {
        for (size_t j = i; j < n_total; ++j) {
            dst[j] = -INFINITY;
        }
    }
}

__global__ __launch_bounds__(256)
void mtp_gather_gemv_q8_0_wave64_kernel(
        const block_q8_0 * __restrict__ w, int n_vocab, int n_embd,
        const int32_t * __restrict__ rows, int m,
        const float * __restrict__ x, float * __restrict__ dst) {
    const int lane = threadIdx.x & 63;
    const int j    = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (j >= m) return;

    const int s = blockIdx.y;
    const int row = rows[(size_t) s * m + j];
    const float * xs = x + (size_t) s * n_embd;
    const int nblocks = n_embd / QK8_0;
    const block_q8_0 * rb = w + (size_t) row * nblocks;

    float acc = 0.0f;
    for (int b = lane; b < nblocks; b += 64) {
        const float d = __half2float(rb[b].d);
        const int8_t * qs = rb[b].qs;
        const float4 * xp = reinterpret_cast<const float4 *>(xs + b * QK8_0);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 xv = xp[i];
            sum = fmaf((float) qs[4 * i + 0], xv.x, sum);
            sum = fmaf((float) qs[4 * i + 1], xv.y, sum);
            sum = fmaf((float) qs[4 * i + 2], xv.z, sum);
            sum = fmaf((float) qs[4 * i + 3], xv.w, sum);
        }
        acc = fmaf(d, sum, acc);
    }
    acc = mtp_wave64_sum(acc);
    if (lane == 0) {
        dst[(size_t) s * n_vocab + row] = acc;
    }
}

__global__ __launch_bounds__(256)
void mtp_gather_gemv_q6_k_wave64_kernel(
        const block_q6_K * __restrict__ w, int n_vocab, int n_embd,
        const int32_t * __restrict__ rows, int m,
        const float * __restrict__ x, float * __restrict__ dst) {
    const int lane = threadIdx.x & 63;
    const int j    = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (j >= m) return;

    const int s = blockIdx.y;
    const int row = rows[(size_t) s * m + j];
    const float * xs = x + (size_t) s * n_embd;
    const int nblocks = n_embd / QK_K;
    const block_q6_K * rb = w + (size_t) row * nblocks;

    const int ip = lane >> 5;
    const int il = lane & 31;
    const int is = 8 * ip + (il >> 4);

    float acc = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const block_q6_K & blk = rb[b];
        const float d = __half2float(blk.d);
        const uint8_t ql0 = blk.ql[64 * ip + il];
        const uint8_t ql1 = blk.ql[64 * ip + il + 32];
        const uint8_t qh  = blk.qh[32 * ip + il];
        const float * xp  = xs + b * QK_K + 128 * ip + il;
        const int q0 = ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32;
        const int q1 = ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32;
        const int q2 = ((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32;
        const int q3 = ((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32;
        float sum = 0.0f;
        sum = fmaf((float) (blk.scales[is + 0] * q0), xp[0],  sum);
        sum = fmaf((float) (blk.scales[is + 2] * q1), xp[32], sum);
        sum = fmaf((float) (blk.scales[is + 4] * q2), xp[64], sum);
        sum = fmaf((float) (blk.scales[is + 6] * q3), xp[96], sum);
        acc = fmaf(d, sum, acc);
    }
    acc = mtp_wave64_sum(acc);
    if (lane == 0) {
        dst[(size_t) s * n_vocab + row] = acc;
    }
}

// ============================================================================
// Cache & Launch Dispatch
// ============================================================================

struct MtpSignKey {
    int        device;
    const void * data;
    ggml_type  type;
    int64_t    ne00;
    int64_t    ne01;
    int        sign_dims;

    bool operator<(const MtpSignKey & o) const {
        return std::tie(device, data, type, ne00, ne01, sign_dims) <
               std::tie(o.device, o.data, o.type, o.ne00, o.ne01, o.sign_dims);
    }
};

struct MtpSignEntry {
    uint32_t * d_bits  = nullptr;
    float    * d_scale = nullptr;
    int32_t  * d_dims  = nullptr;
    int32_t  * d_ids   = nullptr; // preallocated scratch: kMaxDraftBatch * n_chunks * kMaxShortlistK
    int        n_vocab = 0;
    int        n_embd  = 0;
    int        sign_dims = 0;
    int        n_chunks  = 0;
};

static std::mutex g_mtp_sign_mtx;
static std::map<MtpSignKey, MtpSignEntry> g_mtp_sign_cache;

static MtpSignKey make_key(int device, const ggml_tensor * src0, int sign_dims) {
    return MtpSignKey{ device, src0->data, src0->type, src0->ne[0], src0->ne[1], sign_dims };
}

static MtpSignEntry build_sign_entry(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, int sign_dims) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n_embd  = (int) src0->ne[0];
    const int n_vocab = (int) src0->ne[1];
    const int nwords  = sign_dims / 32;
    const int n_chunks = (n_vocab + kChunkRows - 1) / kChunkRows;
    const bool is_q6k = (src0->type == GGML_TYPE_Q6_K);
    cudaStream_t stream = ctx.stream();

    MtpSignEntry e;
    e.n_vocab   = n_vocab;
    e.n_embd    = n_embd;
    e.sign_dims = sign_dims;
    e.n_chunks  = n_chunks;

    const size_t bits_bytes  = (size_t) nwords * n_vocab * sizeof(uint32_t);
    const size_t scale_bytes = (size_t) n_vocab * sizeof(float);
    const size_t dims_bytes  = (size_t) sign_dims * sizeof(int32_t);
    const size_t ids_bytes   = (size_t) kMaxDraftBatch * n_chunks * kMaxShortlistK * sizeof(int32_t);

    CUDA_CHECK(cudaMalloc(&e.d_bits,  bits_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_scale, scale_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_dims,  dims_bytes));
    CUDA_CHECK(cudaMalloc(&e.d_ids,   ids_bytes));

    std::vector<int32_t> h_dims(n_embd);
    std::iota(h_dims.begin(), h_dims.end(), 0);
    if (sign_dims < n_embd) {
        float * d_energy = nullptr;
        CUDA_CHECK(cudaMalloc(&d_energy, (size_t) n_embd * sizeof(float)));
        if (is_q6k) {
            mtp_column_energy_kernel<true><<<(n_embd + 255) / 256, 256, 0, stream>>>(src0->data, n_vocab, n_embd, d_energy);
        } else {
            mtp_column_energy_kernel<false><<<(n_embd + 255) / 256, 256, 0, stream>>>(src0->data, n_vocab, n_embd, d_energy);
        }
        std::vector<float> h_energy(n_embd);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_energy.data(), d_energy, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_energy));
        std::stable_sort(h_dims.begin(), h_dims.end(), [&](int a, int b) {
            return h_energy[a] > h_energy[b];
        });
        h_dims.resize(sign_dims);
        std::sort(h_dims.begin(), h_dims.end());
    }
    CUDA_CHECK(cudaMemcpyAsync(e.d_dims, h_dims.data(), dims_bytes, cudaMemcpyHostToDevice, stream));

    const int build_blocks = (n_vocab + 3) / 4;
    if (is_q6k) {
        mtp_build_sign_1bit_kernel<true><<<build_blocks, 256, 0, stream>>>(
            src0->data, n_vocab, n_embd, e.d_dims, sign_dims, e.d_bits, e.d_scale);
    } else {
        mtp_build_sign_1bit_kernel<false><<<build_blocks, 256, 0, stream>>>(
            src0->data, n_vocab, n_embd, e.d_dims, sign_dims, e.d_bits, e.d_scale);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double mib = (double) (bits_bytes + scale_bytes + dims_bytes + ids_bytes) / (1024.0 * 1024.0);
    GGML_LOG_INFO("[mtp-sign-head] built 1-bit table on dev=%d type=%s vocab=%d embd=%d sign_dims=%d k=%d (%.1f MiB, %.1f ms)\n",
                  ctx.device, ggml_type_name(src0->type), n_vocab, n_embd, sign_dims, get_mtp_sign_config().k_per_chunk, mib, ms);
    return e;
}

template <int kSignDims, int kSingleSlice>
static void dispatch_stage1_dims(
        const MtpSignEntry & e, const float * x, int ne11, int k, int m, cudaStream_t stream) {
    int off = 0;
    while (off < ne11) {
        const int rem = ne11 - off;
        const float   * x_off   = x + (size_t) off * e.n_embd;
        int32_t       * ids_off = e.d_ids + (size_t) off * m;
        if (rem == 1) {
            mtp_sign_single_wave64_kernel<kSignDims, kSingleSlice><<<e.n_chunks, kSignThreads, 0, stream>>>(
                e.d_bits, e.d_scale, e.d_dims, e.n_vocab, e.n_embd, x_off, k, ids_off);
            off += 1;
        } else if (rem == 2) {
            mtp_sign_batch_wave64_kernel<kSignDims, 2><<<e.n_chunks, kSignThreads, 0, stream>>>(
                e.d_bits, e.d_scale, e.d_dims, e.n_vocab, e.n_embd, x_off, 2, k, m, ids_off);
            off += 2;
        } else {
            const int take = std::min(rem, 4);
            mtp_sign_batch_wave64_kernel<kSignDims, 4><<<e.n_chunks, kSignThreads, 0, stream>>>(
                e.d_bits, e.d_scale, e.d_dims, e.n_vocab, e.n_embd, x_off, take, k, m, ids_off);
            off += take;
        }
    }
}

} // namespace

bool ggml_cuda_should_use_mtp_draft_head(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device) {
    const auto & cfg = get_mtp_sign_config();
    if (!cfg.enabled) {
        return false;
    }
    if (dst == nullptr || dst->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(dst, 1) != (int32_t) GGML_HINT_DRAFT_HEAD) {
        return false;
    }
    if (ggml_cuda_info().devices[device].warp_size != 64) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > kMaxDraftBatch) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((src0->ne[1] % 4) != 0 ||
            (((uintptr_t) src1->data) & 15) != 0 || (((uintptr_t) dst->data) & 15) != 0) {
        return false;
    }
    const int n_embd = (int) src0->ne[0];
    if (src0->type == GGML_TYPE_Q6_K && (n_embd % QK_K != 0)) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q8_0 && (n_embd % QK8_0 != 0)) {
        return false;
    }
    if (src0->ne[1] < kChunkRows * 2) {
        return false;
    }
    return resolve_sign_dims(cfg.sign_dims, n_embd) > 0;
}

bool ggml_cuda_mtp_draft_head_is_ready(int device, const ggml_tensor * src0) {
    const auto & cfg = get_mtp_sign_config();
    const int sd = resolve_sign_dims(cfg.sign_dims, (int) src0->ne[0]);
    if (sd <= 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mtp_sign_mtx);
    return g_mtp_sign_cache.find(make_key(device, src0, sd)) != g_mtp_sign_cache.end();
}

bool ggml_cuda_mul_mat_mtp_draft_head(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_cuda_should_use_mtp_draft_head(src0, src1, dst, ctx.device)) {
        return false;
    }
    const auto & cfg = get_mtp_sign_config();
    const int n_embd = (int) src0->ne[0];
    const int sd = resolve_sign_dims(cfg.sign_dims, n_embd);
    const MtpSignKey key = make_key(ctx.device, src0, sd);

    MtpSignEntry e;
    {
        std::lock_guard<std::mutex> lk(g_mtp_sign_mtx);
        auto it = g_mtp_sign_cache.find(key);
        if (it == g_mtp_sign_cache.end()) {
            // Never allocate or synchronize inside HIP graph capture!
            hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(ctx.stream(), &cap_status) == hipSuccess && cap_status != hipStreamCaptureStatusNone) {
                return false;
            }
            e = build_sign_entry(ctx, src0, sd);
            g_mtp_sign_cache.emplace(key, e);
        } else {
            e = it->second;
        }
    }

    const int ne11 = (int) src1->ne[1];
    const int k = cfg.k_per_chunk;
    const int m = e.n_chunks * k;
    cudaStream_t stream = ctx.stream();
    const float * x_ptr = (const float *) src1->data;
    float * dst_ptr = (float *) dst->data;

    // Stage 1: 1-bit sign shortlist
    switch (sd) {
        case 1536: dispatch_stage1_dims<1536, 48>(e, x_ptr, ne11, k, m, stream); break;
        case 2048: dispatch_stage1_dims<2048, 64>(e, x_ptr, ne11, k, m, stream); break;
        case 2816: dispatch_stage1_dims<2816, 44>(e, x_ptr, ne11, k, m, stream); break;
        case 4096: dispatch_stage1_dims<4096, 64>(e, x_ptr, ne11, k, m, stream); break;
        case 5632: dispatch_stage1_dims<5632, 88>(e, x_ptr, ne11, k, m, stream); break;
        default: return false;
    }

    // Stage 2: Fill dst with -INFINITY and scatter exact Q8_0 / Q6_K logits for the M shortlisted rows
    const size_t n_total = (size_t) ne11 * e.n_vocab;
    const unsigned fill_blocks = (unsigned) ((n_total + 1023) / 1024);
    mtp_fill_neginf_kernel<<<fill_blocks, 256, 0, stream>>>(dst_ptr, n_total);

    const dim3 gather_grid((unsigned) ((m + 3) / 4), (unsigned) ne11);
    if (src0->type == GGML_TYPE_Q6_K) {
        mtp_gather_gemv_q6_k_wave64_kernel<<<gather_grid, 256, 0, stream>>>(
            (const block_q6_K *) src0->data, e.n_vocab, e.n_embd, e.d_ids, m, x_ptr, dst_ptr);
    } else {
        mtp_gather_gemv_q8_0_wave64_kernel<<<gather_grid, 256, 0, stream>>>(
            (const block_q8_0 *) src0->data, e.n_vocab, e.n_embd, e.d_ids, m, x_ptr, dst_ptr);
    }
    return true;
}

#else

bool ggml_cuda_should_use_mtp_draft_head(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_mtp_draft_head_is_ready(int, const ggml_tensor *) {
    return false;
}

bool ggml_cuda_mul_mat_mtp_draft_head(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

#endif
