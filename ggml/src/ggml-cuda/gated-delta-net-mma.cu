#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
#if defined(CDNA1)
    asm volatile("" : "+v"(c.x[0]), "+v"(c.x[1]), "+v"(c.x[2]), "+v"(c.x[3]));
#endif
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1, int S_V = D>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && S_V % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    constexpr int n_slices = S_V / V;
    const int slice = blockIdx.x % n_slices;
    const int h = (blockIdx.x / n_slices) % a.H;
    const int seq = blockIdx.x / (n_slices * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * S_V;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * S_V + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp (requires 8 warps/block).
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32 && warps >= 8;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (SPLIT_PROJECTION) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (SPLIT_PROJECTION ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (!SPLIT_PROJECTION || warp < 4); ti += (SPLIT_PROJECTION ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (SPLIT_PROJECTION) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (!SPLIT_PROJECTION) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * S_V + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

#if defined(GGML_USE_HIP)
template <int R, int C> struct matrix_f32 {
    static constexpr int alloc = C + 1; // odd stride -> 0 bank conflicts for both row and transposed loads
    float data[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
        return r * alloc + c;
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int i = index(r, c);
        data[i]     = x.x;
        data[i + 1] = x.y;
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        data[index(r, c)] = x;
    }
};

template <int C, int V> struct alignas(128) shared_f32 {
    matrix_f32<C, D> q, k;
    matrix_f32<C, C> p, inverse;
    matrix_f32<C, V> delta;

    union {
        matrix_f32<D, V> state;
        matrix_f32<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMD_MFMA_AVAILABLE)
template <bool TRANS, int R, int C>
__device__ __forceinline__ tile<16, 8, float, DATA_LAYOUT_I_MAJOR> load_f32(const matrix_f32<R, C> & m, int row, int col) {
    using tile_t = tile<16, 8, float, DATA_LAYOUT_I_MAJOR>;
    tile_t t;
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int r = row + tile_t::get_i(i);
        const int c = col + tile_t::get_j(i);
        t.x[i] = TRANS ? m.data[m.index(c, r)] : m.data[m.index(r, c)];
    }
    return t;
}

template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_f32(acc & c, const matrix_f32<AR, AC> & a, const matrix_f32<BR, BC> & b, int row, int col) {
    auto at_cur = load_f32<TA>(a, row, 0);
    auto bt_cur = load_f32<TB>(b, col, 0);
#pragma unroll
    for (int k = 8; k < K; k += 8) {
        const auto at_nxt = load_f32<TA>(a, row, k);
        const auto bt_nxt = load_f32<TB>(b, col, k);
        mma(c, at_cur, bt_cur);
        at_cur = at_nxt;
        bt_cur = bt_nxt;
    }
    mma(c, at_cur, bt_cur);
}

template <int R, int C> __device__ __forceinline__ void store_f32(matrix_f32<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
}

template <int AR, int AC, int BR, int BC>
__device__ __forceinline__ void block_mul_16x16_f32(
        acc & c, const matrix_f32<AR, AC> & a, int ra, int ka,
        const matrix_f32<BR, BC> & b, int kb, int cb) {
    const auto at0 = load_f32<false>(a, ra, ka);
    const auto bt0 = load_f32<true>(b, cb, kb);
    const auto at1 = load_f32<false>(a, ra, ka + 8);
    const auto bt1 = load_f32<true>(b, cb, kb + 8);
    mma(c, at0, bt0);
    mma(c, at1, bt1);
}
#endif // defined(AMD_MFMA_AVAILABLE)

// CDNA1 (gfx908) specialized exact-FP32 chunked GDN kernel (v_mfma_f32_16x16x4f32):
// - Native FP32 MFMA (4x MFMAs vs 6x BF16 hi/lo, exact FP32, 0 software pack, odd-stride LDS)
// - Skips strictly upper-triangular (c > r) tiles in Gram K*K^T and P=Q*K^T
// - On C=32, V=16 (warps=4): overlaps Gram+P (warps 0..1) with Q*S+K*S projection (warps 2..3),
//   and overlaps out=base+P*solved (warps 2..3) with solved->delta decay scaling (warps 0..1)
template <typename T, int C, int V, int BLOCKS, int S_V>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single_cdna1(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size  = 64;
    constexpr int warps      = 256 / warp_size; // 4
    constexpr int input_rows = 2;               // 64 / 32
    constexpr int N          = 16;
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && S_V % V == 0, "invalid GDN tile");

    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_f32<C, V> *>(bytes);

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int sub   = lane / 32;
    const int slane = lane % 32;

    constexpr int n_slices = S_V / V;
    const int slice = blockIdx.x % n_slices;
    const int h     = (blockIdx.x / n_slices) % a.H;
    const int seq   = blockIdx.x / (n_slices * a.H);
    const int v0    = slice * V;

    const int64_t soff = ((int64_t) seq * a.H + h) * D * S_V;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * S_V + v0;

    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP    = state_tiles / warps;
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps, r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    constexpr bool OVERLAP_32x16 = (C == 32 && V == 16 && warps == 4);
    constexpr int  QK_ROWS = warps * input_rows; // 8

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q = make_float4(0, 0, 0, 0);
            float4 k = make_float4(0, 0, 0, 0);
            if (t0 + t < a.n_tokens) {
                const int64_t off = qoff + (t0 + t) * a.sq2 + d;
                if constexpr (std::is_same_v<T, float>) {
                    if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                        q = *reinterpret_cast<const float4 *>(a.q + off);
                        k = *reinterpret_cast<const float4 *>(a.k + off);
                    } else {
                        q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                        k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
                    }
                } else {
                    q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                                    ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
                    k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                                    ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
                }
            }
            s.q.store2(t, d,     make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d,     make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }

        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float prev = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += prev;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store_f32(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();

        acc base_output[OVERLAP_32x16 ? 1 : (((C / 16) * (V / N) + warps - 1) / warps)];

        auto run_gram_p_tile = [&](bool gram, int r, int c) {
            if (c > r) {
                if (!gram) {
#pragma unroll
                    for (int i = 0; i < acc::ne; ++i) {
                        s.p.store(r + acc::get_i(i), c + acc::get_j(i), 0.f);
                    }
                }
                return;
            }
            acc x;
            if (gram) {
                product_f32<D, false, false>(x, s.k, s.k, r, c);
            } else {
                product_f32<D, false, false>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v  = (rr < valid && cc <= rr) ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        };

        auto run_project_tile = [&](int ti, int out_slot) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc qs, ks;
            product_f32<D, false, true>(qs, s.q, s.scratch.state, r, c);
            product_f32<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t     = r + acc::get_i(i);
                const int   v     = c + acc::get_j(i);
                const float decay = expf(s.prefix[t]);
                const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                base_output[out_slot].x[i] = decay * qs.x[i];
            }
        };

        if constexpr (OVERLAP_32x16) {
            if (warp == 0) {
                run_gram_p_tile(true,  0,  0);
                run_gram_p_tile(true, 16,  0);
                run_gram_p_tile(false, 0,  0);
                run_gram_p_tile(false, 0, 16);
            } else if (warp == 1) {
                run_gram_p_tile(true,  16, 16);
                run_gram_p_tile(false, 16,  0);
                run_gram_p_tile(false, 16, 16);
            } else {
                run_project_tile(warp - 2, 0);
            }
        } else {
            constexpr int n_ctiles = (C / 16) * (C / N);
            for (int ti = warp; ti < 2 * n_ctiles; ti += warps) {
                const bool gram = ti < n_ctiles;
                const int  t = ti % n_ctiles;
                run_gram_p_tile(gram, (t / (C / N)) * 16, (t % (C / N)) * N);
            }
            for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
                run_project_tile(ti, ti / warps);
            }
        }
        __syncthreads();

        // inverse = (I + A)^-1 by forward substitution (exact FP32)
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        __syncthreads();

        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc x;
            product_f32<C, false, true>(x, s.inverse, s.delta, r, c);
            store_f32(s.scratch.solved, x, r, c);
        }
        __syncthreads();

        auto write_out_tile = [&](int ti, int out_slot) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc x;
            product_f32<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * S_V + v] = base_output[out_slot].x[i] + x.x[i];
                }
            }
        };

        if constexpr (OVERLAP_32x16) {
            if (warp >= 2) {
                write_out_tile(warp - 2, 0);
            } else {
                const int local_tid = warp * warp_size + lane;
                for (int i = local_tid; i < C * V; i += 2 * warp_size) {
                    const int t = i / V;
                    const int v = i % V;
                    const float val = s.scratch.solved.data[s.scratch.solved.index(t, v)];
                    s.delta.store(t, v, val * expf(s.prefix[valid - 1] - s.prefix[t]));
                }
            }
        } else {
            for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
                write_out_tile(ti, ti / warps);
            }
            for (int i = tid; i < C * V; i += warps * warp_size) {
                const int t = i / V;
                const int v = i % V;
                const float val = s.scratch.solved.data[s.scratch.solved.index(t, v)];
                s.delta.store(t, v, val * expf(s.prefix[valid - 1] - s.prefix[t]));
            }
        }
        __syncthreads();

        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product_f32<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_MFMA_AVAILABLE)
}

// CDNA1 (gfx908) exact-FP32 r=3 sparse-Q C=48 chunked GDN kernel (NemoChonk Householder rank-3):
// - Exploits q[3*m+0] == q[3*m+1] == 0: Q is 16x128 (3x smaller), P is 16x48 (3 tiles), Q*S & P*solved are 1 tile
// - Exploits g[3*m+1] == g[3*m+2] == 0: precomputes exact 16-entry exp_p and 16x16 exp_diff once per chunk in Phase 0
// - Direct block forward substitution: only stores 6 lower-tri 16x16 Gram blocks + 3 diag 16x16 inverses (63,616 B <= 64 KB),
//   overlapping Q*S with diagonal inversion (Phase 2a) and all 3 P tiles with 0-barrier Warp 0 solve (Phase 2b) -> 6 barriers/chunk
struct alignas(128) shared_f32_r3 {
    matrix_f32<16, D>  q;            //  8,256 B
    matrix_f32<48, D>  k;            // 24,768 B
    matrix_f32<16, 48> p;            //  3,136 B
    matrix_f32<48, 16> delta;        //  3,264 B
    matrix_f32<48, 16> solved;       //  3,264 B
    matrix_f32<D,  16> state;        //  8,704 B
    matrix_f32<16, 16> lower[6];     //  6,528 B (0:A00, 1:A10, 2:A11, 3:A20, 4:A21, 5:A22)
    matrix_f32<16, 16> diag_inv[3];  //  3,264 B (0:M00, 1:M11, 2:M22)
    matrix_f32<16, 16> rhs;          //  1,088 B (Warp 0 forward-sub scratch)

    float beta[48];                  //    192 B
    float exp_p[16];                 //     64 B
    float exp_diff[16 * 17];         //  1,088 B ([mr*17 + mc] = expf(pm[mr] - pm[mc]))
};

template <typename T, int BLOCKS, int S_V>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single_cdna1_f32_r3(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMD_MFMA_AVAILABLE)
    constexpr int C         = 48;
    constexpr int V         = 16;
    constexpr int N         = 16;
    constexpr int warp_size = 64;
    constexpr int warps     = 4;
    static_assert(S_V % V == 0 && sizeof(shared_f32_r3) <= 65536, "invalid r=3 GDN tile");

    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_f32_r3 *>(bytes);

    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int sub   = lane / 32;
    const int slane = lane % 32;
    const int d     = 4 * slane;

    constexpr int n_slices = S_V / V;
    const int slice = blockIdx.x % n_slices;
    const int h     = (blockIdx.x / n_slices) % a.H;
    const int seq   = blockIdx.x / (n_slices * a.H);
    const int v0    = slice * V;

    const int64_t soff = ((int64_t) seq * a.H + h) * D * S_V;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * S_V + v0;

    constexpr int PER_WARP = (D / 16) / warps; // 2 tiles per warp
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r  = ti * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);

        // Load K (48 x 128)
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int t = warp * 2 + sub + 8 * j;
            float4 k = make_float4(0, 0, 0, 0);
            if (t < valid) {
                const int64_t off = qoff + (t0 + t) * a.sq2 + d;
                if constexpr (std::is_same_v<T, float>) {
                    if ((((uintptr_t) (a.k + off)) & 15) == 0) {
                        k = *reinterpret_cast<const float4 *>(a.k + off);
                    } else {
                        k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
                    }
                } else {
                    k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                                    ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
                }
            }
            s.k.store2(t, d,     make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }

        // Load sparse Q (16 x 128): only ir=2 (t = 3*m + 2) is non-zero
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int m = warp * 2 + sub + 8 * j;
            const int t = 3 * m + 2;
            float4 q = make_float4(0, 0, 0, 0);
            if (t < valid) {
                const int64_t off = qoff + (t0 + t) * a.sq2 + d;
                if constexpr (std::is_same_v<T, float>) {
                    if ((((uintptr_t) (a.q + off)) & 15) == 0) {
                        q = *reinterpret_cast<const float4 *>(a.q + off);
                    } else {
                        q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                    }
                } else {
                    q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                                    ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
                }
            }
            s.q.store2(m, d,     make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(m, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
        }

        // Single-wavefront sparse-g prefix scan (g[3*m+1]==g[3*m+2]==0) + exact expf table (0 extra barriers)
        if (warp == 0) {
            const float beta = lane < valid ? a.beta[goff + (t0 + lane) * a.sb2] : 0.f;
            if (lane < C) {
                s.beta[lane] = beta;
            }
            float pm = (lane < 16 && 3 * lane < valid) ? a.g[goff + (t0 + 3 * lane) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < 16; offset *= 2) {
                const float prev = ggml_cuda_shfl_up(pm, offset, warp_size);
                if (lane < 16 && lane >= offset) {
                    pm += prev;
                }
            }
            if (lane < 16) {
                s.exp_p[lane] = expf(pm);
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int   idx = it * 64 + lane;
                const int   mr  = idx / 16;
                const int   mc  = idx % 16;
                const float pr  = ggml_cuda_shfl(pm, mr, warp_size);
                const float pc  = ggml_cuda_shfl(pm, mc, warp_size);
                s.exp_diff[mr * 17 + mc] = (mc < mr) ? expf(pr - pc) : (mc == mr ? 1.f : 0.f);
            }
        }

        // Store state to LDS
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store_f32(s.state, state[j], ti * 16, 0);
        }
        __syncthreads(); // Barrier 1

        // Phase 1: ONLY 9 tiles (6 lower-tri Gram + 3 K*S); P[0..2] and Q*S overlap Phase 2!
        auto run_gram = [&](int blk_idx, int r, int c) {
            acc x;
            product_f32<D, false, false>(x, s.k, s.k, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   li = acc::get_i(i), lj = acc::get_j(i);
                const int   rr = r + li,        cc = c + lj;
                const float v  = (rr < valid && cc < rr) ? x.x[i] * s.exp_diff[(rr / 3) * 17 + (cc / 3)] * s.beta[rr] : 0.f;
                s.lower[blk_idx].store(li, lj, v);
            }
        };
        auto run_ks = [&](int r) {
            acc ks;
            product_f32<D, false, true>(ks, s.k, s.state, r, 0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t     = r + acc::get_i(i);
                const int   v     = acc::get_j(i);
                const float decay = s.exp_p[t / 3];
                const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
            }
        };

        if (warp == 0) {
            run_gram(0, 0,  0);
            run_gram(1, 16, 0);
            run_gram(2, 16, 16);
        } else if (warp == 1) {
            run_gram(3, 32, 0);
            run_ks(0);
        } else if (warp == 2) {
            run_gram(4, 32, 16);
            run_ks(16);
        } else {
            run_gram(5, 32, 32);
            run_ks(32);
        }
        __syncthreads(); // Barrier 2

        // Phase 2a: Warps 0..2 invert 3 diagonal 16x16 blocks M00, M11, M22 WHILE Warp 3 computes Q*S -> base_output
        acc base_output;
        if (warp < 3) {
            const int diag_blk = (warp == 0) ? 0 : (warp == 1 ? 2 : 5);
            const int sub_row  = lane / 16;
            const int col      = lane % 16;
#pragma unroll
            for (int r0 = 0; r0 < 16; r0 += 4) {
                const int r = r0 + sub_row;
                float x = (col == r) ? 1.f : (col < r ? -s.lower[diag_blk].data[s.lower[diag_blk].index(r, col)] : 0.f);
                for (int pivot = r0 + 2; pivot > 0; --pivot) {
                    const float xp = ggml_cuda_shfl(x, sub_row * 16 + pivot, warp_size);
                    if (pivot < r && col < pivot) {
                        x -= xp * s.lower[diag_blk].data[s.lower[diag_blk].index(pivot, col)];
                    }
                }
                s.diag_inv[warp].store(r, col, x);
            }
        } else {
            acc qs;
            product_f32<D, false, true>(qs, s.q, s.state, 0, 0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int m  = acc::get_i(i);
                const int rr = 3 * m + 2;
                base_output.x[i] = (rr < valid) ? s.exp_p[m] * qs.x[i] : 0.f;
            }
        }
        __syncthreads(); // Barrier 3

        // Phase 2b: Warp 0 runs 0-barrier direct block forward substitution (I+A)*solved = delta (24 MFMAs)
        //           WHILE Warps 1..3 compute P(0), P(16), P(32) in parallel (16 MFMAs each)!
        if (warp == 0) {
            // x0 = M00 * d0
            acc x0;
            product_f32<16, false, true>(x0, s.diag_inv[0], s.delta, 0, 0);
            store_f32(s.solved, x0, 0, 0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            // r1 = d1 - A10 * x0;  x1 = M11 * r1
            acc r1;
            product_f32<16, false, true>(r1, s.lower[1], s.solved, 0, 0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                r1.x[i] = s.delta.data[s.delta.index(16 + acc::get_i(i), acc::get_j(i))] - r1.x[i];
            }
            store_f32(s.rhs, r1, 0, 0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            acc x1;
            product_f32<16, false, true>(x1, s.diag_inv[1], s.rhs, 0, 0);
            store_f32(s.solved, x1, 16, 0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            // r2 = d2 - A20 * x0 - A21 * x1;  x2 = M22 * r2
            acc r2;
            block_mul_16x16_f32(r2, s.lower[3], 0, 0, s.solved, 0,  0);
            block_mul_16x16_f32(r2, s.lower[4], 0, 0, s.solved, 16, 0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                r2.x[i] = s.delta.data[s.delta.index(32 + acc::get_i(i), acc::get_j(i))] - r2.x[i];
            }
            store_f32(s.rhs, r2, 0, 0);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            acc x2;
            product_f32<16, false, true>(x2, s.diag_inv[2], s.rhs, 0, 0);
            store_f32(s.solved, x2, 32, 0);
        } else {
            const int c = (warp - 1) * 16;
            acc x;
            product_f32<D, false, false>(x, s.q, s.k, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   m  = acc::get_i(i), cc = c + acc::get_j(i);
                const int   rr = 3 * m + 2;
                const float v  = (rr < valid && cc <= rr) ? x.x[i] * s.exp_diff[m * 17 + (cc / 3)] : 0.f;
                s.p.store(m, cc, v);
            }
        }
        __syncthreads(); // Barrier 4

        // Phase 3: Warp 3 emits out = base_output + P * solved (1 tile!) WHILE Warps 0..2 scale solved -> delta
        const int last_m = valid / 3 - 1;
        if (warp == 3) {
            acc x;
            product_f32<48, false, true>(x, s.p, s.solved, 0, 0);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int m = acc::get_i(i);
                const int v = acc::get_j(i);
                const int t = 3 * m;
                if (t + 2 < valid) {
                    out[(t0 + t + 0) * a.H * S_V + v] = 0.f;
                    out[(t0 + t + 1) * a.H * S_V + v] = 0.f;
                    out[(t0 + t + 2) * a.H * S_V + v] = base_output.x[i] + x.x[i];
                }
            }
        } else {
            const int local_tid = warp * warp_size + lane;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int   i   = local_tid + it * (3 * warp_size);
                const int   t   = i / V;
                const int   v   = i % V;
                const float val = s.solved.data[s.solved.index(t, v)];
                s.delta.store(t, v, val * s.exp_diff[last_m * 17 + (t / 3)]);
            }
        }
        __syncthreads(); // Barrier 5

        // Phase 4: State update S = decay * S + K^T * delta
        const float decay = s.exp_p[last_m];
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r  = ti * 16;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product_f32<48, true, true>(state[j], s.k, s.delta, r, 0);
        }
        __syncthreads(); // Barrier 6
    }

#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r  = ti * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_MFMA_AVAILABLE)
}

template <typename T, int C, int V, int BLOCKS, int S_V>
static bool init_cdna1(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared_f32<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single_cdna1<T, C, V, BLOCKS, S_V>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared_f32<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

template <typename T, int BLOCKS, int S_V>
static bool init_cdna1_r3(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared_f32_r3) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single_cdna1_f32_r3<T, BLOCKS, S_V>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared_f32_r3));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}
#endif // defined(GGML_USE_HIP)

template <typename T, int C, int V, int BLOCKS = 1, int S_V = D>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS, S_V>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head,
    sv64_c32_v16,
    sv64_c16_v32,
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    const bool heads_ok = GGML_CUDA_CC_IS_CDNA(info.cc)
        ? (a.H_k > 0 && a.H > 0 && a.H % a.H_k == 0)
        : (a.H_k == 16 && (a.H == 16 || a.H == 32 || a.H == 48 || a.H == 64));
#else
    const bool heads_ok = a.H_k == 16 && (a.H == 16 || a.H == 32 || a.H == 48 || a.H == 64);
#endif
    if (!a.eligible || !heads_ok || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.S_v != 128 || a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        if (a.S_v == 64) {
            static const bool sv64_en = [] {
                const char * e = getenv("GGML_CUDA_GDN_MMA_SV64");
                return !e || atoi(e) != 0;
            }();
            if (!sv64_en) {
                return gdn_path::ar;
            }
            if (a.H * a.n_seqs * 2 <= 40) {
                if (init<T, 32, 16, 1, 64>(device)) {
                    return gdn_path::sv64_c32_v16;
                }
            }
            return init<T, 16, 32, 1, 64>(device) ? gdn_path::sv64_c16_v32 : gdn_path::ar;
        }
        if (a.S_v != 128) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        if (blocks < 32) {
            return gdn_path::ar;
        }
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    if (a.S_v != 128) {
        return gdn_path::ar;
    }
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const auto & dev_info = ggml_cuda_info().devices[device];
    const int warp_size = dev_info.warp_size;
    if (GGML_CUDA_CC_IS_CDNA1(dev_info.cc)) {
        static const int cdna1_mode = [] {
            if (const char * f32 = getenv("GGML_CUDA_GDN_F32"); f32 && atoi(f32) == 0) {
                GGML_LOG_INFO("gdn_mma: CDNA1 using legacy BF16 hi/lo MFMA\n");
                return 0;
            }
            if (const char * r3 = getenv("GGML_CUDA_GDN_R3"); r3 && atoi(r3) == 0) {
                GGML_LOG_INFO("gdn_mma: CDNA1 using native FP32 MFMA C=32 (r3 disabled)\n");
                return 1;
            }
            GGML_LOG_INFO("gdn_mma: CDNA1 using native FP32 MFMA (r=3 sparse-Q C=48 + block-tri inv)\n");
            return 2;
        }();
        if (cdna1_mode >= 2 && a.r_sparse == 3 && a.S_v == 64 && a.n_tokens % 3 == 0 &&
                init_cdna1_r3<T, 1, 64>(device)) {
            gdn_single_cdna1_f32_r3<T, 1, 64><<<a.H * a.n_seqs * 4, dim3(warp_size, 4), sizeof(shared_f32_r3), stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (cdna1_mode >= 1) {
            if (path == gdn_path::sv64_c32_v16 && init_cdna1<T, 32, 16, 1, 64>(device)) {
                gdn_single_cdna1<T, 32, 16, 1, 64><<<a.H * a.n_seqs * 4, dim3(warp_size, 4), sizeof(shared_f32<32, 16>), stream>>>(a);
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
            if (path == gdn_path::sv64_c16_v32 && init_cdna1<T, 16, 32, 1, 64>(device)) {
                gdn_single_cdna1<T, 16, 32, 1, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 4), sizeof(shared_f32<16, 32>), stream>>>(a);
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
        }
    }
    if (path == gdn_path::sv64_c32_v16) {
        gdn_single<T, 32, 16, 1, 64><<<a.H * a.n_seqs * 4, dim3(warp_size, 256 / warp_size), sizeof(shared<32, 16>), stream>>>(a);
    } else if (path == gdn_path::sv64_c16_v32) {
        gdn_single<T, 16, 32, 1, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
    }
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
