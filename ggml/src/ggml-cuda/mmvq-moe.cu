#include "mmvq-moe.cuh"
#include "unary.cuh"

#include <cstdlib>
#include <type_traits>

// Few-token MUL_MAT_ID (MoE decode and the MTP verify batch) for gfx908, tolerance class.
//
// mul_mat_vec_q_moe runs one warp per (token, expert slot) through vec_dot_*_q8_1: every 2-int weight fragment is
// re-unpacked (nibbles, 6-bit scales, fp16 scales) and re-scaled in float for every token, ~100 VALU instructions per
// (row, token) for ~10 dp4a of real work, and every token re-reads its experts. At 3 tokens the kernel is VALU/latency
// bound (~49% VALU busy, ~640 GB/s) rather than bandwidth bound.
//
// Here a lane owns whole quant blocks of a row (Q4_K/Q5_K: a 64-weight sub-block pair, 16-byte loads of header and
// quants; Q6_K: a 128-weight half superblock; Q5_1: one 32-weight block), unpacks them once, and applies them to every
// token routed to that expert: per token only the dp4a chain and two FMAs per 32 weights remain. Each 32-weight block
// (Q6_K: 16-weight group) is scaled after its integer dot product, so the summation order differs from the reference
// mmvq (tolerance class, KL-gated); the Q4_K min term uses d8*sum(q8) from the exact integer sum as the reference does,
// Q5_1 uses ds.y as its reference does. The batch's routing is read with one load + ballot: the first
// (token, slot) pair that selects an expert computes it for all later tokens, the other pairs exit, so each distinct
// expert is read once. GGML_MOE_V2=0 disables the path; GGML_MOE_DEDUP_STATS=1 counts distinct experts.

static constexpr int moe_warp_size = 64;

// routing of the whole batch in one load (lane l = token*n_used + slot < 64) and one ballot for "selects expert e":
// returns false if an earlier token already selects e (that pair's block does the work), else fills sl[t] with the
// slot of e in token t's routing (-1 if token t does not use it)
template <int NTMAX>
static __device__ __forceinline__ bool moe_route(const int32_t * __restrict__ ids, const int n_used, const int ncols_dst,
        const int ids_stride, int & e, int (&sl)[NTMAX]) {
    const int lane = threadIdx.x;
    const int tok  = blockIdx.y / n_used;
    int idv = -1;
    if (lane < n_used*ncols_dst) {
        const int lt = lane / n_used;
        idv = ids[lane - lt*n_used + lt*ids_stride];
    }
    e = __builtin_amdgcn_readlane(idv, blockIdx.y);
    const uint64_t m = __ballot(idv == e);
    if (m & ((uint64_t{1} << (tok*n_used)) - 1)) {
        return false;
    }
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        const uint64_t mt = t < ncols_dst ? (m >> (t*n_used)) & ((uint64_t{1} << n_used) - 1) : 0;
        sl[t] = (t >= tok && mt) ? __builtin_ctzll(mt) : -1;
    }
    return true;
}

static __device__ __forceinline__ void moe_count(unsigned int * stats, const int n_used, const int ncols_dst) {
    if (stats && blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        // [0] distinct experts, [1] (token, slot) pairs, [2 + ncols_dst - 1] calls per batch size (1..8)
        atomicAdd(&stats[0], 1u);
        if (blockIdx.y == 0) {
            atomicAdd(&stats[1], (unsigned int) (n_used*ncols_dst));
            atomicAdd(&stats[2 + ncols_dst - 1], 1u);
        }
    }
}

// the activations (q8_1 rows) of every token routed to e, staged in shared memory: one cooperative copy. With S8, also
// each block's d8*sum(q8) in fp32 from the exact integer sum (the reference Q4_K dot product does not use the fp16 ds.y);
// with NS = 2 instead 32*d8*sum(q8) of each 16-value half (Q6_K: quants are applied unsigned, the -32 offset as this term)
template <int NTMAX, int NI, bool S8 = false, int NBY = 1, int NS = 1>
static __device__ __forceinline__ void moe_stage_y(int (&y_sh)[NTMAX][NI], const void * __restrict__ vy, const int (&sl)[NTMAX],
        const int nchannels_y, const int stride_channel_y, const int stride_col_y, float (*s8_sh)[NBY*NS] = nullptr) {
    const int nthreads = blockDim.x*blockDim.y;
    const int tid      = threadIdx.y*blockDim.x + threadIdx.x;
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        if (sl[t] < 0) {
            continue;
        }
        const int * ysrc = (const int *) ((const block_q8_1 *) vy + (sl[t] % nchannels_y)*stride_channel_y + t*stride_col_y);
        for (int idx = tid; idx < NI; idx += nthreads) {
            y_sh[t][idx] = ysrc[idx];
        }
        if constexpr (S8) {
            for (int ib = tid; ib < NBY; ib += nthreads) {
                const block_q8_1 * b = (const block_q8_1 *) ysrc + ib;
                const int * q = (const int *) b->qs;
                if constexpr (NS == 1) {
                    int sum = 0;
#pragma unroll
                    for (int k = 0; k < QK8_1/4; ++k) {
                        sum = ggml_cuda_dp4a(0x01010101, q[k], sum);
                    }
                    s8_sh[t][ib] = __low2float(b->ds) * sum;
                } else {
                    int s0 = 0, s1 = 0;
#pragma unroll
                    for (int k = 0; k < QK8_1/8; ++k) {
                        s0 = ggml_cuda_dp4a(0x01010101, q[k],             s0);
                        s1 = ggml_cuda_dp4a(0x01010101, q[k + QK8_1/8], s1);
                    }
                    s8_sh[t][2*ib]     = 32.0f*__low2float(b->ds) * s0;
                    s8_sh[t][2*ib + 1] = 32.0f*__low2float(b->ds) * s1;
                }
            }
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------------------
// Q4_K (gate/up, optionally both with SWIGLU): 8 lanes per row, a wave covers 8 rows, a lane owns pairs p = l8 + 8k of
// the row (pair = 32 qs bytes = sub-blocks 2(p%4), 2(p%4)+1 of superblock p/4). NSB superblocks per row, NSB even.
struct moe_q4K_pair {
    static constexpr int IPS = 4; // items (lane work units) per superblock
    static constexpr int NS8 = 1; // staged activation sums per q8_1 block (moe_stage_y)
    int   q[8];                 // 32 qs bytes
    float dsc_lo, dsc_hi;       // d*sc
    float dmm_lo, dmm_hi;       // dmin*m
};

static __device__ __forceinline__ void moe_q4K_load(const block_q4_K * __restrict__ b, const int pp, moe_q4K_pair & w) {
    const int4 h  = *((const int4 *) b);                        // d, dmin, scales[12]
    const int4 q0 = *((const int4 *) (b->qs + 32*pp));
    const int4 q1 = *((const int4 *) (b->qs + 32*pp + 16));
    w.q[0] = q0.x; w.q[1] = q0.y; w.q[2] = q0.z; w.q[3] = q0.w;
    w.q[4] = q1.x; w.q[5] = q1.y; w.q[6] = q1.z; w.q[7] = q1.w;

    const float2 dm = __half22float2(*((const half2 *) &h.x));
    const int s03 = h.y, s47 = h.z, s811 = h.w;               // scales[0..3], [4..7], [8..11]
    const int j0 = 2*pp;                                        // get_scale_min_k4 for j0 and j0 + 1
    int sc[2], mn[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int j = j0 + s;
        if (j < 4) {
            sc[s] = (s03 >> (8*j)) & 63;
            mn[s] = (s47 >> (8*j)) & 63;
        } else {
            const int b8  = (s811 >> (8*(j - 4))) & 0xFF;       // scales[j + 4]
            const int bm4 = (s03  >> (8*(j - 4))) & 0xFF;       // scales[j - 4]
            const int b0  = (s47  >> (8*(j - 4))) & 0xFF;       // scales[j]
            sc[s] = (b8 & 0xF) | ((bm4 >> 6) << 4);
            mn[s] = (b8 >>  4) | ((b0  >> 6) << 4);
        }
    }
    w.dsc_lo = dm.x*sc[0];
    w.dsc_hi = dm.x*sc[1];
    w.dmm_lo = dm.y*mn[0];
    w.dmm_hi = dm.y*mn[1];
}

static __device__ __forceinline__ float moe_q4K_dot(const moe_q4K_pair & w, const block_q8_1 * __restrict__ ylo, const float * s8) {
    const block_q8_1 * yhi = ylo + 1;
    const int * ul = (const int *) ylo->qs;
    const int * uh = (const int *) yhi->qs;
    int dl = 0, dh = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dl = ggml_cuda_dp4a( w.q[k]       & 0x0F0F0F0F, ul[k], dl);
        dh = ggml_cuda_dp4a((w.q[k] >> 4) & 0x0F0F0F0F, uh[k], dh);
    }
    const float d8l = __low2float(ylo->ds);
    const float d8h = __low2float(yhi->ds);
    return (w.dsc_lo*d8l*dl - w.dmm_lo*s8[0]) + (w.dsc_hi*d8h*dh - w.dmm_hi*s8[1]);
}

// Q5_K (GLM-5.3-Flash down): the Q4_K layout plus qh[32], the 5th bit of every weight; pair pp takes bit 2pp (low
// sub-block) and 2pp+1 (high) of qh[l] for element l, as dequantize_row_q5_K. Quants are unpacked to 5-bit bytes once.
struct moe_q5K_pair {
    static constexpr int IPS = 4;
    static constexpr int NS8 = 1;
    int   lo[8], hi[8];         // 32 + 32 5-bit quants as bytes
    float dsc_lo, dsc_hi;       // d*sc
    float dmm_lo, dmm_hi;       // dmin*m
};

static __device__ __forceinline__ void moe_q5K_load(const block_q5_K * __restrict__ b, const int pp, moe_q5K_pair & w) {
    const int4 h   = *((const int4 *) b);                       // d, dmin, scales[12]
    const int4 qh0 = *((const int4 *) (b->qh));
    const int4 qh1 = *((const int4 *) (b->qh + 16));
    const int4 q0  = *((const int4 *) (b->qs + 32*pp));
    const int4 q1  = *((const int4 *) (b->qs + 32*pp + 16));
    const int q[8]  = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
    const int qh[8] = { qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w };
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        w.lo[k] = ( q[k]       & 0x0F0F0F0F) | (((qh[k] >> (2*pp))     & 0x01010101) << 4);
        w.hi[k] = ((q[k] >> 4) & 0x0F0F0F0F) | (((qh[k] >> (2*pp + 1)) & 0x01010101) << 4);
    }

    const float2 dm = __half22float2(*((const half2 *) &h.x));
    const int s03 = h.y, s47 = h.z, s811 = h.w;
    const int j0 = 2*pp;
    int sc[2], mn[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int j = j0 + s;
        if (j < 4) {
            sc[s] = (s03 >> (8*j)) & 63;
            mn[s] = (s47 >> (8*j)) & 63;
        } else {
            const int b8  = (s811 >> (8*(j - 4))) & 0xFF;
            const int bm4 = (s03  >> (8*(j - 4))) & 0xFF;
            const int b0  = (s47  >> (8*(j - 4))) & 0xFF;
            sc[s] = (b8 & 0xF) | ((bm4 >> 6) << 4);
            mn[s] = (b8 >>  4) | ((b0  >> 6) << 4);
        }
    }
    w.dsc_lo = dm.x*sc[0];
    w.dsc_hi = dm.x*sc[1];
    w.dmm_lo = dm.y*mn[0];
    w.dmm_hi = dm.y*mn[1];
}

static __device__ __forceinline__ float moe_q5K_dot(const moe_q5K_pair & w, const block_q8_1 * __restrict__ ylo, const float * s8) {
    const block_q8_1 * yhi = ylo + 1;
    const int * ul = (const int *) ylo->qs;
    const int * uh = (const int *) yhi->qs;
    int dl = 0, dh = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dl = ggml_cuda_dp4a(w.lo[k], ul[k], dl);
        dh = ggml_cuda_dp4a(w.hi[k], uh[k], dh);
    }
    const float d8l = __low2float(ylo->ds);
    const float d8h = __low2float(yhi->ds);
    return (w.dsc_lo*d8l*dl - w.dmm_lo*s8[0]) + (w.dsc_hi*d8h*dh - w.dmm_hi*s8[1]);
}

// Q6_K (GLM-5.3-Flash XL+ down, K = 2048, and up/gate, K = 4096): a lane owns half h of a superblock (128 weights,
// sub-blocks 4h..4h+3), the unit dequantize_row_q6_K works in: ql[64h..64h+63], qh[32h..32h+31], scales[8h..8h+7].
// Sub-block 4h + j takes the low (j < 2) or high nibbles of ql[64h + 32(j%2) + l] and the 2 bits of qh[32h + l] at 2j.
// Quants are unpacked once to unsigned 6-bit bytes and scales folded into d*sc; the -32 offset is applied per 16-weight
// group as 32*d8*sum(q8) staged with the activations (a packed signed-byte subtract is a per-byte loop on gfx908).
// (Lanes owning 64-weight pairs as Q4_K/Q5_K do would both read the whole 64-byte ql half: 1.5x the load bytes.)
// block_q6_K is 210 bytes, so every other block is only 2-byte aligned; unaligned 16-byte loads cost ~25 % of the
// kernel, so the quants are loaded from the dword boundary below with one extra dword and shifted into place (alignbyte).
struct moe_q6K_half {
    static constexpr int IPS = 2;
    static constexpr int NS8 = 2;
    int   ql_a[8];              // packed low nibbles for sub-blocks 0, 2 (27 VGPRs vs 40 unpacked -> stays <= 128 VGPRs)
    int   ql_b[8];              // packed low nibbles for sub-blocks 1, 3
    int   qh[8];                // packed high 2-bit pairs for sub-blocks 0..3
    int2  sc;                   // 8 signed 8-bit sub-block scales
    float d;                    // superblock scale
};

// N dwords from a 2-byte aligned address: N + 1 dword-aligned loads (N % 4 == 0: 16-byte vectors at dword alignment)
// shifted by the address' byte offset. Preserve addrspace(1) provenance via p - sh so gfx908 emits global_load
// (flat_load increments lgkmcnt and stalls HBM prefetch at every LDS wait).
template <int N>
static __device__ __forceinline__ void moe_load_a2(const uint8_t * p, int (&out)[N]) {
    const int   sh = (int) ((uintptr_t) p & 3);
    const int * q  = (const int *) (p - sh);
    int raw[N + 1];
#pragma unroll
    for (int i = 0; i < N/4; ++i) {
        const int4 v = *((const int4 *) (q + 4*i));
        raw[4*i] = v.x; raw[4*i + 1] = v.y; raw[4*i + 2] = v.z; raw[4*i + 3] = v.w;
    }
    raw[N] = q[N];
#pragma unroll
    for (int k = 0; k < N; ++k) {
        out[k] = __builtin_amdgcn_alignbyte(raw[k + 1], raw[k], sh);
    }
}

static __device__ __forceinline__ void moe_q6K_load(const block_q6_K * __restrict__ b, const int h, moe_q6K_half & w) {
    moe_load_a2<8>(b->ql + 64*h,      w.ql_a);
    moe_load_a2<8>(b->ql + 64*h + 32, w.ql_b);
    moe_load_a2<8>(b->qh + 32*h,      w.qh);
    // scales[8h..8h+7] as 2-byte loads (an extra dword could run past the tensor's last block)
    const uint16_t * s2 = (const uint16_t *) (b->scales + 8*h);
    w.sc = make_int2((int) (s2[0] | ((uint32_t) s2[1] << 16)), (int) (s2[2] | ((uint32_t) s2[3] << 16)));
    w.d  = __half2float(b->d);
}

// y: the 4 q8_1 blocks of the half; s16: their 8 staged 32*d8*sum(q8) terms
static __device__ __forceinline__ float moe_q6K_dot(const moe_q6K_half & w, const block_q8_1 * __restrict__ y, const float * s16) {
    float r = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int * ql    = (j & 1) ? w.ql_b : w.ql_a;
        const int   ql_sh = (j & 2) ? 4 : 0;
        const int   qh_sh = 2 * j;
        const int * u = (const int *) y[j].qs;
        int d0 = 0, d1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q0 = ((ql[k]     >> ql_sh) & 0x0F0F0F0F) | (((w.qh[k]     >> qh_sh) & 0x03030303) << 4);
            const int q1 = ((ql[k + 4] >> ql_sh) & 0x0F0F0F0F) | (((w.qh[k + 4] >> qh_sh) & 0x03030303) << 4);
            d0 = ggml_cuda_dp4a(q0, u[k],     d0);
            d1 = ggml_cuda_dp4a(q1, u[k + 4], d1);
        }
        const int   sc_word = (j < 2) ? w.sc.x : w.sc.y;
        const int   sc_sh   = 16 * (j & 1);
        const float dsc0    = w.d * (float) (int8_t) (sc_word >> sc_sh);
        const float dsc1    = w.d * (float) (int8_t) (sc_word >> (sc_sh + 8));
        const float d8 = __low2float(y[j].ds);
        r += dsc0 * (d8 * d0 - s16[2*j]) + dsc1 * (d8 * d1 - s16[2*j + 1]);
    }
    return r;
}

// overloads so one kernel body serves the three K-quants
static __device__ __forceinline__ void  moe_kq_load(const block_q4_K * b, const int pp, moe_q4K_pair & w) { moe_q4K_load(b, pp, w); }
static __device__ __forceinline__ void  moe_kq_load(const block_q5_K * b, const int pp, moe_q5K_pair & w) { moe_q5K_load(b, pp, w); }
static __device__ __forceinline__ void  moe_kq_load(const block_q6_K * b, const int h,  moe_q6K_half & w) { moe_q6K_load(b, h, w); }
static __device__ __forceinline__ float moe_kq_dot(const moe_q4K_pair & w, const block_q8_1 * y, const float * s8) { return moe_q4K_dot(w, y, s8); }
static __device__ __forceinline__ float moe_kq_dot(const moe_q5K_pair & w, const block_q8_1 * y, const float * s8) { return moe_q5K_dot(w, y, s8); }
static __device__ __forceinline__ float moe_kq_dot(const moe_q6K_half & w, const block_q8_1 * y, const float * s8) { return moe_q6K_dot(w, y, s8); }

// q8_1 of a GLU output chunk of 32 rows (fuse-moe F): the arithmetic of quantize_q8_1 with element iqs in lane iqs of a
// 32-lane group (the same xor butterflies, so the same bytes the down projection's quantize launch would write)
static __device__ __forceinline__ void moe_quantize_q8_1_32(const float xi, block_q8_1 * __restrict__ yb, const int iqs) {
    float amax = fabsf(xi);
    float sum  = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    yb->qs[iqs] = q;
    if (iqs == 0) {
        yb->ds = make_half2(d, sum);
    }
}

// Q8 (fuse-moe F, GLU only): also write the q8_1 of the GLU output to q8_out (layout of the down GEMV's src1 [nrows, n_used,
// tokens], contiguous): the block's rows are staged in shared memory and quantized 32 at a time after the block is done.
template <int NSB, int NW, int RG, int NTMAX, bool GLU, typename block_t = block_q4_K, typename pair_t = moe_q4K_pair, bool Q8 = false>
static __global__ void __launch_bounds__(NW*moe_warp_size, 1) mmvq_moe_q4K(
        const void * __restrict__ vx, const void * __restrict__ vgate, const void * __restrict__ vy,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int stride_row_x, const int stride_channel_x,
        const int stride_col_y, const int stride_channel_y, const int nchannels_y,
        const int stride_col_dst, const int stride_channel_dst,
        const int n_used, const int ncols_dst, const int ids_stride, unsigned int * __restrict__ stats,
        const bool glu_clamp, const float glu_limit, block_q8_1 * __restrict__ q8_out = nullptr) {
    constexpr int IPS = pair_t::IPS;                        // items per superblock: 4 pairs (Q4_K/Q5_K), 2 halves (Q6_K)
    constexpr int QPI = (QK_K/QK8_1)/IPS;                   // q8_1 blocks per item
    static_assert((NSB*IPS) % 8 == 0, "8 lanes per row need a multiple of 8 items per row");
    constexpr int NP  = NSB*IPS/8;                          // items per lane and row
    constexpr int NBY = NSB*(QK_K/QK8_1);
    constexpr int NI  = NBY*(int) (sizeof(block_q8_1)/sizeof(int));
    __shared__ int   y_sh[NTMAX][NI];
    constexpr int NS  = pair_t::NS8;                        // staged sums per q8_1 block
    __shared__ float s8_sh[NTMAX][NBY*NS];
    constexpr int BR = 8*RG*NW;                             // rows per block
    constexpr bool Q8E = Q8 && GLU && BR % QK8_1 == 0;      // instantiated for every config, used where whole chunks fit
    __shared__ float glu_sh[Q8E ? NTMAX : 1][Q8E ? BR : 1];

    int e;
    int sl[NTMAX];
    if (!moe_route<NTMAX>(ids, n_used, ncols_dst, ids_stride, e, sl)) {
        return;
    }
    moe_count(stats, n_used, ncols_dst);

    // the wave does RG groups of 8 rows; its work items i = g*NP + k (group g, pair k) are streamed with a
    // one-item register prefetch so the loads of item i+1 are in flight while item i is applied to every token
    const int lane = threadIdx.x;
    const int l8   = lane % 8;
    const int row_base = (blockIdx.x*NW + threadIdx.y)*(8*RG) + lane/8;
    const block_t * bx = (const block_t *) vx    + e*stride_channel_x;
    const block_t * bg = (const block_t *) vgate + e*stride_channel_x;

    auto load_item = [&](const int i, pair_t & wu, pair_t & wg) {
        const int row = row_base + (i / NP)*8;
        const int p   = l8 + 8*(i % NP);
        if (row < nrows) {
            moe_kq_load(bx + row*stride_row_x + p/IPS, p%IPS, wu);
            if constexpr (GLU) {
                moe_kq_load(bg + row*stride_row_x + p/IPS, p%IPS, wg);
            }
        }
    };

    pair_t cu, cg, nu, ng;
    load_item(0, cu, cg);
    moe_stage_y<NTMAX, NI, true, NBY, NS>(y_sh, vy, sl, nchannels_y, stride_channel_y, stride_col_y, s8_sh);

    float acc[NTMAX], accg[NTMAX];
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        acc[t]  = 0.0f;
        accg[t] = 0.0f;
    }
#pragma unroll 1
    for (int i = 0; i < RG*NP; ++i) {
        if (i + 1 < RG*NP) {
            load_item(i + 1, nu, ng);
        }
        const int k = i % NP;
        const int p = l8 + 8*k;
#pragma unroll
        for (int t = 0; t < NTMAX; ++t) {
            if (sl[t] < 0) {
                continue;
            }
            const int ib = (p/IPS)*(QK_K/QK8_1) + QPI*(p%IPS);
            const block_q8_1 * ylo = (const block_q8_1 *) y_sh[t] + ib;
            acc[t] += moe_kq_dot(cu, ylo, &s8_sh[t][NS*ib]);
            if constexpr (GLU) {
                accg[t] += moe_kq_dot(cg, ylo, &s8_sh[t][NS*ib]);
            }
        }
        if (k == NP - 1) {
            // group done: sum the 8 lanes of each row and write
            const int row = row_base + (i / NP)*8;
#pragma unroll
            for (int t = 0; t < NTMAX; ++t) {
                if (sl[t] < 0) {
                    continue;
                }
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    acc[t] += __shfl_xor_sync(0xffffffff, acc[t], off, moe_warp_size);
                    if constexpr (GLU) {
                        accg[t] += __shfl_xor_sync(0xffffffff, accg[t], off, moe_warp_size);
                    }
                }
                if (l8 == 0 && row < nrows) {
                    float r = acc[t];
                    if constexpr (GLU) {
                        // GGML_GLU_OP_SWIGLU, or GGML_GLU_OP_SWIGLU_CLAMP (GLM-5.3-Flash) as mul_mat_vec_q_moe applies it
                        r = glu_clamp ? ggml_cuda_op_swiglu_clamp_single(accg[t], r, glu_limit) : r*ggml_cuda_op_silu_single(accg[t]);
                    }
                    dst[sl[t]*stride_channel_dst + t*stride_col_dst + row] = r;
                    if constexpr (Q8E) {
                        glu_sh[t][row - blockIdx.x*BR] = r;
                    }
                }
                acc[t]  = 0.0f;
                accg[t] = 0.0f;
            }
        }
        cu = nu;
        cg = ng;
    }
    if constexpr (Q8E) {
        // host guarantees nrows % BR == 0, so every staged row is valid
        __syncthreads();
        constexpr int NCH = BR/QK8_1;
        const int hw  = threadIdx.y*2 + lane/QK8_1;        // half-wave: one 32-row chunk at a time
        const int iqs = lane % QK8_1;
        for (int pc = hw; pc < NTMAX*NCH; pc += 2*NW) {
            const int t  = pc / NCH;
            const int ch = pc % NCH;
            if (sl[t] < 0) {
                continue;
            }
            const int64_t i_cont = ((int64_t) t*n_used + sl[t])*nrows + blockIdx.x*BR + ch*QK8_1;
            moe_quantize_q8_1_32(glu_sh[t][ch*QK8_1 + iqs], q8_out + i_cont/QK8_1, iqs);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Q5_1 (down): 4 lanes per row, a wave covers 16 rows, a lane owns blocks b = l4 + 4k (NB blocks per row, NB % 4 == 0).
struct moe_q51_blk {
    int   v[8];   // 5-bit quants as bytes: v[0..3] = elements 0..15, v[4..7] = elements 16..31
    float d, m;
};

static __device__ __forceinline__ void moe_q51_load(const block_q5_1 * __restrict__ b, moe_q51_blk & w) {
    const int2 a  = *((const int2 *) b);                 // dm, qh
    const int2 q0 = *((const int2 *) b->qs);
    const int2 q1 = *((const int2 *) (b->qs + 8));
    const float2 dm = __half22float2(*((const half2 *) &a.x));
    w.d = dm.x;
    w.m = dm.y;
    const int qs[4] = { q0.x, q0.y, q1.x, q1.y };
    const int qh = a.y;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int vh = qh >> (4*k);
        int lo = (qs[k] >> 0) & 0x0F0F0F0F;
        lo |= (vh <<  4) & 0x00000010;
        lo |= (vh << 11) & 0x00001000;
        lo |= (vh << 18) & 0x00100000;
        lo |= (vh << 25) & 0x10000000;
        int hi = (qs[k] >> 4) & 0x0F0F0F0F;
        hi |= (vh >> 12) & 0x00000010;
        hi |= (vh >>  5) & 0x00001000;
        hi |= (vh <<  2) & 0x00100000;
        hi |= (vh <<  9) & 0x10000000;
        w.v[k]     = lo;
        w.v[k + 4] = hi;
    }
}

static __device__ __forceinline__ float moe_q51_dot(const moe_q51_blk & w, const block_q8_1 * __restrict__ yb) {
    const int * u = (const int *) yb->qs;
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s = ggml_cuda_dp4a(w.v[k], u[k], s);
    }
    const float2 ds = __half22float2(yb->ds);
    return w.d*ds.x*s + w.m*ds.y;
}

template <int NB, int NW, int RG, int NTMAX>
static __global__ void __launch_bounds__(NW*moe_warp_size, 1) mmvq_moe_q51(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int nrows, const int stride_row_x, const int stride_channel_x,
        const int stride_col_y, const int stride_channel_y, const int nchannels_y,
        const int stride_col_dst, const int stride_channel_dst,
        const int n_used, const int ncols_dst, const int ids_stride, unsigned int * __restrict__ stats) {
    static_assert(NB % 4 == 0, "4 lanes per row");
    constexpr int NK = NB/4;
    constexpr int NI = NB*(int) (sizeof(block_q8_1)/sizeof(int));
    __shared__ int y_sh[NTMAX][NI];

    int e;
    int sl[NTMAX];
    if (!moe_route<NTMAX>(ids, n_used, ncols_dst, ids_stride, e, sl)) {
        return;
    }
    moe_count(stats, n_used, ncols_dst);

    // RG groups of 16 rows per wave, items i = g*NK + k streamed with a one-item prefetch (see mmvq_moe_q4K)
    const int lane = threadIdx.x;
    const int l4   = lane % 4;
    const int row_base = (blockIdx.x*NW + threadIdx.y)*(16*RG) + lane/4;
    const block_q5_1 * bx = (const block_q5_1 *) vx + e*stride_channel_x;

    auto load_item = [&](const int i, moe_q51_blk & w) {
        const int row = row_base + (i / NK)*16;
        if (row < nrows) {
            moe_q51_load(bx + row*stride_row_x + l4 + 4*(i % NK), w);
        }
    };

    moe_q51_blk cw, nw;
    load_item(0, cw);
    moe_stage_y<NTMAX, NI>(y_sh, vy, sl, nchannels_y, stride_channel_y, stride_col_y);

    float acc[NTMAX];
#pragma unroll
    for (int t = 0; t < NTMAX; ++t) {
        acc[t] = 0.0f;
    }
#pragma unroll 1
    for (int i = 0; i < RG*NK; ++i) {
        if (i + 1 < RG*NK) {
            load_item(i + 1, nw);
        }
        const int k = i % NK;
#pragma unroll
        for (int t = 0; t < NTMAX; ++t) {
            if (sl[t] >= 0) {
                acc[t] += moe_q51_dot(cw, (const block_q8_1 *) y_sh[t] + l4 + 4*k);
            }
        }
        if (k == NK - 1) {
            const int row = row_base + (i / NK)*16;
#pragma unroll
            for (int t = 0; t < NTMAX; ++t) {
                if (sl[t] < 0) {
                    continue;
                }
                acc[t] += __shfl_xor_sync(0xffffffff, acc[t], 1, moe_warp_size);
                acc[t] += __shfl_xor_sync(0xffffffff, acc[t], 2, moe_warp_size);
                if (l4 == 0 && row < nrows) {
                    dst[sl[t]*stride_channel_dst + t*stride_col_dst + row] = acc[t];
                }
                acc[t] = 0.0f;
            }
        }
        cw = nw;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_MOE_DEDUP_STATS=1: per-device counters (fixed device addresses, so HIP graphs keep working), printed at exit
static unsigned int * moe_dedup_stats(const int device) {
    static const bool on = getenv("GGML_MOE_DEDUP_STATS") && atoi(getenv("GGML_MOE_DEDUP_STATS")) != 0;
    static unsigned int * ptr[GGML_CUDA_MAX_DEVICES] = { nullptr };
    if (!on) {
        return nullptr;
    }
    if (!ptr[device]) {
        CUDA_CHECK(cudaMalloc((void **) &ptr[device], 12*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(ptr[device], 0, 12*sizeof(unsigned int)));
        static bool registered = false;
        if (!registered) {
            registered = true;
            atexit([] {
                for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
                    if (!ptr[d]) {
                        continue;
                    }
                    unsigned int h[12];
                    if (cudaSetDevice(d) != cudaSuccess || cudaMemcpy(h, ptr[d], sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        continue;
                    }
                    fprintf(stderr, "moe_dedup_stats dev %d: distinct %u / pairs %u (%.3f), calls by tokens 1..8: %u %u %u %u %u %u %u %u\n", d,
                        h[0], h[1], h[1] ? (double) h[0] / h[1] : 0.0, h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9]);
                }
            });
        }
    }
    return ptr[device];
}

bool ggml_cuda_mmvq_moe_dedup(
        ggml_type type, const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, int ncols_x, int nrows_x, int nchannels_y,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int ncols_dst, int n_used, int ids_stride, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    // host pass: the CDNA macro only exists in the device pass, so check the device here
    static const bool enabled = !getenv("GGML_MOE_V2") || atoi(getenv("GGML_MOE_V2")) != 0;
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    // n_used < 64: moe_route builds (1 << n_used) - 1 masks. A token must not list the same expert twice (top-k never
    // does): only its first slot of an expert would be written.
    if (!enabled || ncols_dst < 1 || ncols_dst > 8 || n_used < 1 || n_used >= 64 || n_used*ncols_dst > 64 || !GGML_CUDA_CC_IS_CDNA(cc)) {
        return false;
    }
    static const bool dbg = getenv("GGML_MOE_V2_DEBUG") && atoi(getenv("GGML_MOE_V2_DEBUG")) != 0;
    if (dbg) {
        static int n_logged = 0;
        if (n_logged < 12) {
            n_logged++;
            GGML_LOG_WARN("moe_v2: type %d K %d rows %d ncols_dst %d n_used %d x_bias %d gate_bias %d x_scale %d gate_scale %d gate %d glu_op %d\n",
                (int) type, ncols_x, nrows_x, ncols_dst, n_used, fusion.x_bias != nullptr, fusion.gate_bias != nullptr,
                fusion.x_scale != nullptr, fusion.gate_scale != nullptr, fusion.gate != nullptr, (int) fusion.glu_op);
        }
    }
    if (fusion.x_bias || fusion.gate_bias || fusion.x_scale || fusion.gate_scale) {
        return false;
    }
    const bool glu = fusion.gate != nullptr;
    if (glu && fusion.glu_op != GGML_GLU_OP_SWIGLU && fusion.glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }
    const bool  glu_clamp = glu && fusion.glu_op == GGML_GLU_OP_SWIGLU_CLAMP;
    const float glu_limit = fusion.glu_limit;
    unsigned int * stats = moe_dedup_stats(device);
    // fuse-moe F: the GLU output's q8_1 is written by the kernel when the host asked for it (q8_out), the output is the
    // contiguous [nrows, n_used, tokens] tensor the down GEMV quantizes, and a block covers whole 32-row chunks
    auto q8_ok = [&](const int rows_per_block) {
        return fusion.q8_out != nullptr && fusion.q8_done != nullptr && stride_channel_dst == nrows_x &&
            stride_col_dst == n_used*nrows_x && nrows_x % rows_per_block == 0 && rows_per_block % QK8_1 == 0;
    };
    // tuning: GGML_MOE_V2_Q4K = 10*NW + RG, GGML_MOE_V2_Q51 = 10*NW + RG (NW waves per block, RG row groups per wave)
    static const int cfg_q4k = getenv("GGML_MOE_V2_Q4K") ? atoi(getenv("GGML_MOE_V2_Q4K")) : 41;
    static const int cfg_q51 = getenv("GGML_MOE_V2_Q51") ? atoi(getenv("GGML_MOE_V2_Q51")) : 41;
    switch (type) {
        case GGML_TYPE_Q4_K: {
            // Qwen3.8-Flash-Next: K = 2560 (10 superblocks); GLM-5.3-Flash gate/up: K = 4096 (16); GLM-5.3-Flash down
            // in the rune Q4_K quant: K = 2048 (8, no GLU; it fell back to mul_mat_vec_q_moe before - tolerance class,
            // the dedup kernel scales each 32-weight block after its integer dot). GGML_MOE_V2_Q4K_DOWN=0 keeps the fallback.
            static const bool q4k_down_on = !getenv("GGML_MOE_V2_Q4K_DOWN") || atoi(getenv("GGML_MOE_V2_Q4K_DOWN")) != 0;
            const bool k2048 = ncols_x == 8*QK_K && !glu && q4k_down_on;
            if (ncols_x != 10*QK_K && ncols_x != 16*QK_K && !k2048) {
                return false;
            }
            auto launch = [&](auto nw_tag, auto rg_tag) {
                constexpr int NW = decltype(nw_tag)::value;
                constexpr int RG = decltype(rg_tag)::value;
                const dim3 block_dims(moe_warp_size, NW, 1);
                const dim3 block_nums((nrows_x + 8*RG*NW - 1) / (8*RG*NW), n_used*ncols_dst, 1);
                auto go = [&](auto nsb_tag, auto nt_tag) {
                    constexpr int NSB = decltype(nsb_tag)::value;
                    constexpr int NT  = decltype(nt_tag)::value;
                    if (glu && q8_ok(8*RG*NW)) {
                        mmvq_moe_q4K<NSB, NW, RG, NT, true, block_q4_K, moe_q4K_pair, true><<<block_nums, block_dims, 0, stream>>>(vx,
                            fusion.gate, vy, ids, dst,
                            nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                            stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, glu_clamp, glu_limit,
                            (block_q8_1 *) fusion.q8_out);
                        *fusion.q8_done = true;
                        ggml_cuda_fuse_moe_count('F');
                    } else if (glu) {
                        mmvq_moe_q4K<NSB, NW, RG, NT, true><<<block_nums, block_dims, 0, stream>>>(vx, fusion.gate, vy, ids, dst,
                            nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                            stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, glu_clamp, glu_limit);
                    } else {
                        mmvq_moe_q4K<NSB, NW, RG, NT, false><<<block_nums, block_dims, 0, stream>>>(vx, vx, vy, ids, dst,
                            nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                            stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, false, 0.0f);
                    }
                };
                // 1..4 tokens keep the 4-token instantiation; 5..8 (concurrent decode, 6 slots) take 8
                auto go_nt = [&](auto nsb_tag) {
                    if (ncols_dst <= 4) {
                        go(nsb_tag, std::integral_constant<int, 4>{});
                    } else {
                        go(nsb_tag, std::integral_constant<int, 8>{});
                    }
                };
                if (ncols_x == 16*QK_K) {
                    go_nt(std::integral_constant<int, 16>{});
                } else if (ncols_x == 8*QK_K) {
                    go_nt(std::integral_constant<int, 8>{});
                } else {
                    go_nt(std::integral_constant<int, 10>{});
                }
            };
            // 5..8 tokens stage ~41 KB of activations per block (K = 4096): one block per CU, so more waves per block
            // is the only way to add waves: 8 waves (default; GGML_MOE_V2_NT8_NW=4 for 4). Rows map to waves differently,
            // each row is still reduced by the same 8 lanes in the same order (bit-identical). rune GLM, 6 streams: 75.6 -> 79.9 t/s.
            // GGML_MOE_V2_Q4K applies to 5..8 tokens only with GGML_MOE_V2_NT8_NW=4.
            static const int nt8_nw = getenv("GGML_MOE_V2_NT8_NW") ? atoi(getenv("GGML_MOE_V2_NT8_NW")) : 8;
            // review sweep knobs (10*NW + RG): GGML_MOE_V2_NT8_GU / _NT8_DOWN for 5..8 tokens, GGML_MOE_V2_Q4K_DOWN_CFG
            // for the K = 2048 down projection at 1..4 tokens. Bit-identical per row (same 8 lanes, same order).
            static const int cfg_nt8_gu   = getenv("GGML_MOE_V2_NT8_GU")       ? atoi(getenv("GGML_MOE_V2_NT8_GU"))       : 0;
            static const int cfg_nt8_down = getenv("GGML_MOE_V2_NT8_DOWN")     ? atoi(getenv("GGML_MOE_V2_NT8_DOWN"))     : 0;
            static const int cfg_down4    = getenv("GGML_MOE_V2_Q4K_DOWN_CFG") ? atoi(getenv("GGML_MOE_V2_Q4K_DOWN_CFG")) : 0;
            int cfg_sweep = ncols_dst > 4 ? (ncols_x == 8*QK_K ? cfg_nt8_down : cfg_nt8_gu) : (ncols_x == 8*QK_K ? cfg_down4 : 0);
            // K = 2048 down at 5..8 tokens: 4 waves x 2 row groups (20 KB of staged activations: 3 blocks per CU, and
            // 8 items per lane keep the prefetch fed). MI100, 6 tokens all distinct: 300 -> 261 us (755 -> 868 GB/s),
            // 5 tokens -42 us, 8 tokens -71 us; bytes identical. GGML_MOE_V2_NT8_DOWN=81 restores 8 x 1.
            if (cfg_sweep == 0 && ncols_dst > 4 && ncols_x == 8*QK_K && nt8_nw == 8) {
                cfg_sweep = 42;
            }
            if (cfg_sweep != 0) {
                switch (cfg_sweep) {
                    case 21: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}); break;
                    case 22: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
                    case 24: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}); break;
                    case 41: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); break;
                    case 42: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); break;
                    case 44: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}); break;
                    case 82: launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}); break;
                    case 84: launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}); break;
                    default: launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}); break;
                }
                return true;
            }
            if (ncols_dst > 4 && nt8_nw == 8) {
                launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
                return true;
            }
            switch (cfg_q4k) {
                case 11: launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}); break;
                case 12: launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}); break;
                case 22: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
                case 41: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); break;
                case 42: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); break;
                default: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}); break;
            }
            return true;
        }
        case GGML_TYPE_Q5_K: {
            // GLM-5.3-Flash down: K = 2048 (8 superblocks), no GLU
            static const bool q5k_on = !getenv("GGML_MOE_V2_Q5K") || atoi(getenv("GGML_MOE_V2_Q5K")) != 0;
            if (!q5k_on || ncols_x != 8*QK_K || glu) {
                return false;
            }
            static const int nt8_nw5 = getenv("GGML_MOE_V2_NT8_NW") ? atoi(getenv("GGML_MOE_V2_NT8_NW")) : 8;
            if (ncols_dst > 4 && nt8_nw5 == 8) {
                constexpr int NW = 8, RG = 1;
                const dim3 block_dims(moe_warp_size, NW, 1);
                const dim3 block_nums((nrows_x + 8*RG*NW - 1) / (8*RG*NW), n_used*ncols_dst, 1);
                mmvq_moe_q4K<8, NW, RG, 8, false, block_q5_K, moe_q5K_pair><<<block_nums, block_dims, 0, stream>>>(vx, vx, vy, ids, dst,
                    nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                    stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, false, 0.0f);
                return true;
            }
            constexpr int NW = 4, RG = 1;
            const dim3 block_dims(moe_warp_size, NW, 1);
            const dim3 block_nums((nrows_x + 8*RG*NW - 1) / (8*RG*NW), n_used*ncols_dst, 1);
            if (ncols_dst <= 4) {
                mmvq_moe_q4K<8, NW, RG, 4, false, block_q5_K, moe_q5K_pair><<<block_nums, block_dims, 0, stream>>>(vx, vx, vy, ids, dst,
                    nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                    stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, false, 0.0f);
            } else {
                mmvq_moe_q4K<8, NW, RG, 8, false, block_q5_K, moe_q5K_pair><<<block_nums, block_dims, 0, stream>>>(vx, vx, vy, ids, dst,
                    nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                    stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, false, 0.0f);
            }
            return true;
        }
        case GGML_TYPE_Q6_K: {
            // GLM-5.3-Flash XL+ (Q6_K experts in the quant-sensitive layers): down K = 2048 (8 superblocks), no GLU;
            // up K = 4096 (16), with SWIGLU when gate is Q6_K too, else alone (the graph does not fuse mixed types)
            static const bool q6k_on = !getenv("GGML_MOE_V2_Q6K") || atoi(getenv("GGML_MOE_V2_Q6K")) != 0;
            if (!q6k_on || (ncols_x != 8*QK_K && ncols_x != 16*QK_K) || (glu && ncols_x != 16*QK_K)) {
                return false;
            }
            auto launch = [&](auto nw_tag, auto rg_tag, auto nsb_tag, auto nt_tag) {
                constexpr int NW  = decltype(nw_tag)::value;
                constexpr int RG  = decltype(rg_tag)::value;
                constexpr int NSB = decltype(nsb_tag)::value;
                constexpr int NT  = decltype(nt_tag)::value;
                const dim3 block_dims(moe_warp_size, NW, 1);
                const dim3 block_nums((nrows_x + 8*RG*NW - 1) / (8*RG*NW), n_used*ncols_dst, 1);
                if (glu && q8_ok(8*RG*NW)) {
                    mmvq_moe_q4K<NSB, NW, RG, NT, true, block_q6_K, moe_q6K_half, true><<<block_nums, block_dims, 0, stream>>>(vx,
                        fusion.gate, vy, ids, dst,
                        nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                        stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, glu_clamp, glu_limit,
                        (block_q8_1 *) fusion.q8_out);
                    *fusion.q8_done = true;
                    ggml_cuda_fuse_moe_count('F');
                } else if (glu) {
                    mmvq_moe_q4K<NSB, NW, RG, NT, true, block_q6_K, moe_q6K_half><<<block_nums, block_dims, 0, stream>>>(vx, fusion.gate, vy, ids, dst,
                        nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                        stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, glu_clamp, glu_limit);
                } else {
                    mmvq_moe_q4K<NSB, NW, RG, NT, false, block_q6_K, moe_q6K_half><<<block_nums, block_dims, 0, stream>>>(vx, vx, vy, ids, dst,
                        nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                        stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats, false, 0.0f);
                }
            };
            using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>;
            using I4 = std::integral_constant<int, 4>; using I8 = std::integral_constant<int, 8>;
            // waves x row groups per wave, from a sweep on rune (288 experts, 8 used; vs mul_mat_vec_q_moe):
            // down (2 items per lane and row group, so 2 groups keep the prefetch fed) 1 tok 2x2 77 us (96), 3 tok 2x2
            // 186 us (225), 6 tok 4x2 370 us (523); up 1 tok 4x1 80 us (84), 3 tok 4x1 197 us (218), 6 tok 8x2 365 us (479)
            if (ncols_x == 8*QK_K) {
                if (ncols_dst <= 4) {
                    launch(std::integral_constant<int, 2>{}, I2{}, I8{}, I4{});
                } else {
                    launch(I4{}, I2{}, I8{}, I8{});
                }
            } else {
                if (ncols_dst <= 4) {
                    launch(I4{}, I1{}, std::integral_constant<int, 16>{}, I4{});
                } else {
                    launch(I8{}, I2{}, std::integral_constant<int, 16>{}, I8{});
                }
            }
            return true;
        }
        case GGML_TYPE_Q5_1: {
            if (ncols_x != 20*QK5_1 || glu) {
                return false;
            }
            auto launch = [&](auto nw_tag, auto rg_tag) {
                constexpr int NW = decltype(nw_tag)::value;
                constexpr int RG = decltype(rg_tag)::value;
                const dim3 block_dims(moe_warp_size, NW, 1);
                const dim3 block_nums((nrows_x + 16*RG*NW - 1) / (16*RG*NW), n_used*ncols_dst, 1);
                if (ncols_dst <= 4) {
                    mmvq_moe_q51<20, NW, RG, 4><<<block_nums, block_dims, 0, stream>>>(vx, vy, ids, dst,
                        nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                        stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats);
                } else {
                    mmvq_moe_q51<20, NW, RG, 8><<<block_nums, block_dims, 0, stream>>>(vx, vy, ids, dst,
                        nrows_x, stride_row_x, stride_channel_x, stride_col_y, stride_channel_y, nchannels_y,
                        stride_col_dst, stride_channel_dst, n_used, ncols_dst, ids_stride, stats);
                }
            };
            switch (cfg_q51) {
                case 11: launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}); break;
                case 12: launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}); break;
                case 22: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
                case 41: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}); break;
                case 42: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}); break;
                default: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}); break;
            }
            return true;
        }
        default:
            return false;
    }
#else
    GGML_UNUSED_VARS(type, vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, n_used, ids_stride, stream);
    return false;
#endif // defined(GGML_USE_HIP)
}
