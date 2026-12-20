#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       S_v_cols,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;
    if (col >= S_v_cols) {
        return;
    }

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_k, S_v_cols, H, n_seqs] where template param S_v is S_k.
    const int64_t state_in_offset      = (sequence * H + h_idx) * (S_v * S_v_cols);
    const int64_t state_out_offset     = (sequence * H + h_idx) * (S_v * S_v_cols);
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v_cols;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v_cols + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v_cols * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool broadcast>
static __device__ __forceinline__ float gdn_w64_reduce_sum(float x) {
#if defined(GGML_USE_HIP)
    x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x);
    if constexpr (broadcast) {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 63));
    }
    return x;
#else
    return warp_reduce_sum<64>(x);
#endif
}

// Fast wave64 specialized GDN kernel for S_k = 128 (1 col/warp, 2 contiguous floats/lane):
// - 100% coalesced float2 loads for k, q, state
// - DPP reduction + v_readlane_b32(63) (eliminates ds_bpermute_b32 + lgkmcnt stall)
// - pointer-incremented addressing + T_BLK-way register-batched MLP for prefill
// - skips expf when g == 0 (2/3 of steps in r=3 Householder GDP)
// - skips S^T @ q + warp_reduce when q == 0 (2/3 of steps in r=3 Householder GDP)
// - supports both square (S_v_cols == 128) and non-square (S_v_cols == 64) value widths
// - supports rs_replay (pending replay + keep + fused pending input store)
template <typename T, bool replay = false, int T_BLK = 1>
__global__ void __launch_bounds__(256, 2)
gated_delta_net_cuda_w64_s128(
        const T * __restrict__     q,
        const T * __restrict__     k,
        const T * __restrict__     v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state,
        int64_t                    H,
        int64_t                    S_v_cols,
        int64_t                    n_tokens,
        int64_t                    sq1,
        int64_t                    sq2,
        int64_t                    sq3,
        int64_t                    sv1,
        int64_t                    sv2,
        int64_t                    sv3,
        int64_t                    sb1,
        int64_t                    sb2,
        int64_t                    sb3,
        const uint3                neqk1_magic,
        const uint3                rq3_magic,
        float                      scale,
        gdn_replay_args            rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x; // 0..63
    const int      col      = blockIdx.z * blockDim.y + threadIdx.y;
    if (col >= S_v_cols) {
        return;
    }

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_off = ((int64_t) sequence * H + h_idx) * (128 * S_v_cols) + (int64_t) col * 128;
    const float2 * s_in2  = reinterpret_cast<const float2 *>(curr_state + state_off);
    float2       * s_out2 = reinterpret_cast<float2 *>(state + state_off);
    float        * attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v_cols + col;
    const int64_t  attn_stride = S_v_cols * H;

    float2 s = s_in2[lane];

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1 + col;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; ++t) {
            const float2 k2       = reinterpret_cast<const float2 *>(pk)[lane];
            const float  v_col    = pv[0];
            const float  g_log    = pgb[0];
            const float  beta_val = pgb[rep.n_pend * rep.sg2];

            const float kv_col = gdn_w64_reduce_sum<true>(s.x * k2.x + s.y * k2.y);

            if (g_log == 0.0f) {
                const float delta_col = (v_col - kv_col) * beta_val;
                s.x += k2.x * delta_col;
                s.y += k2.y * delta_col;
            } else {
                const float g_val     = expf(g_log);
                const float delta_col = (v_col - g_val * kv_col) * beta_val;
                s.x = g_val * s.x + k2.x * delta_col;
                s.y = g_val * s.y + k2.y * delta_col;
            }

            pk  += rep.sk2;
            pv  += rep.sv2;
            pgb += rep.sg2;
        }

        if (rep.keep) {
            s_out2[lane] = s;
        }
    }

    const T     * q_t = q    + iq3 * sq3 + iq1 * sq1;
    const T     * k_t = k    + iq3 * sq3 + iq1 * sq1;
    const T     * v_t = v    + sequence * sv3 + h_idx * sv1 + col;
    const float * g_t = g    + sequence * sb3 + h_idx * sb1;
    const float * b_t = beta + sequence * sb3 + h_idx * sb1;

    auto load_f2 = [lane] __device__ (const T * ptr) -> float2 {
        if constexpr (std::is_same_v<T, float>) {
            return reinterpret_cast<const float2 *>(ptr)[lane];
        } else {
            return make_float2(ggml_cuda_cast<float>(ptr[2 * lane]), ggml_cuda_cast<float>(ptr[2 * lane + 1]));
        }
    };

    auto step_token = [&] __device__ (int t, float2 k2, float2 q2, float g_log, float beta_val, float v_col) {
        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                const bool first = (blockIdx.z == 0 && threadIdx.y == 0);
                if (first && h_idx < neqk1_magic.z) {
                    float2 * dk2 = reinterpret_cast<float2 *>(rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * 128);
                    dk2[lane] = k2;
                }
                if (lane == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v_cols + col] = v_col;
                }
                if (first && lane == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        const float kv_col = gdn_w64_reduce_sum<true>(s.x * k2.x + s.y * k2.y);

        if (g_log == 0.0f) {
            const float delta_col = (v_col - kv_col) * beta_val;
            s.x += k2.x * delta_col;
            s.y += k2.y * delta_col;
        } else {
            const float g_val     = expf(g_log);
            const float delta_col = (v_col - g_val * kv_col) * beta_val;
            s.x = g_val * s.x + k2.x * delta_col;
            s.y = g_val * s.y + k2.y * delta_col;
        }

#if defined(GGML_USE_HIP)
        const bool q_nonzero = (__ballot(q2.x != 0.0f || q2.y != 0.0f) != 0);
#else
        const bool q_nonzero = (ggml_cuda_ballot(q2.x != 0.0f || q2.y != 0.0f) != 0);
#endif
        if (q_nonzero) {
            const float attn_col = gdn_w64_reduce_sum<false>(s.x * q2.x + s.y * q2.y);
            if (lane == 63) {
                attn_data[0] = attn_col * scale;
            }
        } else if (lane == 63) {
            attn_data[0] = 0.0f;
        }

        attn_data += attn_stride;
    };

    int t = 0;
    if constexpr (T_BLK > 1) {
        for (; t + T_BLK <= n_tokens; t += T_BLK) {
            float2 k_buf[T_BLK];
            float2 q_buf[T_BLK];
            float  g_buf[T_BLK];
            float  b_buf[T_BLK];
            float  v_buf[T_BLK];
            // Issue T_BLK token loads back-to-back for T_BLK-way memory-level parallelism
#pragma unroll
            for (int i = 0; i < T_BLK; ++i) {
                k_buf[i] = load_f2(k_t + i * sq2);
                q_buf[i] = load_f2(q_t + i * sq2);
                g_buf[i] = g_t[i * sb2];
                b_buf[i] = b_t[i * sb2];
                v_buf[i] = ggml_cuda_cast<float>(v_t[i * sv2]);
            }
            k_t += T_BLK * sq2;
            q_t += T_BLK * sq2;
            v_t += T_BLK * sv2;
            g_t += T_BLK * sb2;
            b_t += T_BLK * sb2;
#pragma unroll
            for (int i = 0; i < T_BLK; ++i) {
                step_token(t + i, k_buf[i], q_buf[i], g_buf[i], b_buf[i], v_buf[i]);
            }
        }
    }

    for (; t < n_tokens; ++t) {
        const float2 k2       = load_f2(k_t);
        const float2 q2       = load_f2(q_t);
        const float  g_log    = g_t[0];
        const float  beta_val = b_t[0];
        const float  v_col    = ggml_cuda_cast<float>(v_t[0]);
        k_t += sq2;
        q_t += sq2;
        v_t += sv2;
        g_t += sb2;
        b_t += sb2;
        step_token(t, k2, q2, g_log, beta_val, v_col);
    }

    if constexpr (replay) {
        if (!rep.keep) {
            s_out2[lane] = s;
        }
    } else {
        s_out2[lane] = s;
    }
}

// Wave64 CDNA GDN kernel with fused NemoChonk S_k=128, S_v=64, r-Householder prologue:
// absorbs q/k L2 norm, q pad, v cont, alpha->softplus->mul->clamp->pad, beta sigmoid, and replay stores.
// Uses 8 warps/block (1 single wave on 120-CU MI100 for H=10 TP4) and hoists k/q L2-norm + g/beta into LDS
// across all 8 warps (warps 0..3 normalize k[0..2] and q in parallel once per token).
template <bool replay>
static __global__ void __launch_bounds__(512, 1)
gated_delta_net_cuda_w64_s128_r3_pro(
        const float * __restrict__ curr_state,
        float * __restrict__       dst,
        float * __restrict__       state,
        int64_t                    H,
        int64_t                    S_v_cols,
        int64_t                    n_seq_tokens,
        float                      scale,
        gdn_replay_args            rep,
        ggml_cuda_gated_delta_net_r3_prologue pro) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x; // 0..63
    const int      warp     = threadIdx.y;
    const int      col      = blockIdx.z * blockDim.y + warp;
    const bool     col_ok   = col < S_v_cols;

    const int     r        = pro.r;
    const int64_t n_steps  = n_seq_tokens * r;
    const int64_t state_off = ((int64_t) sequence * H + h_idx) * (128 * S_v_cols) + (int64_t) (col_ok ? col : 0) * 128;
    const float2 * s_in2  = reinterpret_cast<const float2 *>(curr_state + state_off);
    float2       * s_out2 = reinterpret_cast<float2 *>(state + state_off);
    float        * attn_data = dst + ((int64_t) sequence * n_steps * H + h_idx) * S_v_cols + (col_ok ? col : 0);
    const int64_t  attn_stride = S_v_cols * H;

    float2 s = col_ok ? s_in2[lane] : make_float2(0.0f, 0.0f);

    if constexpr (replay) {
        if (col_ok) {
            const int     n_r = rep.n_rep[sequence];
            const float * pk  = rep.pk  + sequence * rep.sk3 + h_idx * rep.sk1;
            const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1 + col;
            const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

            for (int t = 0; t < n_r; ++t) {
                const float2 k2       = reinterpret_cast<const float2 *>(pk)[lane];
                const float  v_col    = pv[0];
                const float  g_log    = pgb[0];
                const float  beta_val = pgb[rep.n_pend * rep.sg2];

                const float kv_col = gdn_w64_reduce_sum<true>(s.x * k2.x + s.y * k2.y);

                if (g_log == 0.0f) {
                    const float delta_col = (v_col - kv_col) * beta_val;
                    s.x += k2.x * delta_col;
                    s.y += k2.y * delta_col;
                } else {
                    const float g_val     = expf(g_log);
                    const float delta_col = (v_col - g_val * kv_col) * beta_val;
                    s.x = g_val * s.x + k2.x * delta_col;
                    s.y = g_val * s.y + k2.y * delta_col;
                }

                pk  += rep.sk2;
                pv  += rep.sv2;
                pgb += rep.sg2;
            }

            if (rep.keep) {
                s_out2[lane] = s;
            }
        }
    }

    // Double-buffered LDS cuts barriers in half (2->1 for single-token decode, 8->4 for MTP verify)
    __shared__ float2 sh_k[2][4][64];
    __shared__ float2 sh_q[2][64];
    __shared__ float  sh_g_log[2];
    __shared__ float  sh_g_val[2];
    __shared__ float  sh_beta[2][4];

    const float dt_h = pro.dt[h_idx];
    const float a_h  = pro.a[h_idx];
    const bool  use_sh = (r <= 4 && blockDim.y >= (unsigned int) (r + 1));

    for (int tok = 0; tok < n_seq_tokens; ++tok) {
        const int     buf     = tok & 1;
        const int64_t tok_idx = (int64_t) sequence * n_seq_tokens + tok;
        const float * k_tok   = pro.k_raw + tok_idx * pro.sk_tok + (int64_t) h_idx * 128;
        const float * v_tok   = pro.v_raw + tok_idx * pro.sv_tok + (int64_t) h_idx * 64 + (col_ok ? col : 0);
        const float * b_tok   = pro.beta  + tok_idx * pro.s_beta_tok + h_idx;

        if (use_sh) {
            if (warp < r) {
                float2 k2 = reinterpret_cast<const float2 *>(k_tok + warp * pro.sk_r)[lane];
                const float k_ss  = gdn_w64_reduce_sum<true>(k2.x * k2.x + k2.y * k2.y);
                const float k_inv = rsqrtf(k_ss * (1.0f / 128.0f) + pro.eps);
                k2.x = (k2.x * k_inv) * pro.qk_scale;
                k2.y = (k2.y * k_inv) * pro.qk_scale;
                sh_k[buf][warp][lane] = k2;
                if (lane == 0) {
                    sh_beta[buf][warp] = 1.0f / (1.0f + expf(-b_tok[warp * H]));
                }
            } else if (warp == r) {
                float2 q2 = reinterpret_cast<const float2 *>(pro.q_raw + tok_idx * pro.sq_tok + (int64_t) h_idx * 128)[lane];
                const float q_ss  = gdn_w64_reduce_sum<true>(q2.x * q2.x + q2.y * q2.y);
                const float q_inv = rsqrtf(q_ss * (1.0f / 128.0f) + pro.eps);
                q2.x = (q2.x * q_inv) * pro.qk_scale;
                q2.y = (q2.y * q_inv) * pro.qk_scale;
                sh_q[buf][lane] = q2;
                if (lane == 0) {
                    const float ax = pro.alpha[tok_idx * pro.s_alpha_tok + h_idx] + dt_h;
                    const float sp = (ax > 20.0f) ? ax : log1pf(expf(ax));
                    const float g0 = fminf(fmaxf(sp * a_h, pro.cmin), pro.cmax);
                    sh_g_log[buf] = g0;
                    sh_g_val[buf] = expf(g0);
                }
            }
            __syncthreads();

            if (col_ok) {
                for (int ir = 0; ir < r; ++ir) {
                    const int    t        = tok * r + ir;
                    const float2 k2       = sh_k[buf][ir][lane];
                    const float  v_col    = v_tok[ir * pro.sv_r];
                    const float  g_log    = (ir == 0) ? sh_g_log[buf] : 0.0f;
                    const float  beta_val = sh_beta[buf][ir];

                    if constexpr (replay) {
                        if (rep.st[0] != nullptr) {
                            const bool first = (blockIdx.z == 0 && warp == 0);
                            if (first) {
                                float2 * dk2 = reinterpret_cast<float2 *>(rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * 128);
                                dk2[lane] = k2;
                            }
                            if (lane == 0) {
                                rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v_cols + col] = v_col;
                            }
                            if (first && lane == 0) {
                                rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                                rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                            }
                        }
                    }

                    const float kv_col = gdn_w64_reduce_sum<true>(s.x * k2.x + s.y * k2.y);
                    if (ir == 0) {
                        const float g_val     = sh_g_val[buf];
                        const float delta_col = (v_col - g_val * kv_col) * beta_val;
                        s.x = g_val * s.x + k2.x * delta_col;
                        s.y = g_val * s.y + k2.y * delta_col;
                    } else {
                        const float delta_col = (v_col - kv_col) * beta_val;
                        s.x += k2.x * delta_col;
                        s.y += k2.y * delta_col;
                    }

                    if (ir == r - 1) {
                        const float2 q2       = sh_q[buf][lane];
                        const float  attn_col = gdn_w64_reduce_sum<false>(s.x * q2.x + s.y * q2.y);
                        if (lane == 63) {
                            attn_data[0] = attn_col * scale;
                        }
                    } else if (lane == 63) {
                        attn_data[0] = 0.0f;
                    }
                    attn_data += attn_stride;
                }
            }
        } else if (col_ok) {
            const float ax = pro.alpha[tok_idx * pro.s_alpha_tok + h_idx] + dt_h;
            const float sp = (ax > 20.0f) ? ax : log1pf(expf(ax));
            const float g0 = fminf(fmaxf(sp * a_h, pro.cmin), pro.cmax);

            for (int ir = 0; ir < r; ++ir) {
                const int t = tok * r + ir;

                float2 k2 = reinterpret_cast<const float2 *>(k_tok + ir * pro.sk_r)[lane];
                const float k_ss  = gdn_w64_reduce_sum<true>(k2.x * k2.x + k2.y * k2.y);
                const float k_inv = rsqrtf(k_ss * (1.0f / 128.0f) + pro.eps);
                k2.x = (k2.x * k_inv) * pro.qk_scale;
                k2.y = (k2.y * k_inv) * pro.qk_scale;

                const float v_col    = v_tok[ir * pro.sv_r];
                const float g_log    = (ir == 0) ? g0 : 0.0f;
                const float beta_val = 1.0f / (1.0f + expf(-b_tok[ir * H]));

                if constexpr (replay) {
                    if (rep.st[0] != nullptr) {
                        const bool first = (blockIdx.z == 0 && warp == 0);
                        if (first) {
                            float2 * dk2 = reinterpret_cast<float2 *>(rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * 128);
                            dk2[lane] = k2;
                        }
                        if (lane == 0) {
                            rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v_cols + col] = v_col;
                        }
                        if (first && lane == 0) {
                            rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                            rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }

                const float kv_col = gdn_w64_reduce_sum<true>(s.x * k2.x + s.y * k2.y);
                if (ir == 0) {
                    const float g_val     = expf(g_log);
                    const float delta_col = (v_col - g_val * kv_col) * beta_val;
                    s.x = g_val * s.x + k2.x * delta_col;
                    s.y = g_val * s.y + k2.y * delta_col;
                } else {
                    const float delta_col = (v_col - kv_col) * beta_val;
                    s.x += k2.x * delta_col;
                    s.y += k2.y * delta_col;
                }

                if (ir == r - 1) {
                    float2 q2 = reinterpret_cast<const float2 *>(pro.q_raw + tok_idx * pro.sq_tok + (int64_t) h_idx * 128)[lane];
                    const float q_ss  = gdn_w64_reduce_sum<true>(q2.x * q2.x + q2.y * q2.y);
                    const float q_inv = rsqrtf(q_ss * (1.0f / 128.0f) + pro.eps);
                    q2.x = (q2.x * q_inv) * pro.qk_scale;
                    q2.y = (q2.y * q_inv) * pro.qk_scale;
                    const float attn_col = gdn_w64_reduce_sum<false>(s.x * q2.x + s.y * q2.y);
                    if (lane == 63) {
                        attn_data[0] = attn_col * scale;
                    }
                } else if (lane == 63) {
                    attn_data[0] = 0.0f;
                }
                attn_data += attn_stride;
            }
        }
    }

    if (col_ok) {
        if constexpr (replay) {
            if (!rep.keep) {
                s_out2[lane] = s;
            }
        } else {
            s_out2[lane] = s;
        }
    }
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_k,   int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // Fast wave64 path for S_k == 128 on CDNA (MI100+): float2 loads, DPP + readlane(63), 8-way MLP batching for prefill
    if constexpr (!KDA && !keep_rs_t) {
        const bool aligned_f2 = !std::is_same_v<T, float> || (
            (((uintptr_t) q_d | (uintptr_t) k_d | (uintptr_t) s_d | (uintptr_t) state_d) & 7) == 0 &&
            ((sq1 | sq2 | sq3) & 1) == 0 &&
            (!replay || (((uintptr_t) rep.pk | (uintptr_t) rep.st[0]) & 7) == 0 && ((rep.sk1 | rep.sk2 | rep.sk3) & 1) == 0));
        if (!prologue && aligned_f2 && warp_size == 64 && S_k == 128 && (n_tokens >= 32 || S_v == 64)) {
            const bool is_prefill = (n_tokens >= 32);
            const int  num_warps  = (is_prefill || H * n_seqs * S_v >= 512) ? 4 : 2;
            dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
            dim3 block_dims(64, num_warps, 1);
            const uint3 neqk1_magic = init_fastdiv_values(neqk1);
            const uint3 rq3_magic   = init_fastdiv_values(rq3);
            const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, stream);
            if (is_prefill) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda_w64_s128<T, replay, 8>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, S_v, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale, rep);
            } else {
                ggml_cuda_kernel_launch(gated_delta_net_cuda_w64_s128<T, replay, 1>, lp,
                    q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                    H, S_v, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                    neqk1_magic, rq3_magic, scale, rep);
            }
            return;
        }
    }
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_k ? warp_size : S_k, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_k == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, S_v,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_k) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, S_v,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, S_v,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, S_v,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, S_v,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        S_v,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) q->ne[0]),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && (S_v == 128 || S_v == 64) && q->ne[0] == 128,
        ggml_get_op_params_i32(dst, 3),
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_k      = neq0;
    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_k);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const T *     q_d = (const T *) src_q->data;
    const T *     k_d = (const T *) src_k->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    if constexpr (std::is_same_v<T, float>) {
        // with a prologue the kernel reads what the q, k, g and beta nodes read
        if (pro) {
            q_d = pro->q;
            k_d = pro->k;
            g_d = pro->alpha;
            b_d = pro->beta;
        }
    } else {
        GGML_ASSERT(pro == nullptr);
    }

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(T);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(T);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_k);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_k, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_k * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_k, S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_k, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}

void ggml_cuda_op_gated_delta_net_r3_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_r3_prologue pro) {
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_state = dst->src[5];
    const ggml_tensor * src_pend  = dst->src[6];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_steps  = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t n_seq_tokens = n_steps / pro.r;

    GGML_ASSERT(S_v == 64 && dst->src[0]->ne[0] == 128 && n_steps == n_seq_tokens * pro.r);

    const float * s_d     = (const float *) src_state->data;
    float *       dst_d   = (float *) dst->data;
    float *       state_d = cache.data;
    const float   scale   = 1.0f / sqrtf(128.0f);

    gdn_replay_args rep = {};
    if (src_pend != nullptr) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        for (int i = 0; i < 4; ++i) {
            rep.st[i]  = cache.in_dst[i];
            rep.st2[i] = cache.in_nb2[i];
            rep.st3[i] = cache.in_nb3[i];
        }
    }

    const int num_warps = (H * n_seqs * S_v >= 512) ? 8 : 4;
    const dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    const dim3 block_dims(64, num_warps, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
    if (src_pend != nullptr) {
        ggml_cuda_kernel_launch(gated_delta_net_cuda_w64_s128_r3_pro<true>, lp,
            s_d, dst_d, state_d, H, S_v, n_seq_tokens, scale, rep, pro);
    } else {
        ggml_cuda_kernel_launch(gated_delta_net_cuda_w64_s128_r3_pro<false>, lp,
            s_d, dst_d, state_d, H, S_v, n_seq_tokens, scale, rep, pro);
    }
}
