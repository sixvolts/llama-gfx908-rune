#pragma once

#include "common.cuh"
#include "vecdotq.cuh"

// Expert-grouped, sub-warp-16 (2 rows/sub-warp), persistent static-grid MXFP4 MUL_MAT_ID kernel for CDNA (wave64).
// Deduplicates active (token, slot) pairs by expert on device in ~5-6 us, then reads each unique expert weight once
// across up to G_MAX=4 tokens while keeping 0 VGPR/SGPR spills, 0 private scratch, and 100% HIP graph capture safety.

#if defined(GGML_USE_HIP)

static constexpr int MMVQ_MXFP4_GRP_GMAX        = 4;
static constexpr int MMVQ_MXFP4_GRP_MAX_EXPERTS = 1024;
static constexpr int MMVQ_MXFP4_GRP_SUB_W       = 16;
static constexpr int MMVQ_MXFP4_GRP_NWARPS      = 4;

static __global__ __launch_bounds__(256, 4) void mmvq_mxfp4_group_experts_kernel(
        const int32_t * __restrict__ ids,
        const int n_experts,
        const int n_expert_used,
        const int ncols_dst,
        const int ids_stride,
        int32_t  * __restrict__ grp_expert,
        int32_t  * __restrict__ grp_count,
        uint32_t * __restrict__ grp_tok_slot,
        int32_t  * __restrict__ out_n_groups) {
#if defined(CDNA)
    // Bucket 0..n_experts-1: valid experts; bucket n_experts: skipped/negative ids (emitted with grp_expert = -1).
    __shared__ int32_t s_cnt[MMVQ_MXFP4_GRP_MAX_EXPERTS + 1];
    __shared__ int32_t s_grp_off[MMVQ_MXFP4_GRP_MAX_EXPERTS + 1];
    __shared__ int32_t s_fill[MMVQ_MXFP4_GRP_MAX_EXPERTS + 1];
    __shared__ int32_t s_warp_tot[4];

    const int tid       = threadIdx.x;
    const int n_buckets = n_experts + 1;

    for (int b = tid; b < n_buckets; b += 256) {
        s_cnt[b]  = 0;
        s_fill[b] = 0;
    }
    __syncthreads();

    // 1. Parallel histogram over (tok, slot) without integer division.
    for (int tok = tid >> 4; tok < ncols_dst; tok += 16) {
        for (int slot = tid & 15; slot < n_expert_used; slot += 16) {
            const int id = ids[slot + tok * ids_stride];
            const int b  = (id >= 0 && id < n_experts) ? id : n_experts;
            atomicAdd(&s_cnt[b], 1);
        }
    }
    __syncthreads();

    // 2. Parallel prefix sum of group counts ceil(s_cnt[b] / G_MAX) across wave64 warps.
    int total_ng = 0;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    for (int base = 0; base < n_buckets; base += 256) {
        const int b    = base + tid;
        const int c    = (b < n_buckets) ? s_cnt[b] : 0;
        const int ng_b = (c + MMVQ_MXFP4_GRP_GMAX - 1) / MMVQ_MXFP4_GRP_GMAX;

        int x = ng_b;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int y = __shfl_up(x, off, 64);
            if (lane >= off) {
                x += y;
            }
        }
        if (lane == 63) {
            s_warp_tot[wave] = x;
        }
        __syncthreads();

        int warp_off = 0;
        if (wave > 0) warp_off += s_warp_tot[0];
        if (wave > 1) warp_off += s_warp_tot[1];
        if (wave > 2) warp_off += s_warp_tot[2];
        const int excl = total_ng + warp_off + x - ng_b;

        if (b < n_buckets && ng_b > 0) {
            s_grp_off[b] = excl;
            const int e_val = (b < n_experts) ? b : -1;
            int rem = c;
            for (int k = 0; k < ng_b; ++k) {
                const int gc = (rem > MMVQ_MXFP4_GRP_GMAX) ? MMVQ_MXFP4_GRP_GMAX : rem;
                grp_expert[excl + k] = e_val;
                grp_count[excl + k]  = gc;
                rem -= gc;
            }
        }
        total_ng += s_warp_tot[0] + s_warp_tot[1] + s_warp_tot[2] + s_warp_tot[3];
        __syncthreads();
    }

    if (tid == 0) {
        out_n_groups[0] = total_ng;
    }

    // 3. Parallel scatter of (tok, slot) into contiguous G_MAX slots per group.
    static_assert(MMVQ_MXFP4_GRP_GMAX == 4, "pos >> 2 assumes MMVQ_MXFP4_GRP_GMAX == 4");
    for (int tok = tid >> 4; tok < ncols_dst; tok += 16) {
        for (int slot = tid & 15; slot < n_expert_used; slot += 16) {
            const int id  = ids[slot + tok * ids_stride];
            const int b   = (id >= 0 && id < n_experts) ? id : n_experts;
            const int pos = atomicAdd(&s_fill[b], 1);
            const int g   = s_grp_off[b] + (pos >> 2);
            const int c   = pos & (MMVQ_MXFP4_GRP_GMAX - 1);
            grp_tok_slot[g * MMVQ_MXFP4_GRP_GMAX + c] = ((uint32_t) tok << 16) | (uint32_t) slot;
        }
    }
#else
    GGML_UNUSED_VARS(ids, n_experts, n_expert_used, ncols_dst, ids_stride,
        grp_expert, grp_count, grp_tok_slot, out_n_groups);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type_dst>
static __global__ __launch_bounds__(64 * MMVQ_MXFP4_GRP_NWARPS, 4) void mmvq_mxfp4_grouped_persistent_kernel(
        const void       * __restrict__ vx_ptr,
        const void       * __restrict__ vy_ptr,
        const int32_t    * __restrict__ grp_expert,
        const int32_t    * __restrict__ grp_count,
        const uint32_t   * __restrict__ grp_tok_slot,
        const int32_t    * __restrict__ n_groups_ptr,
        ggml_cuda_float_type_t<type_dst> * __restrict__ dst,
        const int      blocks_per_row_x,
        const int      nrows_x,
        const uint3    nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst) {
#if defined(CDNA)
    static_assert(QK_MXFP4 == QK8_1, "MXFP4 grouped MoE kernel expects QK_MXFP4 == QK8_1");
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    constexpr int SUB_W         = MMVQ_MXFP4_GRP_SUB_W;
    constexpr int G_MAX         = MMVQ_MXFP4_GRP_GMAX;
    constexpr int ROWS_PER_WAVE = (64 / SUB_W) * 2;                    // 8 rows/wave64
    constexpr int ROWS_PER_BLK  = ROWS_PER_WAVE * MMVQ_MXFP4_GRP_NWARPS; // 32 rows/block

    const block_mxfp4 * __restrict__ vx = (const block_mxfp4 *) vx_ptr;
    const block_q8_1  * __restrict__ vy = (const block_q8_1  *) vy_ptr;

    const int n_groups   = n_groups_ptr[0];
    const int n_rtiles   = (nrows_x + ROWS_PER_BLK - 1) / ROWS_PER_BLK;
    const int total_work = n_groups * n_rtiles;

    const int lane   = threadIdx.x;
    const int wave   = threadIdx.y;
    const int sub_id = lane / SUB_W;
    const int sub_l  = lane & (SUB_W - 1);

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int g     = work / n_rtiles;
        const int rtile = work - g * n_rtiles;
        const int row0  = rtile * ROWS_PER_BLK + wave * ROWS_PER_WAVE + sub_id * 2;
        if (row0 >= nrows_x) {
            continue;
        }
        const bool has_r1 = (row0 + 1 < nrows_x);
        const int  expert = grp_expert[g];
        const int  cnt    = grp_count[g];

        if (expert < 0) {
            if (sub_l == 0) {
                for (int c = 0; c < cnt; ++c) {
                    const uint32_t pk   = grp_tok_slot[g * G_MAX + c];
                    const uint32_t tok  = pk >> 16;
                    const uint32_t slot = pk & 0xFFFFu;
                    const size_t   base = (size_t) slot * stride_channel_dst + (size_t) tok * stride_col_dst + (size_t) row0;
                    dst[base] = ggml_cuda_cast<dst_t>(0.0f);
                    if (has_r1) {
                        dst[base + 1] = ggml_cuda_cast<dst_t>(0.0f);
                    }
                }
            }
            continue;
        }

        const block_mxfp4 * bx0 = vx + (size_t) expert * stride_channel_x + (size_t) row0 * stride_row_x;
        const block_mxfp4 * bx1 = has_r1 ? (bx0 + stride_row_x) : bx0;

        auto run_k = [&](auto kC_tag) {
            constexpr int kC = decltype(kC_tag)::value;
            uint32_t toks[kC], slots[kC];
            const block_q8_1 * ys[kC];
            #pragma unroll
            for (int c = 0; c < kC; ++c) {
                const uint32_t pk        = grp_tok_slot[g * G_MAX + c];
                toks[c]                  = pk >> 16;
                slots[c]                 = pk & 0xFFFFu;
                const uint32_t channel_y = fastmodulo(slots[c], nchannels_y);
                ys[c]                    = vy + (size_t) channel_y * stride_channel_y + (size_t) toks[c] * stride_col_y;
            }

            float acc0[kC], acc1[kC];
            #pragma unroll
            for (int c = 0; c < kC; ++c) {
                acc0[c] = 0.0f;
                acc1[c] = 0.0f;
            }

            for (int kbx = sub_l; kbx < blocks_per_row_x; kbx += SUB_W) {
                uint32_t q4_0[4], q4_1[4];
                const block_mxfp4 * bq0 = bx0 + kbx;
                memcpy(q4_0, bq0->qs, 16);
                const uint8_t e0 = bq0->e;

                uint8_t e1 = 0;
                if (has_r1) {
                    const block_mxfp4 * bq1 = bx1 + kbx;
                    memcpy(q4_1, bq1->qs, 16);
                    e1 = bq1->e;
                } else {
                    q4_1[0] = q4_1[1] = q4_1[2] = q4_1[3] = 0;
                }

                const float fw0 = ggml_cuda_e8m0_to_fp32(e0);
                const float fw1 = ggml_cuda_e8m0_to_fp32(e1);

                const int2 u0 = get_int_from_table_16((int) q4_0[0], kvalues_mxfp4);
                const int2 u1 = get_int_from_table_16((int) q4_0[1], kvalues_mxfp4);
                const int2 u2 = get_int_from_table_16((int) q4_0[2], kvalues_mxfp4);
                const int2 u3 = get_int_from_table_16((int) q4_0[3], kvalues_mxfp4);

                const int2 w0 = get_int_from_table_16((int) q4_1[0], kvalues_mxfp4);
                const int2 w1 = get_int_from_table_16((int) q4_1[1], kvalues_mxfp4);
                const int2 w2 = get_int_from_table_16((int) q4_1[2], kvalues_mxfp4);
                const int2 w3 = get_int_from_table_16((int) q4_1[3], kvalues_mxfp4);

                #pragma unroll
                for (int c = 0; c < kC; ++c) {
                    const int * q8 = (const int *) ys[c][kbx].qs;
                    const int y0 = q8[0], y1 = q8[1], y2 = q8[2], y3 = q8[3];
                    const int y4 = q8[4], y5 = q8[5], y6 = q8[6], y7 = q8[7];
                    const float dy = __low2float(ys[c][kbx].ds) * 0.5f;

                    int s0 = ggml_cuda_dp4a(u0.x, y0, 0);
                    s0     = ggml_cuda_dp4a(u0.y, y4, s0);
                    s0     = ggml_cuda_dp4a(u1.x, y1, s0);
                    s0     = ggml_cuda_dp4a(u1.y, y5, s0);
                    s0     = ggml_cuda_dp4a(u2.x, y2, s0);
                    s0     = ggml_cuda_dp4a(u2.y, y6, s0);
                    s0     = ggml_cuda_dp4a(u3.x, y3, s0);
                    s0     = ggml_cuda_dp4a(u3.y, y7, s0);
                    acc0[c] += (fw0 * dy) * (float) s0;

                    if (has_r1) {
                        int s1 = ggml_cuda_dp4a(w0.x, y0, 0);
                        s1     = ggml_cuda_dp4a(w0.y, y4, s1);
                        s1     = ggml_cuda_dp4a(w1.x, y1, s1);
                        s1     = ggml_cuda_dp4a(w1.y, y5, s1);
                        s1     = ggml_cuda_dp4a(w2.x, y2, s1);
                        s1     = ggml_cuda_dp4a(w2.y, y6, s1);
                        s1     = ggml_cuda_dp4a(w3.x, y3, s1);
                        s1     = ggml_cuda_dp4a(w3.y, y7, s1);
                        acc1[c] += (fw1 * dy) * (float) s1;
                    }
                }
            }

            #pragma unroll
            for (int c = 0; c < kC; ++c) {
                float v0 = acc0[c];
                float v1 = acc1[c];
                #pragma unroll
                for (int off = SUB_W / 2; off > 0; off >>= 1) {
                    v0 += __shfl_xor(v0, off, SUB_W);
                    v1 += __shfl_xor(v1, off, SUB_W);
                }
                if (sub_l == 0) {
                    const size_t base = (size_t) slots[c] * stride_channel_dst + (size_t) toks[c] * stride_col_dst + (size_t) row0;
                    dst[base] = ggml_cuda_cast<dst_t>(v0);
                    if (has_r1) {
                        dst[base + 1] = ggml_cuda_cast<dst_t>(v1);
                    }
                }
            }
        };

        if      (cnt == 1) run_k(std::integral_constant<int, 1>{});
        else if (cnt == 2) run_k(std::integral_constant<int, 2>{});
        else if (cnt == 3) run_k(std::integral_constant<int, 3>{});
        else               run_k(std::integral_constant<int, 4>{});
    }
#else
    GGML_UNUSED_VARS(vx_ptr, vy_ptr, grp_expert, grp_count, grp_tok_slot, n_groups_ptr, dst,
        blocks_per_row_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst);
    NO_DEVICE_CODE;
#endif
}

static bool mmvq_mxfp4_grouped_cdna_try_launch(
        ggml_backend_cuda_context & ctx,
        const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device & fusion, void * dst, const ggml_type type_dst,
        const int64_t ncols_x, const int64_t nrows_x, const int64_t ncols_dst,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t n_experts, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst,
        const int64_t nsamples_x, const int64_t nsamples_dst, const int64_t ids_stride,
        const int cc, cudaStream_t stream) {
    if (!GGML_CUDA_CC_IS_CDNA(cc)) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.warp_size != 64) {
        return false;
    }
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                            fusion.shared_up != nullptr || fusion.shared_gate != nullptr || fusion.shared_dst != nullptr;
    if (has_fusion || ids == nullptr) {
        return false;
    }
    if (ncols_dst < 2 || ncols_dst > 32 ||
            n_experts < 1 || n_experts > MMVQ_MXFP4_GRP_MAX_EXPERTS ||
            nchannels_dst < 1 || nchannels_dst > 64 ||
            nchannels_y < 1 || nchannels_y > UINT32_MAX ||
            nsamples_x != 1 || nsamples_dst != 1 ||
            nrows_x <= 0 || nrows_x > INT32_MAX ||
            ncols_x <= 0 || (ncols_x % QK_MXFP4) != 0 || (ncols_x / QK_MXFP4) > INT32_MAX ||
            ids_stride < 0 || ids_stride > INT32_MAX ||
            stride_row_x < 0 || stride_row_x > UINT32_MAX ||
            stride_col_y < 0 || stride_col_y > UINT32_MAX ||
            stride_col_dst < 0 || stride_col_dst > UINT32_MAX ||
            stride_channel_x < 0 || stride_channel_x > UINT32_MAX ||
            stride_channel_y < 0 || stride_channel_y > UINT32_MAX ||
            stride_channel_dst < 0 || stride_channel_dst > UINT32_MAX ||
            (type_dst != GGML_TYPE_F32 && type_dst != GGML_TYPE_BF16)) {
        return false;
    }

    constexpr int ROWS_PER_BLK = (64 / MMVQ_MXFP4_GRP_SUB_W) * 2 * MMVQ_MXFP4_GRP_NWARPS; // 32
    const int64_t max_groups = ncols_dst * nchannels_dst;
    const int64_t n_rtiles   = (nrows_x + ROWS_PER_BLK - 1) / ROWS_PER_BLK;
    const int64_t max_work   = max_groups * n_rtiles;
    if (max_work > INT32_MAX) {
        return false;
    }

    const size_t  ws_elems   = (size_t) max_groups * (2 + MMVQ_MXFP4_GRP_GMAX) + 1;
    ggml_cuda_pool_alloc<int32_t> ws(ctx.pool(), ws_elems);

    int32_t  * grp_expert   = ws.get();
    int32_t  * grp_count    = grp_expert + max_groups;
    uint32_t * grp_tok_slot = reinterpret_cast<uint32_t *>(grp_count + max_groups);
    int32_t  * n_groups_ptr = grp_count + max_groups + max_groups * MMVQ_MXFP4_GRP_GMAX;

    mmvq_mxfp4_group_experts_kernel<<<1, 256, 0, stream>>>(
        ids, (int) n_experts, (int) nchannels_dst, (int) ncols_dst, (int) ids_stride,
        grp_expert, grp_count, grp_tok_slot, n_groups_ptr);

    const int     grid_x       = (int) std::min<int64_t>((int64_t) dev.nsm * 4, std::max<int64_t>(1, max_work));
    const dim3    block_nums(grid_x, 1, 1);
    const dim3    block_dims(64, MMVQ_MXFP4_GRP_NWARPS, 1);
    const uint3   nchannels_y_fd = init_fastdiv_values((uint32_t) nchannels_y);
    const int     blocks_per_row_x = (int) (ncols_x / QK_MXFP4);

    if (type_dst == GGML_TYPE_F32) {
        mmvq_mxfp4_grouped_persistent_kernel<GGML_TYPE_F32><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, grp_expert, grp_count, grp_tok_slot, n_groups_ptr, (float *) dst,
            blocks_per_row_x, (int) nrows_x, nchannels_y_fd,
            (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
            (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst);
    } else {
        mmvq_mxfp4_grouped_persistent_kernel<GGML_TYPE_BF16><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, grp_expert, grp_count, grp_tok_slot, n_groups_ptr, (nv_bfloat16 *) dst,
            blocks_per_row_x, (int) nrows_x, nchannels_y_fd,
            (uint32_t) stride_row_x, (uint32_t) stride_col_y, (uint32_t) stride_col_dst,
            (uint32_t) stride_channel_x, (uint32_t) stride_channel_y, (uint32_t) stride_channel_dst);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // defined(GGML_USE_HIP)
