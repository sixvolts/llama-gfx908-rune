#include "moe-weighted-reduction.cuh"

// has_add (fuse-moe E): dst = reduction + addend, the following ADD node (one rounding each, as unfused); addend may
// alias dst (same index, read before the write by the same thread; hence no __restrict__ on either)
template <bool has_scale, int NE, bool has_add = false>
static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  const float * addend,
                                                  float * dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used_rt) {
    // explicit operation order (bit-exact with the loop form): with the loop fully unrolled the compiler otherwise
    // contracts e0*w0 + e1*w1 the other way round (fma(w0, e0, e1*w1) instead of fma(e1*s1, w1, e0*w0))
#pragma clang fp contract(off)
    const int n_expert_used = NE > 0 ? NE : n_expert_used_rt; // NE: compile-time expert count (fully unrolled)
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = has_scale ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    // unrolled so the experts' loads are issued together (gfx908: one global round trip per expert otherwise);
    // the sum order is unchanged (bit-exact)
#pragma unroll
    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = has_scale ? expert_scale[row] : 1.0f;
        sum = fmaf(experts[row * n_embd + col] * scale, weights[row], sum);
    }
    if constexpr (has_add) {
        sum = sum + addend[token * n_embd + col];
    }
    dst[token * n_embd + col] = sum;
}

// Vectorized float4 reduction: 4x fewer global transactions on prefill and 64-thread blocks on decode (higher CU use).
// Exact same #pragma clang fp contract(off) + fmaf order per element (100% bit-exact). GGML_CUDA_MOE_RED_V2=0 reverts.
template <bool has_scale, int NE, bool has_add = false>
static __global__ void moe_weighted_reduction_f32_v4(const float * __restrict__ experts,
                                                     const float * __restrict__ expert_scale,
                                                     const float * __restrict__ weights,
                                                     const float * addend,
                                                     float * dst,
                                                     const int64_t n_embd4,
                                                     const int     n_expert_used_rt) {
#pragma clang fp contract(off)
    const int n_expert_used = NE > 0 ? NE : n_expert_used_rt;
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const float4 * exp4      = (const float4 *) experts;
    const uint64_t first_row = (uint64_t) token * n_expert_used;
    const float    s0        = has_scale ? expert_scale[first_row] : 1.0f;
    const float    w0        = weights[first_row];
    const float4   e0        = exp4[first_row * n_embd4 + col4];
    float4         sum       = make_float4((e0.x * s0) * w0, (e0.y * s0) * w0, (e0.z * s0) * w0, (e0.w * s0) * w0);

#pragma unroll
    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row = first_row + expert;
        const float    sc  = has_scale ? expert_scale[row] : 1.0f;
        const float    wt  = weights[row];
        const float4   e   = exp4[row * n_embd4 + col4];
        sum.x = fmaf(e.x * sc, wt, sum.x);
        sum.y = fmaf(e.y * sc, wt, sum.y);
        sum.z = fmaf(e.z * sc, wt, sum.z);
        sum.w = fmaf(e.w * sc, wt, sum.w);
    }
    if constexpr (has_add) {
        const float4 a = ((const float4 *) addend)[token * n_embd4 + col4];
        sum.x = sum.x + a.x;
        sum.y = sum.y + a.y;
        sum.z = sum.z + a.z;
        sum.w = sum.w + a.w;
    }
    ((float4 *) dst)[token * n_embd4 + col4] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          const float * addend,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    static const bool use_v4 = !(getenv("GGML_CUDA_MOE_RED_V2") && atoi(getenv("GGML_CUDA_MOE_RED_V2")) == 0);
    if (use_v4 && (n_embd % 4) == 0 &&
            ((uintptr_t) experts % 16) == 0 && ((uintptr_t) dst % 16) == 0 &&
            (addend == nullptr || ((uintptr_t) addend % 16) == 0)) {
        const int64_t n_embd4 = n_embd / 4;
        const int threads = n_tokens < 16 ? 64 : 256;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        if (addend != nullptr) {
            GGML_ASSERT(expert_scale == nullptr && n_expert_used == 8);
            moe_weighted_reduction_f32_v4<false, 8, true><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, addend, dst, n_embd4, n_expert_used);
            return;
        }
        if (expert_scale != nullptr) {
            if (n_expert_used == 8) {
                moe_weighted_reduction_f32_v4<true, 8><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd4, n_expert_used);
            } else {
                moe_weighted_reduction_f32_v4<true, 0><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd4, n_expert_used);
            }
        } else {
            if (n_expert_used == 8) {
                moe_weighted_reduction_f32_v4<false, 8><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd4, n_expert_used);
            } else {
                moe_weighted_reduction_f32_v4<false, 0><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd4, n_expert_used);
            }
        }
        return;
    }

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    // has_scale as a template parameter: a nullptr test inside the expert loop split it into branches, so the
    // unrolled loads could not be issued together (same arithmetic either way)
    // NE = 8 (GLM-5.3 / DeepSeek top-8) is compiled fully unrolled so all experts' loads are issued together
    if (addend != nullptr) {
        GGML_ASSERT(expert_scale == nullptr && n_expert_used == 8);
        moe_weighted_reduction_f32<false, 8, true><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, addend, dst, n_embd, n_expert_used);
        return;
    }
    if (expert_scale != nullptr) {
        if (n_expert_used == 8) {
            moe_weighted_reduction_f32<true, 8><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd, n_expert_used);
        } else {
            moe_weighted_reduction_f32<true, 0><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd, n_expert_used);
        }
    } else {
        if (n_expert_used == 8) {
            moe_weighted_reduction_f32<false, 8><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd, n_expert_used);
        } else {
            moe_weighted_reduction_f32<false, 0><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, nullptr, dst, n_embd, n_expert_used);
        }
    }
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         addend) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(addend == nullptr || (addend->type == GGML_TYPE_F32 && ggml_is_contiguous(addend) &&
                                      ggml_nelements(addend) == ggml_nelements(dst)));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  addend ? (const float *) addend->data : nullptr,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
