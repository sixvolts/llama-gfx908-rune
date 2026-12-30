#include <climits>
#include <algorithm>
#include <initializer_list>
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "mmvq.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}


// 16-byte vector paths for prompts (32 tokens and more): dim 0 contiguous, n_embd and the row strides multiples of the vector width.
// One thread per 16 bytes of a row; the per-element math and its order match the scalar kernels above.
template <typename T> struct hc_vec { static constexpr int n = 16 / sizeof(T); using type = int4; };

template <typename T>
static __device__ __forceinline__ void hc_load(const T * p, float (&v)[hc_vec<T>::n]) {
    const int4 raw = *reinterpret_cast<const int4 *>(p);
    const T * e = reinterpret_cast<const T *>(&raw);
#pragma unroll
    for (int j = 0; j < hc_vec<T>::n; ++j) {
        v[j] = ggml_cuda_cast<float>(e[j]);
    }
}

template <typename T>
static __device__ __forceinline__ void hc_store(T * p, const float (&v)[hc_vec<T>::n]) {
    int4 raw;
    T * e = reinterpret_cast<T *>(&raw);
#pragma unroll
    for (int j = 0; j < hc_vec<T>::n; ++j) {
        e[j] = ggml_cuda_cast<T>(v[j]);
    }
    *reinterpret_cast<int4 *>(p) = raw;
}

// grid.x = token, grid.y = chunk of n_embd/V
template <bool gated, typename T>
static __global__ void dsv4_hc_pre_vec(
        const T * x, const T * weights, T * dst,
        int n_embd, int hc, int64_t sx1, int64_t sx2, int64_t sw0, int64_t sw1, int64_t sw2, int64_t sd1, float scale) {
    constexpr int V = hc_vec<T>::n;
    ggml_cuda_pdl_lc();
    const int     i0 = (blockIdx.y * blockDim.x + threadIdx.x) * V;
    const int64_t it = blockIdx.x;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    float sum[V];
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = 0.0f;
    }
    for (int ih = 0; ih < hc; ++ih) {
        float xv[V];
        hc_load(x + i0 + ih*sx1 + it*sx2, xv);
        if constexpr (gated) {
            float wv[V];
            hc_load(weights + i0 + ih*sw1 + it*sw2, wv);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] += xv[j] * (1.0f / (1.0f + expf(-wv[j])));
            }
        } else {
            const float wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                sum[j] += xv[j] * wv;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < V; ++j) {
        sum[j] = scale * sum[j];
    }
    hc_store(dst + i0 + it*sd1, sum);
}

// grid.x = token*hc + stream, grid.y = chunk of n_embd/V; the identity comb only
template <bool gated, typename T>
static __global__ void dsv4_hc_post_vec(
        const T * x, const T * residual, const T * post, T * dst,
        int n_embd, int hc, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1, int64_t sd1, int64_t sd2,
        float gate_scale_in, float gate_scale_out) {
    constexpr int V = hc_vec<T>::n;
    ggml_cuda_pdl_lc();
    const int     i0   = (blockIdx.y * blockDim.x + threadIdx.x) * V;
    const int64_t idst = blockIdx.x % hc;
    const int64_t it   = blockIdx.x / hc;
    if (i0 >= n_embd) {
        return;
    }
    ggml_cuda_pdl_sync();

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float xv[V], rv[V], out[V];
    hc_load(x + i0 + it*sx1, xv);
    hc_load(residual + i0 + idst*sr1 + it*sr2, rv);
#pragma unroll
    for (int j = 0; j < V; ++j) {
        float sum = xv[j] * p;
        sum += rv[j];
        out[j] = sum;
    }
    hc_store(dst + i0 + idst*sd1 + it*sd2, out);
}

static bool hc_vec_ok(int64_t n_embd, std::initializer_list<const void *> ptrs, std::initializer_list<int64_t> strides, int V) {
    if (n_embd % V != 0) {
        return false;
    }
    for (const void * p : ptrs) {
        if ((uintptr_t) p % 16 != 0) {
            return false;
        }
    }
    for (int64_t st : strides) {
        if (st % V != 0) {
            return false;
        }
    }
    return true;
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

static __global__ void dsv4_hc_pre_hc3_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        int64_t n_embd4,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw0,
        int64_t sw1,
        int64_t sd1_4,
        float   scale) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd4 * n_tokens;
    if (ir >= nr) {
        return;
    }
    const int64_t i4 = ir % n_embd4;
    const int64_t it = ir / n_embd4;

    const float w0 = weights[0*sw0 + it*sw1] * scale;
    const float w1 = weights[1*sw0 + it*sw1] * scale;
    const float w2 = weights[2*sw0 + it*sw1] * scale;

    const float4 * x4 = (const float4 *) x + i4 + it * sx2_4;
    const float4 s0 = x4[0];
    const float4 s1 = x4[sx1_4];
    const float4 s2 = x4[2 * sx1_4];

    float4 out;
    out.x = s0.x * w0 + s1.x * w1 + s2.x * w2;
    out.y = s0.y * w0 + s1.y * w1 + s2.y * w2;
    out.z = s0.z * w0 + s1.z * w1 + s2.z * w2;
    out.w = s0.w * w0 + s1.w * w1 + s2.w * w2;
    ((float4 *) dst)[i4 + it * sd1_4] = out;
}

// Fused DSV4_HC_PRE (hc == 3, F32) -> RMS_NORM -> MUL(norm_w) with optional inline Q8_1 cache output.
// Eliminates intermediate buffer write/read + separate rms_norm + separate quantize_q8_1 launches!
template <int block_size, int vpt, bool do_q8>
static __global__ void dsv4_hc_pre_rms_norm_mul_hc3_f32(
        const float * __restrict__ x,
        const float * __restrict__ hc_w,
        const float * __restrict__ norm_w,
        float *       __restrict__ dst,
        block_q8_1 *  __restrict__ q8_dst,
        int                        n_embd,
        int64_t                    sx1_4,
        int64_t                    sx2_4,
        int64_t                    sw0,
        int64_t                    sw1,
        int64_t                    sd1_4,
        int64_t                    q8_stride_row,
        float                      hc_scale,
        float                      eps) {
    const int it     = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = n_embd / 4;

    __shared__ float s_sum[32];

    const float w0 = hc_w[0 * sw0 + it * sw1] * hc_scale;
    const float w1 = hc_w[1 * sw0 + it * sw1] * hc_scale;
    const float w2 = hc_w[2 * sw0 + it * sw1] * hc_scale;

    const float4 * x4   = reinterpret_cast<const float4 *>(x) + it * sx2_4;
    const float4 * nw4  = reinterpret_cast<const float4 *>(norm_w);
    float4       * dst4 = reinterpret_cast<float4 *>(dst) + it * sd1_4;

    float4 xs[vpt];
    float  tmp = 0.0f;

    #pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            const float4 s0 = x4[i];
            const float4 s1 = x4[i + sx1_4];
            const float4 s2 = x4[i + 2 * sx1_4];
            float4 v;
            v.x = s0.x * w0 + s1.x * w1 + s2.x * w2;
            v.y = s0.y * w0 + s1.y * w1 + s2.y * w2;
            v.z = s0.z * w0 + s1.z * w1 + s2.z * w2;
            v.w = s0.w * w0 + s1.w * w1 + s2.w * w2;
            xs[k] = v;
            tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float inv_rms = rsqrtf(tmp / (float) n_embd + eps);

    #pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            const float4 m = nw4[i];
            float4 r;
            r.x = xs[k].x * inv_rms * m.x;
            r.y = xs[k].y * inv_rms * m.y;
            r.z = xs[k].z * inv_rms * m.z;
            r.w = xs[k].w * inv_rms * m.w;
            dst4[i] = r;
            if constexpr (do_q8) {
                xs[k] = r;
            }
        }
    }

    if constexpr (do_q8) {
        block_q8_1 * q8c = q8_dst + it * q8_stride_row;
        #pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int  i     = tid + k * block_size;
            const bool valid = i < ncols4;
            const float4 v   = valid ? xs[k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<8>(amax);

            const float  d  = amax / 127.0f;
            const int8_t q0 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.x / d);
            const int8_t q1 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.y / d);
            const int8_t q2 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.z / d);
            const int8_t q3 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.w / d);

            const int sum = warp_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

            if (valid) {
                block_q8_1 * b = q8c + (i >> 3);
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                reinterpret_cast<char4 *>(b->qs)[i & 7] = qv;
                if ((i & 7) == 0) {
                    b->ds = make_half2(d, d * (float) sum);
                }
            }
        }
        for (int ib = n_embd / QK8_1 + tid; ib < (int) q8_stride_row; ib += block_size) {
            block_q8_1 * b = q8c + ib;
            b->ds = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < QK8_1 / 4; ++j) {
                reinterpret_cast<int *>(b->qs)[j] = 0;
            }
        }
    }
}

void ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * pre_node, const ggml_tensor * rms_node, ggml_tensor * mul_node) {
    const ggml_tensor * x       = pre_node->src[0];
    const ggml_tensor * hc_w    = pre_node->src[1];
    const ggml_tensor * norm_w  = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[2];
    const float   hc_scale = ggml_get_op_params_f32(pre_node, 0);
    float         eps      = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const int64_t sx1_4 = (int64_t)(x->nb[1] / sizeof(float4));
    const int64_t sx2_4 = (int64_t)(x->nb[2] / sizeof(float4));
    const int64_t sw0   = (int64_t)(hc_w->nb[0] / sizeof(float));
    const int64_t sw1   = hc_w->ne[1] == 1 ? 0 : (int64_t)(hc_w->nb[1] / sizeof(float));
    const int64_t sd1_4 = (int64_t)(mul_node->nb[1] / sizeof(float4));

    block_q8_1 * q8_dst        = nullptr;
    int64_t      q8_stride_row = 0;
    if (ctx.curr_stream_no == 0 && n_tokens <= MMVQ_MAX_BATCH_SIZE && (n_embd % QK8_1) == 0 &&
            ggml_is_contiguous(mul_node)) {
        const int64_t n_embd_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
        void * q8_slot = ggml_cuda_q8_1_cache_reserve(ctx.device, mul_node, n_embd_padded);
        if (q8_slot != nullptr) {
            q8_dst        = static_cast<block_q8_1 *>(q8_slot);
            q8_stride_row = n_embd_padded / QK8_1;
        }
    }

    if (n_embd == 3072) {
        constexpr int block_size = 768; // 12 wave64s, vpt=1 -> 1 float4/thread, 0 loops, max HBM ILP
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) n_tokens, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
        if (q8_dst != nullptr) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 1, true>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, q8_dst, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, q8_stride_row, hc_scale, eps);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 1, false>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, nullptr, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, 0, hc_scale, eps);
        }
    } else if (n_embd <= 4096) {
        constexpr int block_size = 1024; // 16 wave64s, vpt=1
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) n_tokens, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
        if (q8_dst != nullptr) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 1, true>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, q8_dst, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, q8_stride_row, hc_scale, eps);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 1, false>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, nullptr, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, 0, hc_scale, eps);
        }
    } else if (n_embd <= 6144) {
        constexpr int block_size = 768; // 12 wave64s, vpt=2 -> up to 6144 floats (covers n_embd=5632)
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) n_tokens, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
        if (q8_dst != nullptr) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 2, true>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, q8_dst, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, q8_stride_row, hc_scale, eps);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 2, false>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, nullptr, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, 0, hc_scale, eps);
        }
    } else {
        GGML_ASSERT(n_embd <= 8192);
        constexpr int block_size = 512;
        const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) n_tokens, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
        if (q8_dst != nullptr) {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 4, true>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, q8_dst, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, q8_stride_row, hc_scale, eps);
        } else {
            ggml_cuda_kernel_launch(dsv4_hc_pre_rms_norm_mul_hc3_f32<block_size, 4, false>, lp,
                (const float *) x->data, (const float *) hc_w->data, (const float *) norm_w->data,
                (float *) mul_node->data, nullptr, (int) n_embd,
                sx1_4, sx2_4, sw0, sw1, sd1_4, 0, hc_scale, eps);
        }
    }
}

template <typename TComb>
static __global__ void dsv4_hc_post_hc3_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const TComb * __restrict__ comb,
        float * __restrict__ dst,
        int64_t n_embd4,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4) {
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd4 * n_tokens;
    if (ir >= nr) {
        return;
    }
    const int64_t i4 = ir % n_embd4;
    const int64_t it = ir / n_embd4;

    const float p0 = post[0*sp0 + it*sp1];
    const float p1 = post[1*sp0 + it*sp1];
    const float p2 = post[2*sp0 + it*sp1];

    const int64_t c_base = it * sc2;
    auto load_c = [&](int64_t r, int64_t c) -> float {
        const TComb v = comb[r*sc0 + c*sc1 + c_base];
        if constexpr (std::is_same<TComb, half>::value) {
            return __half2float(v);
        } else {
            return v;
        }
    };
    const float c00 = load_c(0, 0), c01 = load_c(0, 1), c02 = load_c(0, 2);
    const float c10 = load_c(1, 0), c11 = load_c(1, 1), c12 = load_c(1, 2);
    const float c20 = load_c(2, 0), c21 = load_c(2, 1), c22 = load_c(2, 2);

    const float4 xv = ((const float4 *) x)[i4 + it * sx1_4];
    const float4 * r4 = (const float4 *) residual + i4 + it * sr2_4;
    const float4 r0 = r4[0];
    const float4 r1 = r4[sr1_4];
    const float4 r2 = r4[2 * sr1_4];

    float4 * d4 = (float4 *) dst + i4 + it * sd2_4;
    d4[0] = make_float4(
        xv.x * p0 + r0.x * c00 + r1.x * c01 + r2.x * c02,
        xv.y * p0 + r0.y * c00 + r1.y * c01 + r2.y * c02,
        xv.z * p0 + r0.z * c00 + r1.z * c01 + r2.z * c02,
        xv.w * p0 + r0.w * c00 + r1.w * c01 + r2.w * c02);
    d4[sd1_4] = make_float4(
        xv.x * p1 + r0.x * c10 + r1.x * c11 + r2.x * c12,
        xv.y * p1 + r0.y * c10 + r1.y * c11 + r2.y * c12,
        xv.z * p1 + r0.z * c10 + r1.z * c11 + r2.z * c12,
        xv.w * p1 + r0.w * c10 + r1.w * c11 + r2.w * c12);
    d4[2 * sd1_4] = make_float4(
        xv.x * p2 + r0.x * c20 + r1.x * c21 + r2.x * c22,
        xv.y * p2 + r0.y * c20 + r1.y * c21 + r2.y * c22,
        xv.z * p2 + r0.z * c20 + r1.z * c21 + r2.z * c22,
        xv.w * p2 + r0.w * c20 + r1.w * c21 + r2.w * c22);
}

// Fused DSV4_HC_POST (hc == 3, F32) -> DSV4_HC_PRE -> RMS_NORM -> MUL(norm_w) (+ optional inline Q8_1 cache write).
// Writes both updated streams (post_dst) and normalized next-sublayer input (mul_dst + q8_dst) in one pass.
template <int block_size, int vpt, bool do_q8, typename TComb>
static __global__ void dsv4_hc_post_pre_rms_norm_mul_hc3_f32(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post_w,
        const TComb * __restrict__ comb,
        float *       __restrict__ post_dst,
        const float * __restrict__ pre_w,
        const float * __restrict__ norm_w,
        float *       __restrict__ mul_dst,
        block_q8_1 *  __restrict__ q8_dst,
        int                        n_embd,
        int64_t                    sx1_4,
        int64_t                    sr1_4,
        int64_t                    sr2_4,
        int64_t                    sp0,
        int64_t                    sp1,
        int64_t                    sc0,
        int64_t                    sc1,
        int64_t                    sc2,
        int64_t                    spd1_4,
        int64_t                    spd2_4,
        int64_t                    sw0,
        int64_t                    sw1,
        int64_t                    sd1_4,
        int64_t                    q8_stride_row,
        float                      hc_scale,
        float                      eps) {
    const int it     = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = n_embd / 4;

    __shared__ float s_sum[32];

    const float p0 = post_w[0 * sp0 + it * sp1];
    const float p1 = post_w[1 * sp0 + it * sp1];
    const float p2 = post_w[2 * sp0 + it * sp1];

    const int64_t c_base = it * sc2;
    auto load_c = [&](int64_t r, int64_t c) -> float {
        const TComb v = comb[r * sc0 + c * sc1 + c_base];
        if constexpr (std::is_same<TComb, half>::value) {
            return __half2float(v);
        } else {
            return v;
        }
    };
    const float c00 = load_c(0, 0), c01 = load_c(0, 1), c02 = load_c(0, 2);
    const float c10 = load_c(1, 0), c11 = load_c(1, 1), c12 = load_c(1, 2);
    const float c20 = load_c(2, 0), c21 = load_c(2, 1), c22 = load_c(2, 2);

    const float w0 = pre_w[0 * sw0 + it * sw1] * hc_scale;
    const float w1 = pre_w[1 * sw0 + it * sw1] * hc_scale;
    const float w2 = pre_w[2 * sw0 + it * sw1] * hc_scale;

    const float4 * x4    = reinterpret_cast<const float4 *>(x) + it * sx1_4;
    const float4 * r4    = reinterpret_cast<const float4 *>(residual) + it * sr2_4;
    float4       * pd4   = reinterpret_cast<float4 *>(post_dst) + it * spd2_4;
    const float4 * nw4   = reinterpret_cast<const float4 *>(norm_w);
    float4       * mdst4 = reinterpret_cast<float4 *>(mul_dst) + it * sd1_4;

    float4 xs[vpt];
    float  tmp = 0.0f;

    #pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            const float4 xv = x4[i];
            const float4 r0 = r4[i];
            const float4 r1 = r4[i + sr1_4];
            const float4 r2 = r4[i + 2 * sr1_4];

            const float4 d0 = make_float4(
                xv.x * p0 + r0.x * c00 + r1.x * c01 + r2.x * c02,
                xv.y * p0 + r0.y * c00 + r1.y * c01 + r2.y * c02,
                xv.z * p0 + r0.z * c00 + r1.z * c01 + r2.z * c02,
                xv.w * p0 + r0.w * c00 + r1.w * c01 + r2.w * c02);
            const float4 d1 = make_float4(
                xv.x * p1 + r0.x * c10 + r1.x * c11 + r2.x * c12,
                xv.y * p1 + r0.y * c10 + r1.y * c11 + r2.y * c12,
                xv.z * p1 + r0.z * c10 + r1.z * c11 + r2.z * c12,
                xv.w * p1 + r0.w * c10 + r1.w * c11 + r2.w * c12);
            const float4 d2 = make_float4(
                xv.x * p2 + r0.x * c20 + r1.x * c21 + r2.x * c22,
                xv.y * p2 + r0.y * c20 + r1.y * c21 + r2.y * c22,
                xv.z * p2 + r0.z * c20 + r1.z * c21 + r2.z * c22,
                xv.w * p2 + r0.w * c20 + r1.w * c21 + r2.w * c22);

            pd4[i]              = d0;
            pd4[i + spd1_4]     = d1;
            pd4[i + 2 * spd1_4] = d2;

            float4 v;
            v.x = d0.x * w0 + d1.x * w1 + d2.x * w2;
            v.y = d0.y * w0 + d1.y * w1 + d2.y * w2;
            v.z = d0.z * w0 + d1.z * w1 + d2.z * w2;
            v.w = d0.w * w0 + d1.w * w1 + d2.w * w2;
            xs[k] = v;
            tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float inv_rms = rsqrtf(tmp / (float) n_embd + eps);

    #pragma unroll
    for (int k = 0; k < vpt; ++k) {
        const int i = tid + k * block_size;
        if (i < ncols4) {
            const float4 m = nw4[i];
            float4 r;
            r.x = xs[k].x * inv_rms * m.x;
            r.y = xs[k].y * inv_rms * m.y;
            r.z = xs[k].z * inv_rms * m.z;
            r.w = xs[k].w * inv_rms * m.w;
            mdst4[i] = r;
            if constexpr (do_q8) {
                xs[k] = r;
            }
        }
    }

    if constexpr (do_q8) {
        block_q8_1 * q8c = q8_dst + it * q8_stride_row;
        #pragma unroll
        for (int k = 0; k < vpt; ++k) {
            const int  i     = tid + k * block_size;
            const bool valid = i < ncols4;
            const float4 v   = valid ? xs[k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<8>(amax);

            const float  d  = amax / 127.0f;
            const int8_t q0 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.x / d);
            const int8_t q1 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.y / d);
            const int8_t q2 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.z / d);
            const int8_t q3 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.w / d);

            const int sum = warp_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

            if (valid) {
                block_q8_1 * b = q8c + (i >> 3);
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                reinterpret_cast<char4 *>(b->qs)[i & 7] = qv;
                if ((i & 7) == 0) {
                    b->ds = make_half2(d, d * (float) sum);
                }
            }
        }
        for (int ib = n_embd / QK8_1 + tid; ib < (int) q8_stride_row; ib += block_size) {
            block_q8_1 * b = q8c + ib;
            b->ds = make_half2(0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < QK8_1 / 4; ++j) {
                reinterpret_cast<int *>(b->qs)[j] = 0;
            }
        }
    }
}

template <int block_size, int vpt, typename TComb>
static void launch_dsv4_hc_post_pre_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x, const ggml_tensor * residual, const ggml_tensor * post_w, const ggml_tensor * comb,
        ggml_tensor * post_dst, const ggml_tensor * pre_w, const ggml_tensor * norm_w, ggml_tensor * mul_dst,
        block_q8_1 * q8_dst, int64_t q8_stride_row, float hc_scale, float eps) {
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t sx1_4    = (int64_t)(x->nb[1] / sizeof(float4));
    const int64_t sr1_4    = (int64_t)(residual->nb[1] / sizeof(float4));
    const int64_t sr2_4    = (int64_t)(residual->nb[2] / sizeof(float4));
    const int64_t sp0      = (int64_t)(post_w->nb[0] / sizeof(float));
    const int64_t sp1      = post_w->ne[1] == 1 ? 0 : (int64_t)(post_w->nb[1] / sizeof(float));
    const int64_t sc0      = (int64_t)(comb->nb[0] / sizeof(TComb));
    const int64_t sc1      = (int64_t)(comb->nb[1] / sizeof(TComb));
    const int64_t sc2      = comb->ne[2] > 1 ? (int64_t)(comb->nb[2] / sizeof(TComb)) : 0;
    const int64_t spd1_4   = (int64_t)(post_dst->nb[1] / sizeof(float4));
    const int64_t spd2_4   = (int64_t)(post_dst->nb[2] / sizeof(float4));
    const int64_t sw0      = (int64_t)(pre_w->nb[0] / sizeof(float));
    const int64_t sw1      = pre_w->ne[1] == 1 ? 0 : (int64_t)(pre_w->nb[1] / sizeof(float));
    const int64_t sd1_4    = (int64_t)(mul_dst->nb[1] / sizeof(float4));

    const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) n_tokens, 1, 1), dim3(block_size, 1, 1), 0, ctx.stream());
    if (q8_dst != nullptr) {
        ggml_cuda_kernel_launch(dsv4_hc_post_pre_rms_norm_mul_hc3_f32<block_size, vpt, true, TComb>, lp,
            (const float *) x->data, (const float *) residual->data, (const float *) post_w->data, (const TComb *) comb->data,
            (float *) post_dst->data, (const float *) pre_w->data, (const float *) norm_w->data, (float *) mul_dst->data,
            q8_dst, (int) n_embd, sx1_4, sr1_4, sr2_4, sp0, sp1, sc0, sc1, sc2, spd1_4, spd2_4, sw0, sw1, sd1_4,
            q8_stride_row, hc_scale, eps);
    } else {
        ggml_cuda_kernel_launch(dsv4_hc_post_pre_rms_norm_mul_hc3_f32<block_size, vpt, false, TComb>, lp,
            (const float *) x->data, (const float *) residual->data, (const float *) post_w->data, (const TComb *) comb->data,
            (float *) post_dst->data, (const float *) pre_w->data, (const float *) norm_w->data, (float *) mul_dst->data,
            nullptr, (int) n_embd, sx1_4, sr1_4, sr2_4, sp0, sp1, sc0, sc1, sc2, spd1_4, spd2_4, sw0, sw1, sd1_4,
            0, hc_scale, eps);
    }
}

void ggml_cuda_op_dsv4_hc_post_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        ggml_tensor * post_node, const ggml_tensor * pre_node, const ggml_tensor * rms_node, ggml_tensor * mul_node) {
    const ggml_tensor * x        = post_node->src[0];
    const ggml_tensor * residual = post_node->src[1];
    const ggml_tensor * post_w   = post_node->src[2];
    const ggml_tensor * comb     = post_node->src[3];
    const ggml_tensor * pre_w    = pre_node->src[1];
    const ggml_tensor * norm_w   = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const float   hc_scale = ggml_get_op_params_f32(pre_node, 0);
    float         eps      = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    block_q8_1 * q8_dst        = nullptr;
    int64_t      q8_stride_row = 0;
    if (ctx.curr_stream_no == 0 && n_tokens <= MMVQ_MAX_BATCH_SIZE && (n_embd % QK8_1) == 0 &&
            ggml_is_contiguous(mul_node)) {
        const int64_t n_embd_padded = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
        void * q8_slot = ggml_cuda_q8_1_cache_reserve(ctx.device, mul_node, n_embd_padded);
        if (q8_slot != nullptr) {
            q8_dst        = static_cast<block_q8_1 *>(q8_slot);
            q8_stride_row = n_embd_padded / QK8_1;
        }
    }

    auto dispatch = [&](auto comb_tag) {
        using TComb = decltype(comb_tag);
        if (n_embd == 3072) {
            launch_dsv4_hc_post_pre_rms_norm_mul<768, 1, TComb>(ctx, x, residual, post_w, comb, post_node, pre_w, norm_w, mul_node, q8_dst, q8_stride_row, hc_scale, eps);
        } else if (n_embd <= 4096) {
            launch_dsv4_hc_post_pre_rms_norm_mul<1024, 1, TComb>(ctx, x, residual, post_w, comb, post_node, pre_w, norm_w, mul_node, q8_dst, q8_stride_row, hc_scale, eps);
        } else if (n_embd <= 6144) {
            launch_dsv4_hc_post_pre_rms_norm_mul<768, 2, TComb>(ctx, x, residual, post_w, comb, post_node, pre_w, norm_w, mul_node, q8_dst, q8_stride_row, hc_scale, eps);
        } else {
            GGML_ASSERT(n_embd <= 8192);
            launch_dsv4_hc_post_pre_rms_norm_mul<512, 4, TComb>(ctx, x, residual, post_w, comb, post_node, pre_w, norm_w, mul_node, q8_dst, q8_stride_row, hc_scale, eps);
        }
    };
    if (comb->type == GGML_TYPE_F16) {
        dispatch(half{});
    } else {
        dispatch(float{});
    }
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int64_t sw1 = (!gated && weights->ne[1] == 1) ? 0 : (int64_t)(nbw1 / sizeof(T));

    GGML_ASSERT(!(gated && affine));

    if constexpr (std::is_same<T, float>::value) {
        if (!gated && !affine && hc == 3 && (n_embd & 3) == 0 &&
                nbx0 == sizeof(float) && nbd0 == sizeof(float) &&
                (nbx1 & 15) == 0 && (nbx2 & 15) == 0 && (nbd1 & 15) == 0 &&
                (((uintptr_t) x->data) & 15) == 0 && (((uintptr_t) dst->data) & 15) == 0) {
            const int64_t n_embd4 = n_embd / 4;
            const int64_t nr4 = n_embd4 * n_tokens;
            const int block_size = 256;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((nr4 + block_size - 1) / block_size, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_hc_pre_hc3_f32_vec4, launch_params,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd4, n_tokens,
                    (int64_t)(nbx1 / sizeof(float4)), (int64_t)(nbx2 / sizeof(float4)),
                    (int64_t)(nbw0 / sizeof(float)), sw1,
                    (int64_t)(nbd1 / sizeof(float4)), scale);
            return;
        }
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    {
        constexpr int V = hc_vec<T>::n;
        const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T), sx2 = nbx2 / sizeof(T);
        const int64_t sw0 = nbw0 / sizeof(T), sw1 = nbw1 / sizeof(T), sw2 = nbw2 / sizeof(T);
        const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T);
        const bool w_ok = gated ? (sw0 == 1 && sw1 % V == 0 && sw2 % V == 0 && (uintptr_t) weights->data % 16 == 0) : true;
        // small token counts are latency bound: the scalar kernel spreads them over more blocks
        if (n_tokens >= 32 && !affine && sx0 == 1 && sd0 == 1 && w_ok && n_embd <= INT_MAX && hc <= INT_MAX && n_tokens <= INT_MAX &&
                hc_vec_ok(n_embd, { x->data, dst->data }, { sx1, sx2, sd1 }, V)) {
            const int nv = (int) (n_embd / V);
            const int bs = std::min(nv, 256);
            const dim3 grid_v((unsigned) n_tokens, (nv + bs - 1) / bs, 1);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_v, dim3(bs, 1, 1), 0, ctx.stream());
            auto kv = gated ? dsv4_hc_pre_vec<true, T> : dsv4_hc_pre_vec<false, T>;
            ggml_cuda_kernel_launch(kv, lp, (const T *) x->data, (const T *) weights->data, (T *) dst->data,
                    (int) n_embd, (int) hc, sx1, sx2, sw0, sw1, sw2, sd1, scale);
            return;
        }
    }
    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), sw1, nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type || (dst->type == GGML_TYPE_F32 && comb->type == GGML_TYPE_F16));

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = (comb && comb->ne[2] > 1) ? comb->nb[2] : 0;
    const int64_t sp1 = post->ne[1] == 1 ? 0 : (int64_t)(nbp1 / sizeof(T));

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if constexpr (std::is_same<T, float>::value) {
        if (!gated && comb != nullptr && hc == 3 && (n_embd & 3) == 0 &&
                nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float) &&
                (nbx1 & 15) == 0 && (nbr1 & 15) == 0 && (nbr2 & 15) == 0 && (nbd1 & 15) == 0 && (nbd2 & 15) == 0 &&
                (((uintptr_t) x->data) & 15) == 0 && (((uintptr_t) residual->data) & 15) == 0 && (((uintptr_t) dst->data) & 15) == 0) {
            const int64_t n_embd4 = n_embd / 4;
            const int64_t nr4 = n_embd4 * n_tokens;
            const int block_size = 256;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((nr4 + block_size - 1) / block_size, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
            if (comb->type == GGML_TYPE_F16) {
                ggml_cuda_kernel_launch(dsv4_hc_post_hc3_f32_vec4<half>, launch_params,
                        (const float *) x->data, (const float *) residual->data,
                        (const float *) post->data, (const half *) comb->data, (float *) dst->data,
                        n_embd4, n_tokens,
                        (int64_t)(nbx1 / sizeof(float4)),
                        (int64_t)(nbr1 / sizeof(float4)), (int64_t)(nbr2 / sizeof(float4)),
                        (int64_t)(nbp0 / sizeof(float)), sp1,
                        (int64_t)(nbc0 / sizeof(half)), (int64_t)(nbc1 / sizeof(half)), (int64_t)(nbc2 / sizeof(half)),
                        (int64_t)(nbd1 / sizeof(float4)), (int64_t)(nbd2 / sizeof(float4)));
            } else {
                ggml_cuda_kernel_launch(dsv4_hc_post_hc3_f32_vec4<float>, launch_params,
                        (const float *) x->data, (const float *) residual->data,
                        (const float *) post->data, (const float *) comb->data, (float *) dst->data,
                        n_embd4, n_tokens,
                        (int64_t)(nbx1 / sizeof(float4)),
                        (int64_t)(nbr1 / sizeof(float4)), (int64_t)(nbr2 / sizeof(float4)),
                        (int64_t)(nbp0 / sizeof(float)), sp1,
                        (int64_t)(nbc0 / sizeof(float)), (int64_t)(nbc1 / sizeof(float)), (int64_t)(nbc2 / sizeof(float)),
                        (int64_t)(nbd1 / sizeof(float4)), (int64_t)(nbd2 / sizeof(float4)));
            }
            return;
        }
    }

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    {
        constexpr int V = hc_vec<T>::n;
        const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T);
        const int64_t sr0 = nbr0 / sizeof(T), sr1 = nbr1 / sizeof(T), sr2 = nbr2 / sizeof(T);
        const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T), sd2 = nbd2 / sizeof(T);
        if (n_tokens >= 32 && !comb && sx0 == 1 && sr0 == 1 && sd0 == 1 && n_embd <= INT_MAX && hc <= INT_MAX && hc * n_tokens <= INT_MAX &&
                hc_vec_ok(n_embd, { x->data, residual->data, dst->data }, { sx1, sr1, sr2, sd1, sd2 }, V)) {
            const int nv = (int) (n_embd / V);
            const int bs = std::min(nv, 256);
            const dim3 grid_v((unsigned) (hc * n_tokens), (nv + bs - 1) / bs, 1);
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_v, dim3(bs, 1, 1), 0, ctx.stream());
            auto kv = gated ? dsv4_hc_post_vec<true, T> : dsv4_hc_post_vec<false, T>;
            ggml_cuda_kernel_launch(kv, lp, (const T *) x->data, (const T *) residual->data, (const T *) post->data, (T *) dst->data,
                    (int) n_embd, (int) hc, sx1, sr1, sr2, nbp0 / sizeof(T), nbp1 / sizeof(T), sd1, sd2, gate_in, gate_out);
            return;
        }
    }

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), sp1,
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}
