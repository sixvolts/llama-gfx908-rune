#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "mmvq.cuh"
#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

static __global__ void softcap_relu_sqr_f32(const float * __restrict__ x, float * __restrict__ dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    const float v = x[i];
    if (scale > 0.0f && softcap > 0.0f && v <= 0.0f) {
        dst[i] = 0.0f;
    } else {
        const float r = fmaxf(tanhf(scale * v) * softcap, 0.0f);
        dst[i] = r * r;
    }
}

static __device__ __forceinline__ float softcap_relu_sqr_scalar(float v, float scale, float softcap) {
    if (scale > 0.0f && softcap > 0.0f && v <= 0.0f) {
        return 0.0f;
    }
    const float r = fmaxf(tanhf(scale * v) * softcap, 0.0f);
    return r * r;
}

static __global__ void softcap_relu_sqr_f32_q8_1(
        const float * __restrict__ x,
        float *       __restrict__ dst,
        block_q8_1 *  __restrict__ q8_dst,
        const float                scale,
        const float                softcap,
        const int                  ne0,
        const int                  q8_stride_row) {
    const int row    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int ncols4 = ne0 >> 2;

    const float4 * x4   = reinterpret_cast<const float4 *>(x + (int64_t) row * ne0);
    float4       * dst4 = reinterpret_cast<float4 *>(dst + (int64_t) row * ne0);
    block_q8_1   * q8c  = q8_dst + (int64_t) row * q8_stride_row;

    for (int i = tid; i < ncols4; i += blockDim.x) {
        const float4 xv = x4[i];
        float4 v;
        v.x = softcap_relu_sqr_scalar(xv.x, scale, softcap);
        v.y = softcap_relu_sqr_scalar(xv.y, scale, softcap);
        v.z = softcap_relu_sqr_scalar(xv.z, scale, softcap);
        v.w = softcap_relu_sqr_scalar(xv.w, scale, softcap);
        dst4[i] = v;

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);
        const float  d  = amax / 127.0f;
        const int8_t q0 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.x / d);
        const int8_t q1 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.y / d);
        const int8_t q2 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.z / d);
        const int8_t q3 = !(d > 0.0f) ? 0 : (int8_t) roundf(v.w / d);
        const int sum = warp_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);

        block_q8_1 * b = q8c + (i >> 3);
        char4 qv;
        qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
        reinterpret_cast<char4 *>(b->qs)[i & 7] = qv;
        if ((i & 7) == 0) {
            b->ds = make_half2(d, d * (float) sum);
        }
    }
    for (int ib = ne0 / QK8_1 + tid; ib < q8_stride_row; ib += blockDim.x) {
        block_q8_1 * b = q8c + ib;
        b->ds = make_half2(0.0f, 0.0f);
        #pragma unroll
        for (int j = 0; j < QK8_1 / 4; ++j) {
            reinterpret_cast<int *>(b->qs)[j] = 0;
        }
    }
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE + GGML_UNARY_OP_RELU + GGML_OP_SQR
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale2, ggml_tensor * scale1) {
    const ggml_tensor * src0 = scale1->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) scale1->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) scale2->op_params + 0, sizeof(float));

    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = dst->ne[1] * dst->ne[2] * dst->ne[3];
    if (ctx.curr_stream_no == 0 && (ne0 % QK8_1) == 0 && nrows > 0 && nrows <= 64 &&
            (((uintptr_t) src0_d) & 15) == 0 && (((uintptr_t) dst_d) & 15) == 0 &&
            ggml_is_contiguous(dst)) {
        const int64_t ne0_padded = GGML_PAD(ne0, MATRIX_ROW_PADDING);
        void * q8_slot = ggml_cuda_q8_1_cache_reserve(ctx.device, dst, ne0_padded);
        if (q8_slot != nullptr) {
            const int block_size = (ne0 / 4 <= 256) ? 256 : 512;
            const ggml_cuda_kernel_launch_params lp(dim3((unsigned int) nrows, 1, 1), dim3(block_size, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32_q8_1, lp,
                src0_d, dst_d, static_cast<block_q8_1 *>(q8_slot),
                scale, softcap, (int) ne0, (int)(ne0_padded / QK8_1));
            return;
        }
    }

    const int k = ggml_nelements(src0);
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_relu_sqr_f32, launch_params, src0_d, dst_d, scale, softcap, k);
}
