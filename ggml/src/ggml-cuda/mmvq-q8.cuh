#pragma once

#include "common.cuh"

// Dense Q8_0 GEMV for 1..8 columns on CDNA (wave64): bit-identical to mul_mat_vec_q<Q8_0, ncols> (same lane
// partition, accumulation order and reductions) with the K loop unrolled at compile time, chunked upfront loads
// and 8-byte weight loads. Returns false (caller falls back) for unsupported shapes. GGML_MMVQ_Q8_V2=0 disables.
bool ggml_cuda_mmvq_q8_v2(
        const void * vx, const void * vy, float * dst, int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst, int nsamples_x, int nsamples_dst, cudaStream_t stream);

// Multi-output Q8_0 GEMV for 2..6 consecutive projections sharing the same Q8_1 input (K=5632, 1..8 cols, CDNA).
static constexpr int GGML_CUDA_MMVQ_Q8_MULTI_MAX = 6;

struct ggml_cuda_mmvq_q8_multi_args {
    const void * vx[GGML_CUDA_MMVQ_Q8_MULTI_MAX];
    float      * dst[GGML_CUDA_MMVQ_Q8_MULTI_MAX];
    int          nrows[GGML_CUDA_MMVQ_Q8_MULTI_MAX];
    int          stride_row_x[GGML_CUDA_MMVQ_Q8_MULTI_MAX];
    int          stride_col_dst[GGML_CUDA_MMVQ_Q8_MULTI_MAX];
    int          block_end[GGML_CUDA_MMVQ_Q8_MULTI_MAX];
    int          n_outs;
};

bool ggml_cuda_mmvq_q8_v2_multi(
        const ggml_cuda_mmvq_q8_multi_args & args, const void * vy, int ncols_x, int ncols_dst, int stride_col_y, cudaStream_t stream);

// Short rows (K = 128 / 256 / 512), 1..8 columns, optional channels (batched matmul): several rows per wave,
// bit-identical to mul_mat_vec_q<Q8_0>. Returns false for other shapes. GGML_MMVQ_Q8_SMALLK=0 disables.
bool ggml_cuda_mmvq_q8_smallk(
        const void * vx, const void * vy, float * dst, int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst, cudaStream_t stream);
