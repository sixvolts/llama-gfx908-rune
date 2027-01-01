#include "mmvq-q8.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "vecdotq.cuh"

#include <cstdlib>
#include <cstring>

// Ported from glm53 (2b26199b3) and extended for NemoChonk-Flash-422B Q8_0 K dimensions on CDNA (wave64).
// Replays mul_mat_vec_q<GGML_TYPE_Q8_0, ncols_dst>'s exact lane partition and accumulation order:
//   NW = 2 (1..4 columns, bpi = 32 blocks/iter) or NW = 1 (5..8 columns, bpi = 16 blocks/iter),
//   kbx = tid/4 + it*bpi, kqs = 2*(tid%4), 8-byte weight loads (2-byte aligned inside 34-byte block_q8_0;
//   CDNA global loads handle this natively without splitting into two 16-bit get_int_b2 loads).
template <int NB, int ncols, int RPB, int NW = 2, int CH = 1 << 20>
static __global__ void __launch_bounds__(64*NW, 1) mmvq_q8_0_v2(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int nrows, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    constexpr int warp_size = 64;
    constexpr int nwarps    = NW;
    constexpr int qi        = QI8_0;                 // 8
    constexpr int vdr       = VDR_Q8_0_Q8_1_MMVQ;    // 2
    constexpr int bpi       = vdr*nwarps*warp_size/qi;   // blocks per iteration: 32 (2 warps) or 16 (1 warp)
    constexpr int NIT       = (NB + bpi - 1)/bpi;
    constexpr int C         = CH < NIT ? CH : NIT;   // iterations per load chunk

    const int tid  = warp_size*threadIdx.y + threadIdx.x;
    const int row0 = RPB*blockIdx.x;
    const int kb_l = tid/(qi/vdr);
    const int kqs  = vdr*(tid % (qi/vdr));

    float tmp[ncols][RPB] = {{0.0f}};

#pragma unroll
    for (int it0 = 0; it0 < NIT; it0 += C) {
        int  v[C][RPB][vdr];
        half dw[C][RPB];
        int  u[C][ncols][vdr];
        half du[C][ncols];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int kbx = kb_l + (it0 + c)*bpi;
            if (it0 + c < NIT && kbx < NB) {
#pragma unroll
                for (int i = 0; i < RPB; ++i) {
                    const block_q8_0 * bq = (const block_q8_0 *) vx + (row0 + i)*stride_row_x + kbx;
                    if (RPB == 1 || row0 + i < nrows) {
                        int2 q;
                        __builtin_memcpy(&q, bq->qs + 4*kqs, sizeof(q));
                        v[c][i][0] = q.x;
                        v[c][i][1] = q.y;
                        dw[c][i]   = bq->d;
                    } else {
                        v[c][i][0] = 0; v[c][i][1] = 0; dw[c][i] = __float2half(0.0f);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    const block_q8_1 * by = (const block_q8_1 *) vy + j*stride_col_y + kbx;
                    u[c][j][0] = get_int_b4(by->qs, kqs);
                    u[c][j][1] = get_int_b4(by->qs, kqs + 1);
                    du[c][j]   = __low2half(by->ds);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int kbx = kb_l + (it0 + c)*bpi;
            if (it0 + c < NIT && kbx < NB) {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
#pragma unroll
                    for (int i = 0; i < RPB; ++i) {
                        tmp[j][i] += vec_dot_q8_0_q8_1_impl<float, vdr>(v[c][i], u[c][j], dw[c][i], du[c][j]);
                    }
                }
            }
        }
    }

    if constexpr (nwarps > 1) {
        __shared__ float tmp_shared[nwarps-1][ncols][RPB][warp_size];
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
#pragma unroll
                for (int i = 0; i < RPB; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += tmp_shared[0][j][i][threadIdx.x];
            }
        }
    }
    // warp_reduce_sum<64> per accumulator, level by level (exact xor butterfly)
#pragma unroll
    for (int offset = warp_size/2; offset > 0; offset >>= 1) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += ggml_cuda_shfl_xor(tmp[j][i], offset, warp_size);
            }
        }
    }
    dst += row0;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            if ((int) threadIdx.x == i && (RPB == 1 || row0 + i < nrows)) {
                dst[j*stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

template <int NB, int ncols, int RPB, int NW = 2, int CH = 1 << 20>
static void mmvq_q8_0_v2_launch(const void * vx, const void * vy, float * dst, int nrows, int stride_row_x, int stride_col_y,
        int stride_col_dst, cudaStream_t stream) {
    const dim3 block_nums((nrows + RPB - 1)/RPB, 1, 1);
    const dim3 block_dims(64, NW, 1);
    mmvq_q8_0_v2<NB, ncols, RPB, NW, CH><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

template <int NB, int ncols>
static void mmvq_q8_0_v2_rpb(int rpb, const void * vx, const void * vy, float * dst, int nrows, int stride_row_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    // Only instantiate the winning (RPB, CH) pairs for each (NB, ncols) to keep gfx908 codegen fast and spill-free.
    if constexpr (ncols == 1) {
        if constexpr (NB >= 352) {
            mmvq_q8_0_v2_launch<NB, 1, 1, 2, 2>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        } else {
            mmvq_q8_0_v2_launch<NB, 1, 1, 2, 1 << 20>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        }
        return;
    } else if constexpr (NB >= 224) {
        // Long rows (K >= 7168) at 2..4 columns: chunk 1 avoids VGPR spills completely.
        if (rpb == 1) {
            mmvq_q8_0_v2_launch<NB, ncols, 1, 2, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        } else if (rpb >= 4) {
            mmvq_q8_0_v2_launch<NB, ncols, 4, 2, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        } else {
            mmvq_q8_0_v2_launch<NB, ncols, 2, 2, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        }
        return;
    } else if constexpr (NB >= 176) {
        // K = 5632 / 6144 at 2..4 columns: chunk 2 balances occupancy vs load batching (overridable to ch=1 via env).
        static const int ch_env = getenv("GGML_MMVQ_Q8_CH24") ? atoi(getenv("GGML_MMVQ_Q8_CH24")) : 2;
        if (ch_env == 1) {
            if (rpb == 1) {
                mmvq_q8_0_v2_launch<NB, ncols, 1, 2, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else if (rpb >= 4) {
                mmvq_q8_0_v2_launch<NB, ncols, 4, 2, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mmvq_q8_0_v2_launch<NB, ncols, 2, 2, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
        } else {
            if (rpb == 1) {
                mmvq_q8_0_v2_launch<NB, ncols, 1, 2, 2>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else if (rpb >= 4) {
                mmvq_q8_0_v2_launch<NB, ncols, 4, 2, 2>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mmvq_q8_0_v2_launch<NB, ncols, 2, 2, 2>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
        }
        return;
    } else {
        // Short/medium rows (K <= 4096) at 2..4 columns: all loads up front fit in VGPRs.
        if (rpb == 1) {
            mmvq_q8_0_v2_launch<NB, ncols, 1, 2, 1 << 20>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        } else if (rpb >= 4) {
            mmvq_q8_0_v2_launch<NB, ncols, 4, 2, 1 << 20>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        } else {
            mmvq_q8_0_v2_launch<NB, ncols, 2, 2, 1 << 20>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
        }
    }
}

template <int NB, int ncols>
static void mmvq_q8_0_v2_wide(int nrows, const void * vx, const void * vy, float * dst, int stride_row_x, int stride_col_y,
        int stride_col_dst, cudaStream_t stream) {
    static const int rpb_env   = getenv("GGML_MMVQ_Q8_RPB8")       ? atoi(getenv("GGML_MMVQ_Q8_RPB8"))       : 4;
    static const int rpb_small = getenv("GGML_MMVQ_Q8_RPB8_SMALL") ? atoi(getenv("GGML_MMVQ_Q8_RPB8_SMALL")) : 1;
    const int rpb = rpb_small > 0 && nrows <= 512 ? rpb_small : rpb_env;
    if (rpb == 1) {
        mmvq_q8_0_v2_launch<NB, ncols, 1, 1, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
    } else if (rpb >= 4) {
        mmvq_q8_0_v2_launch<NB, ncols, 4, 1, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
    } else {
        mmvq_q8_0_v2_launch<NB, ncols, 2, 1, 1>(vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream);
    }
}

template <int NB>
static void mmvq_q8_0_v2_ncols(int ncols, const void * vx, const void * vy, float * dst, int nrows, int stride_row_x,
        int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    static const int rpb_env   = getenv("GGML_MMVQ_Q8_RPB")       ? atoi(getenv("GGML_MMVQ_Q8_RPB"))       : 0;
    static const int rpb_small = getenv("GGML_MMVQ_Q8_RPB_SMALL") ? atoi(getenv("GGML_MMVQ_Q8_RPB_SMALL")) : 1;
    const int rpb = rpb_env > 0 ? rpb_env : (ncols == 1 ? 1 : (rpb_small > 0 && nrows <= 512 ? rpb_small : (nrows >= 2048 ? 4 : 2)));
    switch (ncols) {
        case 1: mmvq_q8_0_v2_rpb<NB, 1>(rpb, vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 2: mmvq_q8_0_v2_rpb<NB, 2>(rpb, vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 3: mmvq_q8_0_v2_rpb<NB, 3>(rpb, vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 4: mmvq_q8_0_v2_rpb<NB, 4>(rpb, vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 5: mmvq_q8_0_v2_wide<NB, 5>(nrows, vx, vy, dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 6: mmvq_q8_0_v2_wide<NB, 6>(nrows, vx, vy, dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 7: mmvq_q8_0_v2_wide<NB, 7>(nrows, vx, vy, dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: mmvq_q8_0_v2_wide<NB, 8>(nrows, vx, vy, dst, stride_row_x, stride_col_y, stride_col_dst, stream); break;
    }
}

// Short rows (K = 128 / 256 / 512, i.e. NB = 4 / 8 / 16 blocks): packs 64/(4*NB) rows per wave.
template <int NB, int ncols, int R>
static __global__ void __launch_bounds__(64, 1) mmvq_q8_0_smallk(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int nrows, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst) {
    constexpr int qi  = QI8_0;                 // 8
    constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;    // 2
    constexpr int LPR = NB*(qi/vdr);           // lanes per row: 16 / 32 / 64
    constexpr int RW  = 64/LPR;                // rows per wave pass

    const int lane = threadIdx.x;
    const int sub  = lane/LPR;
    const int l    = lane % LPR;
    const int kbx  = l/(qi/vdr);
    const int kqs  = vdr*(l % (qi/vdr));
    const int ch   = blockIdx.y;
    const int row0 = blockIdx.x*(R*RW) + sub;

    const block_q8_0 * x = (const block_q8_0 *) vx + (ch/channel_ratio)*stride_channel_x + kbx;
    const block_q8_1 * y = (const block_q8_1 *) vy + ch*stride_channel_y + kbx;

    int  v[R][vdr];
    half dw[R];
    int  u[ncols][vdr];
    half du[ncols];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r*RW;
        if (row < nrows) {
            const block_q8_0 * bq = x + row*stride_row_x;
            int2 q;
            __builtin_memcpy(&q, bq->qs + 4*kqs, sizeof(q));
            v[r][0] = q.x;
            v[r][1] = q.y;
            dw[r]   = bq->d;
        } else {
            v[r][0] = 0; v[r][1] = 0; dw[r] = __float2half(0.0f);
        }
    }
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        const block_q8_1 * by = y + j*stride_col_y;
        u[j][0] = get_int_b4(by->qs, kqs);
        u[j][1] = get_int_b4(by->qs, kqs + 1);
        du[j]   = __low2half(by->ds);
    }

    float tmp[ncols][R] = {{0.0f}};
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            tmp[j][r] += vec_dot_q8_0_q8_1_impl<float, vdr>(v[r], u[j], dw[r], du[j]);
        }
    }
#pragma unroll
    for (int offset = LPR/2; offset > 0; offset >>= 1) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                tmp[j][r] += ggml_cuda_shfl_xor(tmp[j][r], offset, 64);
            }
        }
    }
    if (l == 0) {
        dst += ch*stride_channel_dst;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r*RW;
            if (row < nrows) {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    dst[j*stride_col_dst + row] = tmp[j][r];
                }
            }
        }
    }
}

template <int NB, int ncols>
static void mmvq_q8_0_smallk_r(int r, const void * vx, const void * vy, float * dst, int nrows, int stride_row_x, int stride_col_y,
        int stride_col_dst, int nchannels_dst, int channel_ratio, int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        cudaStream_t stream) {
    constexpr int RW = 64/(4*NB);
    const dim3 block_dims(64, 1, 1);
#define MMVQ_Q8_SMALLK(R) do { \
        const dim3 block_nums((nrows + R*RW - 1)/(R*RW), nchannels_dst, 1); \
        mmvq_q8_0_smallk<NB, ncols, R><<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, nrows, stride_row_x, stride_col_y, \
            stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst); } while (0)
    switch (r) {
        case 1:  MMVQ_Q8_SMALLK(1); break;
        case 2:  MMVQ_Q8_SMALLK(2); break;
        case 8:  MMVQ_Q8_SMALLK(8); break;
        default: MMVQ_Q8_SMALLK(4); break;
    }
#undef MMVQ_Q8_SMALLK
    CUDA_CHECK(cudaGetLastError());
}

template <int NB>
static void mmvq_q8_0_smallk_ncols(int ncols, int r, const void * vx, const void * vy, float * dst, int nrows, int stride_row_x,
        int stride_col_y, int stride_col_dst, int nchannels_dst, int channel_ratio, int stride_channel_x, int stride_channel_y,
        int stride_channel_dst, cudaStream_t stream) {
#define MMVQ_Q8_SMALLK_N(N) mmvq_q8_0_smallk_r<NB, N>(r, vx, vy, dst, nrows, stride_row_x, stride_col_y, stride_col_dst, \
        nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stream)
    switch (ncols) {
        case 1: MMVQ_Q8_SMALLK_N(1); break;
        case 2: MMVQ_Q8_SMALLK_N(2); break;
        case 3: MMVQ_Q8_SMALLK_N(3); break;
        case 4: MMVQ_Q8_SMALLK_N(4); break;
        case 5: MMVQ_Q8_SMALLK_N(5); break;
        case 6: MMVQ_Q8_SMALLK_N(6); break;
        case 7: MMVQ_Q8_SMALLK_N(7); break;
        default: MMVQ_Q8_SMALLK_N(8); break;
    }
#undef MMVQ_Q8_SMALLK_N
}

bool ggml_cuda_mmvq_q8_smallk(
        const void * vx, const void * vy, float * dst, int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    static const bool enabled = !getenv("GGML_MMVQ_Q8_SMALLK") || atoi(getenv("GGML_MMVQ_Q8_SMALLK")) != 0;
    static const int  r_env   = getenv("GGML_MMVQ_Q8_SMALLK_R") ? atoi(getenv("GGML_MMVQ_Q8_SMALLK_R")) : 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!enabled || !GGML_CUDA_CC_IS_CDNA(cc) || ncols_dst < 1 || ncols_dst > 8 || nchannels_x < 1 ||
        nchannels_y != nchannels_dst || nchannels_dst % nchannels_x != 0) {
        return false;
    }
    const int channel_ratio = nchannels_dst/nchannels_x;
    const int r = r_env > 0 ? r_env : (ncols_x == 128 ? 2 : 4);
    switch (ncols_x) {
        case 128: mmvq_q8_0_smallk_ncols< 4>(ncols_dst, r, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                      nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stream); return true;
        case 256: mmvq_q8_0_smallk_ncols< 8>(ncols_dst, r, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                      nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stream); return true;
        case 512: mmvq_q8_0_smallk_ncols<16>(ncols_dst, r, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                      nchannels_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, stream); return true;
        default: return false;
    }
#else
    GGML_UNUSED_VARS(vx, vy, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y,
        nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst, stream);
    return false;
#endif
}

bool ggml_cuda_mmvq_q8_v2(
        const void * vx, const void * vy, float * dst, int ncols_x, int nrows_x, int ncols_dst,
        int stride_row_x, int stride_col_y, int stride_col_dst,
        int nchannels_x, int nchannels_y, int nchannels_dst, int nsamples_x, int nsamples_dst, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    static const bool enabled = !getenv("GGML_MMVQ_Q8_V2") || atoi(getenv("GGML_MMVQ_Q8_V2")) != 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    static const bool wide = !getenv("GGML_MMVQ_Q8_V2_WIDE") || atoi(getenv("GGML_MMVQ_Q8_V2_WIDE")) != 0;
    if (!enabled || !GGML_CUDA_CC_IS_CDNA(cc) || ncols_dst < 1 || ncols_dst > (wide ? 8 : 4) ||
        nchannels_x != 1 || nchannels_y != 1 || nchannels_dst != 1 || nsamples_x != 1 || nsamples_dst != 1) {
        return false;
    }
    static const bool longk = !getenv("GGML_MMVQ_Q8_LONGK") || atoi(getenv("GGML_MMVQ_Q8_LONGK")) != 0;
    switch (ncols_x) {
        case   384: mmvq_q8_0_v2_ncols< 12>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case   640: mmvq_q8_0_v2_ncols< 20>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  1536: mmvq_q8_0_v2_ncols< 48>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  1792: mmvq_q8_0_v2_ncols< 56>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  2048: mmvq_q8_0_v2_ncols< 64>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  2560: mmvq_q8_0_v2_ncols< 80>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  4096: mmvq_q8_0_v2_ncols<128>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  5632: mmvq_q8_0_v2_ncols<176>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  6144: mmvq_q8_0_v2_ncols<192>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  7168: mmvq_q8_0_v2_ncols<224>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case  8192: mmvq_q8_0_v2_ncols<256>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case 11264: if (ncols_dst > 1 && ncols_dst < 5 && !longk) { return false; }
                    mmvq_q8_0_v2_ncols<352>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case 12288: if (ncols_dst > 1 && ncols_dst < 5 && !longk) { return false; }
                    mmvq_q8_0_v2_ncols<384>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case 16384: if (ncols_dst > 1 && ncols_dst < 5 && !longk) { return false; }
                    mmvq_q8_0_v2_ncols<512>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        case 22528: if (ncols_dst > 1 && ncols_dst < 5 && !longk) { return false; }
                    mmvq_q8_0_v2_ncols<704>(ncols_dst, vx, vy, dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); return true;
        default: return false;
    }
#else
    GGML_UNUSED_VARS(vx, vy, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y,
        nchannels_dst, nsamples_x, nsamples_dst, stream);
    return false;
#endif
}

template <int NB, int ncols, int RPB, int NW = 2, int CH = 2>
static __global__ void __launch_bounds__(64*NW, 1) mmvq_q8_0_v2_multi(
        const ggml_cuda_mmvq_q8_multi_args args, const void * __restrict__ vy, const int stride_col_y) {
    constexpr int warp_size = 64;
    constexpr int nwarps    = NW;
    constexpr int qi        = QI8_0;
    constexpr int vdr       = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int bpi       = vdr*nwarps*warp_size/qi;
    constexpr int NIT       = (NB + bpi - 1)/bpi;
    constexpr int C         = CH < NIT ? CH : NIT;

    int m = 0;
    int blk0 = 0;
#pragma unroll
    for (int k = 0; k < GGML_CUDA_MMVQ_Q8_MULTI_MAX; ++k) {
        if (k < args.n_outs && (int) blockIdx.x >= args.block_end[k]) {
            m = k + 1;
            blk0 = args.block_end[k];
        }
    }
    const void * __restrict__ vx = args.vx[m];
    float      * __restrict__ dst = args.dst[m];
    const int nrows          = args.nrows[m];
    const int stride_row_x   = args.stride_row_x[m];
    const int stride_col_dst = args.stride_col_dst[m];
    const int row0           = RPB * ((int) blockIdx.x - blk0);

    const int tid  = warp_size*threadIdx.y + threadIdx.x;
    const int kb_l = tid/(qi/vdr);
    const int kqs  = vdr*(tid % (qi/vdr));

    float tmp[ncols][RPB] = {{0.0f}};

#pragma unroll
    for (int it0 = 0; it0 < NIT; it0 += C) {
        int  v[C][RPB][vdr];
        half dw[C][RPB];
        int  u[C][ncols][vdr];
        half du[C][ncols];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int kbx = kb_l + (it0 + c)*bpi;
            if (it0 + c < NIT && kbx < NB) {
#pragma unroll
                for (int i = 0; i < RPB; ++i) {
                    const block_q8_0 * bq = (const block_q8_0 *) vx + (row0 + i)*stride_row_x + kbx;
                    if (RPB == 1 || row0 + i < nrows) {
                        int2 q;
                        __builtin_memcpy(&q, bq->qs + 4*kqs, sizeof(q));
                        v[c][i][0] = q.x;
                        v[c][i][1] = q.y;
                        dw[c][i]   = bq->d;
                    } else {
                        v[c][i][0] = 0; v[c][i][1] = 0; dw[c][i] = __float2half(0.0f);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    const block_q8_1 * by = (const block_q8_1 *) vy + j*stride_col_y + kbx;
                    u[c][j][0] = get_int_b4(by->qs, kqs);
                    u[c][j][1] = get_int_b4(by->qs, kqs + 1);
                    du[c][j]   = __low2half(by->ds);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int kbx = kb_l + (it0 + c)*bpi;
            if (it0 + c < NIT && kbx < NB) {
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
#pragma unroll
                    for (int i = 0; i < RPB; ++i) {
                        tmp[j][i] += vec_dot_q8_0_q8_1_impl<float, vdr>(v[c][i], u[c][j], dw[c][i], du[c][j]);
                    }
                }
            }
        }
    }

    if constexpr (nwarps > 1) {
        __shared__ float tmp_shared[nwarps-1][ncols][RPB][warp_size];
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
#pragma unroll
                for (int i = 0; i < RPB; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += tmp_shared[0][j][i][threadIdx.x];
            }
        }
    }
#pragma unroll
    for (int offset = warp_size/2; offset > 0; offset >>= 1) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < RPB; ++i) {
                tmp[j][i] += ggml_cuda_shfl_xor(tmp[j][i], offset, warp_size);
            }
        }
    }
    dst += row0;
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            if ((int) threadIdx.x == i && (RPB == 1 || row0 + i < nrows)) {
                dst[j*stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

template <int NB, int ncols, int RPB, int NW, int CH>
static void mmvq_q8_0_v2_multi_launch(ggml_cuda_mmvq_q8_multi_args args, const void * vy, int stride_col_y, cudaStream_t stream) {
    int total_blocks = 0;
    for (int k = 0; k < args.n_outs; ++k) {
        total_blocks += (args.nrows[k] + RPB - 1) / RPB;
        args.block_end[k] = total_blocks;
    }
    const dim3 block_nums(total_blocks, 1, 1);
    const dim3 block_dims(64, NW, 1);
    mmvq_q8_0_v2_multi<NB, ncols, RPB, NW, CH><<<block_nums, block_dims, 0, stream>>>(args, vy, stride_col_y);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mmvq_q8_v2_multi(
        const ggml_cuda_mmvq_q8_multi_args & args, const void * vy, int ncols_x, int ncols_dst, int stride_col_y, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    static const bool enabled = !getenv("GGML_MMVQ_Q8_MULTI") || atoi(getenv("GGML_MMVQ_Q8_MULTI")) != 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!enabled || !GGML_CUDA_CC_IS_CDNA(cc) || ncols_x != 5632 || ncols_dst < 1 || ncols_dst > 8 ||
        args.n_outs < 2 || args.n_outs > GGML_CUDA_MMVQ_Q8_MULTI_MAX) {
        return false;
    }
    switch (ncols_dst) {
        case 1: mmvq_q8_0_v2_multi_launch<176, 1, 1, 2, 1 << 20>(args, vy, stride_col_y, stream); return true;
        case 2: mmvq_q8_0_v2_multi_launch<176, 2, 2, 2, 2>(args, vy, stride_col_y, stream); return true;
        case 3: mmvq_q8_0_v2_multi_launch<176, 3, 2, 2, 2>(args, vy, stride_col_y, stream); return true;
        case 4: mmvq_q8_0_v2_multi_launch<176, 4, 2, 2, 2>(args, vy, stride_col_y, stream); return true;
        case 5: mmvq_q8_0_v2_multi_launch<176, 5, 2, 1, 1>(args, vy, stride_col_y, stream); return true;
        case 6: mmvq_q8_0_v2_multi_launch<176, 6, 2, 1, 1>(args, vy, stride_col_y, stream); return true;
        case 7: mmvq_q8_0_v2_multi_launch<176, 7, 2, 1, 1>(args, vy, stride_col_y, stream); return true;
        case 8: mmvq_q8_0_v2_multi_launch<176, 8, 2, 1, 1>(args, vy, stride_col_y, stream); return true;
        default: return false;
    }
#else
    GGML_UNUSED_VARS(args, vy, ncols_x, ncols_dst, stride_col_y, stream);
    return false;
#endif
}
