// Comprehensive HIP + CPU regression & parity test suite for diverged GLM-5.3 / rune kernels.
// Runs on CPU + 1 GPU (HIP_VISIBLE_DEVICES=1 safe while prod runs on other GPUs if idle).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static ggml_backend_t init_gpu_backend() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

static void * cstr_tag(const char * s) {
    void * p = nullptr;
    std::memcpy(&p, &s, sizeof(p));
    return p;
}

static std::vector<uint8_t> quantize_random(ggml_type type, int64_t K, int64_t V, uint32_t seed, std::vector<float> & out_f32) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    out_f32.resize((size_t) K * V);
    for (float & v : out_f32) {
        v = nd(rng);
    }
    const size_t row_bytes = ggml_row_size(type, K);
    std::vector<uint8_t> q(row_bytes * V);
    ggml_quantize_chunk(type, out_f32.data(), q.data(), 0, V, K, nullptr);
    return q;
}

// 1. MTP 3-bit bit-sliced shortlist + exact Stage-2 gather + CPU rejection
static int test_mtp_shortlist_ops(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [1] MTP shortlist internal ops (Q8_0/Q6_K/Q4_K, kR=1/2/4/6, V_limit, zero/NaN, CPU reject)...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);

    const ggml_type types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K };
    for (ggml_type wt : types) {
        const int64_t K = (wt == GGML_TYPE_Q8_0) ? 4096 : 512;
        const int64_t V = 32771; // non-multiple of 256
        const int64_t V_limit = 32768; // strict clamp < V
        const int64_t n_waves = (V + 255) / 256;
        const int64_t V_pad   = n_waves * 256;
        const int64_t n_words = K / 32;

        std::vector<float> w_f32;
        auto w_q = quantize_random(wt, K, V, 100 + (uint32_t) wt, w_f32);

        const size_t pool_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 8;
        ggml_init_params p = { pool_sz, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, wt, K, V);
        ggml_tensor * tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, V_pad, n_words + 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, gpu_buft);
        ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());

        // Build sign table & verify CPU rejects internal ops
        {
            ggml_context * bctx = ggml_init(p);
            ggml_tensor * args[1] = { w };
            ggml_tensor * bop = ggml_custom_4d(bctx, GGML_TYPE_I32, V_pad, n_words + 1, 1, 1,
                args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_build"));
            CHECK(ggml_backend_dev_supports_op(gpu_dev, bop));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, bop));
            bop->data = tbl->data;
            bop->buffer = tbl->buffer;
            ggml_cgraph * gf = ggml_new_graph(bctx);
            ggml_build_forward_expand(gf, bop);
            CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            ggml_free(bctx);
        }

        const int batch_sizes[] = { 1, 2, 6 };
        for (int N : batch_sizes) {
            const int k_top = (N == 1) ? 10 : (N == 2 ? 1 : 64);
            const int k_per_wave = (N == 2) ? 1 : 2;
            const int max_words  = (wt == GGML_TYPE_Q8_0 && N == 6) ? 80 : 0;
            const int64_t M = n_waves * k_per_wave;

            ggml_context * rctx = ggml_init(p);
            ggml_tensor * x = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, N);
            ggml_tensor * full = ggml_mul_mat(rctx, w, x);

            ggml_tensor * s1_args[2] = { tbl, x };
            ggml_tensor * ids = ggml_custom_4d(rctx, GGML_TYPE_I32, M, N, 1, 1,
                s1_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_shortlist"));
            ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_limit;
            ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = k_per_wave;
            ids->op_params[GGML_INTERNAL_OP_PARAMS + 2] = max_words;
            CHECK(ggml_backend_dev_supports_op(gpu_dev, ids));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, ids));

            ggml_tensor * s2_args[3] = { w, x, ids };
            ggml_tensor * slog = ggml_custom_4d(rctx, GGML_TYPE_F32, M, N, 1, 1,
                s2_args, 3, nullptr, 1, cstr_tag("ggml_internal_mtp_gather_gemv"));
            CHECK(ggml_backend_dev_supports_op(gpu_dev, slog));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, slog));

            ggml_tensor * s3_args[2] = { slog, ids };
            ggml_tensor * ptk = ggml_custom_4d(rctx, GGML_TYPE_F32, 2 * k_top, N, 1, 1,
                s3_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_shortlist_topk"));
            ptk->op_params[GGML_INTERNAL_OP_PARAMS + 0] = k_top;
            CHECK(ggml_backend_dev_supports_op(gpu_dev, ptk));

            ggml_tensor * s4_args[1] = { ptk };
            ggml_tensor * itk = ggml_custom_4d(rctx, GGML_TYPE_I32, k_top, N, 1, 1,
                s4_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_unpack_topk_ids"));
            CHECK(ggml_backend_dev_supports_op(gpu_dev, itk));

            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rctx, gpu_buft);

            // Plant high-SNR signal aligned to row (r*137 + 11) so exact top-1 is deterministic;
            // on N==6, also test all-zero row (row 4) and NaN-containing row (row 5) for crash/bounds safety.
            std::mt19937 rng(42 + N);
            std::normal_distribution<float> nd(0.0f, 0.05f);
            std::vector<float> x_h((size_t) K * N);
            for (int r = 0; r < N; ++r) {
                const int target_row = (r * 137 + 11) % (int) V_limit;
                for (int c = 0; c < K; ++c) {
                    if (N == 6 && r == 4) {
                        x_h[(size_t) r * K + c] = 0.0f;
                    } else if (N == 6 && r == 5 && c < 8) {
                        x_h[(size_t) r * K + c] = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        x_h[(size_t) r * K + c] = w_f32[(size_t) target_row * K + c] + nd(rng);
                    }
                }
            }
            ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

            ggml_cgraph * gf_ref = ggml_new_graph(rctx);
            ggml_build_forward_expand(gf_ref, full);
            CHECK(ggml_backend_graph_compute(gpu, gf_ref) == GGML_STATUS_SUCCESS);

            ggml_cgraph * gf_sl = ggml_new_graph(rctx);
            ggml_build_forward_expand(gf_sl, ptk);
            ggml_build_forward_expand(gf_sl, itk);
            CHECK(ggml_backend_graph_compute(gpu, gf_sl) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);

            std::vector<float> ref_l((size_t) V * N);
            std::vector<float> got_l((size_t) 2 * k_top * N);
            std::vector<int32_t> got_i((size_t) k_top * N);
            ggml_backend_tensor_get(full, ref_l.data(), 0, ref_l.size() * sizeof(float));
            ggml_backend_tensor_get(ptk, got_l.data(), 0, got_l.size() * sizeof(float));
            ggml_backend_tensor_get(itk, got_i.data(), 0, got_i.size() * sizeof(int32_t));

            for (int r = 0; r < N; ++r) {
                for (int j = 0; j < k_top; ++j) {
                    const int32_t id = got_i[r * k_top + j];
                    CHECK(id >= 0 && id < V_limit);
                    if (j > 0 && !(N == 6 && r >= 4)) {
                        CHECK(got_l[r * (2 * k_top) + j - 1] >= got_l[r * (2 * k_top) + j] - 1e-5f);
                    }
                    if (!(N == 6 && r >= 4)) {
                        const float diff = fabsf(got_l[r * (2 * k_top) + j] - ref_l[(size_t) r * V + id]);
                        const float tol = (wt == GGML_TYPE_Q8_0) ? 0.15f : 0.35f;
                        CHECK(diff < tol);
                    }
                }
                if (!(N == 6 && r >= 4)) {
                    const int expected_top1 = (r * 137 + 11) % (int) V_limit;
                    CHECK(got_i[r * k_top + 0] == expected_top1);
                }
            }

            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx);
        }

        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
    }
    return 0;
}

// 2. Wide HIP argsort (1025..32768, multi-row, ASC & DESC)
static int test_argsort_wide(ggml_backend_t gpu) {
    printf("  [2] Wide HIP argsort (ncols=1025/2048/4096/32768, nrows=4, ASC/DESC)...\n");
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu));
    const int64_t ncols_list[] = { 1025, 2048, 4096, 32768 };
    const ggml_sort_order orders[] = { GGML_SORT_ORDER_ASC, GGML_SORT_ORDER_DESC };

    for (int64_t ncols : ncols_list) {
        const int64_t nrows = 4;
        std::mt19937 rng(123 + (uint32_t) ncols);
        std::uniform_real_distribution<float> ud(-1000.0f, 1000.0f);
        std::vector<float> x_h((size_t) ncols * nrows);
        for (float & v : x_h) v = ud(rng);

        for (ggml_sort_order ord : orders) {
            ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
            ggml_tensor * y = ggml_argsort(ctx, x, ord);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);

            std::vector<int32_t> idx((size_t) ncols * nrows);
            ggml_backend_tensor_get(y, idx.data(), 0, idx.size() * sizeof(int32_t));
            for (int64_t r = 0; r < nrows; ++r) {
                const float * row = x_h.data() + (size_t) r * ncols;
                const int32_t * ri = idx.data() + (size_t) r * ncols;
                std::vector<uint8_t> seen((size_t) ncols, 0);
                for (int64_t c = 0; c < ncols; ++c) {
                    CHECK(ri[c] >= 0 && ri[c] < ncols);
                    CHECK(!seen[ri[c]]);
                    seen[ri[c]] = 1;
                    if (c > 0) {
                        if (ord == GGML_SORT_ORDER_ASC) {
                            CHECK(row[ri[c - 1]] <= row[ri[c]]);
                        } else {
                            CHECK(row[ri[c - 1]] >= row[ri[c]]);
                        }
                    }
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    return 0;
}

// 3. Wave 4D-2 FP32 MFMA router GEMM (mm_thin_f32_mfma)
static int test_mm_thin_f32_router(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [3] Wave 4D-2 mm_thin_f32_mfma (M=65/288/512, N=64/65/512, K=64/4096) vs CPU...\n");
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu));
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(cpu));

    struct shape { int64_t K, M, N; };
    const shape shapes[] = {
        { 64, 65, 64 },
        { 4096, 288, 65 },
        { 4096, 288, 512 },
        { 256, 512, 64 },
    };
    for (const auto & s : shapes) {
        std::mt19937 rng(777 + (uint32_t) s.M + (uint32_t) s.N);
        std::normal_distribution<float> nd(0.0f, 0.2f);
        std::vector<float> a_h((size_t) s.K * s.M), b_h((size_t) s.K * s.N);
        for (float & v : a_h) v = nd(rng);
        for (float & v : b_h) v = nd(rng);

        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
        auto run_on = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.K, s.M);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.K, s.N);
            ggml_tensor * c = ggml_mul_mat(ctx, a, b);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(a, a_h.data(), 0, a_h.size() * sizeof(float));
            ggml_backend_tensor_set(b, b_h.data(), 0, b_h.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, c);
            ggml_status st = ggml_backend_graph_compute(be, gf);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            std::vector<float> out((size_t) s.M * s.N);
            ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto out_gpu = run_on(gpu, gpu_buft);
        auto out_cpu = run_on(cpu, cpu_buft);
        float max_err = 0.0f;
        for (size_t i = 0; i < out_gpu.size(); ++i) {
            max_err = std::max(max_err, fabsf(out_gpu[i] - out_cpu[i]));
        }
        CHECK(max_err < 1e-3f);
    }
    return 0;
}

// 4. Persistent F16 weight cache async-write + eviction + live HIP graph (guards G-2)
static int test_f16_weight_cache_eviction(ggml_backend_t gpu) {
    printf("  [4] Persistent F16 weight cache async-write & eviction with live HIP graph (G-2)...\n");
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    // N=192 > 128 bypasses gfx908 mmq (ne11 <= 128) and M=1024, K=4096 hits cuBLAS F16 + persistent F16 weight cache.
    const int64_t K = 4096, M = 1024, N = 192;
    std::vector<float> w1_f32, w2_f32;
    auto w1_q = quantize_random(GGML_TYPE_Q8_0, K, M, 1001, w1_f32);
    auto w2_q = quantize_random(GGML_TYPE_Q8_0, K, M, 2002, w2_f32);

    std::mt19937 rng(3003);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> x_h((size_t) K * N);
    for (float & v : x_h) v = nd(rng);

    ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
    ggml_context * wctx = ggml_init(p);
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, M);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_context * cctx = ggml_init(p);
    ggml_tensor * x = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, N);
    ggml_tensor * y = ggml_mul_mat(cctx, w, x);
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors_from_buft(cctx, buft);
    ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(cctx);
    ggml_build_forward_expand(gf, y);

    // Populate cache + warm up HIP graph with w1
    ggml_backend_tensor_set(w, w1_q.data(), 0, w1_q.size());
    for (int i = 0; i < 4; ++i) {
        CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> y1((size_t) M * N);
    ggml_backend_tensor_get(y, y1.data(), 0, y1.size() * sizeof(float));

    // Async overwrite weight with w2 -> must evict cached F16 buffer & invalidate live HIP graph
    ggml_backend_tensor_set_async(gpu, w, w2_q.data(), 0, w2_q.size());
    for (int i = 0; i < 4; ++i) {
        CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(gpu);
    std::vector<float> y2((size_t) M * N);
    ggml_backend_tensor_get(y, y2.data(), 0, y2.size() * sizeof(float));

    // Verify multiple (row, col) elements changed from w1 and match w2 exact FP32 dot product
    for (int64_t col : { (int64_t) 0, (int64_t) 17, N - 1 }) {
        for (int64_t row : { (int64_t) 0, (int64_t) 31, M - 1 }) {
            float ref2 = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                ref2 += w2_f32[(size_t) row * K + k] * x_h[(size_t) col * K + k];
            }
            const float got1 = y1[(size_t) col * M + row];
            const float got2 = y2[(size_t) col * M + row];
            CHECK(fabsf(got2 - got1) > 0.25f);
            CHECK(fabsf(got2 - ref2) < 0.35f);
        }
    }

    ggml_backend_buffer_free(cbuf);
    ggml_free(cctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return 0;
}

// 5. Guards G-6: sparse-attn misaligned fallback, GDN misaligned q/k, mmvq-moe Q4_K/Q6_K/Q8_0
static int test_glm53_guards_and_moe(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [5] GLM-5.3 guards (sparse-attn alignment, GDN misaligned q/k, mmvq-moe V2)...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(cpu));

    // 5a. sparse-attn misaligned Q view must return supports_op == false (never abort!)
    {
        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 576 * 16 + 4);
        ggml_tensor * q_bad  = ggml_view_4d(ctx, q_base, 576, 16, 1, 1, 576 * 4, 576 * 16 * 4, 576 * 16 * 4, 4); // 4-byte offset -> unaligned!
        ggml_tensor * k      = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 576, 1, 32, 1);
        ggml_tensor * idx    = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 16, 1, 1);
        ggml_tensor * mask   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 1, 1);
        ggml_tensor * sa     = ggml_sparse_attn(ctx, q_bad, k, idx, mask, 512, 1.0f);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, gpu_buft);
        CHECK(!ggml_backend_dev_supports_op(gpu_dev, sa));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 5b. mmvq-moe (Q4_K, Q6_K, Q8_0) parity vs CPU
    const ggml_type moe_types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    for (ggml_type mt : moe_types) {
        const int64_t K = 512, M = 256, n_exp = 8, n_used = 4, n_tok = 4;
        std::vector<float> w_f32;
        auto w_q = quantize_random(mt, K, M * n_exp, 500 + (uint32_t) mt, w_f32);
        std::mt19937 rng(600 + (uint32_t) mt);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> x_h((size_t) K * n_tok);
        for (float & v : x_h) v = nd(rng);
        std::vector<int32_t> ids_h((size_t) n_used * n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                ids_h[(size_t) t * n_used + u] = (int32_t) ((t * 3 + u * 2) % n_exp);
            }
        }

        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
        auto run_moe = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * w = ggml_new_tensor_3d(ctx, mt, K, M, n_exp);
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * y = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());
            ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));
            ggml_backend_tensor_set(ids, ids_h.data(), 0, ids_h.size() * sizeof(int32_t));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_status st = ggml_backend_graph_compute(be, gf);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            std::vector<float> out((size_t) M * n_used * n_tok);
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto og = run_moe(gpu, gpu_buft);
        auto oc = run_moe(cpu, cpu_buft);
        float max_err = 0.0f;
        for (size_t i = 0; i < og.size(); ++i) max_err = std::max(max_err, fabsf(og[i] - oc[i]));
        CHECK(max_err < 0.05f);
    }

    // 5c. dsv4_hc_pre/post parity vs CPU
    {
        const int64_t n_embd = 256, hc = 4, n_tok = 64;
        std::mt19937 rng(901);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> x_h(n_embd * hc * n_tok), w_h(hc * n_tok), p_h(hc * n_tok), c_h(hc * hc * n_tok), res_h(n_embd * hc * n_tok);
        for (float & v : x_h) v = nd(rng);
        for (float & v : w_h) v = nd(rng);
        for (float & v : p_h) v = nd(rng);
        for (float & v : c_h) v = nd(rng);
        for (float & v : res_h) v = nd(rng);

        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
        auto run_hc = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tok);
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tok);
            ggml_tensor * pre = ggml_dsv4_hc_pre(ctx, x, w);
            ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tok);
            ggml_tensor * pw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tok);
            ggml_tensor * cb  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tok);
            ggml_tensor * post = ggml_dsv4_hc_post(ctx, pre, res, pw, cb);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));
            ggml_backend_tensor_set(w, w_h.data(), 0, w_h.size() * sizeof(float));
            ggml_backend_tensor_set(res, res_h.data(), 0, res_h.size() * sizeof(float));
            ggml_backend_tensor_set(pw, p_h.data(), 0, p_h.size() * sizeof(float));
            ggml_backend_tensor_set(cb, c_h.data(), 0, c_h.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, post);
            ggml_status st = ggml_backend_graph_compute(be, gf);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            std::vector<float> out(n_embd * hc * n_tok);
            ggml_backend_tensor_get(post, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto og = run_hc(gpu, gpu_buft);
        auto oc = run_hc(cpu, cpu_buft);
        float max_err = 0.0f;
        for (size_t i = 0; i < og.size(); ++i) max_err = std::max(max_err, fabsf(og[i] - oc[i]));
        CHECK(max_err < 1e-4f);
    }

    // 5d. GDN KDA misaligned q/k (S=128, n_tok=8, g->ne[0]==S hits launch_gated_delta_net_lpc v_vec guard;
    // 4-byte offset view must disable vectorized LDS path, match CPU, and never fault!)
    {
        const int64_t S = 128, H = 2, n_tok = 8;
        std::mt19937 rng(955);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<float> qh(S * H * n_tok + 1), kh(S * H * n_tok + 1), vh(S * H * n_tok);
        std::vector<float> gh(S * H * n_tok), bh(H * n_tok), sh(S * S * H);
        for (float & v : qh) v = nd(rng);
        for (float & v : kh) v = nd(rng);
        for (float & v : vh) v = nd(rng);
        for (float & v : gh) v = -fabsf(nd(rng));
        for (float & v : bh) v = 0.25f + 0.1f * fabsf(nd(rng));
        for (float & v : sh) v = nd(rng);

        ggml_init_params p = { ggml_tensor_overhead() * 24 + ggml_graph_overhead() * 2, nullptr, true };
        auto run_gdn = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S * H * n_tok + 1);
            ggml_tensor * k_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S * H * n_tok + 1);
            ggml_tensor * q = ggml_view_4d(ctx, q_base, S, H, n_tok, 1, S * 4, S * H * 4, S * H * n_tok * 4, 4); // 4B misaligned!
            ggml_tensor * k = ggml_view_4d(ctx, k_base, S, H, n_tok, 1, S * 4, S * H * 4, S * H * n_tok * 4, 4);
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tok, 1);
            ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_tok, 1);
            ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tok, 1);
            ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, 1);
            ggml_tensor * y = ggml_gated_delta_net(ctx, q, k, v, g, b, s, 1);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(q_base, qh.data(), 0, qh.size() * sizeof(float));
            ggml_backend_tensor_set(k_base, kh.data(), 0, kh.size() * sizeof(float));
            ggml_backend_tensor_set(v, vh.data(), 0, vh.size() * sizeof(float));
            ggml_backend_tensor_set(g, gh.data(), 0, gh.size() * sizeof(float));
            ggml_backend_tensor_set(b, bh.data(), 0, bh.size() * sizeof(float));
            ggml_backend_tensor_set(s, sh.data(), 0, sh.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_status st = ggml_backend_graph_compute(be, gf);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            std::vector<float> out((size_t) ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto og = run_gdn(gpu, gpu_buft);
        auto oc = run_gdn(cpu, cpu_buft);
        float max_err = 0.0f;
        for (size_t i = 0; i < og.size(); ++i) max_err = std::max(max_err, fabsf(og[i] - oc[i]));
        CHECK(max_err < 1e-3f);
    }

    return 0;
}

// 6. PopSieve stateless Hadamard + fused prep_nxb + kR=6 parity (K=4096 & K=5632, Q8_0/Q6_K/Q4_K)
static inline float cpu_hadamard_sign(int round, int j) {
    uint32_t h = (uint32_t) j ^ (round == 0 ? 0x504F5053u : 0x49455645u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return (h & 1u) ? 1.0f : -1.0f;
}

static void cpu_fwht_blocks(std::vector<float> & v, int64_t K, int64_t h_block) {
    const float inv_sqrt = 1.0f / std::sqrt((float) h_block);
    for (int64_t base = 0; base < K; base += h_block) {
        float * x = v.data() + base;
        for (int64_t h = 1; h < h_block; h <<= 1) {
            for (int64_t i = 0; i < h_block; i += (h << 1)) {
                for (int64_t j = i; j < i + h; ++j) {
                    const float a = x[j];
                    const float b = x[j + h];
                    x[j]     = a + b;
                    x[j + h] = a - b;
                }
            }
        }
        for (int64_t i = 0; i < h_block; ++i) {
            x[i] *= inv_sqrt;
        }
    }
}

static void cpu_stateless_hadamard_row(std::vector<float> & v, int64_t K) {
    const int64_t h_block = K & (-K);
    const bool two_round = (h_block < K);
    for (int64_t j = 0; j < K; ++j) {
        v[j] *= cpu_hadamard_sign(0, (int) j);
    }
    cpu_fwht_blocks(v, K, h_block);
    if (two_round) {
        const int64_t n_blks = K / h_block;
        std::vector<float> tmp((size_t) K);
        for (int64_t b = 0; b < n_blks; ++b) {
            for (int64_t i = 0; i < h_block; ++i) {
                int64_t b2 = (i - b) % n_blks;
                if (b2 < 0) b2 += n_blks;
                const int64_t c = b * h_block + i;
                tmp[(size_t) c] = v[(size_t) (b2 * h_block + i)] * cpu_hadamard_sign(1, (int) c);
            }
        }
        v.swap(tmp);
        cpu_fwht_blocks(v, K, h_block);
    }
}

static int test_mtp_hadamard_shortlist(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [6] PopSieve stateless Hadamard + N-adaptive 1/2/3-bit prep_nxb + kR=6/8 (K=4096 & K=5632, Q8_0/Q6_K/Q4_K, r=1/2)...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);

    struct Case { ggml_type wt; int64_t K; int N; int k_per_wave; int max_words; int act_bits; }; // act_bits==0 -> F32 mtp_hadamard_x
    const Case cases[] = {
        { GGML_TYPE_Q8_0, 4096, 6, 2,  0, 3 }, // GLM-5.3 prod shape: K=4096, N=6, 3-bit @ 2.40σ (kUseSepAcc)
        { GGML_TYPE_Q8_0, 4096, 8, 2,  0, 2 }, // GLM-5.3 N-adaptive prob: K=4096, N=8 (kR=8 kUseSepAcc), 2-bit @ 1.96σ
        { GGML_TYPE_Q8_0, 4096, 9, 1,  0, 1 }, // GLM-5.3 N-adaptive greedy + N>8 stride: K=4096, N=9, r=1, 1-bit XNOR
        { GGML_TYPE_Q8_0, 5632, 9, 2,  0, 3 }, // 2-round + kR=8 (!kUseSepAcc) + N>8 stride: K=5632, N=9, 3-bit @ 2.40σ
        { GGML_TYPE_Q8_0, 5632, 6, 2,  0, 2 }, // 2-round involution: K=5632, N=6, 2-bit @ 1.96σ
        { GGML_TYPE_Q8_0, 5632, 9, 2,  0, 1 }, // 2-round involution + N>8 stride: K=5632, N=9, 1-bit XNOR
        { GGML_TYPE_Q6_K, 4096, 6, 2,  0, 2 }, // Q6_K + 1-round Hadamard + 2-bit prequant
        { GGML_TYPE_Q4_K, 5632, 4, 2, 80, 0 }, // Q4_K + 2-round Hadamard + dyn_x via F32 mtp_hadamard_x
    };

    for (const Case & tc : cases) {
        const int64_t K       = tc.K;
        const int64_t V       = 32771;
        const int64_t V_limit = 32768;
        const int64_t n_waves = (V + 255) / 256;
        const int64_t V_pad   = n_waves * 256;
        const int64_t n_words = K / 32;

        std::vector<float> w_f32;
        auto w_q = quantize_random(tc.wt, K, V, 600 + (uint32_t) K + (uint32_t) tc.wt + (uint32_t) tc.N, w_f32);
        for (int r = 0; r < 2; ++r) {
            const int target_row = (r * 193 + 31) % (int) V_limit;
            for (int c = 0; c < 8; ++c) {
                w_f32[(size_t) target_row * K + c * 67] = (c & 1) ? 3.5f : -3.5f;
            }
        }
        ggml_quantize_chunk(tc.wt, w_f32.data(), w_q.data(), 0, V, K, nullptr);

        const size_t pool_sz = ggml_tensor_overhead() * 48 + ggml_graph_overhead() * 8;
        ggml_init_params p = { pool_sz, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, tc.wt, K, V);
        ggml_tensor * tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, V_pad, n_words + 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, gpu_buft);
        ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());

        {
            ggml_context * bctx = ggml_init(p);
            ggml_tensor * args[1] = { w };
            ggml_tensor * bop = ggml_custom_4d(bctx, GGML_TYPE_I32, V_pad, n_words + 1, 1, 1,
                args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_build"));
            bop->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 1; // stateless Hadamard
            CHECK(ggml_backend_dev_supports_op(gpu_dev, bop));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, bop));
            bop->data = tbl->data; bop->buffer = tbl->buffer;
            ggml_cgraph * gf = ggml_new_graph(bctx);
            ggml_build_forward_expand(gf, bop);
            CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            ggml_free(bctx);
        }

        const int N = tc.N;
        const int k_top = 10;
        const int64_t M = n_waves * tc.k_per_wave;

        ggml_context * rctx = ggml_init(p);
        ggml_tensor * x = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, N);
        ggml_tensor * full = ggml_mul_mat(rctx, w, x);

        ggml_tensor * h_args[1] = { x };
        ggml_tensor * x_rot = ggml_custom_4d(rctx, GGML_TYPE_F32, K, N, 1, 1,
            h_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_hadamard_x"));
        CHECK(ggml_backend_dev_supports_op(gpu_dev, x_rot));
        CHECK(!ggml_backend_dev_supports_op(cpu_dev, x_rot));

        ggml_tensor * x_s1 = x_rot;
        if (tc.act_bits > 0) {
            x_s1 = ggml_custom_4d(rctx, GGML_TYPE_I32, (int64_t) tc.act_bits * n_words + 1, N, 1, 1,
                h_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_prep_hadamard_nxb"));
            x_s1->op_params[GGML_INTERNAL_OP_PARAMS + 0] = tc.act_bits;
            CHECK(ggml_backend_dev_supports_op(gpu_dev, x_s1));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, x_s1));
            ggml_tensor * compat_prep = ggml_custom_4d(rctx, GGML_TYPE_I32, 3 * n_words + 1, N, 1, 1,
                h_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_prep_hadamard_nxb"));
            CHECK(ggml_backend_dev_supports_op(gpu_dev, compat_prep));
            ggml_tensor * bad_prep_ab = ggml_custom_4d(rctx, GGML_TYPE_I32, 4 * n_words + 1, N, 1, 1,
                h_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_prep_hadamard_nxb"));
            bad_prep_ab->op_params[GGML_INTERNAL_OP_PARAMS + 0] = 4;
            CHECK(!ggml_backend_dev_supports_op(gpu_dev, bad_prep_ab));
            ggml_tensor * bad_prep_neg = ggml_custom_4d(rctx, GGML_TYPE_I32, 3 * n_words + 1, N, 1, 1,
                h_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_prep_hadamard_nxb"));
            bad_prep_neg->op_params[GGML_INTERNAL_OP_PARAMS + 0] = -1;
            CHECK(!ggml_backend_dev_supports_op(gpu_dev, bad_prep_neg));
            ggml_tensor * bad_prep_ne = ggml_custom_4d(rctx, GGML_TYPE_I32, (int64_t) tc.act_bits * n_words + 2, N, 1, 1,
                h_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_prep_hadamard_nxb"));
            bad_prep_ne->op_params[GGML_INTERNAL_OP_PARAMS + 0] = tc.act_bits;
            CHECK(!ggml_backend_dev_supports_op(gpu_dev, bad_prep_ne));
            ggml_tensor * bad_args[2] = { tbl, x_s1 };
            ggml_tensor * bad_ids = ggml_custom_4d(rctx, GGML_TYPE_I32, M, N, 1, 1,
                bad_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_shortlist"));
            bad_ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_limit;
            bad_ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = tc.k_per_wave;
            bad_ids->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 64;
            CHECK(!ggml_backend_dev_supports_op(gpu_dev, bad_ids));
            ggml_tensor * bad_sl_args[2] = { tbl, bad_prep_ne };
            ggml_tensor * bad_sl_ne = ggml_custom_4d(rctx, GGML_TYPE_I32, M, N, 1, 1,
                bad_sl_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_shortlist"));
            bad_sl_ne->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_limit;
            bad_sl_ne->op_params[GGML_INTERNAL_OP_PARAMS + 1] = tc.k_per_wave;
            bad_sl_ne->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 0;
            CHECK(!ggml_backend_dev_supports_op(gpu_dev, bad_sl_ne));
        }

        ggml_tensor * s1_args[2] = { tbl, x_s1 };
        ggml_tensor * ids = ggml_custom_4d(rctx, GGML_TYPE_I32, M, N, 1, 1,
            s1_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_shortlist"));
        ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_limit;
        ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = tc.k_per_wave;
        ids->op_params[GGML_INTERNAL_OP_PARAMS + 2] = tc.max_words;
        CHECK(ggml_backend_dev_supports_op(gpu_dev, ids));

        ggml_tensor * s2_args[3] = { w, x, ids };
        ggml_tensor * slog = ggml_custom_4d(rctx, GGML_TYPE_F32, M, N, 1, 1,
            s2_args, 3, nullptr, 1, cstr_tag("ggml_internal_mtp_gather_gemv"));

        ggml_tensor * s3_args[2] = { slog, ids };
        ggml_tensor * ptk = ggml_custom_4d(rctx, GGML_TYPE_F32, 2 * k_top, N, 1, 1,
            s3_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_shortlist_topk"));
        ptk->op_params[GGML_INTERNAL_OP_PARAMS + 0] = k_top;

        ggml_tensor * s4_args[1] = { ptk };
        ggml_tensor * itk = ggml_custom_4d(rctx, GGML_TYPE_I32, k_top, N, 1, 1,
            s4_args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_unpack_topk_ids"));

        ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rctx, gpu_buft);

        std::mt19937 rng(777 + (uint32_t) K + (uint32_t) tc.wt + (uint32_t) N);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> x_h((size_t) K * N);
        for (int r = 0; r < N; ++r) {
            const int target_row = (r * 193 + 31) % (int) V_limit;
            for (int c = 0; c < K; ++c) {
                if (r == 2) x_h[(size_t) r * K + c] = 0.0f;
                else if (r == 3 && c < 4) x_h[(size_t) r * K + c] = std::numeric_limits<float>::quiet_NaN();
                else if (r == 4) x_h[(size_t) r * K + c] = (w_f32[(size_t) target_row * K + c] + nd(rng)) * 1e-34f;
                else if (r == 5) x_h[(size_t) r * K + c] = (w_f32[(size_t) target_row * K + c] + nd(rng)) * 1e37f;
                else x_h[(size_t) r * K + c] = w_f32[(size_t) target_row * K + c] + nd(rng);
            }
        }
        ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

        ggml_cgraph * gf_ref = ggml_new_graph(rctx);
        ggml_build_forward_expand(gf_ref, full);
        CHECK(ggml_backend_graph_compute(gpu, gf_ref) == GGML_STATUS_SUCCESS);

        ggml_cgraph * gf_sl = ggml_new_graph(rctx);
        ggml_build_forward_expand(gf_sl, x_rot);
        ggml_build_forward_expand(gf_sl, ptk);
        ggml_build_forward_expand(gf_sl, itk);
        CHECK(ggml_backend_graph_compute(gpu, gf_sl) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);

        // Verify exact CPU vs GPU parity + orthogonality for stateless mtp_hadamard_x across all N rows
        std::vector<float> got_xrot((size_t) K * N);
        ggml_backend_tensor_get(x_rot, got_xrot.data(), 0, got_xrot.size() * sizeof(float));
        for (int r = 0; r < N; ++r) {
            if (r == 4 || r == 5) {
                for (int64_t j = 0; j < K; ++j) CHECK(std::isfinite(got_xrot[(size_t) r * K + j]));
                continue;
            }
            std::vector<float> ref_rot((size_t) K);
            double norm_in = 0.0, norm_out = 0.0;
            for (int64_t j = 0; j < K; ++j) {
                const float raw = x_h[(size_t) r * K + j];
                const float v = std::isfinite(raw) ? raw : 0.0f;
                norm_in += (double) v * (double) v;
                ref_rot[j] = v;
            }
            cpu_stateless_hadamard_row(ref_rot, K);
            float max_diff = 0.0f;
            for (int64_t j = 0; j < K; ++j) {
                const float gv = got_xrot[(size_t) r * K + j];
                CHECK(std::isfinite(gv));
                norm_out += (double) gv * (double) gv;
                max_diff = std::max(max_diff, fabsf(gv - ref_rot[j]));
            }
            CHECK(max_diff < 1e-4f);
            CHECK(std::fabs(std::sqrt(norm_out) - std::sqrt(norm_in)) < 1e-3);
        }

        std::vector<float> ref_l((size_t) V * N);
        std::vector<float> got_l((size_t) 2 * k_top * N);
        std::vector<int32_t> got_i((size_t) k_top * N);
        ggml_backend_tensor_get(full, ref_l.data(), 0, ref_l.size() * sizeof(float));
        ggml_backend_tensor_get(ptk, got_l.data(), 0, got_l.size() * sizeof(float));
        ggml_backend_tensor_get(itk, got_i.data(), 0, got_i.size() * sizeof(int32_t));

        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < k_top; ++j) {
                CHECK(got_i[r * k_top + j] >= 0 && got_i[r * k_top + j] < V_limit);
                if (r < 2) {
                    const float ref_v = ref_l[(size_t) r * V + got_i[r * k_top + j]];
                    const float diff  = fabsf(got_l[r * (2 * k_top) + j] - ref_v);
                    const float tol   = (tc.wt == GGML_TYPE_Q8_0 ? 0.20f : 0.45f) + 0.003f * fabsf(ref_v);
                    CHECK(diff < tol);
                }
            }
            if (r != 2 && r != 3) {
                CHECK(got_i[r * k_top + 0] == (r * 193 + 31) % (int) V_limit);
            }
        }

        ggml_backend_buffer_free(rbuf);
        ggml_free(rctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
    }
    return 0;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = init_gpu_backend();
    CHECK(cpu != nullptr);
    if (!gpu) {
        printf("SKIP GPU tests (no GPU visible)\n");
        ggml_backend_free(cpu);
        return 0;
    }
    printf("Running GLM-5.3 rune kernel regression gate on %s...\n", ggml_backend_name(gpu));
    CHECK(test_mtp_shortlist_ops(gpu, cpu) == 0);
    CHECK(test_argsort_wide(gpu) == 0);
    CHECK(test_mm_thin_f32_router(gpu, cpu) == 0);
    CHECK(test_f16_weight_cache_eviction(gpu) == 0);
    CHECK(test_glm53_guards_and_moe(gpu, cpu) == 0);
    CHECK(test_mtp_hadamard_shortlist(gpu, cpu) == 0);
    printf("test-rune-kernels (GLM-5.3): ALL PASS\n");
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
