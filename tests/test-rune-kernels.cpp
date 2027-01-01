// Comprehensive HIP + CPU regression & parity test suite for diverged NemoChonk / rune kernels.
// Runs on CPU + 1 GPU (HIP_VISIBLE_DEVICES=1 safe while prod is idle).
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

// 1. MTP 3-bit shortlist + Joint DSpark 2-bit Markov shortlist + CPU rejection
static int test_mtp_and_dspark_shortlist(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [1] MTP 3-bit shortlist + Joint DSpark 2-bit Markov shortlist + CPU reject...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);

    // 1a. 3-bit shortlist across Q8_0, Q6_K, Q4_K
    const ggml_type types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K };
    for (ggml_type wt : types) {
        const int64_t K = (wt == GGML_TYPE_Q8_0) ? 4096 : 512;
        const int64_t V = 32771;
        const int64_t V_limit = 32768;
        const int64_t n_waves = (V + 255) / 256;
        const int64_t V_pad   = n_waves * 256;
        const int64_t n_words = K / 32;

        std::vector<float> w_f32;
        auto w_q = quantize_random(wt, K, V, 100 + (uint32_t) wt, w_f32);

        const size_t pool_sz = ggml_tensor_overhead() * 40 + ggml_graph_overhead() * 8;
        ggml_init_params p = { pool_sz, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w   = ggml_new_tensor_2d(ctx, wt, K, V);
        ggml_tensor * tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, V_pad, n_words + 1);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, gpu_buft);
        ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());

        {
            ggml_context * bctx = ggml_init(p);
            ggml_tensor * args[1] = { w };
            ggml_tensor * bop = ggml_custom_4d(bctx, GGML_TYPE_I32, V_pad, n_words + 1, 1, 1,
                args, 1, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_build"));
            CHECK(ggml_backend_dev_supports_op(gpu_dev, bop));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, bop));
            bop->data = tbl->data; bop->buffer = tbl->buffer;
            ggml_cgraph * gf = ggml_new_graph(bctx);
            ggml_build_forward_expand(gf, bop);
            CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            ggml_free(bctx);
        }

        const int N = 4;
        const int k_top = 10;
        const int k_per_wave = 2;
        const int64_t M = n_waves * k_per_wave;

        ggml_context * rctx = ggml_init(p);
        ggml_tensor * x = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, N);
        ggml_tensor * full = ggml_mul_mat(rctx, w, x);

        ggml_tensor * s1_args[2] = { tbl, x };
        ggml_tensor * ids = ggml_custom_4d(rctx, GGML_TYPE_I32, M, N, 1, 1,
            s1_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_shortlist"));
        ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_limit;
        ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = k_per_wave;
        ids->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 0;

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

        std::mt19937 rng(42 + (uint32_t) wt);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> x_h((size_t) K * N);
        for (int r = 0; r < N; ++r) {
            const int target_row = (r * 137 + 19) % (int) V_limit;
            for (int c = 0; c < K; ++c) {
                if (r == 2) x_h[(size_t) r * K + c] = 0.0f;
                else if (r == 3 && c < 4) x_h[(size_t) r * K + c] = std::numeric_limits<float>::quiet_NaN();
                else x_h[(size_t) r * K + c] = w_f32[(size_t) target_row * K + c] + nd(rng);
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
                CHECK(got_i[r * k_top + j] >= 0 && got_i[r * k_top + j] < V_limit);
                if (r < 2) {
                    const float diff = fabsf(got_l[r * (2 * k_top) + j] - ref_l[(size_t) r * V + got_i[r * k_top + j]]);
                    CHECK(diff < (wt == GGML_TYPE_Q8_0 ? 0.15f : 0.35f));
                }
            }
            if (r < 2) {
                CHECK(got_i[r * k_top + 0] == (r * 137 + 19) % (int) V_limit);
            }
        }

        // 1b. Joint DSpark 2-bit Markov test (on Q8_0 w + F16 markov_w2 + F32 bias, V_markov < V)
        if (wt == GGML_TYPE_Q8_0) {
            const int64_t R = 256;
            const int64_t V_m = 32700;
            const int64_t m_words = R / 32;
            std::vector<float> m2_f32;
            auto m2_q = quantize_random(GGML_TYPE_F16, R, V_m, 999, m2_f32);
            std::vector<float> b2_h((size_t) V_m, 0.1f);
            b2_h[19] = 3.0f;

            ggml_context * dctx = ggml_init(p);
            ggml_tensor * w_m2 = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, R, V_m);
            ggml_tensor * b_m2 = ggml_new_tensor_1d(dctx, GGML_TYPE_F32, V_m);
            ggml_tensor * m_tbl = ggml_new_tensor_2d(dctx, GGML_TYPE_I32, V_pad, 2 * m_words + 3);
            ggml_tensor * m_in  = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, R, 2);
            ggml_tensor * x2    = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, K, 2);

            ggml_tensor * sc_args[2] = { tbl, x2 };
            ggml_tensor * approx_base = ggml_custom_4d(dctx, GGML_TYPE_F16, V_pad, 2, 1, 1,
                sc_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_scores"));
            approx_base->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_m;
            approx_base->op_params[GGML_INTERNAL_OP_PARAMS + 1] = 0;
            CHECK(ggml_backend_dev_supports_op(gpu_dev, approx_base));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, approx_base));

            ggml_tensor * j_args[3] = { m_tbl, m_in, approx_base };
            ggml_tensor * j_ids = ggml_custom_4d(dctx, GGML_TYPE_I32, M, 2, 1, 1,
                j_args, 3, nullptr, 1, cstr_tag("ggml_internal_dspark_joint_shortlist"));
            j_ids->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) V_m;
            j_ids->op_params[GGML_INTERNAL_OP_PARAMS + 1] = k_per_wave;
            CHECK(ggml_backend_dev_supports_op(gpu_dev, j_ids));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, j_ids));

            ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(dctx, gpu_buft);
            ggml_backend_tensor_set(w_m2, m2_q.data(), 0, m2_q.size());
            ggml_backend_tensor_set(b_m2, b2_h.data(), 0, b2_h.size() * sizeof(float));
            ggml_backend_tensor_set(x2, x_h.data(), 0, (size_t) K * 2 * sizeof(float));
            std::vector<float> m_h((size_t) R * 2);
            for (int c = 0; c < R; ++c) {
                m_h[c]     = m2_f32[(size_t) 19 * R + c];
                m_h[R + c] = m2_f32[(size_t) 156 * R + c];
            }
            ggml_backend_tensor_set(m_in, m_h.data(), 0, m_h.size() * sizeof(float));

            // Build markov table
            {
                ggml_context * mbctx = ggml_init(p);
                ggml_tensor * margs[2] = { w_m2, b_m2 };
                ggml_tensor * mbop = ggml_custom_4d(mbctx, GGML_TYPE_I32, V_pad, 2 * m_words + 3, 1, 1,
                    margs, 2, nullptr, 1, cstr_tag("ggml_internal_dspark_markov_build"));
                CHECK(ggml_backend_dev_supports_op(gpu_dev, mbop));
                mbop->data = m_tbl->data; mbop->buffer = m_tbl->buffer;
                ggml_cgraph * gf = ggml_new_graph(mbctx);
                ggml_build_forward_expand(gf, mbop);
                CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(gpu);
                ggml_free(mbctx);
            }

            ggml_cgraph * jgf = ggml_new_graph(dctx);
            ggml_build_forward_expand(jgf, j_ids);
            CHECK(ggml_backend_graph_compute(gpu, jgf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);

            std::vector<int32_t> jids_h((size_t) M * 2);
            ggml_backend_tensor_get(j_ids, jids_h.data(), 0, jids_h.size() * sizeof(int32_t));
            bool found19 = false, found156 = false;
            for (int64_t i = 0; i < M; ++i) {
                CHECK(jids_h[i] >= 0 && jids_h[i] < V_m);
                CHECK(jids_h[M + i] >= 0 && jids_h[M + i] < V_m);
                if (jids_h[i] == 19) found19 = true;
                if (jids_h[M + i] == 156) found156 = true;
            }
            CHECK(found19 && found156);

            ggml_backend_buffer_free(dbuf);
            ggml_free(dctx);
        }

        ggml_backend_buffer_free(rbuf);
        ggml_free(rctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(ctx);
    }
    return 0;
}

// 2. Guards CRITICAL N-2: broadcast dsv4_hc_pre/post (weights->ne[1]==1, post->ne[1]==1) F32 & BF16
static int test_dsv4_hc_broadcast(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [2] Broadcast dsv4_hc_pre & dsv4_hc_post (ne[1]==1, n_tokens=64, hc=3/4, F32 & BF16) (N-2)...\n");
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu));
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(cpu));

    const ggml_type dtypes[] = { GGML_TYPE_F32, GGML_TYPE_BF16 };
    const int64_t hcs[] = { 3, 4 };
    for (ggml_type dt : dtypes) {
        for (int64_t hc : hcs) {
            const int64_t n_embd = 256, n_tok = 64;
            std::mt19937 rng(2200 + (uint32_t) dt * 10 + (uint32_t) hc);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<float> xf(n_embd * hc * n_tok), wf(hc), resf(n_embd * hc * n_tok), pf(hc);
            for (float & v : xf) v = nd(rng);
            for (float & v : wf) v = nd(rng);
            for (float & v : resf) v = nd(rng);
            for (float & v : pf) v = nd(rng);

            auto pack = [&](const std::vector<float> & src) {
                std::vector<uint8_t> out(src.size() * ggml_type_size(dt));
                if (dt == GGML_TYPE_F32) {
                    std::memcpy(out.data(), src.data(), out.size());
                } else {
                    auto * dst = (ggml_bf16_t *) out.data();
                    for (size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_bf16(src[i]);
                }
                return out;
            };
            auto unpack = [&](const std::vector<uint8_t> & src) {
                std::vector<float> out(src.size() / ggml_type_size(dt));
                if (dt == GGML_TYPE_F32) {
                    std::memcpy(out.data(), src.data(), src.size());
                } else {
                    const auto * s = (const ggml_bf16_t *) src.data();
                    for (size_t i = 0; i < out.size(); ++i) out[i] = ggml_bf16_to_fp32(s[i]);
                }
                return out;
            };

            auto xb = pack(xf), wb = pack(wf), resb = pack(resf), pb = pack(pf);
            ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
            auto run_hc = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * x = ggml_new_tensor_3d(ctx, dt, n_embd, hc, n_tok);
                ggml_tensor * w = ggml_new_tensor_2d(ctx, dt, hc, 1); // broadcast!
                ggml_tensor * pre = ggml_dsv4_hc_pre(ctx, x, w);
                ggml_tensor * res = ggml_new_tensor_3d(ctx, dt, n_embd, hc, n_tok);
                ggml_tensor * pw  = ggml_new_tensor_2d(ctx, dt, hc, 1); // broadcast!
                ggml_tensor * post = ggml_dsv4_hc_post(ctx, pre, res, pw, nullptr);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                ggml_backend_tensor_set(x, xb.data(), 0, xb.size());
                ggml_backend_tensor_set(w, wb.data(), 0, wb.size());
                ggml_backend_tensor_set(res, resb.data(), 0, resb.size());
                ggml_backend_tensor_set(pw, pb.data(), 0, pb.size());
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, post);
                ggml_status st = ggml_backend_graph_compute(be, gf);
                GGML_ASSERT(st == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                std::vector<uint8_t> raw(ggml_nbytes(post));
                ggml_backend_tensor_get(post, raw.data(), 0, raw.size());
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return unpack(raw);
            };
            auto og = run_hc(gpu, gpu_buft);
            auto oc = run_hc(cpu, cpu_buft);
            float max_err = 0.0f;
            for (size_t i = 0; i < og.size(); ++i) max_err = std::max(max_err, fabsf(og[i] - oc[i]));
            CHECK(max_err < (dt == GGML_TYPE_F32 ? 1e-4f : 0.05f));
        }
    }
    return 0;
}

// 3. Wide HIP argsort
static int test_argsort_wide(ggml_backend_t gpu) {
    printf("  [3] Wide HIP argsort (ncols=1025/2048/4096/32768, nrows=4, ASC/DESC)...\n");
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu));
    const int64_t ncols_list[] = { 1025, 2048, 4096, 32768, 32769 };
    for (int64_t ncols : ncols_list) {
        const int64_t nrows = 4;
        std::mt19937 rng(314 + (uint32_t) ncols);
        std::uniform_real_distribution<float> ud(-1000.0f, 1000.0f);
        std::vector<float> x_h((size_t) ncols * nrows);
        for (float & v : x_h) v = ud(rng);
        for (ggml_sort_order ord : { GGML_SORT_ORDER_ASC, GGML_SORT_ORDER_DESC }) {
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
                        if (ord == GGML_SORT_ORDER_ASC) CHECK(row[ri[c - 1]] <= row[ri[c]]);
                        else CHECK(row[ri[c - 1]] >= row[ri[c]]);
                    }
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    return 0;
}

// 4. mmq-few MXFP4/Q8_0/Q6_K + GGML_HINT_DRAFT_HEAD CPU fallback safety
static int test_mmq_few_and_cpu_hint(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [4] mmq-few (MXFP4/Q8_0/Q6_K, n=3..16) + CPU GGML_HINT_DRAFT_HEAD fallback...\n");
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu));
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(cpu));

    for (ggml_type wt : { GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K }) {
        const int64_t K = 512, M = 256;
        std::vector<float> w_f32;
        auto w_q = quantize_random(wt, K, M, 400 + (uint32_t) wt, w_f32);
        for (int64_t N : { 3, 5, 8, 16 }) {
            std::mt19937 rng(450 + (uint32_t) N);
            std::normal_distribution<float> nd(0.0f, 0.25f);
            std::vector<float> x_h((size_t) K * N);
            for (float & v : x_h) v = nd(rng);

            ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
            auto run_mm = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft, bool set_draft_hint) {
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * w = ggml_new_tensor_2d(ctx, wt, K, M);
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                ggml_tensor * y = ggml_mul_mat(ctx, w, x);
                if (set_draft_hint) {
                    ggml_mul_mat_set_hint(y, GGML_HINT_DRAFT_HEAD);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());
                ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_status st = ggml_backend_graph_compute(be, gf);
                GGML_ASSERT(st == GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(be);
                std::vector<float> out((size_t) M * N);
                ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto og = run_mm(gpu, gpu_buft, false);
            auto oc = run_mm(cpu, cpu_buft, wt == GGML_TYPE_Q8_0 && N == 3); // also tests CPU DRAFT_HEAD hint!
            float max_err = 0.0f;
            for (size_t i = 0; i < og.size(); ++i) max_err = std::max(max_err, fabsf(og[i] - oc[i]));
            CHECK(max_err < 0.08f);
        }
    }
    return 0;
}

// 5. Non-square GDN (S_k=128, S_v=64, r=3) + Lightning Indexer nh=8
static int test_nonsquare_gdn_and_li_nh8(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [5] Non-square GDN (S_k=128, S_v=64, r=3) + Lightning Indexer (nh=8)...\n");
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(gpu));
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(cpu));

    // 5a. Non-square GDN
    for (int64_t n_tok : { 1, 3, 48 }) {
        const int64_t S_k = 128, S_v = 64, H_k = 2, H_v = 4, n_seq = 1;
        std::mt19937 rng(700 + (uint32_t) n_tok);
        std::normal_distribution<float> nd(0.0f, 0.1f);
        std::vector<float> qh(S_k * H_k * n_tok), kh(S_k * H_k * n_tok), vh(S_v * H_v * n_tok);
        std::vector<float> gh(H_v * n_tok), bh(H_v * n_tok), sh(S_k * S_v * H_v);
        for (float & v : qh) v = nd(rng);
        for (float & v : kh) v = nd(rng);
        for (float & v : vh) v = nd(rng);
        for (float & v : gh) v = -fabsf(nd(rng));
        for (float & v : bh) v = 0.25f + 0.1f * fabsf(nd(rng));
        for (float & v : sh) v = nd(rng);

        ggml_init_params p = { ggml_tensor_overhead() * 24 + ggml_graph_overhead() * 2, nullptr, true };
        auto run_gdn = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, H_k, n_tok, n_seq);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, H_k, n_tok, n_seq);
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, n_tok, n_seq);
            ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_tok, n_seq);
            ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_tok, n_seq);
            ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_k, S_v, H_v, n_seq);
            ggml_tensor * y = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(q, qh.data(), 0, qh.size() * sizeof(float));
            ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(float));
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

    // 5b. Lightning Indexer nh=8
    for (int64_t n_batch : { 1, 4, 8 }) {
        const int64_t D = 128, nh = 8, n_kv = 256;
        std::mt19937 rng(800 + (uint32_t) n_batch);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> qh(D * nh * n_batch), kh(D * n_kv), wh(nh * n_batch);
        for (float & v : qh) v = nd(rng);
        for (float & v : kh) v = nd(rng);
        for (float & v : wh) v = 0.25f;
        std::vector<ggml_fp16_t> mh(n_kv * n_batch, ggml_fp32_to_fp16(0.0f));

        ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, nullptr, true };
        auto run_li = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft) {
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, nh, n_batch, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, n_kv, 1);
            ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, n_batch, 1, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, 1);
            ggml_tensor * y = ggml_lightning_indexer(ctx, q, k, w, m);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(q, qh.data(), 0, qh.size() * sizeof(float));
            ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(float));
            ggml_backend_tensor_set(w, wh.data(), 0, wh.size() * sizeof(float));
            ggml_backend_tensor_set(m, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_status st = ggml_backend_graph_compute(be, gf);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            std::vector<float> out((size_t) n_kv * n_batch);
            ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        auto og = run_li(gpu, gpu_buft);
        auto oc = run_li(cpu, cpu_buft);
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
        { GGML_TYPE_Q8_0, 4096, 9, 2,  0, 1 }, // GLM-5.3 N-adaptive greedy + N>8 stride: K=4096, N=9, 1-bit XNOR
        { GGML_TYPE_Q8_0, 5632, 9, 2,  0, 3 }, // NemoChonk prod + kR=8 (!kUseSepAcc) + N>8 stride: K=5632, N=9, 3-bit @ 2.40σ
        { GGML_TYPE_Q8_0, 5632, 6, 2,  0, 2 }, // NemoChonk N-adaptive prob: K=5632, N=6, 2-bit @ 1.96σ
        { GGML_TYPE_Q8_0, 5632, 9, 1,  0, 1 }, // NemoChonk N-adaptive greedy + N>8 stride: K=5632, N=9, r=1, 1-bit XNOR
        { GGML_TYPE_Q8_0, 5632, 4, 2, 80, 0 }, // Explicit dyn_x override via F32 mtp_hadamard_x
        { GGML_TYPE_Q6_K, 5632, 6, 2,  0, 2 }, // Q6_K + 2-round Hadamard + 2-bit prequant
        { GGML_TYPE_Q4_K, 5632, 4, 2,  0, 3 }, // Q4_K + 2-round Hadamard + 3-bit prequant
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
            // Negative support checks: invalid act_bits=4/-1, default 0->3 compat, mismatched prep ne[0], max_active_words!=0, mismatched shortlist ne[0]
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
                else if (r == 4) x_h[(size_t) r * K + c] = (w_f32[(size_t) target_row * K + c] + nd(rng)) * 1e-34f; // extreme-small underflow guard!
                else if (r == 5) x_h[(size_t) r * K + c] = (w_f32[(size_t) target_row * K + c] + nd(rng)) * 1e37f;  // extreme-large overflow guard!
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
                // Extreme-magnitude rows (1e-34f underflow & 1e37f overflow) must produce finite non-NaN rotated values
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

        // Verify Hadamard-rotated mtp_sign_scores (Op 7 / DSpark path)
        if (tc.wt == GGML_TYPE_Q8_0 && tc.k_per_wave == 2 && tc.max_words == 0) {
            ggml_context * sctx = ggml_init(p);
            ggml_tensor * sc_args[2] = { tbl, x_rot };
            ggml_tensor * sc = ggml_custom_4d(sctx, GGML_TYPE_F16, V_pad, N, 1, 1,
                sc_args, 2, nullptr, 1, cstr_tag("ggml_internal_mtp_sign_scores"));
            CHECK(ggml_backend_dev_supports_op(gpu_dev, sc));
            CHECK(!ggml_backend_dev_supports_op(cpu_dev, sc));
            ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, gpu_buft);
            ggml_cgraph * sgf = ggml_new_graph(sctx);
            ggml_build_forward_expand(sgf, sc);
            CHECK(ggml_backend_graph_compute(gpu, sgf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(gpu);
            std::vector<ggml_fp16_t> sc_h((size_t) V_pad * N);
            ggml_backend_tensor_get(sc, sc_h.data(), 0, sc_h.size() * sizeof(ggml_fp16_t));
            for (int r = 0; r < 2; ++r) {
                const int target_row = (r * 193 + 31) % (int) V_limit;
                const int64_t slot = (target_row % n_waves) * 256 + (target_row / n_waves);
                const float target_sc = ggml_fp16_to_fp32(sc_h[(size_t) r * V_pad + slot]);
                const float other_sc  = ggml_fp16_to_fp32(sc_h[(size_t) r * V_pad + ((slot + 7) % V_pad)]);
                CHECK(std::isfinite(target_sc) && target_sc > other_sc + 10.0f);
            }
            ggml_backend_buffer_free(sbuf);
            ggml_free(sctx);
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

static int test_mxfp4_moe_grouped(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [test] mxfp4 grouped MoE MUL_MAT_ID (N=2..32, dupes, neg-id, nchannels_y=1/n_used, odd M)...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

    struct Case {
        int K, M, n_exp, n_used, N, nch_y;
        bool with_neg_id;
        bool heavy_dupes;
    };
    const Case cases[] = {
        {   32,    1, 1024,  4,  6,  1, true,  true  }, // K=32 (1 block), M=1, max n_exp=1024 (n_buckets=1025), neg IDs
        {   64,   63,    8,  4,  2,  1, true,  true  }, // small K (< 16 blocks), odd M, neg IDs
        { 1536, 1791,   32, 10,  4,  1, false, true  }, // NemoChonk TP4 up K=1536, odd M=1791, N=4
        { 1536,   65,  512, 10, 24,  1, true,  true  }, // NemoChonk 512 experts, N=24, heavy dupes (cnt > 4) + neg IDs
        { 1792,   67,  256, 10, 24, 10, true,  true  }, // NemoChonk TP4 down K=1792 (nchannels_y == n_used), odd M, N=24
        {  512,  128,  128,  8, 32,  8, false, true  }, // max N=32, nchannels_y == n_used
    };

    std::mt19937 rng(20260701);
    for (const auto & tc : cases) {
        std::vector<float> h_w_f32((size_t) tc.K * tc.M * tc.n_exp);
        std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
        for (float & v : h_w_f32) v = udist(rng);

        std::vector<uint8_t> h_w_q(ggml_row_size(GGML_TYPE_MXFP4, tc.K) * (size_t) tc.M * tc.n_exp);
        ggml_quantize_chunk(GGML_TYPE_MXFP4, h_w_f32.data(), h_w_q.data(),
            0, (int64_t) tc.M * tc.n_exp, tc.K, nullptr);

        std::vector<float> h_y((size_t) tc.K * tc.nch_y * tc.N);
        for (float & v : h_y) v = udist(rng);

        std::vector<int32_t> h_ids((size_t) tc.n_used * tc.N);
        for (int t = 0; t < tc.N; ++t) {
            for (int s = 0; s < tc.n_used; ++s) {
                if (tc.with_neg_id && ((t + s) % 9 == 0)) {
                    h_ids[(size_t) t * tc.n_used + s] = -1;
                } else if (tc.heavy_dupes && s < 3) {
                    // Force > 4 tokens onto the same expert so multi-group splitting is exercised
                    h_ids[(size_t) t * tc.n_used + s] = s;
                } else {
                    h_ids[(size_t) t * tc.n_used + s] = (int32_t)((t * 7 + s * 13 + 3) % tc.n_exp);
                }
            }
        }

        auto run_on = [&](ggml_backend_t backend, ggml_backend_buffer_type_t buft, std::vector<float> & out) {
            ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, tc.K, tc.M, tc.n_exp);
            ggml_tensor * y   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   tc.K, tc.nch_y, tc.N);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   tc.n_used, tc.N);
            ggml_tensor * dst = ggml_mul_mat_id(ctx, w, y, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(w,   h_w_q.data(), 0, h_w_q.size());
            ggml_backend_tensor_set(y,   h_y.data(),   0, h_y.size() * sizeof(float));
            ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));
            // Pre-fill dst with a non-zero sentinel (12345.0f) so negative-id zeroing is strictly verified.
            std::vector<float> sentinel((size_t) tc.M * tc.n_used * tc.N, 12345.0f);
            ggml_backend_tensor_set(dst, sentinel.data(), 0, sentinel.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);

            out.resize((size_t) tc.M * tc.n_used * tc.N);
            ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return 0;
        };

        std::vector<float> ref_out, gpu_out;
        CHECK(run_on(cpu, cpu_buft, ref_out) == 0);
        CHECK(run_on(gpu, gpu_buft, gpu_out) == 0);

        double max_abs = 0.0;
        for (int t = 0; t < tc.N; ++t) {
            for (int s = 0; s < tc.n_used; ++s) {
                const int id = h_ids[(size_t) t * tc.n_used + s];
                for (int r = 0; r < tc.M; ++r) {
                    const size_t idx = ((size_t) t * tc.n_used + s) * tc.M + r;
                    const float gv = gpu_out[idx];
                    const float rv = ref_out[idx];
                    CHECK(std::isfinite(gv));
                    if (id < 0) {
                        CHECK(gv == 0.0f);
                    } else {
                        const double d = std::fabs((double) gv - (double) rv);
                        max_abs = std::max(max_abs, d);
                        const double tol = 0.08 + 0.02 * std::fabs((double) rv);
                        if (d > tol) {
                            fprintf(stderr, "MXFP4 grouped mismatch K=%d M=%d N=%d nch_y=%d (t=%d s=%d r=%d id=%d): gpu=%g ref=%g diff=%g\n",
                                tc.K, tc.M, tc.N, tc.nch_y, t, s, r, id, gv, rv, d);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int test_sparse_attn(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [test] GGML_OP_SPARSE_ATTN (D=512/576, split, hg2, multi-stream, all-masked)...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

    struct Case {
        int D, DV, n_head, n_q, n_ns, n_kv, n_sel;
        bool all_masked_q0;
    };
    const Case cases[] = {
        { 512, 512, 64,  1, 1, 512, 256, false }, // decode split path (n_split > 1)
        { 512, 512, 64, 64, 1, 256, 130, false }, // prefill hg2 path (n_split == 1), odd n_sel
        { 512, 512, 16,  1, 1, 128, 4160, false }, // n_split > 64 (exercises combine non-smem fallback / high split)
        { 576, 512, 64,  2, 2, 300, 192, false }, // GLM-5.3 D=576/DV=512, multi-stream n_ns=2, split
        { 576, 512, 16,  2, 1, 128,  64, true  }, // all-masked query 0 (must produce finite 0)
    };

    std::mt19937 rng(20260715);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    for (const auto & tc : cases) {
        const int n_tok = tc.n_q * tc.n_ns;
        std::vector<float> h_q((size_t) tc.D * tc.n_head * n_tok);
        for (float & v : h_q) v = nd(rng);

        std::vector<float> h_k_f32((size_t) tc.D * tc.n_kv * tc.n_ns);
        for (float & v : h_k_f32) v = nd(rng);
        std::vector<ggml_fp16_t> h_k(h_k_f32.size());
        ggml_fp32_to_fp16_row(h_k_f32.data(), h_k.data(), (int64_t) h_k_f32.size());

        std::vector<int32_t> h_idx((size_t) tc.n_sel * n_tok);
        std::vector<float>   h_mask((size_t) tc.n_sel * n_tok);
        for (int tok = 0; tok < n_tok; ++tok) {
            for (int j = 0; j < tc.n_sel; ++j) {
                bool masked = (tc.all_masked_q0 && tok == 0) || ((j % 11) == 0 && j > 0);
                // Exercise sentinel idx == n_kv on masked slots (matches glm5-next dead pool/tail slots)
                h_idx[(size_t) tok * tc.n_sel + j] = (masked && (j % 2 == 0)) ? tc.n_kv : ((tok * 17 + j * 3) % tc.n_kv);
                h_mask[(size_t) tok * tc.n_sel + j] = masked ? -INFINITY : 0.0f;
            }
        }
        const float scale = 1.0f / std::sqrt((float) tc.D);

        auto run_on = [&](ggml_backend_t backend, ggml_backend_buffer_type_t buft, std::vector<float> & out) {
            ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.D, tc.n_head, tc.n_q, tc.n_ns);
            ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.D, 1, tc.n_kv, tc.n_ns);
            ggml_tensor * idx  = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, tc.n_sel, tc.n_q, tc.n_ns);
            ggml_tensor * mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.n_sel, tc.n_q, tc.n_ns);
            ggml_tensor * dst  = ggml_sparse_attn(ctx, q, k, idx, mask, tc.DV, scale);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(q,    h_q.data(),    0, h_q.size() * sizeof(float));
            ggml_backend_tensor_set(k,    h_k.data(),    0, h_k.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(idx,  h_idx.data(),  0, h_idx.size() * sizeof(int32_t));
            ggml_backend_tensor_set(mask, h_mask.data(), 0, h_mask.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);

            out.resize((size_t) tc.DV * tc.n_head * n_tok);
            ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return 0;
        };

        std::vector<float> ref_out, gpu_out;
        CHECK(run_on(cpu, cpu_buft, ref_out) == 0);
        CHECK(run_on(gpu, gpu_buft, gpu_out) == 0);

        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(std::isfinite(gpu_out[i]));
            const float diff = fabsf(gpu_out[i] - ref_out[i]);
            const float tol  = 2e-3f + 2e-3f * fabsf(ref_out[i]);
            if (diff > tol) {
                fprintf(stderr, "SPARSE_ATTN mismatch D=%d n_head=%d n_q=%d n_ns=%d n_sel=%d idx=%zu: gpu=%g ref=%g diff=%g\n",
                    tc.D, tc.n_head, tc.n_q, tc.n_ns, tc.n_sel, i, gpu_out[i], ref_out[i], diff);
                return 1;
            }
        }
    }
    return 0;
}

static int test_glm53_moe_and_thin_mm(ggml_backend_t gpu, ggml_backend_t cpu) {
    printf("  [test] GLM-5.3 mmvq-moe (Q4_K/Q6_K dedup + SwiGLU) & mm-thin-f16/f32 router...\n");
    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

    std::mt19937 rng(20260716);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // Part A: mmvq-moe Q4_K (K=4096 SwiGLU up+gate and K=2048 down) & Q6_K (K=2048 down), N=1 and N=6 with expert dupes
    struct MoeCase {
        ggml_type wt;
        int K, M, n_exp, n_used, N, nch_y;
        bool fused_swiglu;
        bool with_neg_id;
    };
    const MoeCase moe_cases[] = {
        { GGML_TYPE_Q4_K, 4096, 128, 32, 8, 1, 1, true,  false }, // GLM-5.3 gate+up SwiGLU N=1
        { GGML_TYPE_Q4_K, 4096, 128, 32, 8, 6, 1, true,  true  }, // GLM-5.3 gate+up SwiGLU N=6 (dedup + neg IDs)
        { GGML_TYPE_Q4_K, 2048, 128, 32, 8, 6, 8, false, true  }, // GLM-5.3 down Q4_K K=2048 N=6 + neg IDs
        { GGML_TYPE_Q5_K, 2048, 128, 32, 8, 6, 8, false, false }, // GLM-5.3 down Q5_K K=2048 N=6
        { GGML_TYPE_Q6_K, 4096, 128, 32, 8, 4, 1, true,  false }, // GLM-5.3 gate+up Q6_K SwiGLU N=4
        { GGML_TYPE_Q6_K, 2048, 128, 32, 8, 6, 8, false, true  }, // GLM-5.3 down Q6_K K=2048 N=6 + neg IDs
    };

    for (const auto & tc : moe_cases) {
        std::vector<float> w_up_f32, w_gate_f32;
        auto w_up_q = quantize_random(tc.wt, tc.K, (int64_t) tc.M * tc.n_exp, 300 + (uint32_t) tc.K + tc.N + (uint32_t) tc.wt, w_up_f32);
        std::vector<uint8_t> w_gate_q;
        if (tc.fused_swiglu) {
            w_gate_q = quantize_random(tc.wt, tc.K, (int64_t) tc.M * tc.n_exp, 500 + (uint32_t) tc.K + tc.N + (uint32_t) tc.wt, w_gate_f32);
        }
        std::normal_distribution<float> y_nd(0.0f, 2.0f / std::sqrt((float) tc.K));
        std::vector<float> h_y((size_t) tc.K * tc.nch_y * tc.N);
        for (float & v : h_y) v = y_nd(rng);

        // Distinct experts per token (top-k invariant), with overlap across tokens to exercise dedup, plus optional -1
        std::vector<int32_t> h_ids((size_t) tc.n_used * tc.N);
        for (int t = 0; t < tc.N; ++t) {
            for (int s = 0; s < tc.n_used; ++s) {
                if (tc.with_neg_id && (t == tc.N - 1 && s == tc.n_used - 1)) {
                    h_ids[(size_t) t * tc.n_used + s] = -1;
                } else {
                    h_ids[(size_t) t * tc.n_used + s] = (s < 3) ? s : ((3 + t * 2 + s) % tc.n_exp);
                }
            }
        }

        auto run_moe = [&](ggml_backend_t backend, ggml_backend_buffer_type_t buft, std::vector<float> & out) {
            ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * w_up = ggml_new_tensor_3d(ctx, tc.wt, tc.K, tc.M, tc.n_exp);
            ggml_tensor * w_gate = tc.fused_swiglu ? ggml_new_tensor_3d(ctx, tc.wt, tc.K, tc.M, tc.n_exp) : nullptr;
            ggml_tensor * y   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.K, tc.nch_y, tc.N);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.n_used, tc.N);
            ggml_tensor * dst = ggml_mul_mat_id(ctx, w_up, y, ids);
            if (tc.fused_swiglu) {
                ggml_tensor * g = ggml_mul_mat_id(ctx, w_gate, y, ids);
                dst = ggml_swiglu_split(ctx, g, dst);
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            ggml_backend_tensor_set(w_up, w_up_q.data(), 0, w_up_q.size());
            if (tc.fused_swiglu) {
                ggml_backend_tensor_set(w_gate, w_gate_q.data(), 0, w_gate_q.size());
            }
            ggml_backend_tensor_set(y,   h_y.data(),   0, h_y.size() * sizeof(float));
            ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));
            std::vector<float> sentinel((size_t) tc.M * tc.n_used * tc.N, 12345.0f);
            ggml_backend_tensor_set(dst, sentinel.data(), 0, sentinel.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);

            out.resize((size_t) tc.M * tc.n_used * tc.N);
            ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return 0;
        };

        std::vector<float> ref_out, gpu_out;
        CHECK(run_moe(cpu, cpu_buft, ref_out) == 0);
        CHECK(run_moe(gpu, gpu_buft, gpu_out) == 0);
        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(std::isfinite(gpu_out[i]));
            const float diff = fabsf(gpu_out[i] - ref_out[i]);
            const float tol  = 0.15f + 0.03f * fabsf(ref_out[i]);
            if (diff > tol) {
                fprintf(stderr, "mmvq-moe mismatch wt=%d K=%d N=%d swiglu=%d idx=%zu: gpu=%g ref=%g diff=%g\n",
                    (int) tc.wt, tc.K, tc.N, (int) tc.fused_swiglu, i, gpu_out[i], ref_out[i], diff);
                return 1;
            }
        }
    }

    // Part B: mm-thin-f16 (Q8_0 thin M=24, M=512, short-K K=128) & mm-thin-f32 (F32 router M=288 K=4096)
    struct ThinCase {
        ggml_type wt;
        int K, M, N, B;
    };
    const ThinCase thin_cases[] = {
        { GGML_TYPE_Q8_0, 4096,  24, 160, 1 }, // hc_*_fn thin M
        { GGML_TYPE_Q8_0, 1024, 512, 160, 1 }, // kv_a thin M=512
        { GGML_TYPE_Q8_0,  128, 768, 160, 1 }, // short-K K=128
        { GGML_TYPE_Q8_0,  128, 512, 160, 4 }, // batched DSA k_b/v_b
        { GGML_TYPE_F32,  4096, 288, 128, 1 }, // GLM-5.3 MoE F32 router MFMA
    };

    for (const auto & tc : thin_cases) {
        std::vector<float> w_f32;
        std::vector<uint8_t> w_q;
        if (tc.wt == GGML_TYPE_Q8_0) {
            w_q = quantize_random(GGML_TYPE_Q8_0, tc.K, (int64_t) tc.M * tc.B, 700 + (uint32_t) tc.M + tc.K, w_f32);
        } else {
            w_f32.resize((size_t) tc.K * tc.M * tc.B);
            for (float & v : w_f32) v = nd(rng);
        }
        std::normal_distribution<float> x_nd(0.0f, 2.0f / std::sqrt((float) tc.K));
        std::vector<float> h_x((size_t) tc.K * tc.N * tc.B);
        for (float & v : h_x) v = x_nd(rng);

        auto run_thin = [&](ggml_backend_t backend, ggml_backend_buffer_type_t buft, std::vector<float> & out) {
            ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * w = ggml_new_tensor_3d(ctx, tc.wt, tc.K, tc.M, tc.B);
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.K, tc.N, tc.B);
            ggml_tensor * dst = ggml_mul_mat(ctx, w, x);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (tc.wt == GGML_TYPE_Q8_0) {
                ggml_backend_tensor_set(w, w_q.data(), 0, w_q.size());
            } else {
                ggml_backend_tensor_set(w, w_f32.data(), 0, w_f32.size() * sizeof(float));
            }
            ggml_backend_tensor_set(x, h_x.data(), 0, h_x.size() * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);

            out.resize((size_t) tc.M * tc.N * tc.B);
            ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return 0;
        };

        std::vector<float> ref_out, gpu_out;
        CHECK(run_thin(cpu, cpu_buft, ref_out) == 0);
        CHECK(run_thin(gpu, gpu_buft, gpu_out) == 0);
        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(std::isfinite(gpu_out[i]));
            const float diff = fabsf(gpu_out[i] - ref_out[i]);
            const float tol  = (tc.wt == GGML_TYPE_F32) ? (2e-3f + 2e-3f * fabsf(ref_out[i]))
                                                        : (0.05f + 0.01f * fabsf(ref_out[i]));
            if (diff > tol) {
                fprintf(stderr, "mm-thin mismatch wt=%d K=%d M=%d N=%d B=%d idx=%zu: gpu=%g ref=%g diff=%g\n",
                    (int) tc.wt, tc.K, tc.M, tc.N, tc.B, i, gpu_out[i], ref_out[i], diff);
                return 1;
            }
        }
    }

    // Part C: GGML_CUDA_F16_WEIGHT_CACHE hit + overwrite eviction (USAGE_WEIGHTS Q8_0 rocBLAS path, M=1024 K=512 N=160)
    {
        const int K = 512, M = 1024, N = 160;
        std::vector<float> w1_f32, w2_f32;
        auto w1_q = quantize_random(GGML_TYPE_Q8_0, K, M, 901, w1_f32);
        auto w2_q = quantize_random(GGML_TYPE_Q8_0, K, M, 902, w2_f32);
        std::normal_distribution<float> x_nd(0.0f, 2.0f / std::sqrt((float) K));
        std::vector<float> h_x((size_t) K * N);
        for (float & v : h_x) v = x_nd(rng);

        ggml_init_params p = { 32u * 1024u * 1024u, nullptr, true };
        ggml_context * wctx = ggml_init(p);
        ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, K, M);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, gpu_buft);
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_context * cctx = ggml_init(p);
        ggml_tensor * x = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, N);
        ggml_tensor * dst = ggml_mul_mat(cctx, w, x);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors_from_buft(cctx, gpu_buft);
        ggml_backend_tensor_set(x, h_x.data(), 0, h_x.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(cctx);
        ggml_build_forward_expand(gf, dst);

        // Run 1 (populate cache) & Run 2 (cache hit) on w1
        ggml_backend_tensor_set(w, w1_q.data(), 0, w1_q.size());
        CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);
        std::vector<float> out1a((size_t) M * N), out1b((size_t) M * N), out2((size_t) M * N);
        ggml_backend_tensor_get(dst, out1a.data(), 0, out1a.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);
        ggml_backend_tensor_get(dst, out1b.data(), 0, out1b.size() * sizeof(float));
        for (size_t i = 0; i < out1a.size(); ++i) {
            CHECK(out1a[i] == out1b[i]);
        }

        // Overwrite w with w2 -> must evict cached F16 copy and match w2 output (NOT stale w1!)
        ggml_backend_tensor_set(w, w2_q.data(), 0, w2_q.size());
        CHECK(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(gpu);
        ggml_backend_tensor_get(dst, out2.data(), 0, out2.size() * sizeof(float));

        double max_diff_w1_w2 = 0.0;
        for (size_t i = 0; i < out2.size(); ++i) {
            max_diff_w1_w2 = std::max(max_diff_w1_w2, (double) fabsf(out2[i] - out1a[i]));
        }
        CHECK(max_diff_w1_w2 > 0.5);

        ggml_backend_buffer_free(cbuf);
        ggml_free(cctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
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
    printf("Running unified rune kernel regression gate on %s...\n", ggml_backend_name(gpu));
    CHECK(test_mtp_and_dspark_shortlist(gpu, cpu) == 0);
    CHECK(test_dsv4_hc_broadcast(gpu, cpu) == 0);
    CHECK(test_argsort_wide(gpu) == 0);
    CHECK(test_mmq_few_and_cpu_hint(gpu, cpu) == 0);
    CHECK(test_nonsquare_gdn_and_li_nh8(gpu, cpu) == 0);
    CHECK(test_mtp_hadamard_shortlist(gpu, cpu) == 0);
    CHECK(test_mxfp4_moe_grouped(gpu, cpu) == 0);
    CHECK(test_sparse_attn(gpu, cpu) == 0);
    CHECK(test_glm53_moe_and_thin_mm(gpu, cpu) == 0);
    printf("test-rune-kernels (unified): ALL PASS\n");
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
