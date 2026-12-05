#include "llama-kv-cache-kpool.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cells.h"
#include "llama-memory-hybrid.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iterator>
#include <map>
#include <thread>
#include <cmath>
#include <cstdlib>
#include <vector>

uint32_t llama_kpool_n_pools(uint32_t n_kv, uint32_t kpool, uint32_t n_seqs) {
    GGML_ASSERT(kpool > 0);
    GGML_ASSERT(n_seqs > 0);

    return n_kv/kpool + 2*n_seqs;
}

uint32_t llama_kpool_select_k(uint32_t n_pools, uint32_t indexer_top_k, uint32_t kpool) {
    GGML_ASSERT(kpool > 0);
    GGML_ASSERT(n_pools > 0);
    GGML_ASSERT(indexer_top_k % kpool == 0 && "indexer_top_k must be a whole number of pools");

    return std::min(n_pools, indexer_top_k/kpool);
}

int llama_kpool_sparse_attn_mode() {
    static const int v = [] {
        const char * e = getenv("LLAMA_DSA_SPARSE");
        return e != nullptr ? atoi(e) : 0;
    }();
    return v;
}

bool llama_kpool_sparse_attn() {
    return llama_kpool_sparse_attn_mode() != 0;
}

bool llama_kpool_sparse_attn_mtp() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_MTP_DSA_SPARSE");
        return llama_kpool_sparse_attn() && (e == nullptr || atoi(e) != 0);
    }();
    return v;
}

// sel_mask and cand_mask hold only 0.0f and -INFINITY, so f16 is exact here
template <typename T> struct kpool_mask_of;

template <> struct kpool_mask_of<float> {
    static float from(float v) { return v; }
};

template <> struct kpool_mask_of<ggml_fp16_t> {
    static ggml_fp16_t from(float v) { return ggml_fp32_to_fp16(v); }
};

template <typename T>
static void kpool_mask_fill(T * dst, int64_t n) {
    std::fill(dst, dst + n, kpool_mask_of<T>::from(-INFINITY));
}

template <typename T>
static void kpool_mask_row(
                T * cur_sel,
                T * cur_cand,
        const llama_pos * pos_at,
        const int32_t   * pool_of,
          int64_t   n_kv,
        llama_pos   q,
        llama_pos   tail_start,
          int64_t   bo_vis) {
    const T v_sel  = kpool_mask_of<T>::from(0.0f);
    const T v_mask = kpool_mask_of<T>::from(-INFINITY);

    for (int64_t j = 0; j < n_kv; ++j) {
        const bool vis    = (uint32_t) pos_at [j] <= (uint32_t) q;
        const bool pooled = (uint32_t) pool_of[j] <  (uint32_t) bo_vis;
        const bool tail   = pos_at[j] >= tail_start;

        cur_sel [j] = vis && tail   ? v_sel : v_mask;
        cur_cand[j] = vis && (pooled || tail) ? v_sel : v_mask;
    }
}

// the original single-threaded implementation, kept as the byte reference for LLAMA_KPOOL_VERIFY=1
static void llama_kv_cache_set_input_kpool_ref(
        const llama_kv_cache * kv,
              int64_t          n_kv,
              ggml_tensor    * cell_pool,
              ggml_tensor    * pool_cells,
              ggml_tensor    * bias,
              ggml_tensor    * pool_bias,
              ggml_tensor    * sel_mask,
              ggml_tensor    * cand_mask,
              ggml_tensor    * tail_cells,
              ggml_tensor    * tail_mask,
              ggml_tensor    * pool_reps,
              ggml_tensor    * new_pool_cells,
              ggml_tensor    * new_pool_reps,
        const uint32_t       * strm_of,
              int64_t          kv_size,
              bool             rebuild,
        const llama_ubatch   * ubatch,
              uint32_t         kpool) {
    GGML_ASSERT(kv != nullptr);
    GGML_ASSERT(kpool > 0);

    // dense masks (sel_mask + cand_mask) or the sparse tail (tail_cells + tail_mask), exactly one of the two
    const bool dense = sel_mask != nullptr;

    GGML_ASSERT((cand_mask  != nullptr) == dense);
    GGML_ASSERT((tail_cells != nullptr) == !dense);
    GGML_ASSERT((tail_mask  != nullptr) == !dense);

    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_bias ->buffer));

    GGML_ASSERT(pool_cells->type == GGML_TYPE_I32);
    GGML_ASSERT(pool_bias ->type == GGML_TYPE_F32 || pool_bias->type == GGML_TYPE_F16);

    GGML_ASSERT(ggml_is_contiguous(pool_cells));
    GGML_ASSERT(ggml_is_contiguous(pool_bias));

    if (dense) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask  ->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(cand_mask ->buffer));
        GGML_ASSERT((sel_mask->type == GGML_TYPE_F16 || sel_mask->type == GGML_TYPE_F32) &&
                "sel_mask must be f16 or f32");
        GGML_ASSERT(cand_mask->type == sel_mask->type && "both masks must have the KQ mask's type");
        GGML_ASSERT(ggml_is_contiguous(sel_mask));
        GGML_ASSERT(ggml_is_contiguous(cand_mask));
        GGML_ASSERT(sel_mask->ne[0] == n_kv);
    } else {
        GGML_ASSERT(ggml_backend_buffer_is_host(tail_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(tail_mask ->buffer));
        GGML_ASSERT(tail_cells->type == GGML_TYPE_I32);
        GGML_ASSERT(tail_mask ->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(tail_cells));
        GGML_ASSERT(ggml_is_contiguous(tail_mask));
        GGML_ASSERT(ggml_are_same_shape(tail_cells, tail_mask));
        GGML_ASSERT(tail_cells->ne[0] == (int64_t) kpool - 1);
    }

    const int64_t n_ns     = pool_cells->ne[1];
    const int64_t r        = kpool;
    const int64_t n_tokens = ubatch->n_tokens;

    // [TAG_KPOOL_SEQ_PARTITION] positions are unambiguous only within one sequence, so one
    // pool map per SEQUENCE, not per stream
    GGML_ASSERT(n_ns == 1 || (int64_t) ubatch->n_seqs_unq == n_ns);

    const int64_t n_ps    = (int64_t) ubatch->n_seqs_unq/n_ns;
    const int64_t n_pools = pool_cells->ne[0]/r;

    GGML_ASSERT(n_ps > 0 && (int64_t) ubatch->n_seqs_unq == n_ns*n_ps);
    GGML_ASSERT(pool_cells->ne[0] % r == 0);
    GGML_ASSERT(n_pools >= 2*n_ps);
    GGML_ASSERT(!dense || (sel_mask->ne[2] == 1 && sel_mask->ne[3] == n_ns));
    GGML_ASSERT(!dense || ggml_are_same_shape(cand_mask, sel_mask));
    GGML_ASSERT(pool_bias->ne[0] == n_pools && pool_bias->ne[2] == n_ns);
    GGML_ASSERT(n_tokens % n_ns == 0);

    const int64_t n_tps  = n_tokens/n_ns;
    const int64_t n_padq = dense ? sel_mask->ne[1] : n_tps;

    GGML_ASSERT(pool_bias->ne[1] == n_tps);
    GGML_ASSERT(n_padq >= n_tps);
    GGML_ASSERT(dense || (tail_cells->ne[1] == n_tps && tail_cells->ne[2] == n_ns));

    if (cell_pool) {
        GGML_ASSERT(ggml_backend_buffer_is_host(cell_pool->buffer));
        GGML_ASSERT(cell_pool->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_contiguous(cell_pool));
        GGML_ASSERT(cell_pool->ne[0] == n_kv && cell_pool->ne[1] == n_ns);

        // one row per stream, so a shared cell has nowhere to put its second pool
        GGML_ASSERT(n_ps == 1 && "the per-cell pool view needs one sequence per stream");
    }

    if (bias) {
        GGML_ASSERT(ggml_backend_buffer_is_host(bias->buffer));
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(bias->ne[0] == n_kv && bias->ne[1] == n_tps && bias->ne[2] == n_ns);
    }

    const bool kcache = pool_reps != nullptr;

    GGML_ASSERT((new_pool_cells != nullptr) == kcache);
    GGML_ASSERT((new_pool_reps  != nullptr) == kcache);

    int64_t n_new_max = 0;

    if (kcache) {
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_reps     ->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_reps ->buffer));

        GGML_ASSERT(pool_reps     ->type == GGML_TYPE_I32);
        GGML_ASSERT(new_pool_cells->type == GGML_TYPE_I32);
        GGML_ASSERT(new_pool_reps ->type == GGML_TYPE_I64);

        GGML_ASSERT(ggml_is_contiguous(pool_reps));
        GGML_ASSERT(ggml_is_contiguous(new_pool_cells));
        GGML_ASSERT(ggml_is_contiguous(new_pool_reps));

        GGML_ASSERT(pool_reps->ne[0] == n_pools && pool_reps->ne[1] == n_ns);
        GGML_ASSERT(new_pool_cells->ne[0] % r == 0 && new_pool_cells->ne[1] == n_ns);

        n_new_max = new_pool_cells->ne[0]/r;

        GGML_ASSERT(new_pool_reps->ne[0] == n_new_max*n_ns);
        GGML_ASSERT(strm_of != nullptr && kv_size > 0);
    }

    int32_t * dst_pool_reps = kcache ? (int32_t *) pool_reps     ->data : nullptr;
    int32_t * dst_new_cells = kcache ? (int32_t *) new_pool_cells->data : nullptr;
    int64_t * dst_new_reps  = kcache ? (int64_t *) new_pool_reps ->data : nullptr;

    int32_t * dst_cell_pool  = cell_pool ? (int32_t *) cell_pool->data : nullptr;
    int32_t * dst_pool_cells = (int32_t *) pool_cells->data;
    float   * dst_bias       = bias ? (float *) bias->data : nullptr;
    float       * dst_pool_bias     = pool_bias->type == GGML_TYPE_F32 ? (float *) pool_bias->data : nullptr;
    ggml_fp16_t * dst_pool_bias_f16 = pool_bias->type == GGML_TYPE_F16 ? (ggml_fp16_t *) pool_bias->data : nullptr;
    const ggml_fp16_t pb_zero16     = GGML_FP32_TO_FP16(0.0f);
    const ggml_fp16_t pb_ninf16     = GGML_FP32_TO_FP16(-INFINITY);
    char    * dst_sel_mask   = dense ? (char *) sel_mask ->data : nullptr;
    char    * dst_cand_mask  = dense ? (char *) cand_mask->data : nullptr;
    int32_t * dst_tail_cells = dense ? nullptr : (int32_t *) tail_cells->data;
    float   * dst_tail_mask  = dense ? nullptr : (float   *) tail_mask ->data;

    const bool   mask_f16 = dense && sel_mask->type == GGML_TYPE_F16;
    const size_t mask_ts  = dense ? ggml_type_size(sel_mask->type) : 0;
    const int64_t n_tail  = r - 1;

    // -1 marks a cell with no usable pool; host side only, never copied into cell_pool
    std::vector<int32_t>   pool_of(n_kv);
    std::vector<int32_t>   filled(n_pools);
    std::vector<llama_pos> pos_at;

    std::vector<int64_t> run_off(n_ps);
    std::vector<int64_t> run_len(n_ps);

    auto seq_of = [&](int64_t s, int64_t ps) {
        return n_ps == 1 ? ubatch->seq_id[s*n_tps][0] : ubatch->seq_id_unq[ps];
    };

    for (int64_t s = 0; s < n_ns; ++s) {
        int32_t * cur_pool_cells = dst_pool_cells + s*(r*n_pools);
        char    * cur_sel_mask   = dense ? dst_sel_mask  + s*(n_padq*n_kv)*mask_ts : nullptr;
        char    * cur_cand_mask  = dense ? dst_cand_mask + s*(n_padq*n_kv)*mask_ts : nullptr;
        float       * cur_pool_bias     = dst_pool_bias     ? dst_pool_bias     + s*(n_tps*n_pools) : nullptr;
        ggml_fp16_t * cur_pool_bias_f16 = dst_pool_bias_f16 ? dst_pool_bias_f16 + s*(n_tps*n_pools) : nullptr;
        int32_t * cur_tail_cells = dense ? nullptr : dst_tail_cells + s*(n_tps*n_tail);
        float   * cur_tail_mask  = dense ? nullptr : dst_tail_mask  + s*(n_tps*n_tail);

        if (!dense) {
            std::fill(cur_tail_cells, cur_tail_cells + n_tps*n_tail, 0);
            std::fill(cur_tail_mask,  cur_tail_mask  + n_tps*n_tail, -INFINITY);
        }

        std::fill(cur_pool_cells, cur_pool_cells + r*n_pools, 0);
        if (cur_pool_bias_f16) {
            std::fill(cur_pool_bias_f16, cur_pool_bias_f16 + n_tps*n_pools, pb_ninf16);
        } else {
            std::fill(cur_pool_bias, cur_pool_bias + n_tps*n_pools, -INFINITY);
        }

        int32_t * cur_pool_reps = kcache ? dst_pool_reps + s*n_pools        : nullptr;
        int32_t * cur_new_cells = kcache ? dst_new_cells + s*(r*n_new_max)  : nullptr;
        int64_t * cur_new_reps  = kcache ? dst_new_reps  + s*n_new_max      : nullptr;

        int64_t n_new = 0;

        // pads the fixed-size write; recomputing a complete pool is idempotent, so a repeat is safe
        const int32_t * any_rep_src = nullptr;

        if (kcache) {
            // a pool with no rep gathers row 0; such a pool is -INFINITY in pool_bias, so discarded
            std::fill(cur_pool_reps, cur_pool_reps + n_pools, 0);
            std::fill(cur_new_cells, cur_new_cells + r*n_new_max, 0);
        }

        if (!dense) {
            // no padded query rows to fill
        } else if (mask_f16) {
            kpool_mask_fill((ggml_fp16_t *) (cur_sel_mask  + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
            kpool_mask_fill((ggml_fp16_t *) (cur_cand_mask + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
        } else {
            kpool_mask_fill((float *) (cur_sel_mask  + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
            kpool_mask_fill((float *) (cur_cand_mask + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
        }

        // [TAG_KPOOL_PACK] one packed run per sequence, NOT one full-width table: the indexer
        // scores every slot against every query, which would multiply the score tensor by n_seq_max
        {
            int64_t n_want = 0;

            for (int64_t ps = 0; ps < n_ps; ++ps) {
                const llama_seq_id seq = seq_of(s, ps);
                const auto & cells = kv->get_cells(seq);

                int64_t b_min = 0;
                int64_t b_max = 0;
                bool    found = false;

                for (int64_t j = 0; j < n_kv; ++j) {
                    if (cells.is_empty(j) || !cells.seq_has(j, seq)) {
                        continue;
                    }
                    const int64_t b = cells.pos_get(j)/r;
                    b_min = found ? std::min(b_min, b) : b;
                    b_max = found ? std::max(b_max, b) : b;
                    found = true;
                }

                run_len[ps] = found ? b_max - b_min + 1 : 0;
                n_want += run_len[ps];
            }

            if (n_want > n_pools) {
                int64_t rem = n_pools;

                for (int64_t ps = 0; ps < n_ps; ++ps) {
                    run_len[ps] = std::min(run_len[ps], rem/(n_ps - ps));
                    rem -= run_len[ps];
                }
            }

            int64_t off = 0;
            for (int64_t ps = 0; ps < n_ps; ++ps) {
                run_off[ps] = off;
                off += run_len[ps];
            }

            GGML_ASSERT(off <= n_pools);
        }

        int64_t n_done = 0;

        for (int64_t ps = 0; ps < n_ps; ++ps) {
            const llama_seq_id seq_of_pool = seq_of(s, ps);
            const auto & cells = kv->get_cells(seq_of_pool);

            const int64_t n_run = run_len[ps];

            int32_t * cur_cell_pool   = dst_cell_pool ? dst_cell_pool + s*n_kv : nullptr;
            int32_t * part_pool_cells = cur_pool_cells + run_off[ps]*r;

            std::fill(pool_of.begin(), pool_of.end(), -1);
            std::fill(filled.begin(),  filled.end(),   0);

            pos_at.resize(n_kv);
            for (int64_t j = 0; j < n_kv; ++j) {
                pos_at[j] = cells.is_empty(j) || !cells.seq_has(j, seq_of_pool) ? -1 : cells.pos_get(j);
            }

            // anchor at the absolute p/kpool (vLLM, SGLang; not HF's valid_keys.argmax(-1)): the only
            // anchor that keeps a pool's identity stable from prefill to the decodes that read it
            int64_t b_base = 0;
            {
                int64_t b_min = 0;
                int64_t b_max = 0;
                bool    found = false;

                for (int64_t j = 0; j < n_kv; ++j) {
                    if (pos_at[j] < 0) {
                        continue;
                    }
                    const int64_t b = pos_at[j]/r;
                    b_min = found ? std::min(b_min, b) : b;
                    b_max = found ? std::max(b_max, b) : b;
                    found = true;
                }

                b_base = std::max(b_min, b_max - (n_run - 1));
            }

            for (int64_t j = 0; j < n_kv; ++j) {
                if (pos_at[j] < 0) {
                    continue;
                }

                const llama_pos p  = pos_at[j];
                const int64_t   bo = p/r - b_base;

                if (bo < 0 || bo >= n_run) {
                    continue;
                }

                pool_of[j] = (int32_t) bo;
                part_pool_cells[bo*r + (p%r)] = (int32_t) j;
                filled[bo]++;
            }

            // pool_valid = grouped_valid_keys.all(-1): the compressor consumes all r keys
            for (int64_t j = 0; j < n_kv; ++j) {
                // != rather than <: two cells claiming one position overwrite each other
                if (pool_of[j] >= 0 && filled[pool_of[j]] != (int32_t) r) {
                    pool_of[j] = -1;
                }
                if (cur_cell_pool) {
                    cur_cell_pool[j] = pool_of[j] < 0 ? 0 : pool_of[j];
                }
            }

            if (kcache) {
                // a complete pool's key lives in the row of its LAST member; a partial pool leaves that
                // slot 0, and cell 0 is a real cell
                for (int64_t p = 0; p < n_run; ++p) {
                    if (filled[p] == (int32_t) r) {
                        cur_pool_reps[run_off[ps] + p] = part_pool_cells[p*r + (r - 1)];

                        if (any_rep_src == nullptr) {
                            any_rep_src = part_pool_cells + p*r;
                        }
                    }
                }

                // touched[] is over the run, so the cost is O(tokens), not O(n_kv)
                std::vector<uint8_t> touched(n_run, 0);

                for (int64_t ii = 0; ii < n_tps; ++ii) {
                    const int64_t i = s*n_tps + ii;

                    if (ubatch->seq_id[i][0] != seq_of_pool) {
                        continue;
                    }

                    const int64_t bo = ubatch->pos[i]/r - b_base;

                    if (bo >= 0 && bo < n_run) {
                        touched[bo] = 1;
                    }
                }

                for (int64_t p = 0; p < n_run; ++p) {
                    if ((!touched[p] && !rebuild) || filled[p] != (int32_t) r) {
                        continue;
                    }

                    // bounded while a sequence's ubatch tokens are a contiguous run (llama-batch.cpp enforces);
                    // fail loudly, clamping would serve a stale key
                    GGML_ASSERT(n_new < n_new_max && "k-pool: more pools completed than the fixed bound");

                    std::copy(part_pool_cells + p*r, part_pool_cells + (p + 1)*r,
                            cur_new_cells + n_new*r);

                    cur_new_reps[n_new] = (int64_t) strm_of[s]*kv_size + part_pool_cells[p*r + (r - 1)];

                    n_new++;
                }
            }

            // sparse: the cell holding each position a query's tail can reach, over [p_lo, p_hi]; -1 if none. Two
            // cells claiming one position keep the later one (the dense sel_mask would attend both; the cache never
            // does that within one sequence)
            llama_pos p_lo = 0;
            std::vector<int32_t> cell_at;

            if (!dense) {
                llama_pos p_hi = -1;
                bool any = false;

                for (int64_t ii = 0; ii < n_tps; ++ii) {
                    const int64_t i = s*n_tps + ii;

                    if (ubatch->seq_id[i][0] != seq_of_pool) {
                        continue;
                    }

                    const llama_pos q  = ubatch->pos[i];
                    const llama_pos ts = (q + 1)/r*r;

                    p_lo = any ? std::min(p_lo, ts) : ts;
                    p_hi = any ? std::max(p_hi, q)  : q;
                    any  = true;
                }

                if (any && p_hi >= p_lo) {
                    cell_at.assign(p_hi - p_lo + 1, -1);

                    for (int64_t j = 0; j < n_kv; ++j) {
                        if (pos_at[j] >= p_lo && pos_at[j] <= p_hi) {
                            cell_at[pos_at[j] - p_lo] = (int32_t) j;
                        }
                    }
                }
            }

            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const int64_t   i = s*n_tps + ii;

                if (ubatch->seq_id[i][0] != seq_of_pool) {
                    continue;
                }

                const llama_pos q = ubatch->pos[i];

                GGML_ASSERT(q >= 0);

                n_done++;

                const llama_pos tail_start = (q + 1)/r*r;

                // the reference tests visibility at a pool's LAST member, so a straddled pool drops whole
                const int64_t bo_vis = std::max<int64_t>(0, tail_start/r - b_base);

                float * cur_bias = dst_bias ? dst_bias + i*n_kv : nullptr;

                if (!dense) {
                    // the tail is the visible part of the query's own partial pool: at most r - 1 cells
                    int32_t * tc = cur_tail_cells + ii*n_tail;
                    float   * tm = cur_tail_mask  + ii*n_tail;

                    for (llama_pos p = tail_start; p <= q; ++p) {
                        const int32_t j = cell_at[p - p_lo];

                        if (j >= 0) {
                            tc[p - tail_start] = j;
                            tm[p - tail_start] = 0.0f;
                        }
                    }
                } else if (mask_f16) {
                    char * cur_sel  = cur_sel_mask  + ii*n_kv*mask_ts;
                    char * cur_cand = cur_cand_mask + ii*n_kv*mask_ts;

                    kpool_mask_row((ggml_fp16_t *) cur_sel, (ggml_fp16_t *) cur_cand,
                            pos_at.data(), pool_of.data(), n_kv, q, tail_start, bo_vis);
                } else {
                    char * cur_sel  = cur_sel_mask  + ii*n_kv*mask_ts;
                    char * cur_cand = cur_cand_mask + ii*n_kv*mask_ts;

                    kpool_mask_row((float *) cur_sel, (float *) cur_cand,
                            pos_at.data(), pool_of.data(), n_kv, q, tail_start, bo_vis);
                }

                if (cur_bias) {
                    for (int64_t j = 0; j < n_kv; ++j) {
                        const bool vis    = (uint32_t) pos_at [j] <= (uint32_t) q;
                        const bool pooled = (uint32_t) pool_of[j] <  (uint32_t) bo_vis;

                        cur_bias[j] = vis && pooled ? 0.0f : -INFINITY;
                    }
                }

                if (cur_pool_bias_f16) {
                    ggml_fp16_t * q_pool_bias = cur_pool_bias_f16 + ii*n_pools + run_off[ps];
                    for (int64_t p = 0; p < n_run; ++p) {
                        const bool valid   = filled[p] == (int32_t) r;
                        const bool visible = p < bo_vis;
                        q_pool_bias[p] = valid && visible ? pb_zero16 : pb_ninf16;
                    }
                } else {
                    float * q_pool_bias = cur_pool_bias + ii*n_pools + run_off[ps];
                    for (int64_t p = 0; p < n_run; ++p) {
                        const bool valid   = filled[p] == (int32_t) r;
                        const bool visible = p < bo_vis;
                        q_pool_bias[p] = valid && visible ? 0.0f : -INFINITY;
                    }
                }
            }
        }

        // exactly one partition per row, or a query reads another sequence's pools
        GGML_ASSERT(n_done == n_tps && "every query must belong to a sequence of the ubatch");

        if (kcache) {
            // the fixed row count means unused slots must name a safe destination: repeat a complete
            // pool (recompute is a no-op), or cell 0 when none exists (nothing reads its pooled third)
            for (int64_t p = n_new; p < n_new_max; ++p) {
                if (any_rep_src) {
                    std::copy(any_rep_src, any_rep_src + r, cur_new_cells + p*r);
                    cur_new_reps[p] = (int64_t) strm_of[s]*kv_size + any_rep_src[r - 1];
                } else {
                    cur_new_reps[p] = (int64_t) strm_of[s]*kv_size;
                }
            }
        }
    }
}

// Per-stream work of llama_kv_cache_set_input_kpool. Same outputs as llama_kv_cache_set_input_kpool_ref, byte for byte,
// with the per-cell passes fused: the reference walks all n_kv cells ~7 times per stream (the run-length scan, pos_at,
// the anchor scan, the pool assignment, the completeness pass, the tail-cell scan), here one scan builds pos_at and the
// pool bounds of every sequence (a used cell has pos >= 0, an empty one -1, so both of the reference's bound scans see
// the same cells) and one pass assigns pools and the tail cells; pool_of (per-cell pool, read only by the dense masks,
// cell_pool and bias) is built only when one of them is requested. Streams write disjoint slices of every output, so
// they run on separate threads.
struct kpool_stream_args {
    const llama_kv_cache * kv;
    int64_t n_kv, n_ns, n_ps, n_pools, n_tps, n_padq, n_tail, n_new_max, r, kv_size;
    bool dense, mask_f16, kcache, rebuild;
    size_t mask_ts;
    const uint32_t * strm_of;
    const llama_ubatch * ubatch;
    int32_t * dst_pool_reps; int32_t * dst_new_cells; int64_t * dst_new_reps;
    int32_t * dst_cell_pool; int32_t * dst_pool_cells; float * dst_bias; float * dst_pool_bias; ggml_fp16_t * dst_pool_bias_f16;
    char * dst_sel_mask; char * dst_cand_mask; int32_t * dst_tail_cells; float * dst_tail_mask;
    // LLAMA_KPOOL_INC: [n_ns] state to seed from this full rebuild (nullptr = none); only with n_ps == 1
    llama_kv_inc_state * const * seed;
};

static void kpool_set_input_stream(const kpool_stream_args & a, const int64_t s) {
    const llama_kv_cache * kv = a.kv;
    const llama_ubatch * ubatch = a.ubatch;
    const int64_t n_kv = a.n_kv, n_ps = a.n_ps, n_pools = a.n_pools, n_tps = a.n_tps, n_padq = a.n_padq;
    const int64_t n_tail = a.n_tail, n_new_max = a.n_new_max, r = a.r;
    const bool dense = a.dense, mask_f16 = a.mask_f16, kcache = a.kcache;
    const size_t mask_ts = a.mask_ts;

    auto seq_of = [&](int64_t ps) {
        return n_ps == 1 ? ubatch->seq_id[s*n_tps][0] : ubatch->seq_id_unq[ps];
    };

    int32_t * cur_pool_cells = a.dst_pool_cells + s*(r*n_pools);
    char    * cur_sel_mask   = dense ? a.dst_sel_mask  + s*(n_padq*n_kv)*mask_ts : nullptr;
    char    * cur_cand_mask  = dense ? a.dst_cand_mask + s*(n_padq*n_kv)*mask_ts : nullptr;
    float       * cur_pool_bias     = a.dst_pool_bias     ? a.dst_pool_bias     + s*(n_tps*n_pools) : nullptr;
    ggml_fp16_t * cur_pool_bias_f16 = a.dst_pool_bias_f16 ? a.dst_pool_bias_f16 + s*(n_tps*n_pools) : nullptr;
    const ggml_fp16_t pb_zero16     = GGML_FP32_TO_FP16(0.0f);
    const ggml_fp16_t pb_ninf16     = GGML_FP32_TO_FP16(-INFINITY);
    int32_t * cur_tail_cells = dense ? nullptr : a.dst_tail_cells + s*(n_tps*n_tail);
    float   * cur_tail_mask  = dense ? nullptr : a.dst_tail_mask  + s*(n_tps*n_tail);
    int32_t * cur_cell_pool  = a.dst_cell_pool ? a.dst_cell_pool + s*n_kv : nullptr;

    if (!dense) {
        std::fill(cur_tail_cells, cur_tail_cells + n_tps*n_tail, 0);
        std::fill(cur_tail_mask,  cur_tail_mask  + n_tps*n_tail, -INFINITY);
    }

    std::fill(cur_pool_cells, cur_pool_cells + r*n_pools, 0);
    if (cur_pool_bias_f16) {
        std::fill(cur_pool_bias_f16, cur_pool_bias_f16 + n_tps*n_pools, pb_ninf16);
    } else {
        std::fill(cur_pool_bias, cur_pool_bias + n_tps*n_pools, -INFINITY);
    }

    int32_t * cur_pool_reps = kcache ? a.dst_pool_reps + s*n_pools       : nullptr;
    int32_t * cur_new_cells = kcache ? a.dst_new_cells + s*(r*n_new_max) : nullptr;
    int64_t * cur_new_reps  = kcache ? a.dst_new_reps  + s*n_new_max     : nullptr;

    int64_t n_new = 0;
    const int32_t * any_rep_src = nullptr;

    if (kcache) {
        std::fill(cur_pool_reps, cur_pool_reps + n_pools, 0);
        std::fill(cur_new_cells, cur_new_cells + r*n_new_max, 0);
    }

    if (!dense) {
        // no padded query rows to fill
    } else if (mask_f16) {
        kpool_mask_fill((ggml_fp16_t *) (cur_sel_mask  + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
        kpool_mask_fill((ggml_fp16_t *) (cur_cand_mask + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
    } else {
        kpool_mask_fill((float *) (cur_sel_mask  + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
        kpool_mask_fill((float *) (cur_cand_mask + n_tps*n_kv*mask_ts), (n_padq - n_tps)*n_kv);
    }

    // one scan per sequence: pos_at (-1 = not this sequence's) and the pool bounds [b_min, b_max] of its cells
    std::vector<std::vector<llama_pos>> pos_at(n_ps);
    std::vector<int64_t> b_lo(n_ps, 0), b_hi(n_ps, 0);
    std::vector<int64_t> run_off(n_ps), run_len(n_ps);
    {
        int64_t n_want = 0;

        for (int64_t ps = 0; ps < n_ps; ++ps) {
            const llama_seq_id seq = seq_of(ps);
            const auto & cells = kv->get_cells(seq);

            pos_at[ps].resize(n_kv);
            llama_pos * pa = pos_at[ps].data();

            int64_t b_min = 0;
            int64_t b_max = 0;
            bool    found = false;

            for (int64_t j = 0; j < n_kv; ++j) {
                if (cells.is_empty(j) || !cells.seq_has(j, seq)) {
                    pa[j] = -1;
                    continue;
                }
                const llama_pos p = cells.pos_get(j);
                pa[j] = p;
                const int64_t b = p/r;
                b_min = found ? std::min(b_min, b) : b;
                b_max = found ? std::max(b_max, b) : b;
                found = true;
            }

            b_lo[ps] = b_min;
            b_hi[ps] = b_max;
            run_len[ps] = found ? b_max - b_min + 1 : 0;
            n_want += run_len[ps];
        }

        if (n_want > n_pools) {
            int64_t rem = n_pools;

            for (int64_t ps = 0; ps < n_ps; ++ps) {
                run_len[ps] = std::min(run_len[ps], rem/(n_ps - ps));
                rem -= run_len[ps];
            }
        }

        int64_t off = 0;
        for (int64_t ps = 0; ps < n_ps; ++ps) {
            run_off[ps] = off;
            off += run_len[ps];
        }

        GGML_ASSERT(off <= n_pools);
    }

    const bool need_pool_of = dense || cur_cell_pool != nullptr || a.dst_bias != nullptr;

    std::vector<int32_t> pool_of(need_pool_of ? n_kv : 0);
    std::vector<int32_t> filled(n_pools);
    std::vector<int32_t> cell_at;

    int64_t n_done = 0;

    for (int64_t ps = 0; ps < n_ps; ++ps) {
        const llama_seq_id seq_of_pool = seq_of(ps);
        const llama_pos  * pa          = pos_at[ps].data();

        const int64_t n_run = run_len[ps];

        int32_t * part_pool_cells = cur_pool_cells + run_off[ps]*r;

        if (need_pool_of) {
            std::fill(pool_of.begin(), pool_of.end(), -1);
        }
        std::fill(filled.begin(), filled.end(), 0);

        const int64_t b_base = std::max(b_lo[ps], b_hi[ps] - (n_run - 1));

        // sparse: positions a query's tail can reach (depends on the ubatch only)
        llama_pos p_lo = 0;
        llama_pos p_hi = -1;
        bool want_cells = false;

        if (!dense) {
            bool any = false;

            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const int64_t i = s*n_tps + ii;

                if (ubatch->seq_id[i][0] != seq_of_pool) {
                    continue;
                }

                const llama_pos q  = ubatch->pos[i];
                const llama_pos ts = (q + 1)/r*r;

                p_lo = any ? std::min(p_lo, ts) : ts;
                p_hi = any ? std::max(p_hi, q)  : q;
                any  = true;
            }

            want_cells = any && p_hi >= p_lo;
            if (want_cells) {
                cell_at.assign(p_hi - p_lo + 1, -1);
            } else {
                cell_at.clear();
            }
        }

        // pool assignment and the tail cells in one pass (later cells win in both, as in the reference)
        for (int64_t j = 0; j < n_kv; ++j) {
            const llama_pos p = pa[j];
            if (p < 0) {
                continue;
            }

            if (want_cells && p >= p_lo && p <= p_hi) {
                cell_at[p - p_lo] = (int32_t) j;
            }

            const int64_t bo = p/r - b_base;

            if (bo < 0 || bo >= n_run) {
                continue;
            }

            if (need_pool_of) {
                pool_of[j] = (int32_t) bo;
            }
            part_pool_cells[bo*r + (p%r)] = (int32_t) j;
            filled[bo]++;
        }

        // pool_valid = grouped_valid_keys.all(-1): the compressor consumes all r keys
        if (need_pool_of) {
            for (int64_t j = 0; j < n_kv; ++j) {
                if (pool_of[j] >= 0 && filled[pool_of[j]] != (int32_t) r) {
                    pool_of[j] = -1;
                }
                if (cur_cell_pool) {
                    cur_cell_pool[j] = pool_of[j] < 0 ? 0 : pool_of[j];
                }
            }
        }

        if (kcache) {
            for (int64_t p = 0; p < n_run; ++p) {
                if (filled[p] == (int32_t) r) {
                    cur_pool_reps[run_off[ps] + p] = part_pool_cells[p*r + (r - 1)];

                    if (any_rep_src == nullptr) {
                        any_rep_src = part_pool_cells + p*r;
                    }
                }
            }

            std::vector<uint8_t> touched(n_run, 0);

            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const int64_t i = s*n_tps + ii;

                if (ubatch->seq_id[i][0] != seq_of_pool) {
                    continue;
                }

                const int64_t bo = ubatch->pos[i]/r - b_base;

                if (bo >= 0 && bo < n_run) {
                    touched[bo] = 1;
                }
            }

            for (int64_t p = 0; p < n_run; ++p) {
                if ((!touched[p] && !a.rebuild) || filled[p] != (int32_t) r) {
                    continue;
                }

                GGML_ASSERT(n_new < n_new_max && "k-pool: more pools completed than the fixed bound");

                std::copy(part_pool_cells + p*r, part_pool_cells + (p + 1)*r, cur_new_cells + n_new*r);

                cur_new_reps[n_new] = (int64_t) a.strm_of[s]*a.kv_size + part_pool_cells[p*r + (r - 1)];

                n_new++;
            }
        }

        if (a.seed && a.seed[s]) {
            // the run is complete here; pool_cells and pool_reps of the stream are final
            GGML_ASSERT(n_ps == 1 && kcache);

            const auto & cells = kv->get_cells(seq_of_pool);

            llama_kv_inc_state & st = *a.seed[s];

            st.valid   = (int64_t) cells.used_max_p1() <= n_kv;
            st.gen     = cells.mut_gen();
            st.n_mut   = cells.mut_n();
            st.seq     = seq_of_pool;
            st.n_kv    = n_kv;
            st.n_pools = n_pools;
            st.b_base  = b_base;
            st.n_run   = n_run;
            st.filled  = filled;
            st.pool_cells.assign(cur_pool_cells, cur_pool_cells + r*n_pools);
            st.pool_reps .assign(cur_pool_reps,  cur_pool_reps  + n_pools);
            st.vals.resize(n_pools);
            st.vals_f16.resize(n_pools);
            for (int64_t p = 0; p < n_pools; ++p) {
                const bool ok = p < n_run && filled[p] == (int32_t) r;
                st.vals[p]     = ok ? 0.0f : -INFINITY;
                st.vals_f16[p] = ok ? pb_zero16 : pb_ninf16;
            }
        }

        for (int64_t ii = 0; ii < n_tps; ++ii) {
            const int64_t i = s*n_tps + ii;

            if (ubatch->seq_id[i][0] != seq_of_pool) {
                continue;
            }

            const llama_pos q = ubatch->pos[i];

            GGML_ASSERT(q >= 0);

            n_done++;

            const llama_pos tail_start = (q + 1)/r*r;

            const int64_t bo_vis = std::max<int64_t>(0, tail_start/r - b_base);

            float * cur_bias = a.dst_bias ? a.dst_bias + i*n_kv : nullptr;

            if (!dense) {
                int32_t * tc = cur_tail_cells + ii*n_tail;
                float   * tm = cur_tail_mask  + ii*n_tail;

                for (llama_pos p = tail_start; p <= q; ++p) {
                    const int32_t j = cell_at[p - p_lo];

                    if (j >= 0) {
                        tc[p - tail_start] = j;
                        tm[p - tail_start] = 0.0f;
                    }
                }
            } else if (mask_f16) {
                char * cur_sel  = cur_sel_mask  + ii*n_kv*mask_ts;
                char * cur_cand = cur_cand_mask + ii*n_kv*mask_ts;

                kpool_mask_row((ggml_fp16_t *) cur_sel, (ggml_fp16_t *) cur_cand,
                        pa, pool_of.data(), n_kv, q, tail_start, bo_vis);
            } else {
                char * cur_sel  = cur_sel_mask  + ii*n_kv*mask_ts;
                char * cur_cand = cur_cand_mask + ii*n_kv*mask_ts;

                kpool_mask_row((float *) cur_sel, (float *) cur_cand,
                        pa, pool_of.data(), n_kv, q, tail_start, bo_vis);
            }

            if (cur_bias) {
                for (int64_t j = 0; j < n_kv; ++j) {
                    const bool vis    = (uint32_t) pa     [j] <= (uint32_t) q;
                    const bool pooled = (uint32_t) pool_of[j] <  (uint32_t) bo_vis;

                    cur_bias[j] = vis && pooled ? 0.0f : -INFINITY;
                }
            }

            if (cur_pool_bias_f16) {
                ggml_fp16_t * q_pool_bias = cur_pool_bias_f16 + ii*n_pools + run_off[ps];
                for (int64_t p = 0; p < n_run; ++p) {
                    const bool valid   = filled[p] == (int32_t) r;
                    const bool visible = p < bo_vis;
                    q_pool_bias[p] = valid && visible ? pb_zero16 : pb_ninf16;
                }
            } else {
                float * q_pool_bias = cur_pool_bias + ii*n_pools + run_off[ps];
                for (int64_t p = 0; p < n_run; ++p) {
                    const bool valid   = filled[p] == (int32_t) r;
                    const bool visible = p < bo_vis;
                    q_pool_bias[p] = valid && visible ? 0.0f : -INFINITY;
                }
            }
        }
    }

    GGML_ASSERT(n_done == n_tps && "every query must belong to a sequence of the ubatch");

    if (kcache) {
        for (int64_t p = n_new; p < n_new_max; ++p) {
            if (any_rep_src) {
                std::copy(any_rep_src, any_rep_src + r, cur_new_cells + p*r);
                cur_new_reps[p] = (int64_t) a.strm_of[s]*a.kv_size + any_rep_src[r - 1];
            } else {
                cur_new_reps[p] = (int64_t) a.strm_of[s]*a.kv_size;
            }
        }
    }
}

// LLAMA_KPOOL_INC: the same outputs for stream s from the state of the previous call plus the cells logged since
// (llama_kv_cells_mut_log). A pool is recomputed from the sequence's (pos, cell) set when a logged position falls in
// it or the run end moves across it; the per-query parts (pool_bias rows, tail, new-pool list) are O(n_tps*kpool) plus
// a copy of the stored rows. Returns false (nothing usable written) when anything differs from what the state
// covers: the caller then runs kpool_set_input_stream, which reseeds the state. Needs n_ps == 1, sparse, kcache.
static bool kpool_set_input_stream_inc(const kpool_stream_args & a, const int64_t s, llama_kv_inc_state & st) {
    const llama_ubatch * ubatch = a.ubatch;
    const int64_t n_kv = a.n_kv, n_pools = a.n_pools, n_tps = a.n_tps, n_tail = a.n_tail, n_new_max = a.n_new_max;
    const int64_t r = a.r;

    const llama_seq_id seq   = ubatch->seq_id[s*n_tps][0];
    const auto       & cells = a.kv->get_cells(seq);
    const uint64_t     n_mut = cells.mut_n();

    if (!st.valid || st.gen != cells.mut_gen() || st.seq != seq || st.n_kv != n_kv || st.n_pools != n_pools ||
            n_mut - st.n_mut > llama_kv_cells::mut_log_t::N) {
        return false;
    }

    // the full path reads cells [0, n_kv) only, the (pos, cell) set holds them all
    if ((int64_t) cells.used_max_p1() > n_kv) {
        return false;
    }

    // decode-sized ubatches only (a prompt overflows the log anyway)
    if (n_tps > 64) {
        return false;
    }

    for (int64_t ii = 0; ii < n_tps; ++ii) {
        const int64_t i = s*n_tps + ii;
        if (ubatch->seq_id[i][0] != seq || ubatch->pos[i] < 0) {
            return false;
        }
    }

    const llama_pos p_min = cells.seq_pos_min(seq);
    const llama_pos p_max = cells.seq_pos_max(seq);

    if (p_min < 0) {
        return false;
    }

    const int64_t b_lo   = p_min/r;
    const int64_t b_hi   = p_max/r;
    const int64_t n_run  = std::min(b_hi - b_lo + 1, n_pools);
    const int64_t b_base = std::max(b_lo, b_hi - (n_run - 1));

    // a moved base renumbers every pool
    if (b_base != st.b_base) {
        return false;
    }

    // pools to recompute: logged positions plus the span the run end moved over
    static thread_local std::vector<int64_t> blk;
    blk.clear();

    for (uint64_t k = st.n_mut; k < n_mut; ++k) {
        const llama_pos p = cells.mut_at(k).p;
        if (p < 0) {
            continue;
        }
        const int64_t bo = p/r - b_base;
        if (bo >= 0 && bo < n_pools) {
            blk.push_back(bo);
        }
    }

    {
        const int64_t lo = std::min(st.n_run, n_run);
        const int64_t hi = std::max(st.n_run, n_run);
        if (hi - lo > 4096) {
            return false;
        }
        for (int64_t bo = lo; bo < hi; ++bo) {
            blk.push_back(bo);
        }
    }

    std::sort(blk.begin(), blk.end());
    blk.erase(std::unique(blk.begin(), blk.end()), blk.end());

    // as the full path: members by position, the highest cell wins a shared position, filled counts every cell
    for (const int64_t bo : blk) {
        int32_t * pc = st.pool_cells.data() + bo*r;

        std::fill(pc, pc + r, 0);

        int32_t cnt = 0;

        if (bo < n_run) {
            const llama_pos p0 = (llama_pos) ((b_base + bo)*r);

            cells.seq_pos_each(seq, p0, p0 + (llama_pos) r, [&](llama_pos p, uint32_t j) {
                pc[p - p0] = (int32_t) j;
                cnt++;
            });
        }

        const bool full = cnt == (int32_t) r;

        const ggml_fp16_t pb_zero16 = GGML_FP32_TO_FP16(0.0f);
        const ggml_fp16_t pb_ninf16 = GGML_FP32_TO_FP16(-INFINITY);

        st.filled[bo]    = cnt;
        st.pool_reps[bo] = full ? pc[r - 1] : 0;
        st.vals[bo]      = full ? 0.0f : -INFINITY;
        if ((int64_t) st.vals_f16.size() == n_pools) {
            st.vals_f16[bo] = full ? pb_zero16 : pb_ninf16;
        }
    }

    st.n_run = n_run;
    st.n_mut = n_mut;

    int32_t     * cur_pool_cells    = a.dst_pool_cells + s*(r*n_pools);
    float       * cur_pool_bias     = a.dst_pool_bias     ? a.dst_pool_bias     + s*(n_tps*n_pools) : nullptr;
    ggml_fp16_t * cur_pool_bias_f16 = a.dst_pool_bias_f16 ? a.dst_pool_bias_f16 + s*(n_tps*n_pools) : nullptr;
    const ggml_fp16_t pb_ninf16     = GGML_FP32_TO_FP16(-INFINITY);
    int32_t * cur_tail_cells = a.dst_tail_cells + s*(n_tps*n_tail);
    float   * cur_tail_mask  = a.dst_tail_mask  + s*(n_tps*n_tail);
    int32_t * cur_pool_reps  = a.dst_pool_reps  + s*n_pools;
    int32_t * cur_new_cells  = a.dst_new_cells  + s*(r*n_new_max);
    int64_t * cur_new_reps   = a.dst_new_reps   + s*n_new_max;

    memcpy(cur_pool_cells, st.pool_cells.data(), r*n_pools*sizeof(int32_t));
    memcpy(cur_pool_reps,  st.pool_reps .data(),   n_pools*sizeof(int32_t));

    std::fill(cur_tail_cells, cur_tail_cells + n_tps*n_tail, 0);
    std::fill(cur_tail_mask,  cur_tail_mask  + n_tps*n_tail, -INFINITY);

    for (int64_t ii = 0; ii < n_tps; ++ii) {
        const llama_pos q          = ubatch->pos[s*n_tps + ii];
        const llama_pos tail_start = (q + 1)/r*r;

        // vals is -INFINITY from n_run on, as the full path leaves those pools
        const int64_t bo_vis = std::max<int64_t>(0, tail_start/r - b_base);
        const int64_t n_vis  = std::min(bo_vis, n_pools);

        if (cur_pool_bias_f16) {
            ggml_fp16_t * row = cur_pool_bias_f16 + ii*n_pools;
            memcpy(row, st.vals_f16.data(), n_vis*sizeof(ggml_fp16_t));
            std::fill(row + n_vis, row + n_pools, pb_ninf16);
        } else {
            float * row = cur_pool_bias + ii*n_pools;
            memcpy(row, st.vals.data(), n_vis*sizeof(float));
            std::fill(row + n_vis, row + n_pools, -INFINITY);
        }

        int32_t * tc = cur_tail_cells + ii*n_tail;
        float   * tm = cur_tail_mask  + ii*n_tail;

        for (llama_pos p = tail_start; p <= q; ++p) {
            int32_t j = -1;
            cells.seq_pos_each(seq, p, p + 1, [&](llama_pos, uint32_t c) { j = (int32_t) c; });
            if (j >= 0) {
                tc[p - tail_start] = j;
                tm[p - tail_start] = 0.0f;
            }
        }
    }

    // pools the ubatch touches, ascending, complete ones only (the full path's order)
    std::fill(cur_new_cells, cur_new_cells + r*n_new_max, 0);

    int64_t tb[64];
    int64_t n_tb = 0;
    for (int64_t ii = 0; ii < n_tps; ++ii) {
        const int64_t bo = ubatch->pos[s*n_tps + ii]/r - b_base;
        if (bo >= 0 && bo < n_run) {
            tb[n_tb++] = bo;
        }
    }
    std::sort(tb, tb + n_tb);
    n_tb = std::unique(tb, tb + n_tb) - tb;

    const int64_t row0 = (int64_t) a.strm_of[s]*a.kv_size;

    int64_t n_new = 0;
    for (int64_t k = 0; k < n_tb; ++k) {
        const int64_t bo = tb[k];
        if (st.filled[bo] != (int32_t) r) {
            continue;
        }
        if (n_new >= n_new_max) {
            return false;   // the full path asserts on it
        }
        const int32_t * pc = st.pool_cells.data() + bo*r;
        std::copy(pc, pc + r, cur_new_cells + n_new*r);
        cur_new_reps[n_new] = row0 + pc[r - 1];
        n_new++;
    }

    const int32_t * any_rep_src = nullptr;
    for (int64_t p = 0; p < n_run; ++p) {
        if (st.filled[p] == (int32_t) r) {
            any_rep_src = st.pool_cells.data() + p*r;
            break;
        }
    }

    for (int64_t p = n_new; p < n_new_max; ++p) {
        if (any_rep_src) {
            std::copy(any_rep_src, any_rep_src + r, cur_new_cells + p*r);
            cur_new_reps[p] = row0 + any_rep_src[r - 1];
        } else {
            cur_new_reps[p] = row0;
        }
    }

    return true;
}

// LLAMA_KPOOL_TIMING / LLAMA_KPOOL_VERIFY report how many streams took the incremental path
static int64_t kpool_inc_n[2] = { 0, 0 };

static void kpool_inc_count(bool inc) {
    kpool_inc_n[inc ? 1 : 0]++;
}

static void llama_kv_cache_set_input_kpool_fast(
        const llama_kv_cache * kv,
              int64_t          n_kv,
              ggml_tensor    * cell_pool,
              ggml_tensor    * pool_cells,
              ggml_tensor    * bias,
              ggml_tensor    * pool_bias,
              ggml_tensor    * sel_mask,
              ggml_tensor    * cand_mask,
              ggml_tensor    * tail_cells,
              ggml_tensor    * tail_mask,
              ggml_tensor    * pool_reps,
              ggml_tensor    * new_pool_cells,
              ggml_tensor    * new_pool_reps,
        const uint32_t       * strm_of,
              int64_t          kv_size,
              bool             rebuild,
        const llama_ubatch   * ubatch,
              uint32_t         kpool) {
    GGML_ASSERT(kv != nullptr);
    GGML_ASSERT(kpool > 0);

    // dense masks (sel_mask + cand_mask) or the sparse tail (tail_cells + tail_mask), exactly one of the two
    const bool dense = sel_mask != nullptr;

    GGML_ASSERT((cand_mask  != nullptr) == dense);
    GGML_ASSERT((tail_cells != nullptr) == !dense);
    GGML_ASSERT((tail_mask  != nullptr) == !dense);

    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_bias ->buffer));

    GGML_ASSERT(pool_cells->type == GGML_TYPE_I32);
    GGML_ASSERT(pool_bias ->type == GGML_TYPE_F32 || pool_bias->type == GGML_TYPE_F16);

    GGML_ASSERT(ggml_is_contiguous(pool_cells));
    GGML_ASSERT(ggml_is_contiguous(pool_bias));

    if (dense) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask  ->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(cand_mask ->buffer));
        GGML_ASSERT((sel_mask->type == GGML_TYPE_F16 || sel_mask->type == GGML_TYPE_F32) &&
                "sel_mask must be f16 or f32");
        GGML_ASSERT(cand_mask->type == sel_mask->type && "both masks must have the KQ mask's type");
        GGML_ASSERT(ggml_is_contiguous(sel_mask));
        GGML_ASSERT(ggml_is_contiguous(cand_mask));
        GGML_ASSERT(sel_mask->ne[0] == n_kv);
    } else {
        GGML_ASSERT(ggml_backend_buffer_is_host(tail_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(tail_mask ->buffer));
        GGML_ASSERT(tail_cells->type == GGML_TYPE_I32);
        GGML_ASSERT(tail_mask ->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(tail_cells));
        GGML_ASSERT(ggml_is_contiguous(tail_mask));
        GGML_ASSERT(ggml_are_same_shape(tail_cells, tail_mask));
        GGML_ASSERT(tail_cells->ne[0] == (int64_t) kpool - 1);
    }

    const int64_t n_ns     = pool_cells->ne[1];
    const int64_t r        = kpool;
    const int64_t n_tokens = ubatch->n_tokens;

    // [TAG_KPOOL_SEQ_PARTITION] positions are unambiguous only within one sequence, so one
    // pool map per SEQUENCE, not per stream
    GGML_ASSERT(n_ns == 1 || (int64_t) ubatch->n_seqs_unq == n_ns);

    const int64_t n_ps    = (int64_t) ubatch->n_seqs_unq/n_ns;
    const int64_t n_pools = pool_cells->ne[0]/r;

    GGML_ASSERT(n_ps > 0 && (int64_t) ubatch->n_seqs_unq == n_ns*n_ps);
    GGML_ASSERT(pool_cells->ne[0] % r == 0);
    GGML_ASSERT(n_pools >= 2*n_ps);
    GGML_ASSERT(!dense || (sel_mask->ne[2] == 1 && sel_mask->ne[3] == n_ns));
    GGML_ASSERT(!dense || ggml_are_same_shape(cand_mask, sel_mask));
    GGML_ASSERT(pool_bias->ne[0] == n_pools && pool_bias->ne[2] == n_ns);
    GGML_ASSERT(n_tokens % n_ns == 0);

    const int64_t n_tps  = n_tokens/n_ns;
    const int64_t n_padq = dense ? sel_mask->ne[1] : n_tps;

    GGML_ASSERT(pool_bias->ne[1] == n_tps);
    GGML_ASSERT(n_padq >= n_tps);
    GGML_ASSERT(dense || (tail_cells->ne[1] == n_tps && tail_cells->ne[2] == n_ns));

    if (cell_pool) {
        GGML_ASSERT(ggml_backend_buffer_is_host(cell_pool->buffer));
        GGML_ASSERT(cell_pool->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_contiguous(cell_pool));
        GGML_ASSERT(cell_pool->ne[0] == n_kv && cell_pool->ne[1] == n_ns);

        // one row per stream, so a shared cell has nowhere to put its second pool
        GGML_ASSERT(n_ps == 1 && "the per-cell pool view needs one sequence per stream");
    }

    if (bias) {
        GGML_ASSERT(ggml_backend_buffer_is_host(bias->buffer));
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(bias->ne[0] == n_kv && bias->ne[1] == n_tps && bias->ne[2] == n_ns);
    }

    const bool kcache = pool_reps != nullptr;

    GGML_ASSERT((new_pool_cells != nullptr) == kcache);
    GGML_ASSERT((new_pool_reps  != nullptr) == kcache);

    int64_t n_new_max = 0;

    if (kcache) {
        GGML_ASSERT(ggml_backend_buffer_is_host(pool_reps     ->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_cells->buffer));
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_reps ->buffer));

        GGML_ASSERT(pool_reps     ->type == GGML_TYPE_I32);
        GGML_ASSERT(new_pool_cells->type == GGML_TYPE_I32);
        GGML_ASSERT(new_pool_reps ->type == GGML_TYPE_I64);

        GGML_ASSERT(ggml_is_contiguous(pool_reps));
        GGML_ASSERT(ggml_is_contiguous(new_pool_cells));
        GGML_ASSERT(ggml_is_contiguous(new_pool_reps));

        GGML_ASSERT(pool_reps->ne[0] == n_pools && pool_reps->ne[1] == n_ns);
        GGML_ASSERT(new_pool_cells->ne[0] % r == 0 && new_pool_cells->ne[1] == n_ns);

        n_new_max = new_pool_cells->ne[0]/r;

        GGML_ASSERT(new_pool_reps->ne[0] == n_new_max*n_ns);
        GGML_ASSERT(strm_of != nullptr && kv_size > 0);
    }

    int32_t * dst_pool_reps = kcache ? (int32_t *) pool_reps     ->data : nullptr;
    int32_t * dst_new_cells = kcache ? (int32_t *) new_pool_cells->data : nullptr;
    int64_t * dst_new_reps  = kcache ? (int64_t *) new_pool_reps ->data : nullptr;

    int32_t * dst_cell_pool  = cell_pool ? (int32_t *) cell_pool->data : nullptr;
    int32_t * dst_pool_cells = (int32_t *) pool_cells->data;
    float   * dst_bias       = bias ? (float *) bias->data : nullptr;
    float       * dst_pool_bias     = pool_bias->type == GGML_TYPE_F32 ? (float *) pool_bias->data : nullptr;
    ggml_fp16_t * dst_pool_bias_f16 = pool_bias->type == GGML_TYPE_F16 ? (ggml_fp16_t *) pool_bias->data : nullptr;
    const ggml_fp16_t pb_zero16     = GGML_FP32_TO_FP16(0.0f);
    const ggml_fp16_t pb_ninf16     = GGML_FP32_TO_FP16(-INFINITY);
    char    * dst_sel_mask   = dense ? (char *) sel_mask ->data : nullptr;
    char    * dst_cand_mask  = dense ? (char *) cand_mask->data : nullptr;
    int32_t * dst_tail_cells = dense ? nullptr : (int32_t *) tail_cells->data;
    float   * dst_tail_mask  = dense ? nullptr : (float   *) tail_mask ->data;

    const bool   mask_f16 = dense && sel_mask->type == GGML_TYPE_F16;
    const size_t mask_ts  = dense ? ggml_type_size(sel_mask->type) : 0;
    const int64_t n_tail  = r - 1;

    kpool_stream_args args;
    args.kv = kv; args.n_kv = n_kv; args.n_ns = n_ns; args.n_ps = n_ps; args.n_pools = n_pools; args.n_tps = n_tps;
    args.n_padq = n_padq; args.n_tail = n_tail; args.n_new_max = n_new_max; args.r = r; args.kv_size = kv_size;
    args.dense = dense; args.mask_f16 = mask_f16; args.kcache = kcache; args.rebuild = rebuild; args.mask_ts = mask_ts;
    args.strm_of = strm_of; args.ubatch = ubatch;
    args.dst_pool_reps = dst_pool_reps; args.dst_new_cells = dst_new_cells; args.dst_new_reps = dst_new_reps;
    args.dst_cell_pool = dst_cell_pool; args.dst_pool_cells = dst_pool_cells; args.dst_bias = dst_bias;
    args.dst_pool_bias = dst_pool_bias; args.dst_pool_bias_f16 = dst_pool_bias_f16; args.dst_sel_mask = dst_sel_mask; args.dst_cand_mask = dst_cand_mask;
    args.dst_tail_cells = dst_tail_cells; args.dst_tail_mask = dst_tail_mask;
    args.seed = nullptr;

    // streams left for the full rebuild
    std::vector<int64_t> todo;
    todo.reserve(n_ns);

    std::vector<llama_kv_inc_state *> seed;

    if (llama_kv_cache::inc_inputs() && n_ps == 1 && !dense && kcache && !cell_pool && !bias) {
        seed.assign(n_ns, nullptr);
        for (int64_t s = 0; s < n_ns; ++s) {
            llama_kv_inc_state & st = kv->get_inc_kpool(ubatch->seq_id[s*n_tps][0]);
            if (!rebuild && kpool_set_input_stream_inc(args, s, st)) {
                kpool_inc_count(true);
                continue;
            }
            kpool_inc_count(false);
            st.valid = false;
            seed[s]  = &st;
            todo.push_back(s);
        }
        args.seed = seed.data();
    } else {
        for (int64_t s = 0; s < n_ns; ++s) {
            todo.push_back(s);
        }
    }

    const int64_t n_todo = todo.size();

    // LLAMA_KPOOL_THREADS: max threads over streams (default 8; 1 = serial). Spawned per call: ~20 us each against
    // ~1 ms of work per 32k-cell stream, so only for enough cells
    static const int max_thr = getenv("LLAMA_KPOOL_THREADS") ? std::max(1, atoi(getenv("LLAMA_KPOOL_THREADS"))) : 8;
    const int64_t n_thr = n_kv*n_todo >= 16384 ? std::min<int64_t>(n_todo, max_thr) : 1;

    if (n_thr <= 1) {
        for (int64_t k = 0; k < n_todo; ++k) {
            kpool_set_input_stream(args, todo[k]);
        }
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_thr - 1);
        for (int64_t t = 1; t < n_thr; ++t) {
            workers.emplace_back([&args, &todo, t, n_thr, n_todo] {
                for (int64_t k = t; k < n_todo; k += n_thr) {
                    kpool_set_input_stream(args, todo[k]);
                }
            });
        }
        for (int64_t k = 0; k < n_todo; k += n_thr) {
            kpool_set_input_stream(args, todo[k]);
        }
        for (auto & w : workers) {
            w.join();
        }
    }
}

// LLAMA_KPOOL_VERIFY=1 (debug): also run the reference implementation and compare every output byte (aborts on a
// difference). LLAMA_KPOOL_TIMING=1: log the mean host time of this input every 256 calls.
void llama_kv_cache_set_input_kpool(
        const llama_kv_cache * kv,
              int64_t          n_kv,
              ggml_tensor    * cell_pool,
              ggml_tensor    * pool_cells,
              ggml_tensor    * bias,
              ggml_tensor    * pool_bias,
              ggml_tensor    * sel_mask,
              ggml_tensor    * cand_mask,
              ggml_tensor    * tail_cells,
              ggml_tensor    * tail_mask,
              ggml_tensor    * pool_reps,
              ggml_tensor    * new_pool_cells,
              ggml_tensor    * new_pool_reps,
        const uint32_t       * strm_of,
              int64_t          kv_size,
              bool             rebuild,
        const llama_ubatch   * ubatch,
              uint32_t         kpool) {
    static const bool verify = getenv("LLAMA_KPOOL_VERIFY") && atoi(getenv("LLAMA_KPOOL_VERIFY"));
    static const bool timing = getenv("LLAMA_KPOOL_TIMING") && atoi(getenv("LLAMA_KPOOL_TIMING"));
    static const bool use_ref = getenv("LLAMA_KPOOL_REF") && atoi(getenv("LLAMA_KPOOL_REF"));

    const auto t0 = std::chrono::steady_clock::now();
    if (use_ref) {
        llama_kv_cache_set_input_kpool_ref(kv, n_kv, cell_pool, pool_cells, bias, pool_bias, sel_mask, cand_mask,
                tail_cells, tail_mask, pool_reps, new_pool_cells, new_pool_reps, strm_of, kv_size, rebuild, ubatch, kpool);
    } else {
        llama_kv_cache_set_input_kpool_fast(kv, n_kv, cell_pool, pool_cells, bias, pool_bias, sel_mask, cand_mask,
                tail_cells, tail_mask, pool_reps, new_pool_cells, new_pool_reps, strm_of, kv_size, rebuild, ubatch, kpool);
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (timing) {
        static double acc_ms = 0.0;
        static int    n_call = 0;
        acc_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (++n_call % 256 == 0) {
            LLAMA_LOG_WARN("kpool input: %.3f ms per call (mean of 256; n_kv %lld, streams %lld; inc streams %lld, full %lld)\n",
                    acc_ms/256, (long long) n_kv, (long long) pool_cells->ne[1], (long long) kpool_inc_n[1],
                    (long long) kpool_inc_n[0]);
            acc_ms = 0.0;
        }
    }

    // LLAMA_KPOOL_VERIFY also audits the scatter list: the fixed-size list may name one global row from several
    // entries (the padding repeats a complete pool; a rebuild with cells shared by seq_cp re-pools a shared pool once
    // per sequence), and the write is benign on every backend only while each entry gives the row the same member
    // cells, hence the same pooled value (upstream #29994 was a race between DIFFERENT values for one row). Also
    // checks that every row lies in its stream and is the row of the entry's last member.
    if (verify && pool_reps) {
        const int64_t n_ns      = pool_cells->ne[1];
        const int64_t r         = kpool;
        const int64_t n_new_max = new_pool_cells->ne[0]/r;
        const int32_t * cells   = (const int32_t *) new_pool_cells->data;
        const int64_t * reps    = (const int64_t *) new_pool_reps->data;

        static int64_t n_dup = 0;
        std::map<int64_t, const int32_t *> first;

        for (int64_t s = 0; s < n_ns; ++s) {
            for (int64_t p = 0; p < n_new_max; ++p) {
                const int64_t   row = reps[s*n_new_max + p];
                const int32_t * mem = cells + s*(r*n_new_max) + p*r;

                if (row < 0 || row/kv_size != (int64_t) strm_of[s] || row % kv_size != mem[r - 1]) {
                    LLAMA_LOG_ERROR("kpool input: scatter row %lld of stream %lld slot %lld is not its last member's "
                            "row in its stream (strm %u, cell %d)\n", (long long) row, (long long) s, (long long) p,
                            strm_of[s], mem[r - 1]);
                    GGML_ABORT("LLAMA_KPOOL_VERIFY bad scatter row");
                }

                auto it = first.find(row);
                if (it == first.end()) {
                    first.emplace(row, mem);
                } else {
                    ++n_dup;
                    if (memcmp(it->second, mem, r*sizeof(int32_t)) != 0) {
                        LLAMA_LOG_ERROR("kpool input: scatter row %lld written from two entries with different "
                                "members (stream %lld slot %lld)\n", (long long) row, (long long) s, (long long) p);
                        GGML_ABORT("LLAMA_KPOOL_VERIFY scatter row race");
                    }
                }
            }
        }

        static int64_t n_audited = 0;
        if (++n_audited % 256 == 0) {
            LLAMA_LOG_WARN("kpool input: %lld scatter lists audited, %lld duplicate rows, all with identical members\n",
                    (long long) n_audited, (long long) n_dup);
        }
    }

    if (verify && !use_ref) {
        ggml_tensor * outs[] = { cell_pool, pool_cells, bias, pool_bias, sel_mask, cand_mask, tail_cells, tail_mask,
                                 pool_reps, new_pool_cells, new_pool_reps };
        std::vector<std::vector<char>> fast;
        for (ggml_tensor * t : outs) {
            fast.emplace_back();
            if (t) {
                fast.back().assign((const char *) t->data, (const char *) t->data + ggml_nbytes(t));
            }
        }
        llama_kv_cache_set_input_kpool_ref(kv, n_kv, cell_pool, pool_cells, bias, pool_bias, sel_mask, cand_mask,
                tail_cells, tail_mask, pool_reps, new_pool_cells, new_pool_reps, strm_of, kv_size, rebuild, ubatch, kpool);
        static int64_t n_checked = 0;
        for (size_t k = 0; k < std::size(outs); ++k) {
            if (outs[k] && memcmp(fast[k].data(), outs[k]->data, fast[k].size()) != 0) {
                LLAMA_LOG_ERROR("kpool input: output %zu differs from the reference (n_kv %lld)\n", k, (long long) n_kv);
                GGML_ABORT("LLAMA_KPOOL_VERIFY mismatch");
            }
        }
        if (++n_checked % 256 == 0) {
            LLAMA_LOG_WARN("kpool input: %lld calls verified identical to the reference (inc streams %lld, full %lld)\n",
                    (long long) n_checked, (long long) kpool_inc_n[1], (long long) kpool_inc_n[0]);
        }
    }
}

bool llm_graph_input_kpool::can_reuse(const llm_graph_params & params) {
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_context *>(params.mctx);
    if (mctx_hyb == nullptr || mctx_hyb->get_idx() == nullptr) {
        return false;
    }
    mctx_attn = mctx_hyb->get_attn();
    mctx_idx  = mctx_hyb->get_idx();

    const llama_ubatch & ub = params.ubatch;

    bool res = k_idxs->ne[0] == (int64_t) ub.n_tokens;

    if (pool_cells == nullptr) {
        return res;   // dense path: only the key/gate store
    }

    // same derivation as build_inp_kpool
    const int64_t n_kv     = mctx_attn->get_n_kv();
    const int64_t n_stream = params.cparams.kv_unified ? 1 : ub.n_seqs_unq;
    const int64_t n_tps    = ub.n_tokens/n_stream;
    const int64_t n_ps     = (int64_t) ub.n_seqs_unq/n_stream;
    const int64_t n_pools  = llama_kpool_n_pools(n_kv, kpool, n_ps);

    // a step that must re-emit every pool uses a different n_new_max: rebuild the graph for it (rare)
    const bool rebuild_now = mctx_attn->get_kv()->get_kpool_dirty(ub);

    res &= !rebuild && !rebuild_now;
    res &= n_new_max == (uint32_t) (n_tps/kpool + n_ps);
    res &= pool_cells->ne[0] == (int64_t) kpool*n_pools && pool_cells->ne[1] == n_stream;
    res &= pool_bias->ne[0]  == n_pools && pool_bias->ne[1] == n_tps && pool_bias->ne[2] == n_stream;
    if (sel_mask) {
        res &= sel_mask->ne[0] == n_kv && sel_mask->ne[1] == n_tps && sel_mask->ne[3] == n_stream;
    } else {
        // the sparse path's gather width depends on n_pools only (checked above), the tail on n_tps
        res &= tail_cells->ne[1] == n_tps && tail_cells->ne[2] == n_stream;
    }
    res &= pool_reps->ne[0]  == n_pools && pool_reps->ne[1] == n_stream;

    return res;
}

void llm_graph_input_kpool::set_input(const llama_ubatch * ubatch) {
    // unconditional: the key/gate STORE runs on the dense path too, or cells below n_select
    // would have no indexer state when the first ubatch crosses it
    mctx_idx->set_input_k_idxs(k_idxs, ubatch);

    if (pool_cells == nullptr) {
        return;
    }

    std::vector<uint32_t> strm_of;

    if (pool_reps) {
        strm_of.resize(mctx_idx->get_n_stream());

        for (uint32_t s = 0; s < strm_of.size(); ++s) {
            strm_of[s] = mctx_idx->get_strm(s);
        }
    }

    llama_kv_cache_set_input_kpool(
            mctx_attn->get_kv(), mctx_attn->get_n_kv(),
            /* cell_pool */ nullptr, pool_cells, /* bias */ nullptr, pool_bias,
            sel_mask, cand_mask, tail_cells, tail_mask,
            pool_reps, new_pool_cells, new_pool_reps,
            strm_of.empty() ? nullptr : strm_of.data(),
            pool_reps ? (int64_t) mctx_idx->get_kv()->get_size() : 0,
            rebuild,
            ubatch, kpool);

    // cleared here, not in build_inp_kpool: a graph built but not evaluated must not clear it
    if (rebuild) {
        mctx_attn->get_kv()->clear_kpool_dirty(*ubatch);
    }
}
