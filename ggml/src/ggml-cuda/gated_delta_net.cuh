#include "common-context.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const float * q;
    const float * k;
    int64_t       sq1, sq2, sq3; // head, token and seq strides of q and k in elements
    float         eps;           // of the rms_norm
    float         qk_scale;      // of the scale after it
    const float * beta;
    int64_t       sb1, sb2, sb3;
    const float * alpha;
    const float * dt;            // [H]
    const float * a;             // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);

// NemoChonk S_k=128, S_v=64, r-Householder prologue for wave64 CDNA decode:
// reads raw q/k/v directly from mixed, applies inline L2 norm (q only at ir==r-1),
// inline softplus+clamp+pad (g only at ir==0), and inline sigmoid(beta).
struct ggml_cuda_gated_delta_net_r3_prologue {
    const float * q_raw;      // [128, H, 1, n_tok]
    const float * k_raw;      // [128, H, r, n_tok]
    const float * v_raw;      // [64,  H, r, n_tok]
    int64_t       sq_tok;
    int64_t       sk_r, sk_tok;
    int64_t       sv_r, sv_tok;
    float         eps;
    float         qk_scale;
    const float * alpha;      // [H, n_tok]
    int64_t       s_alpha_tok;
    const float * dt;         // [H]
    const float * a;          // [H]
    float         cmin, cmax;
    const float * beta;       // [H*r, n_tok]
    int64_t       s_beta_tok;
    int           r;
};

void ggml_cuda_op_gated_delta_net_r3_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache,
                                              ggml_cuda_gated_delta_net_r3_prologue pro);
