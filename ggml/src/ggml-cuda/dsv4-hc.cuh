#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
// fused DSV4_HC_PRE (hc=3, F32) -> RMS_NORM -> MUL(weight) (+ optional inline Q8_1 cache write)
void ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * pre_node, const ggml_tensor * rms_node, ggml_tensor * mul_node);
// fused DSV4_HC_POST (hc=3, F32, comb F16/F32) -> DSV4_HC_PRE -> RMS_NORM -> MUL(weight) (+ optional inline Q8_1 cache write)
void ggml_cuda_op_dsv4_hc_post_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        ggml_tensor * post_node, const ggml_tensor * pre_node, const ggml_tensor * rms_node, ggml_tensor * mul_node);
