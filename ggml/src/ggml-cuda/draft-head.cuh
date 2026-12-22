#pragma once

#include "common-context.cuh"

// Returns true if GGML_CUDA_MTP_SIGN_HEAD is enabled and this MUL_MAT node
// (tagged with GGML_HINT_DRAFT_HEAD) is eligible for the 1-bit sign shortlist + exact rerank head.
bool ggml_cuda_should_use_mtp_draft_head(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int device);

// Returns true if the sign table for src0 on this device is already built and ready for graph capture.
bool ggml_cuda_mtp_draft_head_is_ready(int device, const ggml_tensor * src0);

// Executes Stage-1 (1-bit sign shortlist) + Stage-2 (exact Q8_0/Q6_K gather-scatter GEMV).
// Returns true if executed, false if caller should fall back to standard MUL_MAT.
bool ggml_cuda_mul_mat_mtp_draft_head(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
