#pragma once

#include "common.cuh"

// internal ops (custom ops without a host function, see ggml_custom_4d)
bool ggml_cuda_internal_op_supported(const ggml_tensor * op);
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
