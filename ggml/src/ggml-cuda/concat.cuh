#include "common-context.cuh"

#define CUDA_CONCAT_BLOCK_SIZE 256

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_concat3_dim0(ggml_backend_cuda_context & ctx, ggml_tensor * c1, ggml_tensor * c2);
