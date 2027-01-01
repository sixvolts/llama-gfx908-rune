#pragma once

#include "common-context.cuh"
#include "convert.cuh"

// Persistent F16 weight side-cache for rocBLAS Q8_0 prefill GEMMs on CDNA (Wave 3B).
// Immutable weight buffers are dequantized once via dequantize_block_q8_0_f16 and reused across
// ubatches (bit-exact vs per-call dequantization). Evicted on any buffer free/clear/write.
// Off switch: GGML_CUDA_F16_WEIGHT_CACHE=0.
uint64_t ggml_cuda_f16_weight_cache_evict_epoch(int device);
void ggml_cuda_f16_weight_cache_evict_range(int device, const void * base, size_t size);
const half * ggml_cuda_f16_weight_cache_lookup_or_populate(
        int device,
        const ggml_tensor * src0,
        to_fp16_cuda_t convert_func,
        cudaStream_t main_stream);
