#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Allocate a direct P2P (xGMI/NVLink) AllReduce pipeline for 2..8 all-to-all
// P2P-connected GPUs. Returns nullptr if full peer access is unavailable.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init_p2p(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// Pre-assign P2P slots/tokens for an entire batch of AllReduces so per-rank
// worker threads can enqueue all subgraphs + P2P AllReduces without host barriers.
bool ggml_cuda_ar_p2p_prepare_batch(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_tensor          ** tensors_flat,
    size_t                  n_ar);

// Enqueue the prepared P2P AllReduce `ar_idx` on `rank` only (thread-safe across ranks).
bool ggml_cuda_ar_p2p_launch_rank(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t          backend,
    int                     rank,
    size_t                  ar_idx,
    ggml_tensor           * tensor);

// Returns true if the pipeline is a direct P2P (xGMI/NVLink) pipeline.
bool ggml_cuda_ar_is_p2p(const ggml_cuda_ar_pipeline * pipeline);

// Enqueue a HIP/CUDA-graph-capturable small F32 P2P AllReduce node on `rank`
// using dedicated graph staging/flag rings and a device-side monotonic token counter.
bool ggml_cuda_ar_p2p_launch_graph_node(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t          backend,
    int                     rank,
    size_t                  ar_idx,
    ggml_tensor           * tensor);

