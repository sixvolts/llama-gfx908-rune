#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

// ---------------------------------------------------------------------------
// Direct P2P (xGMI / NVLink) AllReduce for 2..8 all-to-all P2P-connected GPUs
// ---------------------------------------------------------------------------

static constexpr int    GGML_CUDA_P2P_MAX_RANKS    = 8;
static constexpr int    GGML_CUDA_P2P_SMALL_SLOTS  = 8;
static constexpr size_t GGML_CUDA_P2P_SMALL_ELEMS  = 163840;         // 640 KB F32 (covers up to 29 tokens @ n_embd=5632, incl. c6 n_max=3)
static constexpr int    GGML_CUDA_P2P_MED_BLOCKS   = 64;             // max multi-block graph-capturable F32 P2P AR blocks (16/32/64 by ne)

static inline int ggml_cuda_p2p_med_blocks(int64_t ne) {
    if (ne >= 65536) {
        return GGML_CUDA_P2P_MED_BLOCKS;
    }
    if (ne >= 16384) {
        return 32;
    }
    return 16;
}
static constexpr int    GGML_CUDA_P2P_LARGE_SLOTS  = 2;
static constexpr int    GGML_CUDA_P2P_LARGE_BLOCKS = 120;
static constexpr size_t GGML_CUDA_P2P_LARGE_ELEMS  = 6 * 1024 * 1024; // 24 MB F32 -> 12 MB BF16 per chunk (1 chunk @ ub=1024)
static constexpr int    GGML_CUDA_P2P_FLAG_STRIDE  = 16;             // 64 bytes (16 uint32_t) per cache line

struct ggml_cuda_p2p_ptrs {
    void     * in_stage[GGML_CUDA_P2P_MAX_RANKS];
    void     * red_stage[GGML_CUDA_P2P_MAX_RANKS];
    uint32_t * flag1[GGML_CUDA_P2P_MAX_RANKS];
    uint32_t * flag2[GGML_CUDA_P2P_MAX_RANKS];
};

static __device__ __forceinline__ float4 p2p_add_f4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

static __device__ __forceinline__ uint16_t p2p_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    // round to nearest even (preserving NaN)
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ float p2p_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t) b) << 16);
}

static __device__ __forceinline__ uint2 p2p_f4_to_bf16x4(float4 v) {
    uint32_t lo = (uint32_t) p2p_f32_to_bf16(v.x) | ((uint32_t) p2p_f32_to_bf16(v.y) << 16);
    uint32_t hi = (uint32_t) p2p_f32_to_bf16(v.z) | ((uint32_t) p2p_f32_to_bf16(v.w) << 16);
    return make_uint2(lo, hi);
}

static __device__ __forceinline__ float4 p2p_bf16x4_to_f4(uint2 b) {
    return make_float4(
        p2p_bf16_to_f32((uint16_t)(b.x & 0xFFFFu)),
        p2p_bf16_to_f32((uint16_t)(b.x >> 16)),
        p2p_bf16_to_f32((uint16_t)(b.y & 0xFFFFu)),
        p2p_bf16_to_f32((uint16_t)(b.y >> 16)));
}

static __device__ __forceinline__ void p2p_sleep() {
#ifdef GGML_USE_HIP
    __builtin_amdgcn_s_sleep(1);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __nanosleep(40);
#endif
}

// Single-block low-latency P2P AllReduce (F32, ne <= 16384).
// Uses ring of 8 uncached device slots + 1-hop P2P arrival flags: zero host syncs.
template <int N_RANKS>
static __global__ void ggml_cuda_p2p_ar_small_f32_kernel(
        float * __restrict__ data,
        ggml_cuda_p2p_ptrs   ptrs,
        int                  rank,
        int                  ne,
        int                  my_active,
        uint32_t             token) {
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int n4  = ne >> 2;
    const int tail_start = n4 << 2;

    float4 * my_stage4 = reinterpret_cast<float4 *>(ptrs.in_stage[rank]);
    float4 * data4     = reinterpret_cast<float4 *>(data);

    // Phase 1: copy local data (or 0 if inactive) to our uncached P2P staging slot.
    for (int i = tid; i < n4; i += nt) {
        my_stage4[i] = my_active ? data4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < (ne - tail_start)) {
        reinterpret_cast<float *>(ptrs.in_stage[rank])[tail_start + tid] = my_active ? data[tail_start + tid] : 0.0f;
    }

    __threadfence_system();
    __syncthreads();

    // Phase 2: signal arrival and spin until all peers arrive at `token`.
    if (tid == 0) {
        *(volatile uint32_t *) ptrs.flag1[rank] = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) ptrs.flag1[r] != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    // Phase 3: read all peer slices directly over P2P in deterministic rank order and store to local data.
    for (int i = tid; i < n4; i += nt) {
        if constexpr (N_RANKS == 4) {
            const float4 s0 = (rank == 0) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[0])[i];
            const float4 s1 = (rank == 1) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[1])[i];
            const float4 s2 = (rank == 2) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[2])[i];
            const float4 s3 = (rank == 3) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[3])[i];
            data4[i] = p2p_add_f4(p2p_add_f4(s0, s1), p2p_add_f4(s2, s3));
        } else {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int r = 0; r < N_RANKS; ++r) {
                const float4 sr = (r == rank) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f))
                                              : reinterpret_cast<const float4 *>(ptrs.in_stage[r])[i];
                acc = p2p_add_f4(acc, sr);
            }
            data4[i] = acc;
        }
    }
    if (tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc += (r == rank) ? (my_active ? data[idx] : 0.0f) : reinterpret_cast<const float *>(ptrs.in_stage[r])[idx];
        }
        data[idx] = acc;
    }
}

// HIP/CUDA-graph-capturable single-block low-latency P2P AllReduce (F32, ne <= 16384).
// Uses a per-rank device-side monotonic token counter + dedicated uncached graph staging/flag ring,
// computing slot = token & (SMALL_SLOTS - 1) on device so consecutive graph launches never reuse
// the same ring slot back-to-back (even when n_ar % SMALL_SLOTS == 1).
template <int N_RANKS>
static __global__ void ggml_cuda_p2p_ar_small_f32_graph_kernel(
        float * __restrict__ data,
        ggml_cuda_p2p_ptrs   ptrs,
        uint32_t *           my_counters,
        int                  rank,
        int                  ne,
        int                  my_active) {
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int n4  = ne >> 2;
    const int tail_start = n4 << 2;

    const uint32_t prev_tok = my_counters[0];
    const uint32_t token    = (prev_tok + 1u == 0u) ? 1u : (prev_tok + 1u);
    const size_t   slot     = (size_t)(token & (GGML_CUDA_P2P_SMALL_SLOTS - 1));
    const size_t   in_off   = slot * GGML_CUDA_P2P_SMALL_ELEMS;
    const size_t   fl_off   = slot * GGML_CUDA_P2P_MED_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;

    float  * my_stage  = reinterpret_cast<float *>(ptrs.in_stage[rank]) + in_off;
    float4 * my_stage4 = reinterpret_cast<float4 *>(my_stage);
    float4 * data4     = reinterpret_cast<float4 *>(data);

    for (int i = tid; i < n4; i += nt) {
        my_stage4[i] = my_active ? data4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < (ne - tail_start)) {
        my_stage[tail_start + tid] = my_active ? data[tail_start + tid] : 0.0f;
    }

    __threadfence_system();
    __syncthreads();

    // Advance all GGML_CUDA_P2P_MED_BLOCKS counters in lockstep so small & med kernels never diverge.
    if (tid < GGML_CUDA_P2P_MED_BLOCKS) {
        my_counters[tid] = token;
    }
    if (tid == 0) {
        *(volatile uint32_t *) (ptrs.flag1[rank] + fl_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag1[r] + fl_off) != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    for (int i = tid; i < n4; i += nt) {
        if constexpr (N_RANKS == 4) {
            const float4 s0 = (rank == 0) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[0]) + in_off)[i];
            const float4 s1 = (rank == 1) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[1]) + in_off)[i];
            const float4 s2 = (rank == 2) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[2]) + in_off)[i];
            const float4 s3 = (rank == 3) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[3]) + in_off)[i];
            data4[i] = p2p_add_f4(p2p_add_f4(s0, s1), p2p_add_f4(s2, s3));
        } else {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int r = 0; r < N_RANKS; ++r) {
                const float4 sr = (r == rank) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f))
                                              : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[r]) + in_off)[i];
                acc = p2p_add_f4(acc, sr);
            }
            data4[i] = acc;
        }
    }
    if (tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc += (r == rank) ? (my_active ? data[idx] : 0.0f) : (reinterpret_cast<const float *>(ptrs.in_stage[r]) + in_off)[idx];
        }
        data[idx] = acc;
    }
}

// Multi-block non-graph F32 P2P AllReduce (ne >= 4096 && ne <= GGML_CUDA_P2P_SMALL_ELEMS).
// Spreads uncached xGMI reads across GGML_CUDA_P2P_MED_BLOCKS CUs with exact F32 summation order.
template <int N_RANKS>
static __global__ void ggml_cuda_p2p_ar_med_f32_kernel(
        float * __restrict__ data,
        ggml_cuda_p2p_ptrs   ptrs,
        int                  rank,
        int                  ne,
        int                  my_active,
        uint32_t             token) {
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int bid = blockIdx.x;
    const int nb  = gridDim.x;
    const int n4  = ne >> 2;
    const int tail_start = n4 << 2;

    const int b_start = (int)(((int64_t) bid * n4) / nb);
    const int b_end   = (int)(((int64_t) (bid + 1) * n4) / nb);

    float4 * my_stage4 = reinterpret_cast<float4 *>(ptrs.in_stage[rank]);
    float4 * data4     = reinterpret_cast<float4 *>(data);

    for (int i = b_start + tid; i < b_end; i += nt) {
        my_stage4[i] = my_active ? data4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (bid == 0 && tid < (ne - tail_start)) {
        reinterpret_cast<float *>(ptrs.in_stage[rank])[tail_start + tid] = my_active ? data[tail_start + tid] : 0.0f;
    }

    __threadfence_system();
    __syncthreads();

    const int flag_off = bid * GGML_CUDA_P2P_FLAG_STRIDE;
    if (tid == 0) {
        *(volatile uint32_t *) (ptrs.flag1[rank] + flag_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag1[r] + flag_off) != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    for (int i = b_start + tid; i < b_end; i += nt) {
        if constexpr (N_RANKS == 4) {
            const float4 s0 = (rank == 0) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[0])[i];
            const float4 s1 = (rank == 1) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[1])[i];
            const float4 s2 = (rank == 2) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[2])[i];
            const float4 s3 = (rank == 3) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(ptrs.in_stage[3])[i];
            data4[i] = p2p_add_f4(p2p_add_f4(s0, s1), p2p_add_f4(s2, s3));
        } else {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int r = 0; r < N_RANKS; ++r) {
                const float4 sr = (r == rank) ? (my_active ? data4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f))
                                              : reinterpret_cast<const float4 *>(ptrs.in_stage[r])[i];
                acc = p2p_add_f4(acc, sr);
            }
            data4[i] = acc;
        }
    }
    if (bid == 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc += (r == rank) ? (my_active ? data[idx] : 0.0f) : reinterpret_cast<const float *>(ptrs.in_stage[r])[idx];
        }
        data[idx] = acc;
    }
}

// Multi-block HIP/CUDA-graph-capturable F32 P2P AllReduce (ne >= 4096 && ne <= GGML_CUDA_P2P_SMALL_ELEMS).
// Uses per-block device counters & per-block flags so concurrent decode spreads across 16/32/64 CUs
// with exact F32 summation order and zero host sync.
template <int N_RANKS>
static __global__ void ggml_cuda_p2p_ar_med_f32_graph_kernel(
        float * __restrict__ data,
        ggml_cuda_p2p_ptrs   ptrs,
        uint32_t *           my_counters,
        int                  rank,
        int                  ne,
        int                  my_active) {
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int bid = blockIdx.x;
    const int nb  = gridDim.x;
    const int n4  = ne >> 2;
    const int tail_start = n4 << 2;

    const uint32_t prev_tok = my_counters[bid];
    const uint32_t token    = (prev_tok + 1u == 0u) ? 1u : (prev_tok + 1u);
    const size_t   slot     = (size_t)(token & (GGML_CUDA_P2P_SMALL_SLOTS - 1));
    const size_t   in_off   = slot * GGML_CUDA_P2P_SMALL_ELEMS;
    const size_t   flag_off = slot * GGML_CUDA_P2P_MED_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE
                            + (size_t) bid * GGML_CUDA_P2P_FLAG_STRIDE;

    const int b_start = (int)(((int64_t) bid * n4) / nb);
    const int b_end   = (int)(((int64_t) (bid + 1) * n4) / nb);

    float  * my_stage  = reinterpret_cast<float *>(ptrs.in_stage[rank]) + in_off;
    float4 * my_stage4 = reinterpret_cast<float4 *>(my_stage);
    float4 * data4     = reinterpret_cast<float4 *>(data);

    for (int i = b_start + tid; i < b_end; i += nt) {
        my_stage4[i] = my_active ? data4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (bid == 0 && tid < (ne - tail_start)) {
        my_stage[tail_start + tid] = my_active ? data[tail_start + tid] : 0.0f;
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        my_counters[bid] = token;
        *(volatile uint32_t *) (ptrs.flag1[rank] + flag_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag1[r] + flag_off) != token) {
                    p2p_sleep();
                }
            }
        }
    } else if (bid == 0 && tid >= nb && tid < GGML_CUDA_P2P_MED_BLOCKS) {
        // Keep unused block counters in lockstep when nb < GGML_CUDA_P2P_MED_BLOCKS.
        my_counters[tid] = token;
    }
    __syncthreads();
    __threadfence_system();

    for (int i = b_start + tid; i < b_end; i += nt) {
        if constexpr (N_RANKS == 4) {
            const float4 s0 = (rank == 0) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[0]) + in_off)[i];
            const float4 s1 = (rank == 1) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[1]) + in_off)[i];
            const float4 s2 = (rank == 2) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[2]) + in_off)[i];
            const float4 s3 = (rank == 3) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f)) : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[3]) + in_off)[i];
            data4[i] = p2p_add_f4(p2p_add_f4(s0, s1), p2p_add_f4(s2, s3));
        } else {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int r = 0; r < N_RANKS; ++r) {
                const float4 sr = (r == rank) ? (my_active ? data4[i] : make_float4(0.f, 0.f, 0.f, 0.f))
                                              : reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(ptrs.in_stage[r]) + in_off)[i];
                acc = p2p_add_f4(acc, sr);
            }
            data4[i] = acc;
        }
    }
    if (bid == 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc += (r == rank) ? (my_active ? data[idx] : 0.0f) : (reinterpret_cast<const float *>(ptrs.in_stage[r]) + in_off)[idx];
        }
        data[idx] = acc;
    }
}

// Multi-block Reduce-Scatter + All-Gather P2P AllReduce (F32 tensor, BF16 on-wire, ne > GGML_CUDA_P2P_SMALL_ELEMS).
// Each xGMI link transfers only 0.25 * M bytes (1.57 MB/link for 6.3 MB tensor) in BF16!
template <int N_RANKS>
static __global__ void ggml_cuda_p2p_ar_large_rsag_bf16_kernel(
        float * __restrict__ data,
        ggml_cuda_p2p_ptrs   ptrs,
        int                  rank,
        int                  ne,
        int                  my_active,
        uint32_t             token) {
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int bid = blockIdx.x;
    const int nb  = gridDim.x;
    const int n8  = ne >> 3; // 8 floats = 16 bytes BF16 (uint4)
    const int tail_start = n8 << 3;

    const int b_start = (int)(((int64_t) bid * n8) / nb);
    const int b_end   = (int)(((int64_t) (bid + 1) * n8) / nb);
    const int b_len   = b_end - b_start;

    uint4  * my_in8  = reinterpret_cast<uint4 *>(ptrs.in_stage[rank]);
    uint4  * my_red8 = reinterpret_cast<uint4 *>(ptrs.red_stage[rank]);
    float4 * data4   = reinterpret_cast<float4 *>(data);

    // Phase 1: convert local F32 -> BF16 (128-bit uint4 = 8 BF16s) into local fine-grain in_stage.
    for (int i = b_start + tid; i < b_end; i += nt) {
        if (my_active) {
            const uint2 lo = p2p_f4_to_bf16x4(data4[2 * i]);
            const uint2 hi = p2p_f4_to_bf16x4(data4[2 * i + 1]);
            my_in8[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            my_in8[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (bid == 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        reinterpret_cast<uint16_t *>(ptrs.in_stage[rank])[idx] = my_active ? p2p_f32_to_bf16(data[idx]) : 0u;
    }

    __threadfence_system();
    __syncthreads();

    // Barrier 1 (per-block)
    const int flag_off = bid * GGML_CUDA_P2P_FLAG_STRIDE;
    if (tid == 0) {
        *(volatile uint32_t *) (ptrs.flag1[rank] + flag_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag1[r] + flag_off) != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    // Phase 2 (Reduce-Scatter): rank `rank` reduces its 1/N_RANKS sub-slice in FP32, writes F32 to data & BF16 to red_stage.
    const int my_s0 = b_start + (rank * b_len) / N_RANKS;
    const int my_s1 = b_start + ((rank + 1) * b_len) / N_RANKS;
    for (int i = my_s0 + tid; i < my_s1; i += nt) {
        float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            const uint4 raw = reinterpret_cast<const uint4 *>(ptrs.in_stage[r])[i];
            acc0 = p2p_add_f4(acc0, p2p_bf16x4_to_f4(make_uint2(raw.x, raw.y)));
            acc1 = p2p_add_f4(acc1, p2p_bf16x4_to_f4(make_uint2(raw.z, raw.w)));
        }
        const uint2 lo = p2p_f4_to_bf16x4(acc0);
        const uint2 hi = p2p_f4_to_bf16x4(acc1);
        my_red8[i]        = make_uint4(lo.x, lo.y, hi.x, hi.y);
        data4[2 * i]      = p2p_bf16x4_to_f4(lo);
        data4[2 * i + 1]  = p2p_bf16x4_to_f4(hi);
    }
    if (bid == 0 && rank == 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc += p2p_bf16_to_f32(reinterpret_cast<const uint16_t *>(ptrs.in_stage[r])[idx]);
        }
        const uint16_t b = p2p_f32_to_bf16(acc);
        reinterpret_cast<uint16_t *>(ptrs.red_stage[0])[idx] = b;
        data[idx] = p2p_bf16_to_f32(b);
    }

    __threadfence_system();
    __syncthreads();

    // Barrier 2 (per-block)
    if (tid == 0) {
        *(volatile uint32_t *) (ptrs.flag2[rank] + flag_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag2[r] + flag_off) != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    // Phase 3 (All-Gather): read the other N_RANKS-1 reduced BF16 sub-slices -> F32 local data.
    #pragma unroll
    for (int r = 0; r < N_RANKS; ++r) {
        if (r == rank) {
            continue;
        }
        const int r_s0 = b_start + (r * b_len) / N_RANKS;
        const int r_s1 = b_start + ((r + 1) * b_len) / N_RANKS;
        const uint4 * peer_red8 = reinterpret_cast<const uint4 *>(ptrs.red_stage[r]);
        for (int i = r_s0 + tid; i < r_s1; i += nt) {
            const uint4 raw = peer_red8[i];
            data4[2 * i]     = p2p_bf16x4_to_f4(make_uint2(raw.x, raw.y));
            data4[2 * i + 1] = p2p_bf16x4_to_f4(make_uint2(raw.z, raw.w));
        }
    }
    if (bid == 0 && rank != 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        data[idx] = p2p_bf16_to_f32(reinterpret_cast<const uint16_t *>(ptrs.red_stage[0])[idx]);
    }
}

// Exact FP32 Reduce-Scatter + All-Gather P2P AllReduce (used when GGML_CUDA_AR_BF16_THRESHOLD=0
// or ne * sizeof(float) < bf16_threshold). Reuses p2p_large_in/red at half-element chunk size.
template <int N_RANKS>
static __global__ void ggml_cuda_p2p_ar_large_rsag_f32_kernel(
        float * __restrict__ data,
        ggml_cuda_p2p_ptrs   ptrs,
        int                  rank,
        int                  ne,
        int                  my_active,
        uint32_t             token) {
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const int bid = blockIdx.x;
    const int nb  = gridDim.x;
    const int n4  = ne >> 2;
    const int tail_start = n4 << 2;

    const int b_start = (int)(((int64_t) bid * n4) / nb);
    const int b_end   = (int)(((int64_t) (bid + 1) * n4) / nb);
    const int b_len   = b_end - b_start;

    float4 * my_in4  = reinterpret_cast<float4 *>(ptrs.in_stage[rank]);
    float4 * my_red4 = reinterpret_cast<float4 *>(ptrs.red_stage[rank]);
    float4 * data4   = reinterpret_cast<float4 *>(data);

    for (int i = b_start + tid; i < b_end; i += nt) {
        my_in4[i] = my_active ? data4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (bid == 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        reinterpret_cast<float *>(ptrs.in_stage[rank])[idx] = my_active ? data[idx] : 0.0f;
    }

    __threadfence_system();
    __syncthreads();

    const int flag_off = bid * GGML_CUDA_P2P_FLAG_STRIDE;
    if (tid == 0) {
        *(volatile uint32_t *) (ptrs.flag1[rank] + flag_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag1[r] + flag_off) != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    const int my_s0 = b_start + (rank * b_len) / N_RANKS;
    const int my_s1 = b_start + ((rank + 1) * b_len) / N_RANKS;
    for (int i = my_s0 + tid; i < my_s1; i += nt) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc = p2p_add_f4(acc, reinterpret_cast<const float4 *>(ptrs.in_stage[r])[i]);
        }
        my_red4[i] = acc;
        data4[i]   = acc;
    }
    if (bid == 0 && rank == 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            acc += reinterpret_cast<const float *>(ptrs.in_stage[r])[idx];
        }
        reinterpret_cast<float *>(ptrs.red_stage[0])[idx] = acc;
        data[idx] = acc;
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        *(volatile uint32_t *) (ptrs.flag2[rank] + flag_off) = token;
        __threadfence_system();
        #pragma unroll
        for (int r = 0; r < N_RANKS; ++r) {
            if (r != rank) {
                while (*(volatile uint32_t *) (ptrs.flag2[r] + flag_off) != token) {
                    p2p_sleep();
                }
            }
        }
    }
    __syncthreads();
    __threadfence_system();

    #pragma unroll
    for (int r = 0; r < N_RANKS; ++r) {
        if (r == rank) {
            continue;
        }
        const int r_s0 = b_start + (r * b_len) / N_RANKS;
        const int r_s1 = b_start + ((r + 1) * b_len) / N_RANKS;
        const float4 * peer_red4 = reinterpret_cast<const float4 *>(ptrs.red_stage[r]);
        for (int i = r_s0 + tid; i < r_s1; i += nt) {
            data4[i] = peer_red4[i];
        }
    }
    if (bid == 0 && rank != 0 && tid < (ne - tail_start)) {
        const int idx = tail_start + tid;
        data[idx] = reinterpret_cast<const float *>(ptrs.red_stage[0])[idx];
    }
}

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    bool     is_p2p;       // true -> direct P2P xGMI/NVLink path (2..8 GPUs)
    uint32_t p2p_small_token;
    uint32_t p2p_large_token;
    float    * p2p_small_in[GGML_CUDA_P2P_MAX_RANKS];   // [SMALL_SLOTS * SMALL_ELEMS] fine-grained
    uint16_t * p2p_large_in[GGML_CUDA_P2P_MAX_RANKS];   // [LARGE_SLOTS * LARGE_ELEMS] BF16 fine-grained
    uint16_t * p2p_large_red[GGML_CUDA_P2P_MAX_RANKS];  // [LARGE_SLOTS * LARGE_ELEMS] BF16 fine-grained
    uint32_t * p2p_small_flag[GGML_CUDA_P2P_MAX_RANKS]; // [SMALL_SLOTS * FLAG_STRIDE] uncached
    uint32_t * p2p_large_flag1[GGML_CUDA_P2P_MAX_RANKS];// [LARGE_SLOTS * LARGE_BLOCKS * FLAG_STRIDE] uncached
    uint32_t * p2p_large_flag2[GGML_CUDA_P2P_MAX_RANKS];// [LARGE_SLOTS * LARGE_BLOCKS * FLAG_STRIDE] uncached
    float    * p2p_graph_in[GGML_CUDA_P2P_MAX_RANKS];   // [SMALL_SLOTS * SMALL_ELEMS] uncached (whole-graph mode)
    uint32_t * p2p_graph_flag[GGML_CUDA_P2P_MAX_RANKS]; // [SMALL_SLOTS * MED_BLOCKS * FLAG_STRIDE] uncached (whole-graph mode)
    uint32_t * p2p_dev_counter[GGML_CUDA_P2P_MAX_RANKS];// [MED_BLOCKS] per-rank monotonic device counters (whole-graph mode)

    struct p2p_batch_chunk {
        int64_t            off;
        int64_t            chunk_ne;
        uint32_t           token;
        ggml_cuda_p2p_ptrs ptrs;
    };
    struct p2p_batch_op {
        bool    is_small;
        bool    use_bf16;
        int64_t ne;
        size_t  chunk_start;
        size_t  n_chunks;
    };
    std::vector<p2p_batch_op>    p2p_batch_ops;
    std::vector<p2p_batch_chunk> p2p_batch_chunks;

    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

static cudaError_t ggml_cuda_p2p_alloc_uncached(void ** ptr, size_t bytes) {
#ifdef GGML_USE_HIP
    return hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocUncached);
#else
    return cudaMalloc(ptr, bytes);
#endif
}

static cudaError_t ggml_cuda_p2p_alloc_finegrained(void ** ptr, size_t bytes) {
#ifdef GGML_USE_HIP
    return hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocFinegrained);
#else
    return cudaMalloc(ptr, bytes);
#endif
}

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init_p2p(const int * devices, size_t n_devices) {
    if (n_devices < 2 || n_devices > GGML_CUDA_P2P_MAX_RANKS) {
        return nullptr;
    }
    if (n_devices != 2 && n_devices != 4 && n_devices != 8) {
        return nullptr;
    }

    // Verify full all-to-all P2P access (and 1-hop xGMI on ROCm/HIP) and enable peer access for all pairs.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(devices[i]);
        for (size_t j = 0; j < n_devices; ++j) {
            if (i == j) {
                continue;
            }
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, devices[i], devices[j]) != cudaSuccess || !can_access) {
                (void) cudaGetLastError();
                return nullptr;
            }
#if defined(GGML_USE_HIP)
            uint32_t link_type = 0;
            uint32_t hops      = 0;
            if (hipExtGetLinkTypeAndHopCount(devices[i], devices[j], &link_type, &hops) != hipSuccess ||
                    link_type != 4 /* HSA_AMD_LINK_INFO_TYPE_XGMI */ || hops != 1) {
                (void) hipGetLastError();
                return nullptr;
            }
#endif
            cudaError_t rc = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
            } else if (rc != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices      = (int) n_devices;
    p->is_p2p         = true;
    p->bf16_threshold = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    const size_t small_bytes      = (size_t) GGML_CUDA_P2P_SMALL_SLOTS * GGML_CUDA_P2P_SMALL_ELEMS * sizeof(float);
    const size_t large_bytes      = (size_t) GGML_CUDA_P2P_LARGE_SLOTS * GGML_CUDA_P2P_LARGE_ELEMS * sizeof(uint16_t);
    const size_t small_flag_bytes = (size_t) GGML_CUDA_P2P_SMALL_SLOTS * GGML_CUDA_P2P_MED_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE * sizeof(uint32_t);
    const size_t graph_flag_bytes = (size_t) GGML_CUDA_P2P_SMALL_SLOTS * GGML_CUDA_P2P_MED_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE * sizeof(uint32_t);
    const size_t large_flag_bytes = (size_t) GGML_CUDA_P2P_LARGE_SLOTS * GGML_CUDA_P2P_LARGE_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE * sizeof(uint32_t);
    const size_t counter_bytes    = (size_t) GGML_CUDA_P2P_MED_BLOCKS * sizeof(uint32_t);

    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        bool ok =
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_small_in[i]),  small_bytes)      == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_large_in[i]),  large_bytes)      == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_large_red[i]), large_bytes)      == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_small_flag[i]),   small_flag_bytes) == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_large_flag1[i]),  large_flag_bytes) == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_large_flag2[i]),  large_flag_bytes) == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_graph_in[i]),     small_bytes)      == cudaSuccess &&
            ggml_cuda_p2p_alloc_uncached(reinterpret_cast<void **>(&p->p2p_graph_flag[i]),   graph_flag_bytes) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void **>(&p->p2p_dev_counter[i]), counter_bytes)                       == cudaSuccess &&
            cudaMemset(p->p2p_small_flag[i],  0, small_flag_bytes) == cudaSuccess &&
            cudaMemset(p->p2p_large_flag1[i], 0, large_flag_bytes) == cudaSuccess &&
            cudaMemset(p->p2p_large_flag2[i], 0, large_flag_bytes) == cudaSuccess &&
            cudaMemset(p->p2p_graph_flag[i],  0, graph_flag_bytes) == cudaSuccess &&
            cudaMemset(p->p2p_dev_counter[i], 0, counter_bytes)    == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    GGML_LOG_INFO("%s: initialized %zu-GPU direct P2P xGMI AllReduce (%.1f MB/GPU uncached staging, %s large RS+AG)\n",
                  __func__, n_devices, double(small_bytes + 2 * large_bytes) / (1024.0 * 1024.0),
                  p->bf16_threshold > 0 ? "BF16" : "FP32");
    return p;
}

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        if (p->is_p2p) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->p2p_small_in[i])    { CUDA_CHECK(cudaFree(p->p2p_small_in[i])); }
            if (p->p2p_large_in[i])    { CUDA_CHECK(cudaFree(p->p2p_large_in[i])); }
            if (p->p2p_large_red[i])   { CUDA_CHECK(cudaFree(p->p2p_large_red[i])); }
            if (p->p2p_small_flag[i])  { CUDA_CHECK(cudaFree(p->p2p_small_flag[i])); }
            if (p->p2p_large_flag1[i]) { CUDA_CHECK(cudaFree(p->p2p_large_flag1[i])); }
            if (p->p2p_large_flag2[i]) { CUDA_CHECK(cudaFree(p->p2p_large_flag2[i])); }
            if (p->p2p_graph_in[i])    { CUDA_CHECK(cudaFree(p->p2p_graph_in[i])); }
            if (p->p2p_graph_flag[i])  { CUDA_CHECK(cudaFree(p->p2p_graph_flag[i])); }
            if (p->p2p_dev_counter[i]) { CUDA_CHECK(cudaFree(p->p2p_dev_counter[i])); }
            continue;
        }
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

static bool ggml_cuda_ar_p2p_validate_row(ggml_tensor * const * row, int n, int64_t & out_ne) {
    if (row == nullptr || n <= 0 || row[0] == nullptr || row[0]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne = ggml_nelements(row[0]);
    out_ne = ne;
    if (ne < 0) {
        return false;
    }
    for (int r = 0; r < n; ++r) {
        const ggml_tensor * t = row[r];
        if (t == nullptr || t->type != GGML_TYPE_F32 || ggml_nelements(t) != ne) {
            return false;
        }
        if (ne > 0) {
            if (t->data == nullptr || !ggml_is_contiguously_allocated(t)) {
                return false;
            }
            if (((uintptr_t) t->data & 0xF) != 0 || (ggml_nbytes(t) & 0xF) != 0) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_cuda_ar_allreduce_p2p(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    const int n = p->n_devices;
    int64_t ne = 0;
    if (!ggml_cuda_ar_p2p_validate_row(tensors, n, ne)) {
        return false;
    }
    if (ne <= 0) {
        return true;
    }

    bool compute_flag[GGML_CUDA_P2P_MAX_RANKS] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    if ((size_t) ne <= GGML_CUDA_P2P_SMALL_ELEMS) {
        uint32_t token = ++p->p2p_small_token;
        if (token == 0) {
            token = ++p->p2p_small_token;
        }
        const int slot = (int)(token & (GGML_CUDA_P2P_SMALL_SLOTS - 1));
        ggml_cuda_p2p_ptrs ptrs{};
        for (int r = 0; r < n; ++r) {
            ptrs.in_stage[r] = p->p2p_small_in[r] + (size_t) slot * GGML_CUDA_P2P_SMALL_ELEMS;
            ptrs.flag1[r]    = p->p2p_small_flag[r] + (size_t) slot * GGML_CUDA_P2P_MED_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;
        }
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            cudaStream_t stream = cuda_ctx->stream();
            float * data = static_cast<float *>(tensors[i]->data);
            if (ne >= 4096) {
                const int nb = ggml_cuda_p2p_med_blocks(ne);
                const int nt = (ne >= 16384) ? 256 : 128;
                switch (n) {
                    case 2:
                        ggml_cuda_p2p_ar_med_f32_kernel<2><<<nb, nt, 0, stream>>>(data, ptrs, i, (int) ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 4:
                        ggml_cuda_p2p_ar_med_f32_kernel<4><<<nb, nt, 0, stream>>>(data, ptrs, i, (int) ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 8:
                        ggml_cuda_p2p_ar_med_f32_kernel<8><<<nb, nt, 0, stream>>>(data, ptrs, i, (int) ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    default:
                        return false;
                }
            } else {
                const int nt = (ne >= 2048) ? 512 : 256;
                switch (n) {
                    case 2:
                        ggml_cuda_p2p_ar_small_f32_kernel<2><<<1, nt, 0, stream>>>(data, ptrs, i, (int) ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 4:
                        ggml_cuda_p2p_ar_small_f32_kernel<4><<<1, nt, 0, stream>>>(data, ptrs, i, (int) ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 8:
                        ggml_cuda_p2p_ar_small_f32_kernel<8><<<1, nt, 0, stream>>>(data, ptrs, i, (int) ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    default:
                        return false;
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }

    const bool use_bf16 = p->bf16_threshold > 0 && (size_t) ne * sizeof(float) >= p->bf16_threshold;
    const size_t chunk_cap = use_bf16 ? GGML_CUDA_P2P_LARGE_ELEMS : (GGML_CUDA_P2P_LARGE_ELEMS / 2);
    for (int64_t off = 0; off < ne; off += (int64_t) chunk_cap) {
        const int64_t chunk_ne = std::min<int64_t>(chunk_cap, ne - off);
        uint32_t token = ++p->p2p_large_token;
        if (token == 0) {
            token = ++p->p2p_large_token;
        }
        const int slot = (int)(token & (GGML_CUDA_P2P_LARGE_SLOTS - 1));
        ggml_cuda_p2p_ptrs ptrs{};
        for (int r = 0; r < n; ++r) {
            ptrs.in_stage[r]  = p->p2p_large_in[r]  + (size_t) slot * GGML_CUDA_P2P_LARGE_ELEMS;
            ptrs.red_stage[r] = p->p2p_large_red[r] + (size_t) slot * GGML_CUDA_P2P_LARGE_ELEMS;
            ptrs.flag1[r]     = p->p2p_large_flag1[r] + (size_t) slot * GGML_CUDA_P2P_LARGE_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;
            ptrs.flag2[r]     = p->p2p_large_flag2[r] + (size_t) slot * GGML_CUDA_P2P_LARGE_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;
        }
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            cudaStream_t stream = cuda_ctx->stream();
            float * data = static_cast<float *>(tensors[i]->data) + off;
            if (use_bf16) {
                switch (n) {
                    case 2:
                        ggml_cuda_p2p_ar_large_rsag_bf16_kernel<2><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ptrs, i, (int) chunk_ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 4:
                        ggml_cuda_p2p_ar_large_rsag_bf16_kernel<4><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ptrs, i, (int) chunk_ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 8:
                        ggml_cuda_p2p_ar_large_rsag_bf16_kernel<8><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ptrs, i, (int) chunk_ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    default:
                        return false;
                }
            } else {
                switch (n) {
                    case 2:
                        ggml_cuda_p2p_ar_large_rsag_f32_kernel<2><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ptrs, i, (int) chunk_ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 4:
                        ggml_cuda_p2p_ar_large_rsag_f32_kernel<4><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ptrs, i, (int) chunk_ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    case 8:
                        ggml_cuda_p2p_ar_large_rsag_f32_kernel<8><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ptrs, i, (int) chunk_ne, compute_flag[i] ? 1 : 0, token);
                        break;
                    default:
                        return false;
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
}

bool ggml_cuda_ar_p2p_prepare_batch(
        ggml_cuda_ar_pipeline * p,
        ggml_tensor          ** tensors_flat,
        size_t                  n_ar) {
    if (p == nullptr || !p->is_p2p) {
        return false;
    }
    const int n = p->n_devices;
    if (n != 2 && n != 4 && n != 8) {
        return false;
    }

    // Validate all AR boundaries up-front before advancing any tokens.
    for (size_t a = 0; a < n_ar; ++a) {
        ggml_tensor ** row = tensors_flat + a * (size_t) n;
        int64_t ne = 0;
        if (!ggml_cuda_ar_p2p_validate_row(row, n, ne)) {
            return false;
        }
    }

    p->p2p_batch_ops.clear();
    p->p2p_batch_chunks.clear();
    p->p2p_batch_ops.reserve(n_ar);

    for (size_t a = 0; a < n_ar; ++a) {
        ggml_tensor * t0 = tensors_flat[a * (size_t) n];
        const int64_t ne = ggml_nelements(t0);
        if (ne <= 0) {
            p->p2p_batch_ops.push_back({ true, false, 0, 0, 0 });
            continue;
        }
        const size_t chunk_start = p->p2p_batch_chunks.size();
        if ((size_t) ne <= GGML_CUDA_P2P_SMALL_ELEMS) {
            uint32_t token = ++p->p2p_small_token;
            if (token == 0) {
                token = ++p->p2p_small_token;
            }
            const int slot = (int)(token & (GGML_CUDA_P2P_SMALL_SLOTS - 1));
            ggml_cuda_p2p_ptrs ptrs{};
            for (int r = 0; r < n; ++r) {
                ptrs.in_stage[r] = p->p2p_small_in[r] + (size_t) slot * GGML_CUDA_P2P_SMALL_ELEMS;
                ptrs.flag1[r]    = p->p2p_small_flag[r] + (size_t) slot * GGML_CUDA_P2P_MED_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;
            }
            p->p2p_batch_chunks.push_back({ 0, ne, token, ptrs });
            p->p2p_batch_ops.push_back({ true, false, ne, chunk_start, 1 });
        } else {
            const bool use_bf16 = p->bf16_threshold > 0 && (size_t) ne * sizeof(float) >= p->bf16_threshold;
            const size_t chunk_cap = use_bf16 ? GGML_CUDA_P2P_LARGE_ELEMS : (GGML_CUDA_P2P_LARGE_ELEMS / 2);
            size_t n_chunks = 0;
            for (int64_t off = 0; off < ne; off += (int64_t) chunk_cap) {
                const int64_t chunk_ne = std::min<int64_t>(chunk_cap, ne - off);
                uint32_t token = ++p->p2p_large_token;
                if (token == 0) {
                    token = ++p->p2p_large_token;
                }
                const int slot = (int)(token & (GGML_CUDA_P2P_LARGE_SLOTS - 1));
                ggml_cuda_p2p_ptrs ptrs{};
                for (int r = 0; r < n; ++r) {
                    ptrs.in_stage[r]  = p->p2p_large_in[r]  + (size_t) slot * GGML_CUDA_P2P_LARGE_ELEMS;
                    ptrs.red_stage[r] = p->p2p_large_red[r] + (size_t) slot * GGML_CUDA_P2P_LARGE_ELEMS;
                    ptrs.flag1[r]     = p->p2p_large_flag1[r] + (size_t) slot * GGML_CUDA_P2P_LARGE_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;
                    ptrs.flag2[r]     = p->p2p_large_flag2[r] + (size_t) slot * GGML_CUDA_P2P_LARGE_BLOCKS * GGML_CUDA_P2P_FLAG_STRIDE;
                }
                p->p2p_batch_chunks.push_back({ off, chunk_ne, token, ptrs });
                n_chunks++;
            }
            p->p2p_batch_ops.push_back({ false, use_bf16, ne, chunk_start, n_chunks });
        }
    }
    return true;
}

bool ggml_cuda_ar_p2p_launch_rank(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t          backend,
        int                     rank,
        size_t                  ar_idx,
        ggml_tensor           * tensor) {
    const auto & op = p->p2p_batch_ops[ar_idx];
    if (op.ne <= 0) {
        return true;
    }

    const int n = p->n_devices;
    ggml_cuda_set_device(p->devices[rank]);
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    cudaStream_t stream = cuda_ctx->stream();
    const int my_active = (tensor->flags & GGML_TENSOR_FLAG_COMPUTE) ? 1 : 0;
    float * base_data = static_cast<float *>(tensor->data);

    if (op.is_small) {
        const auto & ch = p->p2p_batch_chunks[op.chunk_start];
        if (ch.chunk_ne >= 4096) {
            const int nb = ggml_cuda_p2p_med_blocks(ch.chunk_ne);
            const int nt = (ch.chunk_ne >= 16384) ? 256 : 128;
            switch (n) {
                case 2:
                    ggml_cuda_p2p_ar_med_f32_kernel<2><<<nb, nt, 0, stream>>>(base_data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 4:
                    ggml_cuda_p2p_ar_med_f32_kernel<4><<<nb, nt, 0, stream>>>(base_data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 8:
                    ggml_cuda_p2p_ar_med_f32_kernel<8><<<nb, nt, 0, stream>>>(base_data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                default:
                    return false;
            }
        } else {
            const int nt = (ch.chunk_ne >= 2048) ? 512 : 256;
            switch (n) {
                case 2:
                    ggml_cuda_p2p_ar_small_f32_kernel<2><<<1, nt, 0, stream>>>(base_data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 4:
                    ggml_cuda_p2p_ar_small_f32_kernel<4><<<1, nt, 0, stream>>>(base_data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 8:
                    ggml_cuda_p2p_ar_small_f32_kernel<8><<<1, nt, 0, stream>>>(base_data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                default:
                    return false;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    for (size_t c = 0; c < op.n_chunks; ++c) {
        const auto & ch = p->p2p_batch_chunks[op.chunk_start + c];
        float * data = base_data + ch.off;
        if (op.use_bf16) {
            switch (n) {
                case 2:
                    ggml_cuda_p2p_ar_large_rsag_bf16_kernel<2><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 4:
                    ggml_cuda_p2p_ar_large_rsag_bf16_kernel<4><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 8:
                    ggml_cuda_p2p_ar_large_rsag_bf16_kernel<8><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                default:
                    return false;
            }
        } else {
            switch (n) {
                case 2:
                    ggml_cuda_p2p_ar_large_rsag_f32_kernel<2><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 4:
                    ggml_cuda_p2p_ar_large_rsag_f32_kernel<4><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                case 8:
                    ggml_cuda_p2p_ar_large_rsag_f32_kernel<8><<<GGML_CUDA_P2P_LARGE_BLOCKS, 256, 0, stream>>>(data, ch.ptrs, rank, (int) ch.chunk_ne, my_active, ch.token);
                    break;
                default:
                    return false;
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

bool ggml_cuda_ar_is_p2p(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->is_p2p;
}

bool ggml_cuda_ar_p2p_launch_graph_node(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t          backend,
        int                     rank,
        size_t                  ar_idx,
        ggml_tensor           * tensor) {
    if (p == nullptr || !p->is_p2p || tensor == nullptr || tensor->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne = ggml_nelements(tensor);
    if (ne <= 0) {
        return true;
    }
    if ((size_t) ne > GGML_CUDA_P2P_SMALL_ELEMS) {
        return false;
    }
    if (tensor->data == nullptr || !ggml_is_contiguously_allocated(tensor) ||
            (((uintptr_t) tensor->data & 0xF) != 0) || ((ggml_nbytes(tensor) & 0xF) != 0)) {
        return false;
    }
    (void) ar_idx;
    const int n = p->n_devices;
    ggml_cuda_p2p_ptrs ptrs{};
    for (int r = 0; r < n; ++r) {
        ptrs.in_stage[r] = p->p2p_graph_in[r];
        ptrs.flag1[r]    = p->p2p_graph_flag[r];
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    cudaStream_t stream = cuda_ctx->stream();
    const int my_active = (tensor->flags & GGML_TENSOR_FLAG_COMPUTE) ? 1 : 0;
    float * data = static_cast<float *>(tensor->data);
    if (ne >= 4096) {
        const int nb = ggml_cuda_p2p_med_blocks(ne);
        const int nt = (ne >= 16384) ? 256 : 128;
        switch (n) {
            case 2:
                ggml_cuda_p2p_ar_med_f32_graph_kernel<2><<<nb, nt, 0, stream>>>(data, ptrs, p->p2p_dev_counter[rank], rank, (int) ne, my_active);
                break;
            case 4:
                ggml_cuda_p2p_ar_med_f32_graph_kernel<4><<<nb, nt, 0, stream>>>(data, ptrs, p->p2p_dev_counter[rank], rank, (int) ne, my_active);
                break;
            case 8:
                ggml_cuda_p2p_ar_med_f32_graph_kernel<8><<<nb, nt, 0, stream>>>(data, ptrs, p->p2p_dev_counter[rank], rank, (int) ne, my_active);
                break;
            default:
                return false;
        }
    } else {
        const int nt = (ne >= 2048) ? 512 : 256;
        switch (n) {
            case 2:
                ggml_cuda_p2p_ar_small_f32_graph_kernel<2><<<1, nt, 0, stream>>>(data, ptrs, p->p2p_dev_counter[rank], rank, (int) ne, my_active);
                break;
            case 4:
                ggml_cuda_p2p_ar_small_f32_graph_kernel<4><<<1, nt, 0, stream>>>(data, ptrs, p->p2p_dev_counter[rank], rank, (int) ne, my_active);
                break;
            case 8:
                ggml_cuda_p2p_ar_small_f32_graph_kernel<8><<<1, nt, 0, stream>>>(data, ptrs, p->p2p_dev_counter[rank], rank, (int) ne, my_active);
                break;
            default:
                return false;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    if (p->is_p2p) {
        return ggml_cuda_ar_allreduce_p2p(p, backends, tensors);
    }

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init_p2p(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_p2p_prepare_batch(ggml_cuda_ar_pipeline *, ggml_tensor **, size_t) {
    return false;
}
bool ggml_cuda_ar_p2p_launch_rank(ggml_cuda_ar_pipeline *, ggml_backend_t, int, size_t, ggml_tensor *) {
    return false;
}
bool ggml_cuda_ar_is_p2p(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_p2p_launch_graph_node(ggml_cuda_ar_pipeline *, ggml_backend_t, int, size_t, ggml_tensor *) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
