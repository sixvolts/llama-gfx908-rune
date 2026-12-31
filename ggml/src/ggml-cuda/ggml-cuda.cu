#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mm-thin-f16.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-q8.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/hc-fused.cuh"
#include "ggml-cuda/gdn-gate.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/kpool-compress.cuh"
#include "ggml-cuda/fuse-dense.cuh"
#include "ggml-cuda/fuse-dense-ops.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/sparse-attn.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

// GGML_CUDA_ALLOC_LOG=1 (diagnostics): every device/pinned allocation and free with its address range
static thread_local const ggml_tensor * ggml_cuda_alloc_log_op = nullptr;   // op being computed (diagnostics)
static void ggml_cuda_alloc_log(const char * what, int device, const void * ptr, size_t size) {
    static const bool on = getenv("GGML_CUDA_ALLOC_LOG") && atoi(getenv("GGML_CUDA_ALLOC_LOG")) != 0;
    if (on) {
        const ggml_tensor * t = ggml_cuda_alloc_log_op;
        if (t) {
            const ggml_tensor * s0 = t->src[0];
            const ggml_tensor * s1 = t->src[1];
            GGML_LOG_WARN("[alloc] %-10s dev%d %p - %p (%zu) op %s %s [%lld,%lld,%lld,%lld] src0 %s %s [%lld,%lld,%lld,%lld] src1 %s [%lld,%lld,%lld,%lld]\n",
                what, device, ptr, (const char *) ptr + size, size, t->name, ggml_op_desc(t),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                s0 ? s0->name : "-", s0 ? ggml_type_name(s0->type) : "-",
                s0 ? (long long) s0->ne[0] : 0, s0 ? (long long) s0->ne[1] : 0, s0 ? (long long) s0->ne[2] : 0, s0 ? (long long) s0->ne[3] : 0,
                s1 ? s1->name : "-", s1 ? (long long) s1->ne[0] : 0, s1 ? (long long) s1->ne[1] : 0, s1 ? (long long) s1->ne[2] : 0, s1 ? (long long) s1->ne[3] : 0);
        } else {
            GGML_LOG_WARN("[alloc] %-10s dev%d %p - %p (%zu) op -\n", what, device, ptr, (const char *) ptr + size, size);
        }
    }
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    if (err == cudaSuccess) {
        ggml_cuda_alloc_log("dev_malloc", device, *ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;

    return archNum;
}
#endif // defined(GGML_USE_HIP)

// Which device pairs may use direct peer access / hipMemcpyPeerAsync. On rune the MI100s form two XGMI islands
// (0,2,3,4 and 5,7,8,9) plus two PCIe-only GPUs (1, 6): sustained peer traffic between the islands (PCIe, through the
// PLX switches) once collapsed an island's fabric (uncorrectable ATHUB/XGMI errors, GPU reset), and between a PCIe-only
// GPU and anything else hipMemcpyPeerAsync faults; the runtime's peer query is not a guard to rely on. So on HIP a pair
// is a peer only when the runtime agrees AND the GPUs share a direct XGMI link; every other cross-device copy goes
// through the pinned host-staged path (ggml_cuda_cpy_host_staged) or ggml's host fallback.
// GGML_CUDA_PEER_POLICY: xgmi (HIP default), query (trust cudaDeviceCanAccessPeer alone; CUDA default), none (never).
static bool ggml_cuda_can_access_peer(const int dev, const int dev_other) {
    enum { PEER_QUERY, PEER_XGMI, PEER_NONE };
    static const int policy = [] {
        const char * e = getenv("GGML_CUDA_PEER_POLICY");
#if defined(GGML_USE_HIP)
        int p = PEER_XGMI;
#else
        int p = PEER_QUERY;
#endif // defined(GGML_USE_HIP)
        if (e) {
            if (strcmp(e, "query") == 0) {
                p = PEER_QUERY;
            } else if (strcmp(e, "none") == 0) {
                p = PEER_NONE;
            } else if (strcmp(e, "xgmi") == 0) {
                p = PEER_XGMI;
            } else {
                GGML_LOG_WARN("%s: unknown GGML_CUDA_PEER_POLICY=%s, keeping the default\n", __func__, e);
            }
        }
        return p;
    }();
    static std::mutex mtx;
    static int cache[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};   // 0 unknown, 1 yes, 2 no
    if (dev == dev_other) {
        return true;
    }
    std::lock_guard<std::mutex> lock(mtx);
    int & c = cache[dev][dev_other];
    if (c == 0) {
        int can = 0;
        if (policy != PEER_NONE) {
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, dev, dev_other));
        }
#if defined(GGML_USE_HIP)
        if (can && policy == PEER_XGMI) {
            uint32_t link_type = 0;
            uint32_t hops      = 0;
            if (hipExtGetLinkTypeAndHopCount(dev, dev_other, &link_type, &hops) != hipSuccess) {
                (void) hipGetLastError();
                link_type = 0;
            }
            const bool xgmi = link_type == 4 /* HSA_AMD_LINK_INFO_TYPE_XGMI (hsa_ext_amd.h) */ && hops == 1;
            if (!xgmi) {
                can = 0;   // the runtime says yes, but there is no direct XGMI link (logged below)
            }
        }
#endif // defined(GGML_USE_HIP)
        if (!can) {
            GGML_LOG_WARN("%s: devices %d -> %d: no peer copies (policy %s), staged through host memory\n", __func__, dev, dev_other,
                policy == PEER_NONE ? "none" : policy == PEER_XGMI ? "xgmi" : "query");
        }
        c = can ? 1 : 2;
    }
    return c == 1;
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                if (ggml_cuda_can_access_peer(id, id_other)) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                epoch++;
                free_epoch++;
                ggml_cuda_alloc_log("pool_clear", device, b.ptr, b.size);
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        epoch++;
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_WARN(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        epoch++;
        free_epoch++;
        ggml_cuda_alloc_log("pool_free", device, ptr, size);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            epoch++;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        if (!ggml_cuda_can_access_peer(id_physical, physical_device)) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (hc_mix_scratch != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(hc_mix_scratch));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        ggml_cuda_alloc_log("buf_free", device, dev_ptr, 0);
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

// Persistent F16 weight side-cache for rocBLAS Q8_0 prefill GEMMs (Wave 3B).
// Model Q8_0 weights are immutable; caching their exact dequantize_block_q8_0_f16 output eliminates
// repeated full-weight dequantization on every prompt ubatch while remaining 100% bit-exact.
// Off switch: GGML_CUDA_F16_WEIGHT_CACHE=0.
struct ggml_cuda_f16_weight_key {
    const void * src_ptr;
    int64_t      nelements;
    ggml_type    src_type;

    bool operator<(const ggml_cuda_f16_weight_key & o) const {
        if (src_ptr != o.src_ptr) return src_ptr < o.src_ptr;
        if (nelements != o.nelements) return nelements < o.nelements;
        return src_type < o.src_type;
    }
};

struct ggml_cuda_f16_weight_entry {
    half * ptr;
    size_t nbytes;
    size_t src_nbytes;
};

struct ggml_cuda_f16_weight_cache_dev {
    std::mutex mutex;
    std::atomic<bool> has_entries{false};
    std::atomic<int> in_flight_populate{0};
    std::atomic<uint64_t> evict_epoch{0};
    uint64_t invalidate_gen = 0;
    size_t used_bytes = 0;
    std::map<ggml_cuda_f16_weight_key, ggml_cuda_f16_weight_entry> entries;
    std::vector<half *> deferred_free;
};

static ggml_cuda_f16_weight_cache_dev * ggml_cuda_f16_weight_cache() {
    static auto * cache = new ggml_cuda_f16_weight_cache_dev[GGML_CUDA_MAX_DEVICES];
    return cache;
}

static uint64_t ggml_cuda_f16_weight_cache_evict_epoch(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    return ggml_cuda_f16_weight_cache()[device].evict_epoch.load(std::memory_order_acquire);
}

static void ggml_cuda_f16_weight_cache_evict_range(int device, const void * base, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || base == nullptr || size == 0) {
        return;
    }
    auto & dev = ggml_cuda_f16_weight_cache()[device];
    // Load in_flight_populate BEFORE has_entries so a populate that stores has_entries=true
    // and then decrements in_flight_populate to 0 cannot slip past both acquire loads.
    if (dev.in_flight_populate.load(std::memory_order_acquire) == 0 &&
        !dev.has_entries.load(std::memory_order_acquire)) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::vector<half *> to_free;
    {
        std::lock_guard<std::mutex> lock(dev.mutex);
        if (!dev.deferred_free.empty()) {
            to_free.swap(dev.deferred_free);
        }
        bool evicted_any = false;
        for (auto it = dev.entries.begin(); it != dev.entries.end(); ) {
            const uintptr_t p = (uintptr_t) it->first.src_ptr;
            if (p < hi && p + it->second.src_nbytes > lo) {
                to_free.push_back(it->second.ptr);
                dev.used_bytes -= it->second.nbytes;
                it = dev.entries.erase(it);
                evicted_any = true;
            } else {
                ++it;
            }
        }
        if (dev.entries.empty()) {
            dev.has_entries.store(false, std::memory_order_release);
        }
        if (evicted_any || dev.in_flight_populate.load(std::memory_order_relaxed) > 0) {
            dev.invalidate_gen++;
        }
        if (evicted_any) {
            dev.evict_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    if (!to_free.empty()) {
        int prev_dev = -1;
        (void) cudaGetDevice(&prev_dev);
        ggml_cuda_set_device(device);
        // Ensure no in-flight stream or captured graph launch is still reading the evicted F16 buffer.
        const cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err == cudaSuccess) {
            for (half * p : to_free) {
                (void) cudaFree(p);
            }
        } else {
            // Do not free buffers while stream capture or device error prevented full stream drain;
            // retain pointers for reclamation on the next clean eviction.
            GGML_LOG_WARN("%s: cudaDeviceSynchronize failed on dev%d (%d); deferring free of %zu cached F16 buffer(s)\n",
                __func__, device, (int) sync_err, to_free.size());
            (void) cudaGetLastError();
            std::lock_guard<std::mutex> lock(dev.mutex);
            dev.deferred_free.insert(dev.deferred_free.end(), to_free.begin(), to_free.end());
            dev.has_entries.store(true, std::memory_order_release);
        }
        if (prev_dev >= 0 && prev_dev != device) {
            ggml_cuda_set_device(prev_dev);
        }
    }
}

static const half * ggml_cuda_f16_weight_cache_lookup_or_populate(
        int device,
        const ggml_tensor * src0,
        to_fp16_cuda_t convert_func,
        cudaStream_t main_stream) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_F16_WEIGHT_CACHE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src0->data == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = src0->buffer ? src0->buffer : (src0->view_src ? src0->view_src->buffer : nullptr);
    if (buf == nullptr || ggml_backend_buffer_get_usage(buf) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return nullptr;
    }

    const int64_t ne = ggml_nelements(src0);
    if (ne <= 0) {
        return nullptr;
    }
    const size_t f16_bytes = (size_t) ne * sizeof(half);

    static const size_t max_tensor_bytes = [] {
        const char * e = getenv("GGML_CUDA_F16_WEIGHT_CACHE_MAX_TENSOR_MB");
        const size_t mb = e ? (size_t) std::max(0, atoi(e)) : 128u;
        return mb * 1024u * 1024u;
    }();
    static const size_t max_dev_bytes = [] {
        const char * e = getenv("GGML_CUDA_F16_WEIGHT_CACHE_MB");
        const size_t mb = e ? (size_t) std::max(0, atoi(e)) : 1024u;
        return mb * 1024u * 1024u;
    }();
    static const size_t reserve_bytes = [] {
        const char * e = getenv("GGML_CUDA_F16_WEIGHT_CACHE_RESERVE_MB");
        const size_t mb = e ? (size_t) std::max(0, atoi(e)) : 1536u;
        return mb * 1024u * 1024u;
    }();

    if (f16_bytes > max_tensor_bytes || f16_bytes > max_dev_bytes) {
        return nullptr;
    }

    const ggml_cuda_f16_weight_key key{ src0->data, ne, src0->type };
    auto & dev = ggml_cuda_f16_weight_cache()[device];

    uint64_t gen0 = 0;
    {
        std::lock_guard<std::mutex> lock(dev.mutex);
        auto it = dev.entries.find(key);
        if (it != dev.entries.end()) {
            return it->second.ptr;
        }
        if (dev.used_bytes + f16_bytes > max_dev_bytes) {
            return nullptr;
        }
        gen0 = dev.invalidate_gen;
        dev.in_flight_populate.fetch_add(1, std::memory_order_acq_rel);
    }
    struct populate_guard {
        std::atomic<int> & cnt;
        ~populate_guard() { cnt.fetch_sub(1, std::memory_order_acq_rel); }
    } guard{ dev.in_flight_populate };

    // Never allocate during HIP/CUDA stream capture (the warmup call runs eagerly and populates the cache).
#ifdef GGML_USE_HIP
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(main_stream, &cap_status) != hipSuccess || cap_status != hipStreamCaptureStatusNone) {
        return nullptr;
    }
#else
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(main_stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
#endif

    size_t mem_free = 0, mem_total = 0;
    if (cudaMemGetInfo(&mem_free, &mem_total) != cudaSuccess || mem_free < f16_bytes + reserve_bytes) {
        (void) cudaGetLastError();
        return nullptr;
    }

    void * raw_ptr = nullptr;
    if (cudaMalloc(&raw_ptr, f16_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    half * f16_ptr = (half *) raw_ptr;

    // Dequantize on main_stream and synchronize it so any prior async writes to src0 on main_stream
    // are strictly ordered before populate, and the cached F16 buffer is immediately visible to all streams.
    convert_func(src0->data, f16_ptr, ne, main_stream);
    CUDA_CHECK(cudaStreamSynchronize(main_stream));

    half * free_after_unlock = nullptr;
    const half * ret_ptr = f16_ptr;
    {
        std::lock_guard<std::mutex> lock(dev.mutex);
        if (dev.invalidate_gen != gen0) {
            // A concurrent eviction occurred while populating; discard potentially stale/torn F16 data.
            free_after_unlock = f16_ptr;
            ret_ptr = nullptr;
        } else {
            auto it = dev.entries.find(key);
            if (it != dev.entries.end()) {
                free_after_unlock = f16_ptr;
                ret_ptr = it->second.ptr;
            } else if (dev.used_bytes + f16_bytes > max_dev_bytes) {
                free_after_unlock = f16_ptr;
                ret_ptr = nullptr;
            } else {
                dev.entries.emplace(key, ggml_cuda_f16_weight_entry{ f16_ptr, f16_bytes, ggml_nbytes(src0) });
                dev.used_bytes += f16_bytes;
                dev.has_entries.store(true, std::memory_order_release);
            }
        }
    }
    if (free_after_unlock != nullptr) {
        (void) cudaFree(free_after_unlock);
    }
    return ret_ptr;
}

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_f16_weight_cache_evict_range(ctx->device, ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static bool ggml_cuda_d2h_kernel_copy(int device, cudaStream_t stream, void * host, const void * dev, size_t nbytes);
static bool ggml_cuda_h2d_kernel_copy(int device, cudaStream_t stream, void * dev, const void * host, size_t nbytes);

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_cuda_f16_weight_cache_evict_range(ctx->device, (const char *) tensor->data + offset, size);

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    ggml_cuda_f16_weight_cache_evict_range(ctx->device, (const char *) tensor->data + offset, size);

    ggml_cuda_set_device(ctx->device);
    if (!ggml_cuda_h2d_kernel_copy(ctx->device, cudaStreamPerThread, (char *) tensor->data + offset, data, size)) {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (!ggml_cuda_d2h_kernel_copy(ctx->device, cudaStreamPerThread, data, (const char *) tensor->data + offset, size)) {
        CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
    if (n_copies > 0) {
        ggml_cuda_f16_weight_cache_evict_range(ctx->device, (const char *) tensor->data + offset, (n_copies - 1) * stride_tensor + size);
    }

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        ggml_cuda_f16_weight_cache_evict_range(dst_ctx->device, dst->data, ggml_nbytes(src));
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        ggml_cuda_set_device(src_ctx->device);   // the copy runs on the owning device's stream, not the current one
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            if (!ggml_cuda_can_access_peer(src_physical, dst_physical)) {
                return false;   // ggml_backend_tensor_copy falls back to a copy through host memory
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_f16_weight_cache_evict_range(ctx->device, ctx->dev_ptr, buffer->size);

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_cuda_alloc_log("host_free", -1, buffer->context, buffer->size);
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_cuda_alloc_log("host_malloc", -1, ptr, size);
    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // Diagnostics: GGML_CUDA_DUMP_MM=1 logs every GEMM routed to cuBLAS/rocBLAS (type, K, M rows, N cols, batch).
    {
        static const bool dump = getenv("GGML_CUDA_DUMP_MM") != nullptr;
        if (dump) {
            fprintf(stderr, "[mm cublas] %s%s K=%lld M=%lld N=%lld ne02=%lld ne12=%lld src0=%s\n", ggml_type_name(src0->type), ggml_is_quantized(src0->type) ? "->f16" : "",
                (long long) src0->ne[0], (long long) src0->ne[1], (long long) src1->ne[1], (long long) src0->ne[2], (long long) src1->ne[2], src0->name);
        }
    }
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            const cuda_t * cached_ptr = nullptr;
            if constexpr (compute_type == GGML_TYPE_F16) {
                cached_ptr = (const cuda_t *) ggml_cuda_f16_weight_cache_lookup_or_populate(
                    ctx.device, src0, convert_func, main_stream);
            }
            if (cached_ptr != nullptr) {
                src0_ptr = cached_ptr;
            } else {
                src0_alloc.alloc(ggml_nelements(src0));
                convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
                src0_ptr = src0_alloc.get();
            }
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            src0_alloc.alloc(ggml_nelements(src0));
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
            src0_ptr = src0_alloc.get();
        }
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// fuse-moe C: dense Q8_0 gate + up + SWIGLU_CLAMP at 2..8 columns (shared expert) as one mmvq_q8_0_v2 launch
static bool ggml_cuda_fuse_moe_c_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    return up->op == GGML_OP_MUL_MAT && gate->op == GGML_OP_MUL_MAT && src0->type == GGML_TYPE_Q8_0 &&
        gate->src[0]->type == GGML_TYPE_Q8_0 && gate->src[1] == src1 && src1->type == GGML_TYPE_F32 &&
        up->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
        ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP && ggml_get_op_params_i32(glu, 1) == 0 &&
        glu->src[0] == gate && glu->src[1] == up &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 && !src0->view_src &&
        ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_are_same_shape(src0, gate->src[0]) && ggml_are_same_stride(src0, gate->src[0]) &&
        ggml_cuda_mmvq_q8_v2_glu_supported(src0->ne[0], up->ne[1]) &&
        // only where ggml_cuda_mul_mat would run the two GEMVs on mmvq (CDNA1 Q8_0: up to 6 columns, then MMQ)
        ggml_cuda_should_use_mmvq(src0->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc, up->ne[1]);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // Diagnostics: GGML_CUDA_DUMP_MM_ALL=1 logs every dense MUL_MAT with the path it takes (type K M N batch path name).
    static const bool dump_all = getenv("GGML_CUDA_DUMP_MM_ALL") != nullptr;
    auto mm_path = [&](const char * path) {
        if (dump_all) {
            fprintf(stderr, "[mm path] %s K=%lld M=%lld N=%lld ne02=%lld ne12=%lld %s %s\n", ggml_type_name(src0->type),
                (long long) ne00, (long long) ne01, (long long) ne11, (long long) ne02, (long long) ne12, path, src0->name);
        }
    };

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        mm_path("cublas-badpad");
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        mm_path("mmvf");
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        mm_path("mmvf-T");
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    // gfx908: thin F32 projections (M <= GGML_MMVF_SMALL_M rows, default 64) at prefill go through the F32 vector kernel
    // with swapped roles instead of rocBLAS SGEMM (0.3 TFLOPS for M=4/48 at N=512). 0 disables.
    {
        static const int64_t small_m = [] { const char * e = getenv("GGML_MMVF_SMALL_M"); return e ? atoll(e) : 64; }();
        if (small_m > 0 && GGML_CUDA_CC_IS_CDNA1(cc) && src0->type == GGML_TYPE_F32 && ne01 <= small_m && ne01 > 1
                && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1 && ne00 % 64 == 0
                && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            mm_path("mmvf-small-m");
            ggml_cuda_mul_mat_vec_f_small_m(ctx, src0, src1, dst);
            return;
        }
    }
    // gfx908 prefill: thin F32 x F32 projections (e.g. MoE router ffn_gate_inp [4096, 288] x [4096, 512]) on
    // v_mfma_f32_16x16x4f32 (pure FP32; avoids rocBLAS SGEMM 20/120 CU under-occupancy). GGML_CUDA_F32_MFMA_ROUTER=0 disables.
    if (ggml_cuda_mm_thin_f32_supported(src0, src1, dst, cc)) {
        mm_path("thin-f32");
        ggml_cuda_mm_thin_f32(ctx, src0, src1, dst);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        mm_path("mmf");
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        mm_path("mmvq");
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        mm_path("mmq");
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    // gfx908 prefill: thin Q8_0 projections (M <= 512) and short-K ones (K <= 128) on f16 MFMA with the rocBLAS path's
    // f16 inputs (same dequant/convert rounding) and f32 accumulation, without the separate dequant/convert passes
    // (mm-thin-f16.cu; tolerance class: summation order only). GGML_CUDA_MM_THIN_F16=0 restores rocBLAS.
    if (ggml_cuda_mm_thin_f16_supported(src0, src1, dst, cc)) {
        mm_path("thin-f16");
        ggml_cuda_mm_thin_f16(ctx, src0, src1, dst);
        return;
    }
    // gfx908: rocBLAS/Tensile picks a 64x32 macro-tile for the tall Q8_0 projections at prefill (K=2560, M>=6144,
    // N=512: ~28 TFLOPS) while MMQ (int8 MFMA) runs them 1.5x faster; small-K and small-M shapes stay on rocBLAS
    // (measured). Numerics: MMQ quantizes the activations to Q8_1 blocks (as the decode mmvq path already does).
    // GGML_MMQ_DENSE_MIN_M=<rows> sets the threshold (0 disables).
    {
        static const int64_t min_m = [] { const char * e = getenv("GGML_MMQ_DENSE_MIN_M"); return e ? atoll(e) : 6144; }();
        // thin Q8_0 projections (M <= GGML_MMQ_DENSE_THIN_M; OPT-IN, default 0 = off) can also go to MMQ at prefill:
        // rocBLAS pays a per-call Q8_0->f16 weight dequant + f32->f16 activation convert and runs M=24..512 tiles at 1-8
        // TFLOPS (GLM-5.3: hc_*_fn M=24, ssm_f_a/g_a M=128, ssm_beta M=64, indexer k / compressor gate M=128, kv_a M=512).
        // Off by default (gemm review): MMQ quantizes the activations to q8_1, which is 200-1000x the rocBLAS path's
        // error vs a double reference (NMSE 1.4e-5 vs 6.7e-8 uniform, 7.6e-5 vs 7.6e-8 heavy-tailed) and costs +0.006
        // mean KLD at 8k (0.0131 vs 0.0069) for ~1.7% of trunk GPU time; GGML_MMQ_DENSE_THIN_M=1024 re-enables it.
        static const int64_t thin_m = [] { const char * e = getenv("GGML_MMQ_DENSE_THIN_M"); return e ? atoll(e) : 0; }();
        if (GGML_CUDA_CC_IS_CDNA1(cc) && src0->type == GGML_TYPE_Q8_0 && ne11 > 128
                && ggml_get_op_params_i32(dst, 0) != GGML_PREC_F32
                && ((min_m > 0 && ne01 >= min_m) || (thin_m > 0 && ne01 <= thin_m))
                && ne00 % 256 == 0 && ne02 == 1 && ne03 == 1 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
            mm_path("mmq-dense-rule");
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
            return;
        }
    }
    mm_path("cublas");
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    struct alloc_log_scope {   // diagnostics: the op being computed, cleared on every exit path
        alloc_log_scope(const ggml_tensor * t) { ggml_cuda_alloc_log_op = t; }
        ~alloc_log_scope() { ggml_cuda_alloc_log_op = nullptr; }
    } alloc_log_scope_(dst);

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_MIX:
            ggml_cuda_op_dsv4_hc_mix(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_SPARSE_ATTN:
            ggml_cuda_sparse_attn(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    ggml_cuda_f16_weight_cache_evict_range(cuda_ctx->device, (const char *) tensor->data + offset, size);

    if (!ggml_cuda_h2d_kernel_copy(cuda_ctx->device, cuda_ctx->stream(), (char *) tensor->data + offset, data, size)) {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    }
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (!ggml_cuda_d2h_kernel_copy(cuda_ctx->device, cuda_ctx->stream(), data, (const char *) tensor->data + offset, size)) {
        CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
    }
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");
    if (n_copies > 0) {
        ggml_cuda_f16_weight_cache_evict_range(cuda_ctx->device, (const char *) tensor->data + offset, (n_copies - 1) * stride_tensor + size);
    }

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

// GGML_CUDA_SPLIT_TIMING=<path> (diagnostics, rune prefill pipeline): GPU time of every graph compute and staged-ring
// push / pull, from timing events around them on the device's stream. An entry is written when its slot is reused
// (lag <= K entries per device): "t_host_us dev kind n busy_us gap_after_us", kind 0 = graph compute (n = nodes),
// 1 = ring push (n = bytes), 2 = ring pull (n = bytes; starts after the cross-device wait); gap_after = stream time from
// the entry's end to the next entry's start on that device (idle, waits, or untimed work such as peer blits / output
// copies), -1 if unknown. Off: one static check per call.
struct ggml_cuda_split_timing {
    static constexpr int K = 128;
    struct entry { cudaEvent_t s = nullptr, e = nullptr; int64_t t_us = 0, n = 0; int kind = 0; bool used = false; };
    entry      ent[GGML_CUDA_MAX_DEVICES][K];
    int        next[GGML_CUDA_MAX_DEVICES] = {};
    FILE *     f = nullptr;
    std::mutex mtx;
};
static ggml_cuda_split_timing * g_split_timing = nullptr;
static void ggml_cuda_split_timing_flush() {
    ggml_cuda_split_timing * st = g_split_timing;
    if (!st || !st->f) {
        return;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    constexpr int K = ggml_cuda_split_timing::K;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        for (int off = 0; off < K; ++off) {
            const int j = (st->next[d] + off) % K;
            auto & en = st->ent[d][j];
            if (!en.used) {
                continue;
            }
            float busy = -1.0f, gap = -1.0f;
#if defined(GGML_USE_HIP)
            auto ev_done = [](cudaEvent_t ev) { return hipEventQuery(ev) == hipSuccess; };
#else
            auto ev_done = [](cudaEvent_t ev) { return cudaEventQuery(ev) == cudaSuccess; };
#endif
            if (ev_done(en.e)) {
                cudaEventElapsedTime(&busy, en.s, en.e);
                const int jn = (j + 1) % K;
                auto & nx = st->ent[d][jn];
                if (off + 1 < K && nx.used && ev_done(nx.s)) {
                    cudaEventElapsedTime(&gap, en.e, nx.s);
                }
                fprintf(st->f, "%lld %d %d %lld %.0f %.0f\n", (long long) en.t_us, d, en.kind, (long long) en.n, busy * 1e3f, gap * 1e3f);
            }
            en.used = false;
        }
    }
    fflush(st->f);
}
static ggml_cuda_split_timing * ggml_cuda_split_timing_get() {
    static ggml_cuda_split_timing * st = [] () -> ggml_cuda_split_timing * {
        const char * p = getenv("GGML_CUDA_SPLIT_TIMING");
        FILE * f = p && *p ? fopen(p, "a") : nullptr;
        if (!f) {
            return nullptr;
        }
        auto * s = new ggml_cuda_split_timing;
        s->f = f;
        g_split_timing = s;
        atexit(ggml_cuda_split_timing_flush);
        return s;
    }();
    return st;
}
// records the start event on `stream` (current device must be `device`); returns the slot for _end, -1 when off
static int ggml_cuda_split_timing_begin(int device, cudaStream_t stream, int kind, int64_t n) {
    ggml_cuda_split_timing * st = ggml_cuda_split_timing_get();
    if (!st) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(st->mtx);
    constexpr int K = ggml_cuda_split_timing::K;
    const int j = st->next[device];
    st->next[device] = (j + 1) % K;
    auto & en = st->ent[device][j];
    if (en.used) {
        // harvest the oldest entry; its successor (the next oldest) gives the gap
        auto & nx = st->ent[device][(j + 1) % K];
        float busy = -1.0f, gap = -1.0f;
        CUDA_CHECK(cudaEventSynchronize(en.e));
        CUDA_CHECK(cudaEventElapsedTime(&busy, en.s, en.e));
        if (nx.used) {
            CUDA_CHECK(cudaEventSynchronize(nx.s));
            CUDA_CHECK(cudaEventElapsedTime(&gap, en.e, nx.s));
        }
        fprintf(st->f, "%lld %d %d %lld %.0f %.0f\n", (long long) en.t_us, device, en.kind, (long long) en.n, busy * 1e3f, gap * 1e3f);
    }
    if (!en.s) {
        CUDA_CHECK(cudaEventCreateWithFlags(&en.s, cudaEventDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&en.e, cudaEventDefault));
    }
    en.t_us = ggml_time_us(); en.n = n; en.kind = kind; en.used = true;
    CUDA_CHECK(cudaEventRecord(en.s, stream));
    return j;
}
static void ggml_cuda_split_timing_end(int device, cudaStream_t stream, int j) {
    if (j < 0) {
        return;
    }
    ggml_cuda_split_timing * st = ggml_cuda_split_timing_get();
    std::lock_guard<std::mutex> lock(st->mtx);
    CUDA_CHECK(cudaEventRecord(st->ent[device][j].e, stream));
}

// Device pairs without peer access (rune's PCIe-only "orphan" GPUs): hipMemcpyPeerAsync faults there, so the copy is staged
// through a small ring of pinned host buffers per (src, dst) pair: D2H on the src stream, H2D on the dst stream after an
// event, slot reuse gated by an event recorded after its H2D. Both streams stay asynchronous (pipeline parallelism keeps
// overlapping); the host only waits if a slot is still in flight N copies later.
struct ggml_cuda_stage_ring {
    static constexpr int N = 64;   // capacity; GGML_CUDA_STAGE_RING=<n> slots are used (default 4)
    void *      buf[N]      = {};
    size_t      size[N]     = {};
    cudaEvent_t d2h_done[N] = {};   // created on the src device
    cudaEvent_t h2d_done[N] = {};   // created on the dst device
    bool        used[N]     = {};
    int         next        = 0;
};

// Host-memory transfers by kernels, not SDMA (rune GLM-5.3, 2026-10-12): on the GPUs behind the second PCIe switch an
// SDMA transfer between device memory and pinned host memory was reported complete (its completion signal, the event
// recorded after it, host and cross-device waits all passed) before its data was visible to the reader. Traced cases:
// the GPU9 -> GPU6 crossing's H2D delivered the staging slot's previous content (16 copies old) or the consumer read
// its input's previous content, which corrupted KV / recurrent state (persistent drift); and the logits D2H from GPU6
// delivered the previous ubatch's logits (one grossly wrong ubatch). HIP graph replays only exposed it by removing the
// host launch pacing. Copy kernels on the same paths never failed (12 runs, 0 inconsistent pulls); HSA_ENABLE_SDMA=0
// also cures it but costs 77 % of prefill. GGML_CUDA_D2H_KERNEL=0 / GGML_CUDA_STAGE_RING_PULL=0 restore the SDMA paths.

// device -> host tensor reads (logits, state saves): a copy kernel writing into the host-mapped pinned destination;
// returns false (caller uses cudaMemcpyAsync) when disabled or the destination is not device-mapped (pageable memory)
static __global__ void ggml_cuda_d2h_copy_words(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst, size_t nwords) {
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < nwords; k += (size_t) gridDim.x * blockDim.x) {
        dst[k] = src[k];
    }
    __threadfence_system();
}
static __global__ void ggml_cuda_d2h_copy_bytes(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, size_t n) {
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < n; k += (size_t) gridDim.x * blockDim.x) {
        dst[k] = src[k];
    }
    __threadfence_system();
}
// host -> device copy kernels: write to local VRAM consumed on the same stream (no system-scope PCIe fence needed)
static __global__ void ggml_cuda_h2d_copy_words(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst, size_t nwords) {
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < nwords; k += (size_t) gridDim.x * blockDim.x) {
        dst[k] = src[k];
    }
}
static __global__ void ggml_cuda_h2d_copy_bytes(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, size_t n) {
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < n; k += (size_t) gridDim.x * blockDim.x) {
        dst[k] = src[k];
    }
}
// GGML_CUDA_H2D_KERNEL=1 (default off): async host -> device tensor writes from host-mapped pinned memory (the scheduler's
// staged inputs) by a copy kernel instead of SDMA, the same transfer class the 12th build moved off SDMA for the staged
// crossings / logits on the second-switch GPUs. Returns false (caller uses cudaMemcpyAsync) when off or not mapped.
static bool ggml_cuda_h2d_kernel_copy(int device, cudaStream_t stream, void * dev, const void * host, size_t nbytes) {
    static const bool on = getenv("GGML_CUDA_H2D_KERNEL") && atoi(getenv("GGML_CUDA_H2D_KERNEL")) != 0;
    if (!on || nbytes == 0) {
        return false;
    }
    void * hd = nullptr;
    if (cudaHostGetDevicePointer(&hd, const_cast<void *>(host), 0) != cudaSuccess || hd == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    ggml_cuda_set_device(device);
    if ((nbytes % 4) == 0 && ((uintptr_t) dev % 4) == 0 && ((uintptr_t) hd % 4) == 0) {
        const size_t nwords = nbytes / 4;
        const int nblk = (int) std::min<size_t>(1024, (nwords + 2047) / 2048);
        ggml_cuda_h2d_copy_words<<<nblk, 256, 0, stream>>>((const uint32_t *) hd, (uint32_t *) dev, nwords);
    } else {
        const int nblk = (int) std::min<size_t>(1024, (nbytes + 2047) / 2048);
        ggml_cuda_h2d_copy_bytes<<<nblk, 256, 0, stream>>>((const uint8_t *) hd, (uint8_t *) dev, nbytes);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool ggml_cuda_d2h_kernel_copy(int device, cudaStream_t stream, void * host, const void * dev, size_t nbytes) {
    static const bool on = !(getenv("GGML_CUDA_D2H_KERNEL") && atoi(getenv("GGML_CUDA_D2H_KERNEL")) == 0);
    if (!on || nbytes == 0) {
        return false;
    }
    void * hd = nullptr;
    if (cudaHostGetDevicePointer(&hd, host, 0) != cudaSuccess || hd == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    ggml_cuda_set_device(device);
    if ((nbytes % 4) == 0 && ((uintptr_t) dev % 4) == 0 && ((uintptr_t) hd % 4) == 0) {
        const size_t nwords = nbytes / 4;
        const int nblk = (int) std::min<size_t>(1024, (nwords + 2047) / 2048);
        ggml_cuda_d2h_copy_words<<<nblk, 256, 0, stream>>>((const uint32_t *) dev, (uint32_t *) hd, nwords);
    } else {
        const int nblk = (int) std::min<size_t>(1024, (nbytes + 2047) / 2048);
        ggml_cuda_d2h_copy_bytes<<<nblk, 256, 0, stream>>>((const uint8_t *) dev, (uint8_t *) hd, nbytes);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// staged crossings: the producer's kernel writes the data into the host-mapped slot plus a {seq, hash} trailer; the
// consumer's kernel pulls the slot into the destination while hashing it, and a finisher compares against the trailer
// and, if the trailer or the data has not landed yet, re-reads the slot (volatile host loads) until seq and hash agree
#define GGML_CUDA_RING_TRAILER 64
static __device__ __forceinline__ uint64_t ggml_cuda_ring_mix(uint32_t w, uint64_t k) {
    uint64_t x = (uint64_t) w * 0x9E3779B97F4A7C15ull + k * 0xC2B2AE3D27D4EB4Full;
    x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
    return x;
}
static __device__ __forceinline__ uint64_t ggml_cuda_ring_block_sum(uint64_t h) {
    __shared__ uint64_t sh[256];
    sh[threadIdx.x] = h;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) { sh[threadIdx.x] += sh[threadIdx.x + s]; }
        __syncthreads();
    }
    return sh[0];
}
// copy src -> dst (either may be host-mapped) with per-block partial hashes of the words copied
static __global__ void ggml_cuda_ring_copy_kernel(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst, size_t nwords, uint64_t * partial) {
    uint64_t h = 0;
    for (size_t k = blockIdx.x * (size_t) blockDim.x + threadIdx.x; k < nwords; k += (size_t) gridDim.x * blockDim.x) {
        const uint32_t w = src[k];
        dst[k] = w;
        h += ggml_cuda_ring_mix(w, k);
    }
    h = ggml_cuda_ring_block_sum(h);
    if (threadIdx.x == 0) { partial[blockIdx.x] = h; }
}
// producer finisher: reduce the partials, publish the trailer {seq, hash} after the data
static __global__ void ggml_cuda_ring_push_fin(const uint64_t * partial, int nblk, uint64_t seq, volatile uint64_t * trailer) {
    uint64_t h = 0;
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) { h += partial[b]; }
    h = ggml_cuda_ring_block_sum(h);
    if (threadIdx.x == 0) {
        __threadfence_system();
        trailer[1] = h;
        __threadfence_system();
        trailer[0] = seq;
        __threadfence_system();
    }
}
// consumer finisher: compare with the trailer; on a mismatch re-pull the slot until seq and hash agree (bounded)
static __global__ void ggml_cuda_ring_pull_fin(const uint64_t * partial, int nblk, uint64_t seq, const volatile uint64_t * trailer,
        const volatile uint32_t * slot, uint32_t * dst, size_t nwords) {
    uint64_t h = 0;
    for (int b = threadIdx.x; b < nblk; b += blockDim.x) { h += partial[b]; }
    h = ggml_cuda_ring_block_sum(h);
    __shared__ int ok;
    if (threadIdx.x == 0) { ok = (trailer[0] == seq && trailer[1] == h); }
    __syncthreads();
    if (ok) { return; }
    unsigned long long tries = 0;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) { ok = (trailer[0] == seq); }
        __syncthreads();
        if (ok) {
            uint64_t hh = 0;
            for (size_t k = threadIdx.x; k < nwords; k += blockDim.x) {
                const uint32_t w = slot[k];
                dst[k] = w;
                hh += ggml_cuda_ring_mix(w, k);
            }
            hh = ggml_cuda_ring_block_sum(hh);
            if (threadIdx.x == 0) { ok = (hh == trailer[1] && trailer[0] == seq); }
            __syncthreads();
            if (ok) { break; }
        }
        if (++tries > 2000000ull) {
            __trap();
        }
    }
}

struct ggml_cuda_ring_pull_state {
    uint64_t * partial_src[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};   // on the src device
    uint64_t * partial_dst[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};   // on the dst device
    uint64_t seq[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {};
};
static ggml_cuda_ring_pull_state g_ring_pull;

static void ggml_cuda_cpy_host_staged(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst,
        void * dst, const void * src, const size_t nbytes) {
    if (nbytes == 0) {
        return;
    }
    static std::mutex mtx;
    static ggml_cuda_stage_ring rings[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES];
    std::lock_guard<std::mutex> lock(mtx);
    static const bool pull_on = !(getenv("GGML_CUDA_STAGE_RING_PULL") && atoi(getenv("GGML_CUDA_STAGE_RING_PULL")) == 0);
    const bool pull = pull_on && nbytes % 4 == 0 && (uintptr_t) src % 4 == 0 && (uintptr_t) dst % 4 == 0;
    const size_t slot_bytes = pull ? ((nbytes + 15) & ~(size_t) 15) + GGML_CUDA_RING_TRAILER : nbytes;

    // more slots let a source GPU run further ahead of its destination (rotating pipeline copies) before the host waits
    static const int n_slots = getenv("GGML_CUDA_STAGE_RING") ? std::max(1, std::min(ggml_cuda_stage_ring::N, atoi(getenv("GGML_CUDA_STAGE_RING")))) : 4;
    ggml_cuda_stage_ring & r = rings[ctx_src->device][ctx_dst->device];
    const int i = r.next;
    r.next = (r.next + 1) % n_slots;
    if (r.used[i]) {
        const bool ht = ggml_host_trace_on();
        if (ht) { ggml_host_trace("ring_b", ctx_src->device, ctx_dst->device); }
        CUDA_CHECK(cudaEventSynchronize(r.h2d_done[i]));   // slot i's previous H2D has consumed the buffer
        if (ht) { ggml_host_trace("ring_e", ctx_src->device, (int64_t) nbytes); }
    }
    if (r.size[i] < slot_bytes) {
        // cudaFreeHost synchronizes the device (~1 ms on rune): decode copies of varying size kept regrowing slots
        // to the exact size every few steps (w74 trace: ~1.5 per decode step, all GPUs idle). Grow by 1.5x in 1 MiB
        // steps instead (GGML_CUDA_STAGE_RING_GROW=0: exact size). The trailer check keys on the sequence number, so
        // bytes past nbytes in a larger slot are never read as data.
        // A regrow under prefill load is a pipeline drain (cudaFreeHost waits for the queued work: w84 trace 315-345 ms
        // for the first slot, ~90 ms = one stage for each further pair), paid once per slot per size step (16 slots x
        // 7 pairs; the stage-0 n_kv-sized input steps 8 -> 16 -> 24 MiB at 32k/64k/96k cells: 25 s of a cold 98k).
        // GGML_CUDA_STAGE_RING_MIN_MB=<n>: allocate every slot with at least n MiB (33 covers prompt copies of -ub 512
        // up to 128k cells: no regrow). GGML_CUDA_STAGE_RING_GROW=2: a regrow resizes every allocated smaller slot of
        // the ring at once (one drain per ring and size step instead of one per slot).
        static const int  grow_mode = getenv("GGML_CUDA_STAGE_RING_GROW") ? atoi(getenv("GGML_CUDA_STAGE_RING_GROW")) : 1;
        static const size_t min_slot = getenv("GGML_CUDA_STAGE_RING_MIN_MB") ? (size_t) std::max(0, atoi(getenv("GGML_CUDA_STAGE_RING_MIN_MB"))) << 20 : 0;
        const size_t alloc = std::max(min_slot, grow_mode != 0 ? GGML_PAD(std::max(slot_bytes, r.size[i] + r.size[i] / 2), (size_t) 1 << 20) : slot_bytes);
        static const bool alloc_log = getenv("GGML_CUDA_ALLOC_LOG") && atoi(getenv("GGML_CUDA_ALLOC_LOG")) != 0;
        for (int j = 0; j < n_slots; ++j) {
            if (j != i && !(grow_mode == 2 && r.buf[j] != nullptr && r.size[j] < alloc)) {
                continue;
            }
            if (j != i && r.used[j]) {
                CUDA_CHECK(cudaEventSynchronize(r.h2d_done[j]));   // slot j's in-flight copy has consumed its buffer
            }
            if (alloc_log) {
                GGML_LOG_WARN("[ring] dev%d->dev%d slot %d regrow %zu -> %zu (copy %zu bytes)\n",
                    ctx_src->device, ctx_dst->device, j, r.size[j], alloc, nbytes);
            }
            if (r.buf[j]) {
                CUDA_CHECK(cudaFreeHost(r.buf[j]));
            }
            CUDA_CHECK(cudaMallocHost(&r.buf[j], alloc));
            memset(r.buf[j], 0, alloc);
            r.size[j] = alloc;
        }
    }
    if (!r.d2h_done[i]) {
        ggml_cuda_set_device(ctx_src->device);
        CUDA_CHECK(cudaEventCreateWithFlags(&r.d2h_done[i], cudaEventDisableTiming));
        ggml_cuda_set_device(ctx_dst->device);
        CUDA_CHECK(cudaEventCreateWithFlags(&r.h2d_done[i], cudaEventDisableTiming));
    }
    if (pull) {
        const int sd = ctx_src->device, dd = ctx_dst->device;
        const size_t nwords = nbytes / 4;
        const int nblk = (int) std::min<size_t>(1024, (nwords + 2047) / 2048);
        if (!g_ring_pull.partial_src[sd][dd]) {
            ggml_cuda_set_device(sd);
            CUDA_CHECK(cudaMalloc(&g_ring_pull.partial_src[sd][dd], 1024 * sizeof(uint64_t)));
            ggml_cuda_set_device(dd);
            CUDA_CHECK(cudaMalloc(&g_ring_pull.partial_dst[sd][dd], 1024 * sizeof(uint64_t)));
        }
        const uint64_t seq = ++g_ring_pull.seq[sd][dd];
        const size_t tr_off = (nbytes + 15) & ~(size_t) 15;
        // producer: copy into the host-mapped slot + trailer
        ggml_cuda_set_device(sd);
        void * slot_src = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&slot_src, r.buf[i], 0));
        const int tm_push = ggml_cuda_split_timing_begin(sd, ctx_src->stream(), 1, (int64_t) nbytes);
        ggml_cuda_ring_copy_kernel<<<nblk, 256, 0, ctx_src->stream()>>>((const uint32_t *) src, (uint32_t *) slot_src, nwords, g_ring_pull.partial_src[sd][dd]);
        ggml_cuda_ring_push_fin<<<1, 256, 0, ctx_src->stream()>>>(g_ring_pull.partial_src[sd][dd], nblk, seq, (volatile uint64_t *) ((char *) slot_src + tr_off));
        ggml_cuda_split_timing_end(sd, ctx_src->stream(), tm_push);
        CUDA_CHECK(cudaEventRecord(r.d2h_done[i], ctx_src->stream()));
        // consumer: pull + validate (the event keeps the fast path ordered; the finisher covers late data)
        ggml_cuda_set_device(dd);
        void * slot_dst = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&slot_dst, r.buf[i], 0));
        CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), r.d2h_done[i], 0));
        const int tm_pull = ggml_cuda_split_timing_begin(dd, ctx_dst->stream(), 2, (int64_t) nbytes);
        ggml_cuda_ring_copy_kernel<<<nblk, 256, 0, ctx_dst->stream()>>>((const uint32_t *) slot_dst, (uint32_t *) dst, nwords, g_ring_pull.partial_dst[sd][dd]);
        ggml_cuda_ring_pull_fin<<<1, 256, 0, ctx_dst->stream()>>>(g_ring_pull.partial_dst[sd][dd], nblk, seq, (const volatile uint64_t *) ((char *) slot_dst + tr_off),
            (const volatile uint32_t *) slot_dst, (uint32_t *) dst, nwords);
        ggml_cuda_split_timing_end(dd, ctx_dst->stream(), tm_pull);
        CUDA_CHECK(cudaEventRecord(r.h2d_done[i], ctx_dst->stream()));
        r.used[i] = true;
        ggml_cuda_set_device(sd);
        return;
    }
    ggml_cuda_set_device(ctx_src->device);
    CUDA_CHECK(cudaMemcpyAsync(r.buf[i], src, nbytes, cudaMemcpyDeviceToHost, ctx_src->stream()));
    CUDA_CHECK(cudaEventRecord(r.d2h_done[i], ctx_src->stream()));
    ggml_cuda_set_device(ctx_dst->device);
    CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), r.d2h_done[i], 0));
    CUDA_CHECK(cudaMemcpyAsync(dst, r.buf[i], nbytes, cudaMemcpyHostToDevice, ctx_dst->stream()));
    CUDA_CHECK(cudaEventRecord(r.h2d_done[i], ctx_dst->stream()));
    r.used[i] = true;
    ggml_cuda_set_device(ctx_src->device);
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    ggml_cuda_f16_weight_cache_evict_range(cuda_ctx_dst->device, dst->data, ggml_nbytes(dst));

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            if (ggml_cuda_can_access_peer(src_physical, dst_physical)) {
                CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
            } else {
                ggml_cuda_cpy_host_staged(cuda_ctx_src, cuda_ctx_dst, dst->data, src->data, ggml_nbytes(dst));
                static const bool skip_evt = !(getenv("GGML_CUDA_STAGED_SKIP_EVT") && atoi(getenv("GGML_CUDA_STAGED_SKIP_EVT")) == 0);
                if (skip_evt) {
                    return true; // staged copy already ordered src->dst via r.d2h_done[i] and pulled on dst stream
                }
            }
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    // Prompt-sized batches do not use graphs (GGML_CUDA_GRAPH_MAX_BATCH, default 32 rows: decode and speculative
    // verify batches of every slot stay graphed). On rune (GLM-5.3 745B, 10x MI100) replaying captured instances
    // across prompt ubatches - every ubatch is a new n_kv, so the 64-entry cache thrashes and reuses entries
    // chunk to chunk - intermittently corrupted whole 4k-token chunks (PPL 2.5 -> 3600, KLD inf) in 4 of 6
    // prefill runs; with graphs off, or with ubatch 64 (64 shapes per chunk, never reused), every run sat at the
    // numerics floor. The row count is read from the weight matmuls' activations.
    static const int64_t max_batch = getenv("GGML_CUDA_GRAPH_MAX_BATCH") ? atoll(getenv("GGML_CUDA_GRAPH_MAX_BATCH")) : 32;
    // GGML_CUDA_GRAPH_FULL_BATCH=<ubatch>: prompt batches of exactly that many rows stay graphed. With a KV pad the
    // full ubatches have few distinct shapes (one per pad step), so they never recycle the shape cache, and they are
    // where graphs pay (GLM-5.3-Flash prefill 497 vs 408 t/s on rune); the partial last ubatch of a prompt, whose row
    // count is arbitrary and which is what makes the cache thrash, still runs eagerly.
    static const int64_t full_batch = getenv("GGML_CUDA_GRAPH_FULL_BATCH") ? atoll(getenv("GGML_CUDA_GRAPH_FULL_BATCH")) : 0;
    if (max_batch > 0) {
        int64_t batch = 0;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] && node->src[1] &&
                node->src[0]->buffer && ggml_backend_buffer_get_usage(node->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                batch = std::max(batch, node->op == GGML_OP_MUL_MAT ? node->src[1]->ne[1] : node->src[1]->ne[2]);
            }
        }
        if (batch > max_batch && !(full_batch > 0 && batch == full_batch)) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: not using CUDA graphs for batches over %lld rows (GGML_CUDA_GRAPH_MAX_BATCH); first seen %lld\n",
                        __func__, (long long) max_batch, (long long) batch);
            }
            return false;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // A context builds every graph into the same buffer, so nodes[0] alone is the same pointer for graphs of
    // different shapes (e.g. the MTP head's 3-row catch-up and 1-row draft, or the trunk at different slot counts),
    // which then evict each other's instance and re-capture on every call. Mix the node count and the first/last
    // node shapes into the key. The key only selects a cache slot; node properties are still compared in full.
    // The key is built from the DATA layout, not from tensor struct addresses: after a llama graph rebuild (a batch of a
    // different shape in between) the scheduler re-creates the split's nodes at new addresses and picks the input copy
    // of its current rotation, so a struct-address key would start a fresh warmup (2 eager runs + a 7 ms capture) at
    // every shape change. Data pointers of the first/last node and of the first node's inputs, plus the shapes, identify
    // a captured instance exactly (node properties are still compared in full before it is launched).
    // GGML_CUDA_GRAPH_KEY_MODE=0 restores the struct-address key (bisection aid)
    static const int key_mode = getenv("GGML_CUDA_GRAPH_KEY_MODE") ? atoi(getenv("GGML_CUDA_GRAPH_KEY_MODE")) : 1;
    if (cgraph->n_nodes <= 0) {
        return nullptr;
    }
    const ggml_tensor * first = cgraph->nodes[0];
    const ggml_tensor * last  = cgraph->nodes[cgraph->n_nodes - 1];
    uint64_t h = key_mode ? (uint64_t) (uintptr_t) first->data : (uint64_t) (uintptr_t) first;
    auto mix = [&h](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix((uint64_t) cgraph->n_nodes);
    mix(key_mode ? (uint64_t) (uintptr_t) last->data : 0);
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        mix((uint64_t) (uintptr_t) (first->src[j] ? first->src[j]->data : nullptr));
    }
    // every node's shape: a KV view that grows with the context, or a batch of another size, is then a different
    // cached instance instead of a property change that restarts this instance's warmup
    // GGML_CUDA_GRAPH_KEY_INPUTS (default 1): also the data of every input-flagged source (the scheduler's per-copy input
    // copies): a reused graph that rotates pipeline copies (ggml_backend_sched_rotate_copy) gets one cached instance per
    // copy instead of one instance whose properties change every call (eager forever)
    static const bool key_inputs = !(getenv("GGML_CUDA_GRAPH_KEY_INPUTS") && atoi(getenv("GGML_CUDA_GRAPH_KEY_INPUTS")) == 0);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        mix((uint64_t) n->op);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            mix((uint64_t) n->ne[d]);
        }
        if (key_inputs && key_mode) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = n->src[j];
                if (s && (s->flags & GGML_TENSOR_FLAG_INPUT)) {
                    mix((uint64_t) (uintptr_t) s->data);
                }
            }
        }
    }
    return (const void *) (uintptr_t) h;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    static const int harden = getenv("GGML_CUDA_GRAPH_HARDEN") ? atoi(getenv("GGML_CUDA_GRAPH_HARDEN")) : 15;
    const uint64_t pool_epoch = (harden & 4) ? cuda_ctx->pool_epoch_all() : cuda_ctx->pool().epoch;
    const uint64_t f16_evict_epoch = ggml_cuda_f16_weight_cache_evict_epoch(cuda_ctx->device);
    const bool pool_changed = (graph->pool_epoch != pool_epoch) || (graph->f16_cache_evict_epoch != f16_evict_epoch);
    graph->pool_epoch            = pool_epoch;
    graph->f16_cache_evict_epoch = f16_evict_epoch;
    graph->pool_free_epoch       = cuda_ctx->pool_free_epoch_all();

    // GGML_CUDA_GRAPH_DIAG bits (diagnostics): 1 = never take the uid shortcut (compare node properties every call),
    // 2 = re-capture on every call, 4 = re-instantiate instead of cudaGraphExecUpdate
    static const int diag = getenv("GGML_CUDA_GRAPH_DIAG") ? atoi(getenv("GGML_CUDA_GRAPH_DIAG")) : 0;
    if (diag & 2) {
        graph->uid = cgraph->uid;
        graph->node_props.resize(cgraph->n_nodes);
        return true;
    }
    if (!(diag & 1) && cgraph->uid != 0 &&
        cgraph->uid == graph->uid && !pool_changed) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }
    res = pool_changed;

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    // GGML_CUDA_GRAPH_PROPS_MODE: 0 = full struct compare (upstream), 1 = blank struct pointers, 2 = 1 + ignore the
    // data pointer of empty views (bisection aid)
    static const int props_mode = getenv("GGML_CUDA_GRAPH_PROPS_MODE") ? atoi(getenv("GGML_CUDA_GRAPH_PROPS_MODE")) : 2;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop;
        memset(&prop, 0, sizeof(prop));   // the struct is compared with memcmp: padding bytes included
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));
        // struct addresses do not affect the captured kernels (data pointers, shapes, strides and params do): blank
        // them so a rebuilt graph with the same layout matches its captured instance
        if (props_mode >= 1) {
            prop.node.view_src = nullptr;
            prop.node.buffer   = nullptr;
            prop.node.extra    = nullptr;
            memset(prop.node.src,  0, sizeof(prop.node.src));
            memset(prop.node.name, 0, sizeof(prop.node.name));
        }
        if (props_mode >= 2 && ggml_nelements(cgraph->nodes[i]) == 0) {
            prop.node.data = nullptr;   // an empty view (e.g. a rollback-slot view of a recurrent state) touches no bytes
        }

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                const ggml_tensor * src = cgraph->nodes[i]->src[j];
                prop.node_src_data_ptrs[j] = src->data;
                memcpy(prop.node_src_ne[j], src->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], src->nb, sizeof(prop.node_src_nb[j]));
                prop.node_src_type[j] = (int32_t) src->type;
                prop.node_src_op[j]   = (int32_t) src->op;
                prop.node_src_view[j] = src->view_src != nullptr;
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            // GGML_CUDA_GRAPH_DEBUG=1: say which node broke the match (first differing node per call)
            static const bool dbg = getenv("GGML_CUDA_GRAPH_DEBUG") && atoi(getenv("GGML_CUDA_GRAPH_DEBUG")) != 0;
            if (dbg && !res) {
                const auto & o = graph->node_props[i];
                const char * what = o.node.data != prop.node.data ? "data ptr" :
                    memcmp(o.node.ne, prop.node.ne, sizeof(prop.node.ne)) != 0 ? "ne" :
                    memcmp(o.node.nb, prop.node.nb, sizeof(prop.node.nb)) != 0 ? "nb" :
                    memcmp(o.node_src_data_ptrs, prop.node_src_data_ptrs, sizeof(prop.node_src_data_ptrs)) != 0 ? "src data ptr" :
                    memcmp(o.node_src_ne, prop.node_src_ne, sizeof(prop.node_src_ne)) != 0 ? "src ne" :
                    memcmp(o.node.op_params, prop.node.op_params, sizeof(prop.node.op_params)) != 0 ? "op_params" :
                    memcmp(o.node.src, prop.node.src, sizeof(prop.node.src)) != 0 ? "src tensor ptr" : "other field";
                const ggml_tensor * vs = cgraph->nodes[i]->view_src;
                GGML_LOG_WARN("cuda graph dev%d: props changed at node %d/%d '%s' (%s, view of '%s' %s): %s ne [%lld,%lld,%lld,%lld] -> [%lld,%lld,%lld,%lld] data %p -> %p\n",
                    cuda_ctx->device, i, cgraph->n_nodes, prop.node.name, ggml_op_name(prop.node.op), vs ? vs->name : "-", vs ? ggml_op_name(vs->op) : "-", what,
                    (long long) o.node.ne[0], (long long) o.node.ne[1], (long long) o.node.ne[2], (long long) o.node.ne[3],
                    (long long) prop.node.ne[0], (long long) prop.node.ne[1], (long long) prop.node.ne[2], (long long) prop.node.ne[3], o.node.data, prop.node.data);
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    static const int diag = getenv("GGML_CUDA_GRAPH_DIAG") ? atoi(getenv("GGML_CUDA_GRAPH_DIAG")) : 0;
    if (stat == cudaErrorGraphExecUpdateFailure || (diag & 4)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// fusions declined by an allocation-dependent check (memory ranges / aliasing), per pattern: printed at exit with
// GGML_CUDA_FUSE_MOE_STATS=1 (same counters as the fuse-moe diagnostics)
static void ggml_cuda_fusion_decline_count(const char * what, int n) {
    static const bool stats = getenv("GGML_CUDA_FUSE_MOE_STATS") && atoi(getenv("GGML_CUDA_FUSE_MOE_STATS")) != 0;
    if (!stats) {
        return;
    }
    static std::mutex mtx;
    static std::map<std::string, int64_t> * counts = [] {
        auto * m = new std::map<std::string, int64_t>();
        atexit([] {
            std::lock_guard<std::mutex> lock(mtx);
            fprintf(stderr, "fusion declines (layout-dependent):");
            for (auto & kv : *counts) {
                fprintf(stderr, " %s=%lld", kv.first.c_str(), (long long) kv.second);
            }
            fprintf(stderr, "\n");
        });
        return m;
    }();
    std::lock_guard<std::mutex> lock(mtx);
    (*counts)[std::string(what) + "/" + std::to_string(n)]++;
}

static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false,
                                                 const ggml_tensor * may_alias   = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // may_alias: a source the fused kernel reads and writes at the same index (in-place safe)
                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias || src == may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        static int diag = getenv("GGML_CUDA_DIAG_FUSE_OVERLAP") ? atoi(getenv("GGML_CUDA_DIAG_FUSE_OVERLAP")) : 0;
                        if (diag > 0) {
                            diag--;
                            GGML_LOG_INFO("fusion overlap: rows %lld start %s (%s, %d nodes): out %s [%s] overlaps src %s [%s] of node %s\n",
                                (long long) ggml_nrows(cgraph->nodes[node_idx]), cgraph->nodes[node_idx]->name, ggml_op_desc(cgraph->nodes[node_idx]), node_count, dst->name,
                                ggml_op_desc(dst), src->name, ggml_op_desc(src), cgraph->nodes[j]->name);
                        }
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    if (!is_ok) {
        ggml_cuda_fusion_decline_count(ggml_op_name(cgraph->nodes[node_idx]->op), node_count);
    }
    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

static std::atomic<int64_t> ggml_cuda_fuse_moe_counts[5];

static void ggml_cuda_fuse_moe_print_counts() {
    fprintf(stderr, "fuse-moe fired: C %lld D %lld E %lld F %lld G %lld\n",
        (long long) ggml_cuda_fuse_moe_counts[0].load(), (long long) ggml_cuda_fuse_moe_counts[1].load(),
        (long long) ggml_cuda_fuse_moe_counts[2].load(), (long long) ggml_cuda_fuse_moe_counts[3].load(),
        (long long) ggml_cuda_fuse_moe_counts[4].load());
}

void ggml_cuda_fuse_moe_count(char item) {
    static const bool stats = [] {
        const bool on = getenv("GGML_CUDA_FUSE_MOE_STATS") && atoi(getenv("GGML_CUDA_FUSE_MOE_STATS")) != 0;
        if (on) {
            atexit(ggml_cuda_fuse_moe_print_counts);
        }
        return on;
    }();
    if (stats && item >= 'C' && item <= 'G') {
        ggml_cuda_fuse_moe_counts[item - 'C']++;
    }
}

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
    ggml_tensor *       add_dst      = nullptr;   // fuse-moe E: the ADD of addend to dst
    const ggml_tensor * addend       = nullptr;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    match.add_dst      = nullptr;
    match.addend       = nullptr;

    // fuse-moe E: the next node adds a tensor computed before the reduction (GLM: the shared expert, built first when
    // E is on) to its sum; fold it in, the reduction's own output is then never written
    const int add_idx = node_idx + node_count;
    if (ggml_cuda_fuse_moe('E') && expert_scale == nullptr && n_expert_used == 8 && add_idx < cgraph->n_nodes) {
        const ggml_tensor * add = cgraph->nodes[add_idx];
        const ggml_tensor * red = match.dst;
        if (add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) &&
                (add->src[0] == red) != (add->src[1] == red)) {
            const ggml_tensor * other = add->src[0] == red ? add->src[1] : add->src[0];
            bool other_in_range = false;
            for (int k = node_idx; k < add_idx; ++k) {
                other_in_range |= cgraph->nodes[k] == other;
            }
            if (!other_in_range && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                    ggml_are_same_shape(other, red) && ggml_are_same_shape(add, red)) {
                ops.push_back(GGML_OP_ADD);
                if (ggml_can_fuse_subgraph(cgraph, node_idx, node_count + 1, ops.data(), &add_idx, 1)) {
                    match.add_dst = cgraph->nodes[add_idx];
                    match.addend  = other;
                }
            }
        }
    }
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
// allocation-range overlap of two tensors, leaf or not (the HC fused kernels read some inputs at
// shifted indices, so they must refuse in-place aliasing that the generic check would exempt for leaves)
static bool ggml_cuda_hc_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const int64_t a0 = (int64_t) a->data, a1 = a0 + (int64_t) ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const int64_t b0 = (int64_t) b->data, b1 = b0 + (int64_t) ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return (b0 <= a0 && a0 < b1) || (a0 <= b0 && b0 < a1);
}

// ---- DSV4 hyper-connection boundary (llama-halo-hybrid dad429ac7) ----------------------------------------------
static bool dsv4_hc_is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}
static int dsv4_hc_next(const ggml_cgraph * g, int j) {
    while (j < g->n_nodes && dsv4_hc_is_view_op(g->nodes[j])) { j++; }
    return j;
}
static bool dsv4_hc_uses1(const ggml_cgraph * g, int j) {
    return ggml_node_get_use_count(g, j) == 1 && (g->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
}
static bool dsv4_hc_unary(const ggml_tensor * t, ggml_unary_op u) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u;
}
// the fused kernel reads `in` at indices other than the one it writes in `out`: an `out` that ggml-alloc placed over
// memory `in` occupied (legal unfused, where `in` is dead by then) would race with itself, so the fusion declines
static bool dsv4_hc_disjoint(const ggml_tensor * out, const ggml_tensor * in) {
    const char * a0 = (const char *) out->data; const char * a1 = a0 + ggml_nbytes(out);
    const char * b0 = (const char *) in->data;  const char * b1 = b0 + ggml_nbytes(in);
    return a1 <= b0 || b1 <= a0;
}
static bool dsv4_hc_f32_rows16(const ggml_tensor * t) {   // f32, contiguous dim 0, 16-byte aligned rows (float4 loads)
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && ((uintptr_t) t->data) % 16 == 0 &&
           t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
}

// the hyper-connection boundary in one launch (dsv4-hc.cu, dsv4_hc_mix_fused): an optional DSV4_HC_POST whose dst is
// the next DSV4_HC_MIX's input, the HC_MIX, and the RMS_NORM -> MUL(w) of its pre-mix row (the view at offset 0). The
// hc_post dst and the post/comb part of the mix are still written (other consumers read them); the un-normed row is
// skipped when the norm is its only reader. GGML_CUDA_NO_HC_NORM_FUSE=1 disables; GGML_CUDA_NO_HC_POST_FUSE=1 keeps the
// norm tail but leaves hc_post as its own launch.
// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (#34052, #34207)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FUSE_HC_WEIGHTS");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return 0;
    }

    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // #34207: if only HC_PRE uses the weights, compute them inside HC_PRE
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && dsv4_hc_uses1(cgraph, idxs[3])) {
        ggml_tensor * pre = cgraph->nodes[j];
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 &&
            dsv4_hc_disjoint(pre, x) && dsv4_hc_disjoint(pre, scale_in) && dsv4_hc_disjoint(pre, base)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && !dsv4_hc_disjoint(dst, x)) || !dsv4_hc_disjoint(dst, scale_in) ||
        !dsv4_hc_disjoint(dst, base)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

static int ggml_cuda_try_fuse_hc_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_HC_NORM_FUSE") != nullptr && std::atoi(getenv("GGML_CUDA_NO_HC_NORM_FUSE"));
    if (disabled) {
        return 0;
    }
    const int n = cgraph->n_nodes;
    ggml_tensor * node = cgraph->nodes[i];
    ggml_tensor * post = nullptr;
    int im = i;
    static const bool no_post = getenv("GGML_CUDA_NO_HC_POST_FUSE") != nullptr && std::atoi(getenv("GGML_CUDA_NO_HC_POST_FUSE"));
    if (node->op == GGML_OP_DSV4_HC_POST) {
        if (no_post) {
            return 0;
        }
        im = dsv4_hc_next(cgraph, i + 1);
        if (im >= n || cgraph->nodes[im]->op != GGML_OP_DSV4_HC_MIX || cgraph->nodes[im]->src[0] != node) {
            return 0;
        }
        post = node;
    } else if (node->op != GGML_OP_DSV4_HC_MIX) {
        return 0;
    }
    ggml_tensor * mix = cgraph->nodes[im];
    const ggml_tensor * x = mix->src[0];
    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[2];
    if (x->type != GGML_TYPE_F32 || x->ne[1] != 4 || 4*n_embd != 16384 || x->ne[3] != 1 || mix->type != GGML_TYPE_F32 ||
            (mix->src[1]->type != GGML_TYPE_Q8_0 && mix->src[1]->type != GGML_TYPE_F32) || !dsv4_hc_f32_rows16(x)) {
        return 0;
    }
    if (post) {
        const ggml_tensor * px = post->src[0], * pr = post->src[1], * pp = post->src[2], * pc = post->src[3];
        const bool ok = post->type == GGML_TYPE_F32 && ggml_are_same_shape(post, x) &&
            px->ne[0] == n_embd && px->ne[1] == nt && px->ne[2] == 1 && px->ne[3] == 1 && dsv4_hc_f32_rows16(px) &&
            pr->ne[0] == n_embd && pr->ne[1] == 4 && pr->ne[2] == nt && pr->ne[3] == 1 && dsv4_hc_f32_rows16(pr) &&
            pp->type == GGML_TYPE_F32 && pp->ne[0] == 4 && pp->ne[1] == nt && pp->ne[2] == 1 && pp->ne[3] == 1 &&
            pc->type == GGML_TYPE_F32 && pc->ne[0] == 4 && pc->ne[1] == 4 && pc->ne[2] == nt && pc->ne[3] == 1 &&
            dsv4_hc_disjoint(post, px) && dsv4_hc_disjoint(post, pr) && dsv4_hc_disjoint(post, pp) && dsv4_hc_disjoint(post, pc) &&
            dsv4_hc_disjoint(mix, px) && dsv4_hc_disjoint(mix, pr) && dsv4_hc_disjoint(mix, pp) && dsv4_hc_disjoint(mix, pc);
        if (!ok) {
            ggml_cuda_fusion_decline_count("hc_post_check", 0);
            return 0;
        }
    }
    // the norm tail: VIEW(mix, offset 0, n_embd x nt) -> RMS_NORM -> MUL(w [n_embd])
    ggml_tensor * rn  = nullptr;
    ggml_tensor * mul = nullptr;
    bool write_out = true;
    const int ir = dsv4_hc_next(cgraph, im + 1);
    if (ir + 1 < n && cgraph->nodes[ir]->op == GGML_OP_RMS_NORM && cgraph->nodes[ir + 1]->op == GGML_OP_MUL) {
        ggml_tensor * r = cgraph->nodes[ir];
        ggml_tensor * m = cgraph->nodes[ir + 1];
        const ggml_tensor * v  = r->src[0];
        const ggml_tensor * wv = m->src[0] == r ? m->src[1] : (m->src[1] == r ? m->src[0] : nullptr);
        const bool norm_base_ok = v->view_src == mix && v->view_offs == 0 && v->ne[0] == n_embd && v->ne[1] == nt &&
            v->ne[2] == 1 && v->ne[3] == 1 && v->nb[0] == sizeof(float) && v->nb[1] == mix->nb[1] &&
            r->type == GGML_TYPE_F32 && dsv4_hc_uses1(cgraph, ir) &&
            wv && wv->type == GGML_TYPE_F32 && ggml_is_contiguous(wv) && wv->ne[0] == n_embd && ggml_nrows(wv) == 1 &&
            m->type == GGML_TYPE_F32 && ggml_are_same_shape(m, r) && m->nb[0] == sizeof(float);
        const bool norm_mix_disjoint = dsv4_hc_disjoint(m, x) && dsv4_hc_disjoint(m, mix) && dsv4_hc_disjoint(m, wv);
        const bool norm_post_disjoint = !post || (dsv4_hc_disjoint(m, post->src[0]) && dsv4_hc_disjoint(m, post->src[1]) &&
                                                  dsv4_hc_disjoint(m, post->src[2]) && dsv4_hc_disjoint(m, post->src[3]));
        // If fusing HC_POST would force dropping the fused norm tail (which is NOT bit-exact with standalone rms_norm),
        // decline HC_POST instead (HC_POST standalone IS bit-exact) so HC_MIX + NORM still fuses on the next node.
        // This closes the layout-dependent hc_post_norm_alias leak in GGML_CUDA_FUSE_DEPS=1 for all nt (prefill & decode).
        static const bool fix_post_norm = !(getenv("GGML_CUDA_FUSE_DEPS_EXTRA") && atoi(getenv("GGML_CUDA_FUSE_DEPS_EXTRA")) == 0);
        if (norm_base_ok && norm_mix_disjoint && !norm_post_disjoint) {
            ggml_cuda_fusion_decline_count("hc_post_norm_alias", 0);
            if (fix_post_norm) {
                return 0;
            }
        }
        bool ok = norm_base_ok && norm_mix_disjoint && norm_post_disjoint;
        if (!ok && wv && dsv4_hc_uses1(cgraph, ir) && !norm_mix_disjoint) {
            ggml_cuda_fusion_decline_count("hc_norm_alias", 0);
        }
        // rune diagnostics: GGML_CUDA_DIAG_NO_HC_NORM_TAIL=1 takes the hc_norm_alias decline path everywhere (A/B)
        static const bool diag_no_tail = getenv("GGML_CUDA_DIAG_NO_HC_NORM_TAIL") && atoi(getenv("GGML_CUDA_DIAG_NO_HC_NORM_TAIL")) != 0;
        if (diag_no_tail) {
            ok = false;
        }
        if (ok) {
            rn = r; mul = m;
            for (int q = im + 1; q < ir; ++q) {
                if (cgraph->nodes[q] == v) { write_out = !dsv4_hc_uses1(cgraph, q); }
            }
        }
    }
    if (!post && !mul) {
        return 0;
    }
    ggml_cuda_op_dsv4_hc_mix_fused(*cuda_ctx, mix, post, rn, mul, write_out);
    return (mul ? ir + 1 : im) - i;
}

// halo-hybrid: KDA conv tail at decode (glm5next build_kda_layer): concat(concat(w_q, w_k, 1), w_v, 1) -> ssm_conv ->
// silu -> l2_norm(Q-head view), l2_norm(K-head view) becomes one launch that reads the three conv weights directly
// (the two concats only rebuild a constant) and normalises the Q and K heads in-block. The SiLU output is still
// written in full, V is read from it through a view. Decode widths only (n_t <= 8); prefill keeps the unfused path.
// GGML_CUDA_NO_KDA_CONV_L2=1 disables.
static int ggml_cuda_try_fuse_kda_conv_l2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = getenv("GGML_CUDA_NO_KDA_CONV_L2") != nullptr && std::atoi(getenv("GGML_CUDA_NO_KDA_CONV_L2"));
    if (disabled) {
        return 0;
    }
    const int n = cgraph->n_nodes;
    auto is_w = [](const ggml_tensor * w, const ggml_tensor * ref) {
        return w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_are_same_shape(w, ref);
    };
    auto concat_dim1 = [](const ggml_tensor * t) {
        return t->op == GGML_OP_CONCAT && t->type == GGML_TYPE_F32 && ggml_get_op_params_i32(t, 0) == 1;
    };

    ggml_tensor * c1 = cgraph->nodes[i];
    if (!concat_dim1(c1) || !dsv4_hc_uses1(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * w_q = c1->src[0];
    const ggml_tensor * w_k = c1->src[1];
    if (w_q->ne[2] != 1 || w_q->ne[3] != 1 || !is_w(w_q, w_q) || !is_w(w_k, w_q)) {
        return 0;
    }
    const int64_t d_conv  = w_q->ne[0];
    const int64_t d_inner = w_q->ne[1];

    const int j1 = dsv4_hc_next(cgraph, i + 1);
    if (j1 >= n || !concat_dim1(cgraph->nodes[j1]) || cgraph->nodes[j1]->src[0] != c1 || !dsv4_hc_uses1(cgraph, j1)) {
        return 0;
    }
    ggml_tensor * c2 = cgraph->nodes[j1];
    const ggml_tensor * w_v = c2->src[1];
    if (!is_w(w_v, w_q)) {
        return 0;
    }

    const int j2 = dsv4_hc_next(cgraph, j1 + 1);
    if (j2 >= n || cgraph->nodes[j2]->op != GGML_OP_SSM_CONV || cgraph->nodes[j2]->src[1] != c2 || !dsv4_hc_uses1(cgraph, j2)) {
        return 0;
    }
    ggml_tensor * conv = cgraph->nodes[j2];
    const ggml_tensor * conv_in = conv->src[0];
    const int j3 = dsv4_hc_next(cgraph, j2 + 1);
    if (j3 >= n || !dsv4_hc_unary(cgraph->nodes[j3], GGML_UNARY_OP_SILU) || cgraph->nodes[j3]->src[0] != conv) {
        return 0;
    }
    ggml_tensor * silu = cgraph->nodes[j3];
    if (conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 || conv_in->type != GGML_TYPE_F32 ||
        conv_in->nb[0] != sizeof(float) || conv_in->nb[1] != conv_in->ne[0]*sizeof(float) ||
        silu->nb[0] != sizeof(float) || silu->ne[0] != 3*d_inner ||
        !ggml_cuda_ssm_conv_kda_l2_supported(d_conv, d_inner, silu->ne[1])) {
        return 0;
    }

    // the two L2 norms: views of the SiLU output, one 128-wide head per row, at the Q and K channel offsets
    ggml_tensor * l2[2] = { nullptr, nullptr };
    int j = j3;
    for (int r = 0; r < 2; ++r) {
        j = dsv4_hc_next(cgraph, j + 1);
        if (j >= n || cgraph->nodes[j]->op != GGML_OP_L2_NORM) {
            return 0;
        }
        ggml_tensor * t = cgraph->nodes[j];
        const ggml_tensor * v = t->src[0];
        if (v->op != GGML_OP_VIEW || v->view_src != silu || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            v->ne[0] != 128 || v->ne[1] != d_inner/128 || v->ne[2] != silu->ne[1] || v->ne[3] != silu->ne[2] ||
            v->nb[0] != sizeof(float) || v->nb[1] != 128*sizeof(float) || v->nb[2] != silu->nb[1] || v->nb[3] != silu->nb[2]) {
            return 0;
        }
        const size_t k = v->view_offs == 0 ? 0 : v->view_offs == (size_t) d_inner*sizeof(float) ? 1 : 2;
        if (k > 1 || l2[k] != nullptr) {
            return 0;
        }
        l2[k] = t;
    }
    const float eps = ggml_get_op_params_f32(l2[0], 0);
    if (eps != ggml_get_op_params_f32(l2[1], 0) || !(eps >= 0.0f)) {
        return 0;
    }
    // the fused kernel reads conv_in while writing silu/q/k from other blocks: they must not alias
    if (!dsv4_hc_disjoint(silu, conv_in) || !dsv4_hc_disjoint(l2[0], conv_in) || !dsv4_hc_disjoint(l2[1], conv_in) ||
        !dsv4_hc_disjoint(l2[0], silu) || !dsv4_hc_disjoint(l2[1], silu) || !dsv4_hc_disjoint(l2[0], l2[1])) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s aliases its conv input or outputs, KDA conv-l2 fusion declined\n", __func__, silu->name);
        }
        ggml_cuda_fusion_decline_count("kda_conv_l2_alias", 0);
        return 0;
    }

    ggml_cuda_op_ssm_conv_kda_l2(*cuda_ctx, conv_in, w_q, w_k, w_v, silu, l2[0], l2[1], eps);
    return j - i;
}

// halo-hybrid: KDA conv-input assembly (build_conv_state of glm5next/kimi-linear at decode) as one launch:
//     c1 = CONCAT(q, k, 0), [one MUL_MAT producing v when the GEMV hoist did not run], c2 = CONCAT(c1, v, 0),
//     c3 = CONCAT(states, TRANSPOSE(RESHAPE(c2)), 0), then up to KDA_CONV_ROWS_MAX_DST CPY(VIEW(c3), slot view).
//     2 + 1 + K launches -> 1 (K = n_rs_seq + 1). Decode only (n_seqs == 1, nt <= 8); structure-only here so that
//     graph_optimize can call it before allocation; the aliasing checks are in ggml_cuda_kda_conv_rows_disjoint.
//     GGML_CUDA_NO_KDA_CONV_ROWS=1 disables.
struct ggml_cuda_kda_conv_rows_match {
    ggml_tensor * c1;
    ggml_tensor * c2;
    ggml_tensor * c3;
    ggml_tensor * mid;   // the v MUL_MAT between c1 and c2, or nullptr
    int           n_cpy;
    ggml_tensor * cpy[KDA_CONV_ROWS_MAX_DST];
    int           s_idx[KDA_CONV_ROWS_MAX_DST];
    int           last;  // index of the last fused node
};

static bool ggml_cuda_kda_conv_rows_disabled() {
    static const bool disabled = getenv("GGML_CUDA_NO_KDA_CONV_ROWS") != nullptr && std::atoi(getenv("GGML_CUDA_NO_KDA_CONV_ROWS"));
    return disabled;
}

// rune: prefill (nt > 8) through the tiled kernel; GGML_CUDA_KDA_CONV_ROWS_PREFILL=0 keeps prefill unfused
static bool ggml_cuda_kda_conv_rows_prefill_enabled() {
    static const bool en = getenv("GGML_CUDA_KDA_CONV_ROWS_PREFILL") == nullptr || atoi(getenv("GGML_CUDA_KDA_CONV_ROWS_PREFILL")) != 0;
    return en;
}

// use count of any tensor in the graph (views included), -1 when unknown
static int kda_use_count(const ggml_cgraph * g, const ggml_tensor * t) {
    if (!g->use_counts || !ggml_hash_contains(&g->visited_hash_set, (ggml_tensor *) t)) {
        return -1;
    }
    return g->use_counts[ggml_hash_find(&g->visited_hash_set, t)];
}

static bool kda_f32_cols(const ggml_tensor * t, int64_t nt) {
    return t->type == GGML_TYPE_F32 && t->ne[1] == nt && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float);
}

static bool ggml_cuda_kda_conv_rows_find(const ggml_cgraph * g, int i, ggml_cuda_kda_conv_rows_match & m) {
    const int n = g->n_nodes;
    ggml_tensor * c1 = g->nodes[i];
    auto concat0 = [](const ggml_tensor * t) {
        return t->op == GGML_OP_CONCAT && ggml_get_op_params_i32(t, 0) == 0 && t->type == GGML_TYPE_F32 &&
               !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    if (!concat0(c1)) {
        return false;
    }
    const ggml_tensor * q = c1->src[0];
    const ggml_tensor * k = c1->src[1];
    const int64_t nt = q->ne[1];
    if (nt < 1 || (nt > KDA_CONV_ROWS_DECODE_MAX_NT && !ggml_cuda_kda_conv_rows_prefill_enabled()) ||
            !kda_f32_cols(q, nt) || !kda_f32_cols(k, nt) || kda_use_count(g, c1) != 1) {
        return false;
    }
    int j = dsv4_hc_next(g, i + 1);
    m.mid = nullptr;
    if (j < n && g->nodes[j]->op == GGML_OP_MUL_MAT) {
        m.mid = g->nodes[j];
        if (m.mid->src[0] == c1 || m.mid->src[1] == c1) {
            return false;
        }
        j = dsv4_hc_next(g, j + 1);
    }
    if (j >= n || !concat0(g->nodes[j])) {
        return false;
    }
    ggml_tensor * c2 = g->nodes[j];
    const ggml_tensor * v = c2->src[1];
    if (c2->src[0] != c1 || !kda_f32_cols(v, nt) || kda_use_count(g, c2) != 1 || (m.mid && v != m.mid)) {
        return false;
    }
    const int64_t C = c2->ne[0];
    if (C > INT_MAX / 2) {
        return false;
    }
    const int k3 = dsv4_hc_next(g, j + 1);
    if (k3 >= n || g->nodes[k3]->op != GGML_OP_CONCAT || ggml_get_op_params_i32(g->nodes[k3], 0) != 0 ||
            g->nodes[k3]->type != GGML_TYPE_F32) {
        return false;
    }
    ggml_tensor * c3 = g->nodes[k3];
    const ggml_tensor * st = c3->src[0];
    const ggml_tensor * xt = c3->src[1];
    const int64_t ns = st->ne[0];
    // x^T: element (t, c) at c2 + (t*C + c)*4, reached only through single-use view nodes
    if (xt->view_src != c2 || xt->view_offs != 0 || xt->ne[0] != nt || xt->ne[1] != C || xt->ne[2] != 1 || xt->ne[3] != 1 ||
            xt->nb[0] != (size_t) C*sizeof(float) || xt->nb[1] != sizeof(float)) {
        return false;
    }
    for (const ggml_tensor * t = xt; t != c2; t = t->src[0]) {
        if (!dsv4_hc_is_view_op(t) || !t->src[0] || kda_use_count(g, t) != 1) {
            return false;
        }
    }
    if (st->type != GGML_TYPE_F32 || ns < 1 || ns > KDA_CONV_ROWS_MAX_DST || st->ne[1] != C || st->ne[2] != 1 || st->ne[3] != 1 ||
            !ggml_is_contiguous(c3) || c3->ne[0] != ns + nt || c3->ne[1] != C) {
        return false;
    }
    m.c1 = c1; m.c2 = c2; m.c3 = c3;
    m.n_cpy = 0;
    m.last  = k3;
    for (int p = dsv4_hc_next(g, k3 + 1); p < n && m.n_cpy < KDA_CONV_ROWS_MAX_DST; p = dsv4_hc_next(g, p + 1)) {
        ggml_tensor * cp = g->nodes[p];
        if (cp->op != GGML_OP_CPY) {
            break;
        }
        const ggml_tensor * s = cp->src[0];
        const ggml_tensor * d = cp->src[1];
        if (s->view_src != c3 || s->type != GGML_TYPE_F32 || s->ne[0] != ns || s->ne[1] != C || s->ne[2] != 1 || s->ne[3] != 1 ||
                s->nb[0] != sizeof(float) || s->nb[1] != c3->nb[1] || s->view_offs % sizeof(float) != 0 ||
                (int64_t) (s->view_offs / sizeof(float)) + ns > ns + nt) {
            break;
        }
        if (d->type != GGML_TYPE_F32 || !ggml_is_contiguous(d) || ggml_nelements(d) != ns*C) {
            break;
        }
        m.cpy[m.n_cpy]   = cp;
        m.s_idx[m.n_cpy] = (int) (s->view_offs / sizeof(float));
        m.n_cpy++;
        m.last = p;
    }
    return true;
}

// the fused kernel reads q/k/v while it writes conv_input and the slots; the unfused graph let the allocator reuse
//     q/k/v memory for conv_input (and, without the hoist, v's for q/k). Decline on any overlap except the one the
//     kernel handles: a slot that IS the contiguous states memory (build_rs's single-slot view path).
static bool ggml_cuda_kda_conv_rows_disjoint(const ggml_cuda_kda_conv_rows_match & m) {
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const ggml_tensor * q  = m.c1->src[0];
    const ggml_tensor * k  = m.c1->src[1];
    const ggml_tensor * v  = m.c2->src[1];
    const ggml_tensor * st = m.c3->src[0];
    const ggml_tensor * in[4] = { q, k, v, st };
    for (const ggml_tensor * t : in) {
        if (overlap(m.c3, t)) {
            return false;
        }
    }
    if (m.mid && (overlap(v, q) || overlap(v, k))) {
        return false;
    }
    for (int a = 0; a < m.n_cpy; ++a) {
        const ggml_tensor * d = m.cpy[a]->src[1];
        if (overlap(d, q) || overlap(d, k) || overlap(d, v) || overlap(d, m.c3)) {
            return false;
        }
        if (overlap(d, st) && !(d->data == st->data && ggml_is_contiguous(st))) {
            return false;
        }
        for (int b = 0; b < a; ++b) {
            if (overlap(d, m.cpy[b]->src[1])) {
                return false;
            }
        }
    }
    return true;
}

// the tiled prefill kernel writes the slots from other blocks than the one that reads the states: no slot may alias them
static bool ggml_cuda_kda_conv_rows_slots_apart(const ggml_cuda_kda_conv_rows_match & m) {
    const ggml_tensor * st = m.c3->src[0];
    const char * s0 = (const char *) st->data;
    const char * s1 = s0 + ggml_nbytes(st);
    for (int a = 0; a < m.n_cpy; ++a) {
        const ggml_tensor * d = m.cpy[a]->src[1];
        const char * d0 = (const char *) d->data;
        const char * d1 = d0 + ggml_nbytes(d);
        if (d0 < s1 && s0 < d1) {
            return false;
        }
    }
    return true;
}

static int ggml_cuda_try_fuse_kda_conv_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (ggml_cuda_kda_conv_rows_disabled()) {
        return 0;
    }
    ggml_cuda_kda_conv_rows_match m;
    if (!ggml_cuda_kda_conv_rows_find(cgraph, i, m)) {
        return 0;
    }
    if (!ggml_cuda_kda_conv_rows_disjoint(m) || (m.c1->src[0]->ne[1] > KDA_CONV_ROWS_DECODE_MAX_NT && !ggml_cuda_kda_conv_rows_slots_apart(m))) {
        // expected only where graph_optimize's alloc deps did not run (an RPC server's graphs are allocated by the client)
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: %s: conv_input or a slot overlaps q/k/v, unfused path (logged once)\n", __func__, m.c3->name);
        }
        ggml_cuda_fusion_decline_count("kda_conv_rows_alias", 0);
        return 0;
    }
    // v's GEMV (no hoist: it sits between the two concats) runs first, as in the graph; the check above made sure
    // it does not land on q or k, which the unfused graph had already consumed at that point
    if (m.mid && !ggml_cuda_compute_forward(*cuda_ctx, m.mid)) {
        GGML_ABORT("%s: op not supported %s (%s)", __func__, m.mid->name, ggml_op_name(m.mid->op));
    }
    ggml_cuda_kda_conv_rows_args a = {};
    a.q = m.c1->src[0];
    a.k = m.c1->src[1];
    a.v = m.c2->src[1];
    a.states = m.c3->src[0];
    a.conv_input = m.c3;
    a.n_dst = m.n_cpy;
    for (int kk = 0; kk < m.n_cpy; ++kk) {
        a.dst[kk]   = (float *) m.cpy[kk]->src[1]->data;
        a.s_idx[kk] = m.s_idx[kk];
    }
    ggml_cuda_op_kda_conv_rows(*cuda_ctx, a);
    return m.last - i;
}

bool ggml_cuda_fd_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return ggml_backend_buffer_is_cuda(buffer);
}

#if defined(GGML_USE_HIP)
// Decode fusion: GET_ROWS(pooled_rd [F16], pool_reps [I32]) -> (reshape views) -> LIGHTNING_INDEXER (n_batch <= 8).
// Reads F16 pooled K directly via pool_reps and promotes to F32 on load (bit-exact with k_get_rows_float + decode_f32),
// eliminating 12 get_rows launches/step and halving indexer K L2 footprint at 98k (12.6 -> 6.3 MB).
// GGML_CUDA_LI_F16_FUSE=0 disables.
static int ggml_cuda_try_fuse_li_f16_idx(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = !(getenv("GGML_CUDA_LI_F16_FUSE") && atoi(getenv("GGML_CUDA_LI_F16_FUSE")) == 0);
    static const bool li_dec_on = !(getenv("GGML_CUDA_LI_DECODE") && atoi(getenv("GGML_CUDA_LI_DECODE")) == 0);
    if (!on || !li_dec_on) {
        return 0;
    }
    const ggml_tensor * gr = cgraph->nodes[i];
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || !dsv4_hc_uses1(cgraph, i)) {
        return 0;
    }
    const ggml_tensor * k_f16 = gr->src[0];
    const ggml_tensor * reps  = gr->src[1];
    if (!k_f16 || !reps || k_f16->type != GGML_TYPE_F16 || reps->type != GGML_TYPE_I32 ||
        k_f16->ne[0] != 128 || k_f16->nb[0] != sizeof(half) || reps->nb[0] != sizeof(int32_t) ||
        ((uintptr_t) k_f16->data % 4) != 0 || (k_f16->nb[1] % 4) != 0 || (k_f16->nb[2] % 4) != 0) {
        return 0;
    }
    const int j = dsv4_hc_next(cgraph, i + 1);
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_LIGHTNING_INDEXER) {
        return 0;
    }
    // Every intermediate view node between i and j must be a single-use view of gr
    for (int u = i + 1; u < j; ++u) {
        if (cgraph->nodes[u]->view_src != gr || !dsv4_hc_uses1(cgraph, u)) {
            return 0;
        }
    }
    ggml_tensor * li = cgraph->nodes[j];
    const ggml_tensor * q = li->src[0];
    const ggml_tensor * k = li->src[1];
    const ggml_tensor * w = li->src[2];
    const ggml_tensor * m = li->src[3];
    if (!q || !k || !w || !m || k->view_src != gr ||
        li->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16) {
        return 0;
    }
    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_pools  = li->ne[0];
    if (n_embd != 128 || (n_head != 32 && n_head != 64) || n_batch < 1 || n_batch > 8 ||
        k_f16->ne[3] != 1 || reps->ne[2] != 1 || reps->ne[3] != 1 ||
        reps->ne[0] != n_pools || reps->ne[1] != n_stream || k_f16->ne[2] != n_stream ||
        !dsv4_hc_disjoint(li, k_f16) || !dsv4_hc_disjoint(li, reps)) {
        return 0;
    }
    ggml_cuda_lightning_indexer_f16_idx(*cuda_ctx, li, k_f16, reps);
    return j - i;
}
#endif

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // rune diagnostics: GGML_CUDA_FUSE_SKIP_OPS=",OP1,OP2," skips every fusion that starts at a node of those ops
    // (ggml_op_desc names, e.g. ",RMS_NORM,ADD,"), for bisecting a layout-dependent fused/unfused difference
    static const char * skip_ops = getenv("GGML_CUDA_FUSE_SKIP_OPS");
    if (skip_ops) {
        const std::string key = std::string(",") + ggml_op_desc(node) + ",";
        if (strstr(skip_ops, key.c_str())) {
            return 0;
        }
    }

    if (node->op == GGML_OP_DSV4_HC_POST || node->op == GGML_OP_DSV4_HC_MIX) {
        const int skip = ggml_cuda_try_fuse_hc_norm(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    if (node->op == GGML_OP_MUL) {
        const int skip = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    // halo-hybrid: glm5next DSA indexer pool compressor, 9 launches -> 1 (kpool-compress.cu)
    if (node->op == GGML_OP_GET_ROWS) {
        // rune: off unless GGML_CUDA_FD_KPOOL / GGML_CUDA_FUSE_DENSE (it never matched before the fuse-dense fix)
        static const bool no_kpool = (getenv("GGML_CUDA_NO_KPOOL_COMPRESS") != nullptr && std::atoi(getenv("GGML_CUDA_NO_KPOOL_COMPRESS"))) ||
                                     !ggml_cuda_fd_on("GGML_CUDA_FD_KPOOL");
        ggml_cuda_kpool_compress_match km;
        if (!no_kpool && ggml_cuda_kpool_compress_match_graph(cgraph, i, km)) {
            ggml_cuda_op_kpool_compress(*cuda_ctx, km);
            ggml_cuda_fd_count(FD_KPOOL);
            return km.last - i;
        }
#if defined(GGML_USE_HIP)
        {
            const int skip = ggml_cuda_try_fuse_li_f16_idx(cuda_ctx, cgraph, i);
            if (skip > 0) {
                return skip;
            }
        }
#endif
    }

    if (node->op == GGML_OP_CONT) {
        const int skip = ggml_cuda_fd_try_topk_mask(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
        const int skip_t = ggml_cuda_fd_try_kda_tail(*cuda_ctx, cgraph, i, ggml_cuda_compute_forward);
        if (skip_t > 0) {
            return skip_t;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        const int skip = ggml_cuda_fd_try_kda_gate(*cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
        const int skip_b = ggml_cuda_fd_try_kda_beta(*cuda_ctx, cgraph, i);
        if (skip_b > 0) {
            return skip_b;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        const int skip = ggml_cuda_try_fuse_kda_conv_l2(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
        const int skip_ms = ggml_cuda_fd_try_conv_ms(*cuda_ctx, cgraph, i, ggml_cuda_compute_forward);
        if (skip_ms > 0) {
            return skip_ms;
        }
    }

    // GDN gate chain (qwen4exp build_delta_net), two thin F32 GEMVs on the same activation and their elementwise tails:
    //   [i+0] mul_mat(W_alpha, x) [i+1] reshape [i+2] add(dt) [i+3] softplus [i+4] mul(a) [i+5] reshape
    //   [i+6] mul_mat(W_beta, x)  [i+7] reshape [i+8] sigmoid
    // One launch (gdn-gate.cu) replaces the nine nodes for decode-size batches. GGML_GDN_GATE_FUSE=0 disables.
    static const bool gdn_gate_fuse = !(getenv("GGML_GDN_GATE_FUSE") && std::atoi(getenv("GGML_GDN_GATE_FUSE")) == 0);
    if (gdn_gate_fuse && node->op == GGML_OP_MUL_MAT && i + 8 < cgraph->n_nodes && node->src[0]->type == GGML_TYPE_F32) {
        std::initializer_list<enum ggml_op> gdn_gate_ops = {
            GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE,
            GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY };
        if (ggml_can_fuse_subgraph(cgraph, i, gdn_gate_ops, { i + 4, i + 5, i + 8 }) &&
            ggml_check_edges(cgraph, i, { {1,0,0}, {2,0,1}, {3,0,2}, {4,0,3}, {5,0,4}, {7,0,6}, {8,0,7} })) {
            const ggml_tensor * mm_a  = cgraph->nodes[i];
            ggml_tensor *       add   = cgraph->nodes[i + 2];
            const ggml_tensor * sp    = cgraph->nodes[i + 3];
            ggml_tensor *       gate  = cgraph->nodes[i + 4];
            const ggml_tensor * mm_b  = cgraph->nodes[i + 6];
            ggml_tensor *       sigm  = cgraph->nodes[i + 8];
            const ggml_tensor * w_a = mm_a->src[0];
            const ggml_tensor * w_b = mm_b->src[0];
            const ggml_tensor * x   = mm_a->src[1];
            const ggml_tensor * dt  = add->src[1];
            const ggml_tensor * a   = gate->src[1];
            const bool ok =
                ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS && ggml_get_unary_op(sigm) == GGML_UNARY_OP_SIGMOID &&
                mm_b->src[1] == x && w_b->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
                dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && sigm->type == GGML_TYPE_F32 &&
                w_a->ne[0] == x->ne[0] && w_b->ne[0] == x->ne[0] &&
                dt->ne[0] == w_a->ne[1] && ggml_nelements(dt) == w_a->ne[1] && a->ne[0] == w_a->ne[1] && ggml_nelements(a) == w_a->ne[1] &&
                ggml_nelements(gate) == w_a->ne[1]*x->ne[1] && ggml_nelements(sigm) == w_b->ne[1]*x->ne[1] &&
                ggml_is_contiguous(w_a) && ggml_is_contiguous(w_b) && ggml_is_contiguous(x) && ggml_is_contiguous(dt) &&
                ggml_is_contiguous(a) && ggml_is_contiguous(gate) && ggml_is_contiguous(sigm) &&
                w_a->ne[2] == 1 && w_a->ne[3] == 1 && w_b->ne[2] == 1 && w_b->ne[3] == 1 &&
                ggml_backend_buffer_is_cuda(w_a->buffer) && ggml_backend_buffer_is_cuda(w_b->buffer) &&   // plain device buffers (no split / host)
                add->src[0] == cgraph->nodes[i + 1] && gate->src[0] == sp;
            int out_nodes[] = { i + 4, i + 5, i + 8 };
            if (ok && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 9, out_nodes, 3, false, nullptr) &&
                ggml_cuda_op_gdn_gate_fused(*cuda_ctx, w_a, w_b, x, dt, a, gate, sigm)) {
                return 8;
            }
        }
    }

    // HyperConnection combine (qwen4exp build_hc_combine). Node order is ggml's DFS post-order;
    // the leading reshape(block_out) is a view the caller already skipped:
    //   [i+0] repeat(reshape(block_out))  [i+1] scale(inject)  [i+2] sigmoid  [i+3] scale
    //   [i+4] reshape(w)                  [i+5] mul(repeat, w) [i+6] add(residual, mul)
    // GGML_HC_FUSE_DISABLE=1 turns the HyperConnection fusions off for A/B measurement
    static const bool hc_fuse_disabled = getenv("GGML_HC_FUSE_DISABLE") != nullptr && std::atoi(getenv("GGML_HC_FUSE_DISABLE"));
    if (node->op == GGML_OP_REPEAT && !hc_fuse_disabled) {
        std::initializer_list<enum ggml_op> hc_combine_ops = {
            GGML_OP_REPEAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_ADD };
        // when only some rows are output (the trunk's last layer, every layer of the MTP head) the graph gathers
        // inject's rows first: REPEAT, GET_ROWS, SCALE, ... The gather runs as its own op, the other seven fuse.
        std::initializer_list<enum ggml_op> hc_combine_ops_gr = {
            GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_ADD };
        bool matched = false;
        int  gr = -1;   // 0: plain pattern, 1: with the gather
        if (i + 6 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, hc_combine_ops, { i + 6 })) {
            gr = 0;
        } else if (i + 7 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, hc_combine_ops_gr, { i + 7 })) {
            gr = 1;
        }
        if (gr >= 0) {
            const ggml_tensor * repeat = cgraph->nodes[i];
            ggml_tensor *       grows  = gr ? cgraph->nodes[i + 1] : nullptr;
            const ggml_tensor * scale1 = cgraph->nodes[i + gr + 1];
            const ggml_tensor * sigm   = cgraph->nodes[i + gr + 2];
            const ggml_tensor * scale2 = cgraph->nodes[i + gr + 3];
            const ggml_tensor * resh_w = cgraph->nodes[i + gr + 4];
            const ggml_tensor * mul    = cgraph->nodes[i + gr + 5];
            ggml_tensor *       add    = cgraph->nodes[i + gr + 6];

            const ggml_tensor * residual  = add->src[0];
            const ggml_tensor * block_out = repeat->src[0];   // reshape view of the block output
            const ggml_tensor * inject    = scale1->src[0];   // = grows when gathered

            const bool wired = ggml_get_unary_op(sigm) == GGML_UNARY_OP_SIGMOID && (!gr || inject == grows) &&
                (gr ? ggml_check_edges(cgraph, i, {{2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}, {6, 0, 0}, {6, 1, 5}, {7, 1, 6}})
                    : ggml_check_edges(cgraph, i, {{2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 0}, {5, 1, 4}, {6, 1, 5}}));

            const int64_t ne0 = add->ne[0], hc = add->ne[1], nt = add->ne[2];
            const bool shapes_ok = wired && add->ne[3] == 1 &&
                ggml_are_same_shape(residual, add) && ggml_are_same_shape(mul, add) && ggml_are_same_shape(repeat, add) &&
                block_out->ne[0] == ne0 && ggml_nelements(block_out) == ne0 * nt &&
                inject->ne[0] == hc && ggml_nelements(inject) == hc * nt &&
                resh_w->ne[0] == 1 && resh_w->ne[1] == hc && resh_w->ne[2] == nt;
            const bool types_ok = shapes_ok &&
                residual->type == GGML_TYPE_F32 && block_out->type == GGML_TYPE_F32 &&
                inject->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                scale1->type == GGML_TYPE_F32 && scale2->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32;
            const bool contig_ok = types_ok &&
                ggml_is_contiguous(residual) && ggml_is_contiguous(block_out) &&
                ggml_is_contiguous(inject) && ggml_is_contiguous(add) &&
                // block_out and inject are read at shifted indices: refuse any in-place overlap with the output
                !ggml_cuda_hc_ranges_overlap(add, block_out) && !ggml_cuda_hc_ranges_overlap(add, inject) &&
                // gathered variant: the unfused graph reads block_out (REPEAT) before the gather writes grows, so the
                // allocator may have placed grows on block_out's memory; here the gather runs first, so refuse overlap
                (!gr || (!ggml_cuda_hc_ranges_overlap(grows, block_out) && !ggml_cuda_hc_ranges_overlap(grows, residual)));

            if (contig_ok) {
                int out_nodes[] = { i + gr + 6 };
                // residual is read and written at the same index, so exact in-place reuse of its buffer is safe;
                // a shifted partial overlap is not, and still rejects
                const ggml_tensor * may_alias = (residual->data == add->data) ? residual : nullptr;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 7 + gr, out_nodes, 1, false, may_alias)) {
                    if (gr) {
                        const bool ok = ggml_cuda_compute_forward(*cuda_ctx, grows);   // the gather itself, unchanged
                        GGML_ASSERT(ok);
                    }
                    float s1, b1, s2, b2;
                    memcpy(&s1, (const float *) scale1->op_params + 0, sizeof(float));
                    memcpy(&b1, (const float *) scale1->op_params + 1, sizeof(float));
                    memcpy(&s2, (const float *) scale2->op_params + 0, sizeof(float));
                    memcpy(&b2, (const float *) scale2->op_params + 1, sizeof(float));
                    ggml_cuda_op_hc_combine(*cuda_ctx, residual, block_out, inject, s1, b1, s2, b2, add);
                    matched = true;
                }
            }
        }
        if (matched) {
            return 6 + gr;
        }
        // one-shot diagnostic: an hc_combine ADD within reach that did not fuse prints the real op sequence
        static bool hc_dbg = getenv("GGML_HC_FUSE_DEBUG") != nullptr;
        static bool hc_dbg_printed = false;
        if (hc_dbg && !hc_dbg_printed) {
            for (int k = 0; k <= 8 && i + k < cgraph->n_nodes; ++k) {
                const char * nm = cgraph->nodes[i + k]->name;
                if (strncmp(nm, "hc_combine", 10) == 0 || strncmp(nm, "mtp_hc_", 7) == 0) {
                    hc_dbg_printed = true;
                    std::string ops;
                    for (int j = -1; j <= k + 2 && i + j < cgraph->n_nodes; ++j) {
                        if (i + j >= 0) { ops += " "; ops += ggml_op_name(cgraph->nodes[i + j]->op); ops += "("; ops += cgraph->nodes[i + j]->name; ops += ")"; }
                    }
                    GGML_LOG_WARN("hc_combine NOT fused at node %d (%s): matched=%d ops from i-1:%s\n", i, nm, (int) matched, ops.c_str());
                    break;
                }
            }
        }
    }

    // HyperConnection grouped norm (qwen4exp build_hc_mix): rms_norm over [ne0, hc, nt] rows, then a reshape to
    // [hc*ne0, nt] and a mul with the [hc*ne0] gamma. The generic RMS_NORM+MUL fusion cannot see through the
    // reshape; route it through the same fused kernel with gamma viewed as [ne0, hc] (row-indexed broadcast).
    // Bit-identical: the fused kernel rounds (scale*x) then *gamma exactly like the two kernels it replaces.
    if (!hc_fuse_disabled && node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes) {
        std::initializer_list<enum ggml_op> hc_norm_ops = { GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL };
        if (ggml_can_fuse_subgraph(cgraph, i, hc_norm_ops, { i + 2 })) {
            ggml_tensor *       rms   = cgraph->nodes[i];
            const ggml_tensor * resh  = cgraph->nodes[i + 1];
            ggml_tensor *       mul   = cgraph->nodes[i + 2];
            const ggml_tensor * gamma = mul->src[1];
            const ggml_tensor * x     = rms->src[0];
            const int64_t ne0 = rms->ne[0];
            const int64_t hc  = rms->ne[1];
            const int64_t nt  = rms->ne[2];
            const bool ok = resh->src[0] == rms && mul->src[0] == resh &&
                rms->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                rms->ne[3] == 1 && ggml_is_contiguous(rms) && ggml_is_contiguous(mul) && ggml_is_contiguous(gamma) &&
                ggml_is_contiguous_rows(x) && x->nb[0] == sizeof(float) &&
                resh->ne[0] == hc*ne0 && resh->ne[1] == nt && resh->ne[2] == 1 && resh->ne[3] == 1 &&
                ggml_nelements(gamma) == hc*ne0 && gamma->ne[0] == hc*ne0 &&
                ggml_are_same_shape(mul, resh) && mul->data != nullptr && rms->data != nullptr;
            if (ok) {
                int out_nodes[] = { i + 2 };
                // the output may sit in x's buffer only if it is the very same range (each row reads its own x before writing)
                const ggml_tensor * may_alias = (x->data == mul->data) ? x : nullptr;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_nodes, 1, false, may_alias)) {
                    // gamma as [ne0, hc, 1, 1]: the fused kernel indexes it by (col, row % hc)
                    ggml_tensor gamma_v = *gamma;
                    gamma_v.ne[0] = ne0; gamma_v.ne[1] = hc; gamma_v.ne[2] = 1; gamma_v.ne[3] = 1;
                    gamma_v.nb[0] = sizeof(float); gamma_v.nb[1] = ne0*sizeof(float);
                    gamma_v.nb[2] = hc*ne0*sizeof(float); gamma_v.nb[3] = gamma_v.nb[2];
                    ggml_tensor mul_v = *mul;   // output node with rms as its direct operand and the viewed gamma
                    mul_v.src[0] = rms;
                    mul_v.src[1] = &gamma_v;
                    ggml_cuda_op_rms_norm_fused(*cuda_ctx, rms, &mul_v);
                    return 2;
                }
            }
        }
    }

    // HyperConnection low-rank megakernel (qwen4exp build_hc_mix, decode nt == 1, hc == 4). DFS order:
    //   [i+0] mul_mat(w_down, xn) [i+1] scale [i+2] silu [i+3] mul_mat(w_up, lo) [i+4] sigmoid [i+5] mul(xn, gate)
    //   [i+6] reshape [i+7] view [i+8] cont [i+9] view [i+10] add [i+11] view [i+12] add [i+13] view [i+14] add [i+15] scale
    // GGML_HC_MEGA_DISABLE=1 falls back to the per-op path (scale_silu + hc_mix_epilogue fusions still apply)
    static const bool hc_mega_disabled = getenv("GGML_HC_MEGA_DISABLE") != nullptr && std::atoi(getenv("GGML_HC_MEGA_DISABLE"));
    if (!hc_fuse_disabled && !hc_mega_disabled && node->op == GGML_OP_MUL_MAT && i + 15 < cgraph->n_nodes) {
        std::initializer_list<enum ggml_op> hc_mega_ops = {
            GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
            GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONT,
            GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_SCALE };
        if (ggml_can_fuse_subgraph(cgraph, i, hc_mega_ops, { i + 15 })) {
            const ggml_tensor * mm_down = cgraph->nodes[i];
            const ggml_tensor * scl_lo  = cgraph->nodes[i + 1];
            const ggml_tensor * silu    = cgraph->nodes[i + 2];
            const ggml_tensor * mm_up   = cgraph->nodes[i + 3];
            const ggml_tensor * sigm    = cgraph->nodes[i + 4];
            const ggml_tensor * mul     = cgraph->nodes[i + 5];
            const ggml_tensor * resh    = cgraph->nodes[i + 6];
            ggml_tensor *       scl     = cgraph->nodes[i + 15];
            const ggml_tensor * w_down  = mm_down->src[0];
            const ggml_tensor * xn      = mm_down->src[1];
            const ggml_tensor * w_up    = mm_up->src[0];
            const bool wired = ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 1, 2}, {4, 0, 3}, {5, 1, 4},
                {6, 0, 5}, {7, 0, 6}, {8, 0, 7}, {9, 0, 6}, {10, 0, 8}, {10, 1, 9}, {11, 0, 6}, {12, 0, 10}, {12, 1, 11},
                {13, 0, 6}, {14, 0, 12}, {14, 1, 13}, {15, 0, 14}});
            const int64_t ne0 = scl->ne[0];
            const int64_t hc  = 4;
            const int64_t nt  = scl->ne[1];
            // nt 2..4 (MTP verify): same per-column math as the ncols=nt mmvq path it replaces (GCN table: nwarps=2 for 1..4)
            static const bool hc_mega_mt_disabled = getenv("GGML_HC_MEGA_MT_DISABLE") != nullptr && std::atoi(getenv("GGML_HC_MEGA_MT_DISABLE"));
            bool ok = wired && nt >= 1 && nt <= (hc_mega_mt_disabled ? 1 : 4) && scl->ne[2] == 1 && scl->ne[3] == 1 &&
                ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && ggml_get_unary_op(sigm) == GGML_UNARY_OP_SIGMOID &&
                mul->src[0] == xn &&
                w_down->type == GGML_TYPE_Q8_0 && w_up->type == GGML_TYPE_Q8_0 &&
                xn->type == GGML_TYPE_F32 && scl->type == GGML_TYPE_F32 && mm_down->type == GGML_TYPE_F32 && mm_up->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w_down) && ggml_is_contiguous(w_up) && ggml_is_contiguous(xn) && ggml_is_contiguous(scl) &&
                xn->ne[0] == hc*ne0 && xn->ne[1] == nt && xn->ne[2] == 1 && xn->ne[3] == 1 &&
                w_down->ne[0] == hc*ne0 && w_down->ne[2] == 1 && w_down->ne[3] == 1 &&
                w_up->ne[0] == w_down->ne[1] && w_up->ne[1] == hc*ne0 && w_up->ne[2] == 1 && w_up->ne[3] == 1 &&
                resh->ne[0] == ne0 && resh->ne[1] == hc && resh->ne[2] == nt &&
                // replayed mmvq variants: full K loop for the down projection, small_k for the up projection (warp 64, nwarps 2)
                w_down->ne[0] / QK8_0 >= 32 && w_up->ne[0] / QK8_0 < 32 && w_up->ne[0] % QK8_0 == 0 &&
                ggml_cuda_info().devices[cuda_ctx->device].warp_size == 64;
            if (ok) {
                const int view_idx[4] = { 7, 9, 11, 13 };
                for (int cidx = 0; cidx < 4 && ok; ++cidx) {
                    const ggml_tensor * v = cgraph->nodes[i + view_idx[cidx]];
                    ok = v->ne[0] == ne0 && v->ne[1] == nt &&
                         v->nb[1] == (size_t) (hc * ne0 * sizeof(float)) &&
                         (const char *) v->data == (const char *) resh->data + cidx * ne0 * sizeof(float);
                }
            }
            // xn is read at j + c*ne0 (+ t*hc*ne0) by the block that writes dst[j (+ t*ne0)]: in-place is safe only for a
            // single token with an exact same base; with several tokens other blocks would read overwritten xn
            ok = ok && (!ggml_cuda_hc_ranges_overlap(scl, xn) || (nt == 1 && xn->data == scl->data));
            if (ok) {
                int out_nodes[] = { i + 15 };
                const ggml_tensor * may_alias = (nt == 1 && xn->data == scl->data) ? xn : nullptr;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 16, out_nodes, 1, false, may_alias)) {
                    float s_lo, b_lo, s_out, b_out;
                    memcpy(&s_lo,  (const float *) scl_lo->op_params + 0, sizeof(float));
                    memcpy(&b_lo,  (const float *) scl_lo->op_params + 1, sizeof(float));
                    memcpy(&s_out, (const float *) scl->op_params + 0, sizeof(float));
                    memcpy(&b_out, (const float *) scl->op_params + 1, sizeof(float));
                    ggml_cuda_op_hc_mix_mega(*cuda_ctx, w_down, w_up, xn, s_lo, b_lo, s_out, b_out, scl);
                    return 15;
                }
            }
        }
    }

    // HyperConnection mix epilogue (qwen4exp build_hc_mix, hc == 4), DFS order confirmed from the graph:
    //   [i+0] sigmoid(up) [i+1] mul(xn, gate) [i+2] reshape [i+3] view [i+4] cont
    //   [i+5] view [i+6] add [i+7] view [i+8] add [i+9] view [i+10] add [i+11] scale
    if (!hc_fuse_disabled && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        std::initializer_list<enum ggml_op> hc_mix_ops = {
            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONT,
            GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_SCALE };
        if (i + 11 < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, hc_mix_ops, { i + 11 })) {
            const ggml_tensor * sigm  = cgraph->nodes[i];
            const ggml_tensor * mul   = cgraph->nodes[i + 1];
            const ggml_tensor * resh  = cgraph->nodes[i + 2];
            ggml_tensor *       scl   = cgraph->nodes[i + 11];
            const ggml_tensor * up = sigm->src[0];
            const ggml_tensor * xn = mul->src[0];
            const bool wired = ggml_check_edges(cgraph, i, {{1, 1, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3},
                {5, 0, 2}, {6, 0, 4}, {6, 1, 5}, {7, 0, 2}, {8, 0, 6}, {8, 1, 7}, {9, 0, 2}, {10, 0, 8}, {10, 1, 9}, {11, 0, 10}});
            const int64_t ne0 = scl->ne[0], nt = scl->ne[1];
            const int64_t hc  = 4;
            bool ok = wired && scl->ne[2] == 1 && scl->ne[3] == 1 &&
                ggml_are_same_shape(xn, up) && xn->ne[0] == hc * ne0 && xn->ne[1] == nt && xn->ne[2] == 1 && xn->ne[3] == 1 &&
                resh->ne[0] == ne0 && resh->ne[1] == hc && resh->ne[2] == nt &&
                xn->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && scl->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(xn) && ggml_is_contiguous(up) && ggml_is_contiguous(scl);
            // the four stream views must select rows 0, ne0, 2*ne0, 3*ne0 of each token block, in order
            if (ok) {
                const int view_idx[4] = { 3, 5, 7, 9 };
                for (int cidx = 0; cidx < 4 && ok; ++cidx) {
                    const ggml_tensor * v = cgraph->nodes[i + view_idx[cidx]];
                    ok = v->ne[0] == ne0 && v->ne[1] == nt &&
                         v->nb[1] == (size_t) (hc * ne0 * sizeof(float)) &&
                         (const char *) v->data == (const char *) resh->data + cidx * ne0 * sizeof(float);
                }
            }
            // xn and up are read at c*ne0 offsets: in-place is safe only for a single token with an exact same base
            auto alias_ok = [&](const ggml_tensor * src) {
                return !ggml_cuda_hc_ranges_overlap(scl, src) || (nt == 1 && src->data == scl->data);
            };
            ok = ok && alias_ok(xn) && alias_ok(up);
            if (ok) {
                int out_nodes[] = { i + 11 };
                // up is read at shifted indices (c*ne0), so in-place reuse of its buffer is only safe for a
                // single token (decode): then the sole coinciding read (c == 0) is the same thread's own element
                const ggml_tensor * may_alias = (nt == 1 && up->data == scl->data) ? up : nullptr;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 12, out_nodes, 1, false, may_alias)) {
                    float s, b;
                    memcpy(&s, (const float *) scl->op_params + 0, sizeof(float));
                    memcpy(&b, (const float *) scl->op_params + 1, sizeof(float));
                    ggml_cuda_op_hc_mix_epilogue(*cuda_ctx, xn, up, hc, s, b, scl);
                    return 11;
                }
            }
        }
    }

    // generic scale -> silu pair (qwen4exp hc_mix low-rank path emits one per hc_mix)
    if (!hc_fuse_disabled && node->op == GGML_OP_SCALE && i + 1 < cgraph->n_nodes) {
        std::initializer_list<enum ggml_op> scale_silu_ops = { GGML_OP_SCALE, GGML_OP_UNARY };
        if (ggml_can_fuse_subgraph(cgraph, i, scale_silu_ops, { i + 1 })) {
            const ggml_tensor * scl = cgraph->nodes[i];
            ggml_tensor *       act = cgraph->nodes[i + 1];
            if (ggml_get_unary_op(act) == GGML_UNARY_OP_SILU && act->src[0] == scl &&
                scl->src[0]->type == GGML_TYPE_F32 && scl->type == GGML_TYPE_F32 && act->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(scl->src[0]) && ggml_is_contiguous(act) && ggml_are_same_shape(scl->src[0], act)) {
                int out_nodes[] = { i + 1 };
                const ggml_tensor * may_alias = (scl->src[0]->data == act->data) ? scl->src[0] : nullptr; // same-index in-place
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1, false, may_alias)) {
                    float s, b;
                    memcpy(&s, (const float *) scl->op_params + 0, sizeof(float));
                    memcpy(&b, (const float *) scl->op_params + 1, sizeof(float));
                    ggml_cuda_op_scale_silu(*cuda_ctx, scl->src[0], s, b, act);
                    return 1;
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            if (match.add_dst) {
                const int add_idx = i + match.node_count;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count + 1, &add_idx, 1, false, match.addend)) {
                    ggml_cuda_fuse_moe_count('E');
                    ggml_cuda_op_moe_weighted_reduction(
                        *cuda_ctx, match.experts, match.expert_scale, match.weights, match.add_dst, match.addend);
                    return match.node_count;
                }
            }
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        const int skip = ggml_cuda_try_fuse_kda_conv_rows(cuda_ctx, cgraph, i);
        if (skip > 0) {
            return skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // rune diagnostics: GGML_CUDA_NO_MMV_FUSE=1 skips the mul_mat(_vec) + glu / bias / scale fusions below (A/B of
    // the fused path against the unfused graph; a layout-dependent memory-range decline takes the unfused path)
    static const bool no_mmv_fuse = getenv("GGML_CUDA_NO_MMV_FUSE") && atoi(getenv("GGML_CUDA_NO_MMV_FUSE")) != 0;
    static const std::vector<ggml_op> mmv_fuse_ops = no_mmv_fuse ? std::vector<ggml_op>{} : std::vector<ggml_op>{ GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : mmv_fuse_ops) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up) || (op == GGML_OP_MUL_MAT && ggml_cuda_fuse_moe_c_ok(up, gate, glu))) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : mmv_fuse_ops) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : mmv_fuse_ops) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph_in, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;
    bool use_cuda_graph = use_cuda_graph_in;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            {
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                    ggml_cuda_lock_cv.notify_all();
                }
            }
            // pool memory unmapped DURING the capture (a full pool evicting a buffer): a recorded kernel may hold
            // that address, so the capture is discarded and the graph runs eagerly this time; growth alone is fine
            static const int harden = getenv("GGML_CUDA_GRAPH_HARDEN") ? atoi(getenv("GGML_CUDA_GRAPH_HARDEN")) : 15;
            const uint64_t f16_evict_now = ggml_cuda_f16_weight_cache_evict_epoch(cuda_ctx->device);
            if ((harden & 2) && (cuda_ctx->pool_free_epoch_all() != graph->pool_free_epoch ||
                                 f16_evict_now != graph->f16_cache_evict_epoch)) {
                GGML_LOG_WARN("cuda graph dev%d: pool or F16 weight-cache memory freed during capture, running eagerly\n", cuda_ctx->device);
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
                graph->warmup_complete = false;
                use_cuda_graph = false;
                graph_evaluated_or_captured = false;
                // host-side state filled in during the capture: the q8 activation cache and convert_scratch hold
                // entries whose quantize kernels were only recorded, never executed - drop them before eager re-run
                ggml_cuda_q8_cache_end(*cuda_ctx);
                ggml_cuda_q8_cache_begin(*cuda_ctx);
                cuda_ctx->convert_scratch_clear();
            } else if (harden & 1) {
                graph->pool_epoch            = (harden & 4) ? cuda_ctx->pool_epoch_all() : cuda_ctx->pool().epoch; // growth during the capture is already recorded in it
                graph->f16_cache_evict_epoch = f16_evict_now;
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        static const bool skip_first_upd = !(getenv("GGML_CUDA_GRAPH_SKIP_FIRST_UPD") && atoi(getenv("GGML_CUDA_GRAPH_SKIP_FIRST_UPD")) == 0);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
            if (!skip_first_upd && cuda_graph_update_required) {
                ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
            }
        } else if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_dsv4_hc_mix_scratch_init(*cuda_ctx);   // once per context, before any capture

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call.
                // GGML_CUDA_GRAPH_WARMUP=0 captures on the first call instead: with shape-complete keys a new key is a
                // new batch shape / KV length, and two eager runs of a 2300-node decode graph cost more than one capture.
                static const int warmup_calls = getenv("GGML_CUDA_GRAPH_WARMUP") ? atoi(getenv("GGML_CUDA_GRAPH_WARMUP")) : 2;
                if (!properties_changed || warmup_calls <= 1) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    // outside any capture: the events bracket the graph launch / eager kernels on the stream
    const int tm_graph = ggml_cuda_split_timing_begin(cuda_ctx->device, cuda_ctx->stream(), 0, cgraph->n_nodes);

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    // GGML_CUDA_GRAPH_DUMP=<n_nodes>: print the nodes of the first graph with exactly that many nodes (diagnostics)
    static const int dump_n = getenv("GGML_CUDA_GRAPH_DUMP") ? atoi(getenv("GGML_CUDA_GRAPH_DUMP")) : 0;
    static bool dumped = false;
    if (dump_n > 0 && !dumped && cgraph->n_nodes == dump_n) {
        dumped = true;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            GGML_LOG_WARN("graph dump dev%d node %4d %-12s %-28s [%lld,%lld,%lld,%lld] %s src0=%s\n", cuda_ctx->device, i, ggml_op_name(n->op),
                n->name, (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3], ggml_type_name(n->type),
                n->src[0] ? n->src[0]->name : "-");
        }
    }
    ggml_cuda_q8_cache_begin(*cuda_ctx);
    // GGML_CUDA_GRAPH_STATS=1: per-device counts of graph launches by kind (reused exec / re-captured / eager) and the
    // host time of re-captures, logged every 1000 computes. Diagnostics only.
    static const bool graph_stats = getenv("GGML_CUDA_GRAPH_STATS") && atoi(getenv("GGML_CUDA_GRAPH_STATS")) != 0;
    static int64_t gs_n[GGML_CUDA_MAX_DEVICES][3] = {};
    static double  gs_t[GGML_CUDA_MAX_DEVICES][3] = {};
    const int64_t gs_t0 = graph_stats ? ggml_time_us() : 0;
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    ggml_cuda_split_timing_end(cuda_ctx->device, cuda_ctx->stream(), tm_graph);
    if (ggml_host_trace_on()) {
        // 0 = replayed instance, 1 = (re)captured, 2 = eager (warmup / not graph-compatible)
        ggml_host_trace("g_kind", cuda_ctx->device, !use_cuda_graph ? 2 : (cuda_graph_update_required ? 1 : 0));
    }
    if (graph_stats) {
        const int kind = !use_cuda_graph ? 2 : (cuda_graph_update_required ? 1 : 0);
        const int d = cuda_ctx->device;
        gs_n[d][kind]++; gs_t[d][kind] += ggml_time_us() - gs_t0;
        const int64_t tot = gs_n[d][0] + gs_n[d][1] + gs_n[d][2];
        if (tot % 1000 == 0) {
            GGML_LOG_WARN("cuda graph stats dev%d: reused %lld (%.2f ms avg) | re-captured %lld (%.2f ms avg) | eager %lld (%.2f ms avg) | nodes %d | keys %zu\n", d,
                (long long) gs_n[d][0], gs_n[d][0] ? gs_t[d][0]/gs_n[d][0]/1e3 : 0.0, (long long) gs_n[d][1], gs_n[d][1] ? gs_t[d][1]/gs_n[d][1]/1e3 : 0.0,
                (long long) gs_n[d][2], gs_n[d][2] ? gs_t[d][2]/gs_n[d][2]/1e3 : 0.0, cgraph->n_nodes, cuda_ctx->cuda_graphs.size());
        }
    }
    ggml_cuda_q8_cache_end(*cuda_ctx);
    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        ggml_cuda_set_device(cuda_ctx->device);   // the event may belong to another device (scheduler source-stream waits)
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// [TAG_CONVERT_SCRATCH] (#34122)
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

static void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled) {
        return;
    }

    struct producer_info {
        ggml_tensor * mul;
        int norm;
        int last;
    };
    constexpr int MAX_STACK_PRODUCERS = 128;
    producer_info stack_buf[MAX_STACK_PRODUCERS];
    std::vector<producer_info> heap_buf;
    producer_info * producers = stack_buf;
    int n_producers = 0;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        mul->extra = nullptr;

        const int64_t ne0 = mul->ne[0];
        // skip norms already fused into DSV4_HC_MIX at decode
        if (mul->type != GGML_TYPE_F32 || ne0 % QK8_1 != 0 || ne0 > 4*4096 ||
            (node->src[0] != nullptr && node->src[0]->view_src != nullptr && node->src[0]->view_src->op == GGML_OP_DSV4_HC_MIX)) {
            continue;
        }
        if (n_producers == MAX_STACK_PRODUCERS) {
            heap_buf.assign(stack_buf, stack_buf + MAX_STACK_PRODUCERS);
        }
        if (n_producers >= MAX_STACK_PRODUCERS) {
            heap_buf.push_back({ mul, i, -1 });
            producers = heap_buf.data();
        } else {
            stack_buf[n_producers] = { mul, i, -1 };
        }
        ++n_producers;
        mul->extra = (void *) (uintptr_t) n_producers;
    }

    if (n_producers == 0) {
        return;
    }

    for (int j = producers[0].norm + 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src1 = node->src[1];
        const ggml_tensor * prod = ggml_cuda_convert_producer(src1);
        if (prod->op != GGML_OP_MUL || prod->extra == nullptr) {
            continue;
        }
        const uintptr_t tag = (uintptr_t) prod->extra;
        if (tag == 0 || tag > (uintptr_t) n_producers) {
            continue;
        }
        producer_info & info = producers[tag - 1];
        if (info.mul != prod || j <= info.norm + 1 || prod->ne[0] != src1->ne[0]) {
            continue;
        }
        if (!ggml_is_quantized(node->src[0]->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        info.last = std::max(info.last, ggml_cuda_convert_chain_end(cgraph, j));
    }

    for (int p = 0; p < n_producers; ++p) {
        producer_info & info = producers[p];
        if (info.last < 0) {
            info.mul->extra = nullptr;
            continue;
        }
        const int64_t ne0_padded = GGML_PAD(info.mul->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        info.mul->extra = scratch;
        scratch->extra  = info.mul;
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!disable_fusion) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) {
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                continue;
            }

            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            if (match.add_dst != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.add_dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.add_dst);
            }
            i += match.node_count - 1;
        }
    }

    if (!disable_fusion) {
        ggml_cuda_fd_alloc_deps(*cuda_ctx, cgraph, params);
    }

    // rune: GGML_CUDA_FUSE_DEPS=1 (default off) keeps the inputs of fusions whose fused and unfused results differ
    // (topk-moe; the gate/up/GLU mat-vec) alive until their outputs are allocated, so the memory-range check never
    // declines them and the numerics no longer depend on the compute-buffer layout (which LLAMA_PP_RESERVE_FULL,
    // GGML_CUDA_FUSE_DENSE's own alloc deps, the reservation history ... all change).
    //   topk-moe: the weights/ids outputs overlapped ffn_moe_logits (allowed only up to TOPK_MOE_ROWS_PER_BLOCK rows)
    //   gate/up/GLU (MUL_MAT, MUL_MAT, GLU): the GLU output overlapped the shared activation (measured exact either
    //   way; kept so the decline counters stay quiet)
    //   hc_mix + norm tail: the MUL output overlapping x / mix (not seen on rune yet; the fallback is not exact)
    static const bool fuse_deps = getenv("GGML_CUDA_FUSE_DEPS") && atoi(getenv("GGML_CUDA_FUSE_DEPS")) != 0;
    if (!disable_fusion && fuse_deps) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * node = cgraph->nodes[i];
            if (node->op == GGML_OP_UNARY || node->op == GGML_OP_SOFT_MAX) {
                ggml_cuda_topk_moe_args args;
                if (ggml_cuda_topk_moe_fusion(cgraph, i, args) && !args.delayed_softmax) {
                    const int n_act  = args.sigmoid ? 1 : args.sqrt_softplus ? 2 : 1;
                    const int i_prob = i + n_act - 1;
                    const int i_ids  = args.prob_bias ? i_prob + 4 : i_prob + 3;
                    const int n_ops  = n_act + (args.prob_bias ? 5 : 4) + (args.norm ? 5 : 0) + (args.scale ? 1 : 0);
                    const int i_w    = i + n_ops - 1;
                    if (i_w < cgraph->n_nodes && node->src[0] != nullptr) {
                        params->add_alloc_dep(params->user_data, node->src[0], cgraph->nodes[i_ids]);
                        params->add_alloc_dep(params->user_data, node->src[0], cgraph->nodes[i_w]);
                    }
                }
            }
            static const bool fuse_deps_extra = !(getenv("GGML_CUDA_FUSE_DEPS_EXTRA") && atoi(getenv("GGML_CUDA_FUSE_DEPS_EXTRA")) == 0);
            // hc_post + hc_mix (+ norm tail) at decode widths (nt <= 8): keeping px/pr/pp/pc alive across mix/mul
            // costs only ~512 KiB at nt<=8 (avoids 32 MiB prefill overhead) and eliminates hc_post_check declines.
            if (fuse_deps_extra && node->op == GGML_OP_DSV4_HC_POST && node->ne[2] <= 8) {
                const int im = dsv4_hc_next(cgraph, i + 1);
                if (im < cgraph->n_nodes && cgraph->nodes[im]->op == GGML_OP_DSV4_HC_MIX && cgraph->nodes[im]->src[0] == node) {
                    ggml_tensor * mix = cgraph->nodes[im];
                    for (int s = 0; s < 4; ++s) {
                        if (node->src[s] != nullptr) {
                            params->add_alloc_dep(params->user_data, node->src[s], mix);
                        }
                    }
                    const int ir = dsv4_hc_next(cgraph, im + 1);
                    if (ir + 1 < cgraph->n_nodes && cgraph->nodes[ir]->op == GGML_OP_RMS_NORM && cgraph->nodes[ir + 1]->op == GGML_OP_MUL &&
                            cgraph->nodes[ir]->src[0] != nullptr && cgraph->nodes[ir]->src[0]->view_src == mix) {
                        for (int s = 0; s < 4; ++s) {
                            if (node->src[s] != nullptr) {
                                params->add_alloc_dep(params->user_data, node->src[s], cgraph->nodes[ir + 1]);
                            }
                        }
                    }
                }
            }
            // hc_mix + its pre-mix row's RMS_NORM -> MUL (ggml_cuda_try_fuse_hc_norm): the fused norm is not the
            // standalone rms_norm bit for bit, and the tail is declined when the MUL output lands on x / mix
            if (node->op == GGML_OP_DSV4_HC_MIX) {
                const int ir = dsv4_hc_next(cgraph, i + 1);
                if (ir + 1 < cgraph->n_nodes && cgraph->nodes[ir]->op == GGML_OP_RMS_NORM && cgraph->nodes[ir + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[ir]->src[0] != nullptr && cgraph->nodes[ir]->src[0]->view_src == node) {
                    params->add_alloc_dep(params->user_data, node->src[0], cgraph->nodes[ir + 1]);
                    params->add_alloc_dep(params->user_data, node, cgraph->nodes[ir + 1]);
                }
            }
            // kda_conv_l2 (decode, n_t <= 8): keep conv_in alive across silu/l2[0]/l2[1], and silu alive across l2[0]/l2[1]
            if (fuse_deps_extra && node->op == GGML_OP_SSM_CONV && node->ne[1] <= 8 && node->src[0] != nullptr) {
                const int j3 = dsv4_hc_next(cgraph, i + 1);
                if (j3 < cgraph->n_nodes && dsv4_hc_unary(cgraph->nodes[j3], GGML_UNARY_OP_SILU) && cgraph->nodes[j3]->src[0] == node) {
                    ggml_tensor * silu = cgraph->nodes[j3];
                    const int j4 = dsv4_hc_next(cgraph, j3 + 1);
                    const int j5 = j4 < cgraph->n_nodes ? dsv4_hc_next(cgraph, j4 + 1) : cgraph->n_nodes;
                    if (j5 < cgraph->n_nodes && cgraph->nodes[j4]->op == GGML_OP_L2_NORM && cgraph->nodes[j5]->op == GGML_OP_L2_NORM &&
                            cgraph->nodes[j4]->src[0] != nullptr && cgraph->nodes[j4]->src[0]->view_src == silu &&
                            cgraph->nodes[j5]->src[0] != nullptr && cgraph->nodes[j5]->src[0]->view_src == silu) {
                        params->add_alloc_dep(params->user_data, node->src[0], silu);
                        params->add_alloc_dep(params->user_data, node->src[0], cgraph->nodes[j4]);
                        params->add_alloc_dep(params->user_data, node->src[0], cgraph->nodes[j5]);
                        params->add_alloc_dep(params->user_data, silu, cgraph->nodes[j4]);
                        params->add_alloc_dep(params->user_data, silu, cgraph->nodes[j5]);
                    }
                }
            }
            // li_f16_idx (decode): keep GET_ROWS(pooled_rd, pool_reps)'s pool_reps alive across LIGHTNING_INDEXER
            if (fuse_deps_extra && node->op == GGML_OP_GET_ROWS && node->src[1] != nullptr) {
                const int jl = dsv4_hc_next(cgraph, i + 1);
                if (jl < cgraph->n_nodes && cgraph->nodes[jl]->op == GGML_OP_LIGHTNING_INDEXER &&
                        cgraph->nodes[jl]->src[1] != nullptr && cgraph->nodes[jl]->src[1]->view_src == node) {
                    params->add_alloc_dep(params->user_data, node->src[1], cgraph->nodes[jl]);
                }
            }
            if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                    cgraph->nodes[i + 2]->op == GGML_OP_GLU && node->src[1] == cgraph->nodes[i + 1]->src[1]) {
                params->add_alloc_dep(params->user_data, node->src[1], cgraph->nodes[i + 2]);
            }
        }
    }

    // keep q/k/v of the KDA conv-input assembly alive until conv_input is allocated, so the fused kernel
    // (ggml_cuda_try_fuse_kda_conv_rows) never finds conv_input placed over them and has to fall back
    if (!disable_fusion && !ggml_cuda_kda_conv_rows_disabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_kda_conv_rows_match m;
            if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !ggml_cuda_kda_conv_rows_find(cgraph, i, m)) {
                continue;
            }
            params->add_alloc_dep(params->user_data, m.c1->src[0], m.c3);
            params->add_alloc_dep(params->user_data, m.c1->src[1], m.c3);
            params->add_alloc_dep(params->user_data, m.c2->src[1], m.c3);
            i = m.last;
        }
    }
#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!disable_fusion && !enable_graph_optimization) {
        ggml_cuda_convert_add_scratch(cgraph, params);
    }

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0])) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_MIX:
            return op->src[0]->type == GGML_TYPE_F32 && (op->src[1]->type == GGML_TYPE_Q8_0 || op->src[1]->type == GGML_TYPE_F32) &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                4*op->src[0]->ne[0] == 16*1024 && op->src[0]->nb[1] % 16 == 0 && op->src[0]->nb[2] % 16 == 0;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_SPARSE_ATTN:
            return ggml_cuda_sparse_attn_supported(dev_ctx->device, op);
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
