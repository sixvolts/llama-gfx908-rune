#include "common.cuh"
#include "internal-ops.cuh"
#include "mtp-shortlist.cuh"

#include <cstring>

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*compute)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_mtp_sign_build",      ggml_cuda_internal_mtp_sign_build_supported,      ggml_cuda_internal_mtp_sign_build      },
    { "ggml_internal_mtp_hadamard_x",         ggml_cuda_internal_mtp_hadamard_x_supported,         ggml_cuda_internal_mtp_hadamard_x         },
    { "ggml_internal_mtp_prep_hadamard_nxb",  ggml_cuda_internal_mtp_prep_hadamard_nxb_supported,  ggml_cuda_internal_mtp_prep_hadamard_nxb  },
    { "ggml_internal_mtp_sign_shortlist",  ggml_cuda_internal_mtp_sign_shortlist_supported,  ggml_cuda_internal_mtp_sign_shortlist  },
    { "ggml_internal_mtp_gather_gemv",     ggml_cuda_internal_mtp_gather_gemv_supported,     ggml_cuda_internal_mtp_gather_gemv     },
    { "ggml_internal_mtp_shortlist_topk",  ggml_cuda_internal_mtp_shortlist_topk_supported,  ggml_cuda_internal_mtp_shortlist_topk  },
    { "ggml_internal_mtp_unpack_topk_ids", ggml_cuda_internal_mtp_unpack_topk_ids_supported, ggml_cuda_internal_mtp_unpack_topk_ids },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(id, iop.id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->compute(ctx, dst);
    return true;
}
