#!/usr/bin/env bash
# Mandatory Pre-Push / Pre-Deploy Tier 1 + Tier 2 Gate for GLM-5.3-Flash (rune, 10x MI100 / gfx908).
# Runs safely without taking down prod by targeting RUNE_TEST_GPU (default 1, >18 GiB free).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
GPU="${RUNE_TEST_GPU:-1}"

echo "================================================================"
echo " GLM-5.3 Rune Gate (Tier 1 CPU/Unit + Tier 2 HIP Spill/Kernels)"
echo " BUILD=$BUILD | HIP_VISIBLE_DEVICES=$GPU"
echo "================================================================"

echo "[1/5] HIP Register Spill Gate (gfx908)..."
python3 "$ROOT/scripts/check_hip_spills.py" "$BUILD" \
    mtp-shortlist.cu argsort.cu mmvq-moe.cu mm-thin-f16.cu \
    dsv4-hc.cu hc-fused.cu sparse-attn.cu top-k.cu fuse-dense.cu
python3 "$ROOT/scripts/check_hip_spills.py" --vgpr-only "$BUILD" \
    gated_delta_net.cu

echo "[2/5] Tier 1: State Blob THP/MADV_NOHUGEPAGE + Recycle Pool Gate..."
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 LLAMA_CKPT_RECYCLE=0 "$BUILD/bin/test-state-blob"
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 LLAMA_CKPT_RECYCLE=1 "$BUILD/bin/test-state-blob"

echo "[3/5] Tier 1: Core CPU & Sampling/Alloc/Arch Unit Tests..."
"$BUILD/bin/test-sampling" >/dev/null && echo "  [OK] test-sampling"
"$BUILD/bin/test-alloc"    >/dev/null && echo "  [OK] test-alloc"
"$BUILD/bin/test-batch-alloc" >/dev/null && echo "  [OK] test-batch-alloc"
LLAMA_DECODE_GROUPS_BY_SEQ=1 "$BUILD/bin/test-batch-alloc" >/dev/null && echo "  [OK] test-batch-alloc (BY_SEQ=1)"
HIP_VISIBLE_DEVICES="$GPU" "$BUILD/bin/test-llama-archs" -b ROCm0 -a glm4moe >/dev/null && echo "  [OK] test-llama-archs (glm4moe ROCm0)"
HIP_VISIBLE_DEVICES="$GPU" "$BUILD/bin/test-llama-archs" -b ROCm0 -a deepseek2 >/dev/null && echo "  [OK] test-llama-archs (deepseek2 ROCm0)"
if [ -x "$BUILD/bin/test-mtmd-impl" ]; then
    "$BUILD/bin/test-mtmd-impl" >/dev/null && echo "  [OK] test-mtmd-impl"
fi

echo "[4/5] Tier 2: Custom Diverged HIP Kernel & Regression Suite..."
HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_FUSE_MOE=1 GGML_MOE_V2=1 GGML_CUDA_GRAPH_MAX_BATCH=256 "$BUILD/bin/test-rune-kernels"

echo "[5/5] Tier 2: Targeted ROCm0 test-backend-ops (Diverged Ops)..."
for op in ARGSORT DSV4_HC_PRE DSV4_HC_POST GATED_DELTA_NET LIGHTNING_INDEXER TOP_K; do
    HIP_VISIBLE_DEVICES="$GPU" "$BUILD/bin/test-backend-ops" test -b ROCm0 -o "$op" >/dev/null
    echo "  [OK] test-backend-ops ($op)"
done

echo "================================================================"
echo " ALL GLM-5.3 TIER 1 + TIER 2 GATES PASSED"
echo "================================================================"
