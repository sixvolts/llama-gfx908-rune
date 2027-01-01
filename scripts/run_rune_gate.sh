#!/usr/bin/env bash
# Mandatory Pre-Push / Pre-Deploy Tier 1 + Tier 2 Gate for NemoChonk (rune, 10x MI100 / gfx908).
# Runs safely without taking down prod by targeting RUNE_TEST_GPU (default 1, >18 GiB free).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
GPU="${RUNE_TEST_GPU:-1}"

echo "================================================================"
echo " Unified MI100 Rune Gate (Tier 1 CPU/Unit + Tier 2 HIP Kernels)"
echo " BUILD=$BUILD | HIP_VISIBLE_DEVICES=$GPU"
echo "================================================================"

echo "[1/5] HIP Register Spill Gate (gfx908)..."
python3 "$ROOT/scripts/check_hip_spills.py" "$BUILD" \
    argsort.cu dsv4-hc.cu top-k.cu allreduce.cu mmvq.cu sparse-attn.cu mmvq-moe.cu mm-thin-f16.cu
python3 "$ROOT/scripts/check_hip_spills.py" --vgpr-only "$BUILD" \
    mtp-shortlist.cu gated_delta_net.cu

echo "[2/5] Tier 1: State Blob THP/MADV_NOHUGEPAGE Gate..."
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 "$BUILD/bin/test-state-blob"

echo "[3/5] Tier 1: Core CPU, Sampling, Alloc, Server & Arch Tests..."
"$BUILD/bin/test-sampling"         >/dev/null && echo "  [OK] test-sampling"
"$BUILD/bin/test-alloc"            >/dev/null && echo "  [OK] test-alloc"
"$BUILD/bin/test-batch-alloc"      >/dev/null && echo "  [OK] test-batch-alloc"
"$BUILD/bin/test-server-component" >/dev/null && echo "  [OK] test-server-component"
HIP_VISIBLE_DEVICES="$GPU" "$BUILD/bin/test-llama-archs" -b ROCm0 -a '^(nemochonk|glm5-next)$' >/dev/null && echo "  [OK] test-llama-archs (nemochonk + glm5-next ROCm0)"
if [ -x "$BUILD/bin/test-unicode" ]; then
    "$BUILD/bin/test-unicode" >/dev/null && echo "  [OK] test-unicode"
fi

echo "[4/5] Tier 2: Custom Diverged HIP Kernel & Regression Suite..."
HIP_VISIBLE_DEVICES="$GPU" "$BUILD/bin/test-rune-kernels"

echo "[5/5] Tier 2: Targeted ROCm0 test-backend-ops (Diverged Ops)..."
for op in ARGSORT DSV4_HC_PRE DSV4_HC_POST GATED_DELTA_NET LIGHTNING_INDEXER TOP_K; do
    HIP_VISIBLE_DEVICES="$GPU" "$BUILD/bin/test-backend-ops" test -b ROCm0 -o "$op" >/dev/null
    echo "  [OK] test-backend-ops ($op)"
done

echo "================================================================"
echo " ALL UNIFIED RUNE TIER 1 + TIER 2 GATES PASSED"
echo "================================================================"
