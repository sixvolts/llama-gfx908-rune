# llama-gfx908-rune

Unified `llama.cpp` runtime tuned for **AMD Instinct MI100 (`gfx908`, CDNA1)** on a 10× MI100 server ("rune").
`main` is a single unified build (based on upstream `llama.cpp` v1.2.0-dev `b13449`) that serves both
**NemoChonk-Flash-422B-A24B-Preview** (`nemochonk`, 4-1-4 xGMI Meta tensor-parallel + MTP + vision) and
**Swift-1.5-GLM-5.3-Flash** (`glm5-next` / legacy `glm5next` GGUF alias, 9-stage HIP pipeline-parallel + MTP + vision)
from the same binaries — without experimental `amazon-ergo` changes.

## Measured 10× MI100 Performance (Unified `main`)

Validated on 10× MI100 (ROCm 6.4.3, two 4-GPU xGMI hives + 2 PCIe cards; GPUs 0..8 trunk, GPU 9 / ROCm9 MTP drafter + mmproj):

| Model | Layout | Single-Stream Decode (greedy / sampled) | 6-Stream Concurrent Decode | Uncached Prefill | Vision (`mmproj`) |
|---|---|---|---|---|---|
| **NemoChonk-Flash-422B-A24B-Preview** (`MXFP4-Q8_0` + Q8_0 MTP + BF16 mmproj) | 4-1-4 xGMI Meta TP (`--tensor-groups 4,1,4 -ts 25,3,26`, 384k unified KV `q8_0`) | **54.2–57.4 t/s** (exact greedy match; 55–60 t/s prose) | **85.7 agg t/s** (burst wall, 576 tok in 6.72 s; 2-stream **52.5 agg t/s**) | **1,198 t/s** (4.4k prompt + checkpoint) | BF16 on ROCm9 |
| **Swift-1.5-GLM-5.3-Flash** (`Q4_K_XL-du6` + Q4_K_XL MTP + F16 mmproj) | 9-stage HIP PP (`-ts 6,4,5,5,5,5,5,5,7`, 6×128k KV) | **38.5–39.3 t/s** greedy / **37.7 t/s** prod (`top_k=0`) | **116.5 sum_dec t/s** (**84.4 wall agg t/s**, 19.4 t/s/stream) | **2,063 t/s** (16.8k prompt, ~2.4k steady) | **42.8 t/s** (F16 on ROCm9) |

## What to grab

| You want | Use |
|---|---|
| Unified production build (NemoChonk + Swift-1.5-GLM-5.3-Flash) | `main` |
| Previous pre-unified GLM-5.3-only `main` (`b11245`) | tag `main-b11245-1d4253e` |
| Earlier GLM-5.3 standalone production builds | tags `glm53-build02` ... `glm53-build23`, branch `glm53/build26` |
| Earlier NemoChonk standalone branch | branch `nemochonk/rune` |
| Retired / unmerged experiments | tags `archive/*` |

## Key MI100 (`gfx908`) Optimizations

- **PopSieve bitwise MTP shortlist (`mtp-shortlist.cu`)**: stateless Hadamard rotation + N-adaptive 1/2/3-bit bit-sliced activations × 1-bit `output.weight` + exact Stage-2 gather rerank (`Q8_0` / `Q6_K` / `Q4_K`), with `kR=6/8` multi-query support (plus `GGML_HINT_DRAFT_HEAD` routing in `draft-head.cu` with safe CPU fallback).
- **CDNA1 MoE & dense GEMM/GEMV**: MXFP4 grouped MoE (`MUL_MAT_ID`), expert-deduplicated `Q4_K`/`Q5_K`/`Q6_K`/`Q5_1` MoE (`mmvq-moe.cu`), hoisted CDNA `Q6_K` MMQ (`J <= 32`, 0 VGPR/SGPR spills), thin `Q8_0` F16 MFMA & FP32 MFMA router GEMM (`mm-thin-f16.cu`), persistent F16 weight cache for rocBLAS `Q8_0` prefill (`f16-weight-cache.cuh`), and `K=12288/16384` `mmvq-q8` kernels.
- **Attention, DeltaNet & Indexer**: CDNA MFMA `GGML_OP_SPARSE_ATTN` (`LLAMA_DSA_SPARSE=1`, with CPU fallback & Meta `AXIS_1`), native FP32 MFMA Gated DeltaNet (`gated-delta-net-mma.cu`), KDA LDS token-ring prefill (4.7–6.9× faster) & CPW=4 decode (`gated_delta_net.cu`), plus MFMA (`n_head=8/32`) and decode-shaped (`n_head=32/64`) Lightning Indexer.
- **Multi-GPU Pipeline, Memory & Sampling**: multi-copy scheduler rotation (`GGML_SCHED_COPIES` up to 16) with lockstep-free rotated P2P copies (`ggml_backend_sched_cpy_dst_free`), shared per-copy host input staging for deep pipelines (`n_copies > 2`), single 16 MiB (`128 × 128 KiB`) pinned H2D slab per GPU with cached base device pointers (eliminating ROCm `hipHostMalloc` storms), Meta TP 2-copy decode lanes + non-Meta 1-copy seq-keyed decode lanes, `MADV_NOHUGEPAGE` on Linux state blobs (`nh_vmas > 0`), and exact AVX2+FMA `prefilter_minp` for `top_k=0`.

## Build

ROCm 6.4, `gfx908`:

```sh
cmake -B build -G Ninja \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx908 -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server llama-perplexity test-rune-kernels test-llama-archs test-backend-ops
```

## Run (Production Configurations)

### 1. NemoChonk-Flash-422B-A24B-Preview (4-1-4 xGMI Meta TP + ROCm9 MTP/vision)

```sh
export HIP_VISIBLE_DEVICES=0,2,3,4,5,7,8,9,6,1
export ROC_P2P_SDMA_SIZE=1048576 GGML_SCHED_COPIES=2
export LLAMA_KV_PAD_PREFILL=2048 LLAMA_KV_PAD_DECODE=4096 LLAMA_KV_RESERVE_MAX=393216
export LLAMA_NEXTN_RING=4 LLAMA_SPEC_DEFER=3 LLAMA_PP_RESERVE_FULL=1
export LLAMA_CKPT_SPEC_MARKER=1 LLAMA_CKPT_GEN_STEP=512
export LLAMA_DECODE_GROUPS=4 LLAMA_DECODE_GROUPS_BY_SEQ=1 LLAMA_DECODE_GROUPS_MAX_TOKENS=16
export LLAMA_SERVER_BUSY_PROMPT_CAP=2048 LLAMA_PROMPT_SJF=2000
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1

llama-server -m NemoChonk-Flash-422B-A24B-Preview-MXFP4-Q8_0.gguf \
  -ngl 99 -fa on -sm layer -t 16 \
  -dev ROCm0,ROCm1,ROCm2,ROCm3,ROCm8,ROCm4,ROCm5,ROCm6,ROCm7 \
  --tensor-groups 4,1,4 -ts 25,3,26 \
  -ctk q8_0 -ctv q8_0 --ctx-checkpoints 16 --checkpoint-min-step 2048 \
  -b 8192 -ub 1024 -np 6 -c 393216 --kv-unified --kv-unified-per-slot 262144 --cache-ram 131072 \
  -md NemoChonk-Flash-422B-A24B-Preview-MTP-MXFP4-Q8_0.gguf -ngld 99 -devd ROCm9 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic \
  -mm mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf -mmdev ROCm9 \
  --backend-sampling --temp 0.7 --top-p 0.95 --top-k 40 --min-p 0.01 \
  --host 0.0.0.0 --port 8080 --alias nemochonk-flash-422b --metrics
```

### 2. Swift-1.5-GLM-5.3-Flash (9-stage HIP PP + ROCm9 MTP/vision)

```sh
export HIP_VISIBLE_DEVICES=0,2,3,4,5,7,8,9,6,1
export ROC_P2P_SDMA_SIZE=1048576 LLAMA_PIPELINE_PARALLEL=1 LLAMA_DSA_SPARSE=1
export GGML_SCHED_COPIES=8 GGML_CUDA_STAGE_RING=16 GGML_CUDA_STAGE_RING_MIN_MB=33 GGML_CUDA_STAGE_RING_GROW=2
export GGML_SCHED_STAGE_VIEWS=1 GGML_CUDA_H2D_KERNEL=1 GGML_CUDA_GRAPH_FULL_BATCH=512
export GGML_CUDA_LI_MFMA=1 GGML_CUDA_FUSE_HC_WEIGHTS=0 GGML_CUDA_CONVERT_SCRATCH=0
export LLAMA_KV_PAD_PREFILL=32768 LLAMA_PP_RESERVE_FULL=1
export LLAMA_DECODE_GROUPS=6 LLAMA_DECODE_GROUPS_BY_SEQ=1 LLAMA_DECODE_GROUPS_MIN_SEQS=2
export LLAMA_SPEC_MAX_GEN=2 LLAMA_SPEC_NMAX_BY_GEN=2 LLAMA_SPEC_DEFER=3 LLAMA_NEXTN_RING=4
export LLAMA_CKPT_SPEC_MARKER=1 LLAMA_CKPT_TAIL_ALIGN=1 LLAMA_SERVER_BUSY_PROMPT_CAP=2048 LLAMA_PROMPT_SJF=1000
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1

llama-server -m Swift-1.5-GLM-5.3-Flash-Q4_K_XL-du6-rune-glm5next.gguf \
  -ngl 99 -dev ROCm0,ROCm1,ROCm2,ROCm3,ROCm4,ROCm5,ROCm6,ROCm7,ROCm8 -ts 6,4,5,5,5,5,5,5,7 \
  -fa off --load-mode none -lzm off -t 16 \
  -md Swift-1.5-GLM-5.3-Flash-MTP-Q4_K_XL-rune-sc.gguf --spec-type draft-mtp \
  --spec-draft-n-max 2 --spec-draft-sampling probabilistic -ngld 99 -devd ROCm9 \
  -mm mmproj-Swift-1.5-GLM-5.3-Flash-F16-glm5next.gguf -mmdev ROCm9 \
  -c 786432 -np 6 -ub 512 -b 8192 --no-cache-idle-slots --cache-ram 65536 \
  --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.01 \
  --reasoning-effort high --chat-template-kwargs '{"clear_thinking":true}' \
  --host 0.0.0.0 --port 8080 --alias glm-5.3-flash --metrics
```

## Verification Gates

- **Tier 1 + Tier 2 (single MI100, safe while prod runs on other GPUs):** `./scripts/run_rune_gate.sh`
  - Checks 0 `gfx908` VGPR/SGPR spills across 636 strict kernels + 0 VGPR spills across 413 GDN/PopSieve kernels, Linux `smaps` `MADV_NOHUGEPAGE` state-blob gate, CPU/sampling/alloc/batch-alloc/server/`test-llama-archs` (`nemochonk` + `glm5-next`), unified `test-rune-kernels` (PopSieve, MXFP4 MoE, `SPARSE_ATTN`, GLM-5.3 `mmvq-moe`/`mm-thin-f16`, GDN, Lightning Indexer, wide argsort, DSV4 HC), and targeted `ROCm0` `test-backend-ops`.
- **Tier 3 (10-GPU production canary):** `./scripts/gate_prod_10gpu.py --bin build/bin/llama-server`
  - Verifies 10-GPU boot, greedy determinism, 2-stream & 6-stream concurrency, 4.4k prompt checkpoint + `nh_vmas > 0`, and 0 fatal/fusion-overlap log entries (restoring the active prod service automatically).

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
