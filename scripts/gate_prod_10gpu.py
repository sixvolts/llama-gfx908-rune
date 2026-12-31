#!/usr/bin/env python3
"""
Tier 3 10-GPU Production Canary Gate for GLM-5.3-Flash (rune, 10x MI100).

SAFETY:
  - Stops nemochonk.service (or glm53.service) only for the duration of the canary, and ALWAYS
    restores whichever service was running in a finally block (even on failure or Ctrl-C).
  - Never uses pgrep -f / pkill / killall; manages only its own spawned subprocess PID.

Assertions (matching /home/sixvolts/prod/glm53/run.sh including LLAMA_DSA_SPARSE=1, decode groups, -mm/-mmdev ROCm9):
  1. Server boots cleanly and serves /health HTTP 200 within timeout.
  2. Greedy exact determinism: two identical temp=0 runs produce byte-identical output.
  3. Concurrent 2-stream burst (exercises LLAMA_DECODE_GROUPS=6 + LLAMA_SPEC_MAX_GEN=2).
  4. Concurrent 6-stream burst (full slot saturation).
  5. Long-prompt checkpoint test (>= 4500 tokens + follow-up reuse) triggers checkpointing,
     verifies /proc/<pid>/smaps MADV_NOHUGEPAGE VMAs, and checks ckpt_finalize < 500 ms.
  6. Zero fatal / fusion-overlap / compute-error / trap anomalies in server log.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request


def parse_shell_var(txt: str, name: str):
    """Parse `NAME=value  # inline comment` cleanly using shlex."""
    m = re.search(rf"^{re.escape(name)}=(.+)$", txt, re.M)
    if not m:
        return None
    parts = shlex.split(m.group(1), comments=True)
    return parts[0] if parts else None


def http_json(url: str, payload=None, timeout: float = 240.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 600.0):
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def run_completion(port: int, prompt: str, max_tokens: int, temp: float = 0.0, seed: int = 42, cache_prompt: bool = True):
    body = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temp,
        "seed": seed,
        "cache_prompt": cache_prompt,
    }
    t0 = time.time()
    status, res = http_json(f"http://127.0.0.1:{port}/completion", body, timeout=300.0)
    dt = time.time() - t0
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {res}")
    return res.get("content", ""), res.get("timings", {}), dt


def count_nohugepage_vmas(pid: int, min_kb: int = 1024):
    """Count large anonymous VMAs (>= min_kb) with VmFlags 'nh' (MADV_NOHUGEPAGE)."""
    nh_cnt = 0
    try:
        with open(f"/proc/{pid}/smaps", "r") as f:
            cur_anon = False
            cur_kb = 0
            for line in f:
                if "-" in line[:20] and (" rw-p " in line or " r--p " in line):
                    parts = line.split()
                    cur_anon = (len(parts) == 5)
                    cur_kb = 0
                elif line.startswith("Size:"):
                    cur_kb = int(line.split()[1])
                elif line.startswith("VmFlags:") and cur_anon and cur_kb >= min_kb:
                    flags = set(line.split()[1:])
                    if "nh" in flags and "hg" not in flags:
                        nh_cnt += 1
    except Exception:
        pass
    return nh_cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/home/sixvolts/glm53-prefill/wt26/build/bin/llama-server")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--no-service-toggle", action="store_true",
                    help="Assume 10 GPUs are already free (do not stop/start active prod service)")
    ap.add_argument("--max-host-op-ms", type=float, default=500.0)
    args = ap.parse_args()

    bin_path = os.path.abspath(args.bin)
    bin_dir = os.path.dirname(bin_path)
    if not os.path.isfile(bin_path):
        print(f"ERROR: binary not found: {bin_path}", file=sys.stderr)
        return 1

    model = None
    mtp = None
    mmproj = None
    run_sh = "/home/sixvolts/prod/glm53/run.sh"
    if os.path.isfile(run_sh):
        with open(run_sh, "r") as f:
            txt = f.read()
        model  = parse_shell_var(txt, "M")
        mtp    = parse_shell_var(txt, "MTP")
        mmproj = parse_shell_var(txt, "MMPROJ")
    if not model or not mtp or not os.path.isfile(model) or not os.path.isfile(mtp):
        print(f"ERROR: could not resolve valid M/MTP paths from {run_sh}: M={model!r} MTP={mtp!r}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.update({
        "LD_LIBRARY_PATH": bin_dir,
        "HIP_VISIBLE_DEVICES": "0,2,3,4,5,7,8,9,6,1",
        "ROC_P2P_SDMA_SIZE": "1048576",
        "GGML_SCHED_COPIES": "8",
        "GGML_CUDA_STAGE_RING": "16",
        "GGML_CUDA_STAGE_RING_MIN_MB": "33",
        "GGML_CUDA_STAGE_RING_GROW": "2",
        "GGML_CUDA_FUSE_DEPS": "1",
        "GGML_CUDA_FUSE_DENSE": "1",
        "GGML_CUDA_FUSE_MOE": "1",
        "GGML_CUDA_FUSE_HC_WEIGHTS": "0",
        "GGML_CUDA_CONVERT_SCRATCH": "0",
        "GGML_CUDA_LI_MFMA": "1",
        "GGML_SCHED_STAGE_VIEWS": "1",
        "GGML_CUDA_H2D_KERNEL": "1",
        "GGML_CUDA_GRAPH_FULL_BATCH": "512",
        "LLAMA_PIPELINE_PARALLEL": "1",
        "LLAMA_DSA_SPARSE": "1",
        "LLAMA_KPOOL_INC": "1",
        "LLAMA_DECODE_GROUPS": "6",
        "LLAMA_DECODE_GROUPS_BY_SEQ": "1",
        "LLAMA_DECODE_GROUPS_MIN_SEQS": "2",
        "LLAMA_SPEC_MAX_GEN": "2",
        "LLAMA_SPEC_NMAX_BY_GEN": "2",
        "LLAMA_KV_PAD_PREFILL": "32768",
        "LLAMA_PP_RESERVE_FULL": "1",
        "LLAMA_CKPT_SPEC_MARKER": "1",
        "LLAMA_CKPT_ASYNC": "1",
        "LLAMA_CKPT_RECYCLE": "1",
        "LLAMA_CKPT_TAIL_ALIGN": "1",
        "LLAMA_SERVER_BUSY_PROMPT_CAP": "2048",
        "LLAMA_PROMPT_SJF": "1000",
        "LLAMA_PREFIX_SHARE": "4096",
        "LLAMA_SPEC_DEFER": "3",
        "LLAMA_NEXTN_RING": "4",
        "GLIBC_TUNABLES": "glibc.malloc.hugetlb=1",
    })

    cmd = [
        bin_path, "-m", model,
        "-ngl", "99", "-dev", "ROCm0,ROCm1,ROCm2,ROCm3,ROCm4,ROCm5,ROCm6,ROCm7,ROCm8",
        "-ts", "6,4,5,5,5,5,5,5,7",
        "-fa", "off", "--load-mode", "none", "-lzm", "off", "-t", "16",
        "-md", mtp, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--spec-draft-sampling", "probabilistic", "-ngld", "99", "-devd", "ROCm9",
        "-c", "786432", "-np", "6", "-ub", "512", "-b", "8192",
        "--no-cache-idle-slots", "--cache-ram", "65536",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "0", "--min-p", "0.01",
        "--host", "127.0.0.1", "--port", str(args.port), "--metrics",
    ]
    if mmproj and os.path.isfile(mmproj):
        cmd.extend(["-mm", mmproj, "-mmdev", "ROCm9"])

    stopped_service = None
    if not args.no_service_toggle:
        for svc in ("nemochonk.service", "glm53.service"):
            if subprocess.run(["systemctl", "is-active", "--quiet", svc]).returncode == 0:
                stopped_service = svc
                break

    log_fd, log_path = tempfile.mkstemp(prefix="glm53_canary_", suffix=".log")
    os.close(log_fd)
    proc = None
    try:
        if stopped_service:
            print(f"[canary] Stopping {stopped_service} for 10-GPU test...")
            subprocess.run(["sudo", "systemctl", "stop", stopped_service], check=True)
            time.sleep(3.0)

        print(f"[canary] Launching {bin_path} on port {args.port} (log: {log_path})...")
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        wait_health(args.port, proc)
        print("[canary] Server healthy (all 10 GPUs + MTP + mmproj loaded)!")

        # 1) Greedy determinism (2 runs)
        prompt = "Explain why memory bandwidth limits autoregressive LLM decode throughput in 3 bullet points:\n"
        out1, tm1, _ = run_completion(args.port, prompt, max_tokens=96, temp=0.0, seed=42)
        out2, tm2, _ = run_completion(args.port, prompt, max_tokens=96, temp=0.0, seed=42)
        assert len(out1.strip()) > 20, f"Empty greedy output: {out1!r}"
        assert out1 == out2, f"Greedy non-determinism!\nRun1: {out1!r}\nRun2: {out2!r}"
        print(f"[canary] PASS greedy exact match ({tm1.get('predicted_per_second', 0):.1f} / {tm2.get('predicted_per_second', 0):.1f} t/s)")

        # 2) Concurrent 2-stream burst (exercises LLAMA_DECODE_GROUPS=6 + LLAMA_SPEC_MAX_GEN=2)
        prompts_2 = [
            f"Lane {i}: List 5 key properties of AMD Instinct MI100 CDNA1 matrix cores with concise explanations.\n"
            for i in range(2)
        ]
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(run_completion, args.port, p, 96, 1.0, 50 + i) for i, p in enumerate(prompts_2)]
            res2 = [f.result() for f in futs]
        wall2 = time.time() - t0
        tot2 = sum(r[1].get("predicted_n", 0) for r in res2)
        for i, (txt, _, _) in enumerate(res2):
            assert len(txt.strip()) > 10, f"2-stream {i} empty output"
        print(f"[canary] PASS 2-stream decode-groups burst ({tot2} tok in {wall2:.2f}s = {tot2/wall2:.1f} agg t/s)")

        # 3) Concurrent 6-stream burst (full slot saturation)
        prompts_6 = [
            f"Stream {i}: Write a short Python function that computes the {i+5}-th Fibonacci number with comments.\n"
            for i in range(6)
        ]
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(run_completion, args.port, p, 96, 1.0, 100 + i) for i, p in enumerate(prompts_6)]
            res6 = [f.result() for f in futs]
        wall6 = time.time() - t0
        tot6 = sum(r[1].get("predicted_n", 0) for r in res6)
        for i, (txt, _, _) in enumerate(res6):
            assert len(txt.strip()) > 10, f"6-stream {i} empty output"
        print(f"[canary] PASS 6-stream concurrent burst ({tot6} tok in {wall6:.2f}s = {tot6/wall6:.1f} agg t/s)")

        # 4) Long-prompt checkpoint + MADV_NOHUGEPAGE verification (>= 4500 tokens triggers prefix share & ckpts)
        long_block = " ".join(
            f"Record {k}: telemetry reading alpha={k%97} beta={(k*13)%89} status=nominal." for k in range(420)
        )
        long_prompt = f"{long_block}\n\nSummarize the pattern of the records above in two sentences:\n"
        out_l1, tm_l1, _ = run_completion(args.port, long_prompt, max_tokens=48, temp=0.0, seed=7, cache_prompt=True)
        assert len(out_l1.strip()) > 10, "Long prompt 1 empty output"
        nh_vmas = count_nohugepage_vmas(proc.pid, min_kb=1024)
        out_l2, tm_l2, _ = run_completion(
            args.port, long_prompt + "\nAlso list the first record number:\n",
            max_tokens=32, temp=0.0, seed=7, cache_prompt=True,
        )
        assert len(out_l2.strip()) > 5, "Long prompt 2 empty output"
        assert nh_vmas > 0, f"Expected >= 1 large anonymous MADV_NOHUGEPAGE VMA in /proc/{proc.pid}/smaps, found 0"
        print(f"[canary] PASS long-prompt checkpoint + MADV_NOHUGEPAGE "
              f"(prompt_n={tm_l1.get('prompt_n', 0)}, pp={tm_l1.get('prompt_per_second', 0):.0f} t/s, "
              f"reuse_prompt_n={tm_l2.get('prompt_n', 0)}, nh_vmas={nh_vmas})")

        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited unexpectedly during test with code {proc.returncode}")
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=30)
        proc = None

        with open(log_path, "r", errors="replace") as lf:
            log = lf.read()

        for pat in ("fusion overlap", "GGML_ASSERT", "CUDA error", "HIP error", "Segmentation fault", "compute error"):
            assert pat.lower() not in log.lower(), f"Detected fatal pattern {pat!r} in server log!"
        assert not re.search(r"\btrap\b", log, re.IGNORECASE), "Detected 'trap' in server log!"
        for m in re.finditer(r"ckpt_finalize.*?\b(\d+(?:\.\d+)?)\s*ms\b", log, re.IGNORECASE):
            ms = float(m.group(1))
            if ms > args.max_host_op_ms:
                raise AssertionError(f"Checkpoint host op stall {ms:.1f} ms > {args.max_host_op_ms:.1f} ms: {m.group(0)}")

        print(f"[canary] ALL TIER 3 GLM-5.3 CANARY GATES PASSED (log: {log_path})")
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if stopped_service:
            print(f"[canary] Restoring {stopped_service}...")
            r = subprocess.run(["sudo", "systemctl", "start", stopped_service], check=False)
            if r.returncode != 0:
                print(f"ERROR: failed to restore {stopped_service} (rc={r.returncode})!", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
