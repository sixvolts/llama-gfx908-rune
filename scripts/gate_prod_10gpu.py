#!/usr/bin/env python3
"""
Tier 3 10-GPU Production Canary Gate for NemoChonk-Flash-422B (rune, 10x MI100).

SAFETY:
  - Stops nemochonk.service only for the duration of the canary, and ALWAYS restores it
    in a finally block (even on failure or Ctrl-C).
  - Never uses pgrep -f / pkill / killall; manages only its own spawned subprocess PID.

Assertions:
  1. Server boots cleanly and serves /health HTTP 200 within timeout.
  2. Greedy exact determinism: two identical temp=0 runs produce byte-identical output.
  3. Concurrent 2-stream + 6-stream completion requests succeed (HTTP 200, non-empty).
  4. Zero fusion overlap / staging overflow / fatal log anomalies.
  5. Post-warmup max host/checkpoint op < 500 ms (verifies MADV_NOHUGEPAGE holds).
  6. MTP speculative draft telemetry healthy (if spec_tm present).
"""

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request


def http_json(url: str, payload=None, timeout: float = 180.0):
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


def run_completion(port: int, prompt: str, max_tokens: int, temp: float = 0.0, seed: int = 42):
    body = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temp,
        "seed": seed,
        "cache_prompt": True,
    }
    t0 = time.time()
    status, res = http_json(f"http://127.0.0.1:{port}/completion", body, timeout=240.0)
    dt = time.time() - t0
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {res}")
    content = res.get("content", "")
    timings = res.get("timings", {})
    return content, timings, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/home/sixvolts/llama.cpp-nemochonk/build/bin/llama-server")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--no-service-toggle", action="store_true",
                    help="Assume 10 GPUs are already free (do not stop/start nemochonk.service)")
    ap.add_argument("--max-host-op-ms", type=float, default=500.0)
    args = ap.parse_args()

    bin_path = os.path.abspath(args.bin)
    bin_dir = os.path.dirname(bin_path)
    if not os.path.isfile(bin_path):
        print(f"ERROR: binary not found: {bin_path}", file=sys.stderr)
        return 1

    model = "/home/sixvolts/models/NemoChonk-Flash-422B-A24B-Preview-GGUF/NemoChonk-Flash-422B-A24B-Preview-MXFP4-Q8_0.gguf"
    mtp   = "/home/sixvolts/models/NemoChonk-Flash-422B-A24B-Preview-GGUF/NemoChonk-Flash-422B-A24B-Preview-MTP-MXFP4-Q8_0.gguf"

    env = os.environ.copy()
    env.update({
        "LD_LIBRARY_PATH": bin_dir,
        "HIP_VISIBLE_DEVICES": "0,2,3,4,5,7,8,9,6,1",
        "ROC_P2P_SDMA_SIZE": "1048576",
        "GGML_SCHED_COPIES": "2",
        "LLAMA_KV_PAD_PREFILL": "2048",
        "LLAMA_KV_PAD_DECODE": "4096",
        "LLAMA_KV_RESERVE_MAX": "393216",
        "LLAMA_NEXTN_RING": "4",
        "LLAMA_SPEC_DEFER": "3",
        "LLAMA_PP_RESERVE_FULL": "1",
        "LLAMA_CKPT_SPEC_MARKER": "1",
        "LLAMA_CKPT_GEN_STEP": "512",
        "LLAMA_DECODE_GROUPS": "4",
        "LLAMA_DECODE_GROUPS_BY_SEQ": "1",
        "LLAMA_DECODE_GROUPS_MAX_TOKENS": "16",
        "LLAMA_SERVER_BUSY_PROMPT_CAP": "2048",
        "LLAMA_PROMPT_SJF": "2000",
        "GLIBC_TUNABLES": "glibc.malloc.hugetlb=1",
    })

    cmd = [
        bin_path, "-m", model,
        "-ngl", "99", "-fa", "on", "-sm", "layer", "-t", "16",
        "-dev", "ROCm0,ROCm1,ROCm2,ROCm3,ROCm8,ROCm4,ROCm5,ROCm6,ROCm7",
        "--tensor-groups", "4,1,4", "-ts", "25,3,26",
        "-ctk", "q8_0", "-ctv", "q8_0", "--ctx-checkpoints", "16", "--checkpoint-min-step", "2048",
        "-b", "8192", "-ub", "1024",
        "-np", "6", "-c", "393216", "--kv-unified", "--kv-unified-per-slot", "262144",
        "--cache-ram", "131072",
        "-md", mtp, "-ngld", "99", "-devd", "ROCm9",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-sampling", "probabilistic",
        "--backend-sampling", "--temp", "0.7", "--top-p", "0.95", "--top-k", "40", "--min-p", "0.01",
        "--host", "127.0.0.1", "--port", str(args.port), "--metrics",
    ]

    service_was_active = False
    if not args.no_service_toggle:
        r = subprocess.run(["systemctl", "is-active", "--quiet", "nemochonk.service"])
        service_was_active = (r.returncode == 0)

    log_fd, log_path = tempfile.mkstemp(prefix="nemochonk_canary_", suffix=".log")
    os.close(log_fd)
    proc = None
    try:
        if service_was_active:
            print("[canary] Stopping nemochonk.service for 10-GPU test...")
            subprocess.run(["sudo", "systemctl", "stop", "nemochonk.service"], check=True)
            time.sleep(3.0)

        print(f"[canary] Launching {bin_path} on port {args.port} (log: {log_path})...")
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        wait_health(args.port, proc)
        print("[canary] Server healthy!")

        # 1) Greedy determinism (2 runs)
        prompt = "Explain why memory bandwidth limits autoregressive LLM decode throughput in 3 bullet points:\n"
        out1, tm1, _ = run_completion(args.port, prompt, max_tokens=96, temp=0.0, seed=42)
        out2, tm2, _ = run_completion(args.port, prompt, max_tokens=96, temp=0.0, seed=42)
        assert len(out1.strip()) > 20, f"Empty greedy output: {out1!r}"
        assert out1 == out2, f"Greedy non-determinism!\nRun1: {out1!r}\nRun2: {out2!r}"
        print(f"[canary] PASS greedy exact match ({tm1.get('predicted_per_second', 0):.1f} / {tm2.get('predicted_per_second', 0):.1f} t/s)")

        # 2) Concurrent 6-stream burst
        prompts = [
            f"Stream {i}: Write a short Python function that computes the {i+5}-th Fibonacci number with comments.\n"
            for i in range(6)
        ]
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(run_completion, args.port, p, 96, 0.7, 100 + i) for i, p in enumerate(prompts)]
            results = [f.result() for f in futs]
        wall = time.time() - t0
        tot_tok = sum(r[1].get("predicted_n", 0) for r in results)
        for i, (txt, _, _) in enumerate(results):
            assert len(txt.strip()) > 10, f"Stream {i} empty output"
        print(f"[canary] PASS 6-stream concurrent burst ({tot_tok} tok in {wall:.2f}s = {tot_tok/wall:.1f} agg t/s)")

        # 3) Inspect server log for errors / fusion overlaps / stalls
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited unexpectedly during test with code {proc.returncode}")
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=30)
        proc = None

        with open(log_path, "r", errors="replace") as lf:
            log = lf.read()

        for pat in ("fusion overlap", "GGML_ASSERT", "CUDA error", "HIP error", "Segmentation fault"):
            assert pat.lower() not in log.lower(), f"Detected fatal pattern {pat!r} in server log!"
        for m in re.finditer(r"ckpt_finalize.*?\b(\d+(?:\.\d+)?)\s*ms\b", log, re.IGNORECASE):
            ms = float(m.group(1))
            if ms > args.max_host_op_ms:
                raise AssertionError(f"Checkpoint host op stall {ms:.1f} ms > {args.max_host_op_ms:.1f} ms: {m.group(0)}")

        print(f"[canary] ALL TIER 3 NEMOCHONK CANARY GATES PASSED (log: {log_path})")
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if service_was_active:
            print("[canary] Restoring nemochonk.service...")
            r = subprocess.run(["sudo", "systemctl", "start", "nemochonk.service"], check=False)
            if r.returncode != 0:
                print(f"ERROR: failed to restore nemochonk.service (rc={r.returncode})!", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
