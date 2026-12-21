#!/usr/bin/env python3
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

PORT = 18084
BASE = f"http://127.0.0.1:{PORT}"
BIN = "/home/sixvolts/llama.cpp-nemochonk/build/bin/llama-server"
LIBDIR = "/home/sixvolts/llama.cpp-nemochonk/build/bin"
M = "/home/sixvolts/models/NemoChonk-Flash-422B-A24B-Preview-GGUF/NemoChonk-Flash-422B-A24B-Preview-MXFP4-Q8_0.gguf"
MTP = "/home/sixvolts/models/NemoChonk-Flash-422B-A24B-Preview-GGUF/NemoChonk-Flash-422B-A24B-Preview-MTP-MXFP4-Q8_0-outQ6_K.gguf"
MMPROJ = "/home/sixvolts/models/NemoChonk-Flash-422B-A24B-Preview-GGUF/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf"

TOPICS = [
    "distributed consensus algorithms, Paxos vs Raft, log compaction, and Byzantine fault tolerance in high-throughput storage clusters",
    "compilers, SSA form, register allocation via graph coloring and linear scan, and instruction scheduling for out-of-order CPUs",
    "Linux kernel virtual memory management, page tables, TLB shootdowns, huge pages, and slab allocators under NUMA workloads",
    "GPU microarchitecture, warp/wavefront scheduling, HBM2 memory controllers, LDS bank conflicts, and matrix core pipelines",
    "cryptographic hash functions, sponge constructions, elliptic curve pairings, and zero-knowledge proof systems",
    "relational database query optimizers, B+ tree latching, MVCC snapshot isolation, and write-ahead logging recovery",
]

def make_prompt(stream_idx: int, approx_tokens: int = 300) -> str:
    topic = TOPICS[stream_idx % len(TOPICS)]
    base = (
        f"Stream {stream_idx} technical deep-dive on {topic}. "
        f"Consider architecture trade-offs, failure modes, memory hierarchy effects, and quantitative latency models. "
    )
    repeats = max(1, approx_tokens // 28)
    body = " ".join(f"[Section {i+1}: {base}]" for i in range(repeats))
    return (
        f"<|im_start|>user\n{body}\n"
        f"Write a thorough, detailed, well-structured technical essay covering all sections above.<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def post_completion(prompt: str, n_predict: int, temp: float = 0.0, seed: int = 42, cache_prompt: bool = False, id_slot: int = -1, timeout: int = 300):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temp,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
    }
    if id_slot >= 0:
        payload["id_slot"] = id_slot
    if temp > 0.0:
        payload["top_p"] = 0.95
        payload["top_k"] = 40
        payload["min_p"] = 0.01
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{BASE}/completion", data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return res, dt

def get_free_vram():
    out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram", "--csv"], text=True)
    res = {}
    for line in out.splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            res[parts[0]] = round((int(parts[1]) - int(parts[2])) / (1024 * 1024))
    return res

def vram_summary(v):
    h0 = min(v.get(f"card{i}", 99999) for i in (0, 2, 3, 4))
    h1 = min(v.get(f"card{i}", 99999) for i in (5, 7, 8, 9))
    g6 = v.get("card6", -1)
    g1 = v.get("card1", -1)
    return {"hive0_free_mib": h0, "gpu6_free_mib": g6, "hive1_free_mib": h1, "gpu1_free_mib": g1}

def start_server(tag: str, extra_env: dict):
    env = os.environ.copy()
    env.update({
        "LD_LIBRARY_PATH": LIBDIR,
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
        "LLAMA_SERVER_BUSY_PROMPT_CAP": "2048",
        "LLAMA_PROMPT_SJF": "2000",
        "GLIBC_TUNABLES": "glibc.malloc.hugetlb=1",
    })
    env.update(extra_env)
    cmd = [
        BIN, "-m", M,
        "-ngl", "99", "-fa", "on", "-sm", "layer", "-t", "16",
        "-dev", "ROCm0,ROCm1,ROCm2,ROCm3,ROCm8,ROCm4,ROCm5,ROCm6,ROCm7",
        "--tensor-groups", "4,1,4", "-ts", "25,3,26",
        "-ctk", "q8_0", "-ctv", "q8_0", "--ctx-checkpoints", "8", "--checkpoint-min-step", "2048",
        "-b", "8192", "-ub", "1024",
        "-np", "6", "-c", "393216", "--kv-unified", "--kv-unified-per-slot", "262144",
        "--no-cache-idle-slots", "--cache-ram", "65536",
        "-md", MTP, "-ngld", "99", "-devd", "ROCm9",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-sampling", "probabilistic",
        "-mm", MMPROJ, "-mmdev", "ROCm9",
        "--backend-sampling", "--temp", "0.7", "--top-p", "0.95", "--top-k", "40", "--min-p", "0.01",
        "--host", "127.0.0.1", "--port", str(PORT), "--metrics",
    ]
    log_path = f"/tmp/step4_{tag}.log"
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    for _ in range(120):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"Server {tag} exited early ({proc.returncode}); check {log_path}")
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, lf, log_path
        except Exception:
            pass
        time.sleep(2)
    proc.terminate()
    lf.close()
    raise RuntimeError(f"Server {tag} failed to become ready; check {log_path}")

def stop_server(proc, lf):
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
    try:
        lf.close()
    except Exception:
        pass
    time.sleep(2)

def run_concurrent(n_streams: int, n_predict: int, temp: float = 0.0, rounds: int = 2, base_idx: int = 0, cache_prompt: bool = False):
    round_results = []
    for r in range(rounds):
        prompts = [make_prompt(base_idx + i + r * 17, approx_tokens=300) for i in range(n_streams)]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as ex:
            futs = [ex.submit(post_completion, prompts[i], n_predict, temp, 42 + i, cache_prompt) for i in range(n_streams)]
            outs = [f.result() for f in futs]
        wall_s = time.monotonic() - t0
        total_tok = sum(o[0]["timings"]["predicted_n"] for o in outs)
        max_pred_ms = max(o[0]["timings"]["predicted_ms"] for o in outs)
        avg_pred_tps = sum(o[0]["timings"]["predicted_per_second"] for o in outs) / n_streams
        tot_draft_n = sum(o[0]["timings"].get("draft_n", 0) for o in outs)
        tot_draft_acc = sum(o[0]["timings"].get("draft_n_accepted", 0) for o in outs)
        # Approximate verify steps per stream: predicted_n / (1 + acc/verif)
        # More accurately: draft_n / 3 is ~verif_steps when n_max=3
        est_steps = max(1.0, (tot_draft_n / n_streams) / 3.0) if tot_draft_n > 0 else n_predict
        ms_per_step = max_pred_ms / est_steps
        hashes = [hashlib.sha256(o[0]["content"].encode("utf-8")).hexdigest()[:12] for o in outs]
        round_results.append({
            "wall_s": round(wall_s, 3),
            "total_tok": total_tok,
            "wall_tps": round(total_tok / wall_s, 2),
            "decode_wall_tps": round(total_tok / (max_pred_ms / 1000.0), 2),
            "per_stream_tps": round(avg_pred_tps, 2),
            "ms_per_step": round(ms_per_step, 2),
            "draft_acc": round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n > 0 else 0.0,
            "hashes": hashes,
        })
    return round_results

def run_parity(n_streams: int, n_predict: int = 128):
    prompts = [make_prompt(100 + i, approx_tokens=200) for i in range(n_streams)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as ex:
        futs = [ex.submit(post_completion, prompts[i], n_predict, 0.0, 42, False) for i in range(n_streams)]
        outs = [f.result() for f in futs]
    return [hashlib.sha256(o[0]["content"].encode("utf-8")).hexdigest()[:12] for o in outs]

def tokenize(text: str, add_special: bool = True):
    data = json.dumps({"content": text, "add_special": add_special}).encode("utf-8")
    req = urllib.request.Request(f"{BASE}/tokenize", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["tokens"]

def run_gen_ckpt_test():
    # Generate 1,100 tokens from a ~3,500-token prompt on slot 0 (cache_prompt=True),
    # then send the EXACT cached token sequence (n_prefix == slot.prompt.n_tokens(), has_new_tokens == False)
    # back to slot 0 to reproduce Finding #8 (identical-prompt replay) and measure replay tokens & ms.
    p = make_prompt(0, approx_tokens=3500)
    p_toks = tokenize(p, add_special=True)
    r1, dt1 = post_completion(p_toks, n_predict=1100, temp=0.0, seed=42, cache_prompt=True, id_slot=0)
    ans_toks = tokenize(r1["content"], add_special=False)
    exact_cached_toks = p_toks + ans_toks[:-1]
    r2, dt2 = post_completion(exact_cached_toks, n_predict=16, temp=0.0, seed=42, cache_prompt=True, id_slot=0)
    return {
        "turn1_prompt_n": r1["timings"]["prompt_n"],
        "turn1_gen_n": r1["timings"]["predicted_n"],
        "turn1_gen_tps": round(r1["timings"]["predicted_per_second"], 2),
        "exact_cached_len": len(exact_cached_toks),
        "replay_prompt_n": r2["timings"]["prompt_n"],
        "replay_cache_n": r2["timings"].get("cache_n", 0),
        "replay_prompt_ms": round(r2["timings"]["prompt_ms"], 1),
        "replay_wall_ms": round(dt2 * 1000.0, 1),
    }

def main():
    print("Stopping nemochonk.service...", flush=True)
    subprocess.run(["sudo", "systemctl", "stop", "nemochonk.service"], check=True)
    time.sleep(2)
    results = {}
    try:
        configs = [
            ("g0_base", {"LLAMA_DECODE_GROUPS": "0", "LLAMA_CKPT_GEN_STEP": "0"}, [1, 2, 3, 4, 6], True),
            ("g2_byseq", {"LLAMA_DECODE_GROUPS": "2", "LLAMA_DECODE_GROUPS_BY_SEQ": "1", "LLAMA_CKPT_GEN_STEP": "512"}, [1, 2, 3, 4, 6], True),
            ("g3_byseq", {"LLAMA_DECODE_GROUPS": "3", "LLAMA_DECODE_GROUPS_BY_SEQ": "1", "LLAMA_CKPT_GEN_STEP": "512"}, [1, 2, 3, 4, 6], False),
            ("g4_byseq", {"LLAMA_DECODE_GROUPS": "4", "LLAMA_DECODE_GROUPS_BY_SEQ": "1", "LLAMA_CKPT_GEN_STEP": "512"}, [2, 3, 4, 6], False),
        ]
        for tag, extra_env, stream_counts, do_ckpt in configs:
            print(f"\n=== Starting {tag} ({extra_env}) ===", flush=True)
            proc, lf, log_path = start_server(tag, extra_env)
            try:
                v_start = vram_summary(get_free_vram())
                cfg_res = {"vram_start": v_start, "parity": {}, "streams": {}}
                print(f"  VRAM start: {v_start}", flush=True)

                # Warmup 1s
                post_completion(make_prompt(99, 150), 32, temp=0.0, seed=42)

                # Deterministic parity check (1s, 2s, 4s)
                for ns in (1, 2, 4):
                    cfg_res["parity"][str(ns)] = run_parity(ns, 128)
                print(f"  Parity hashes: {cfg_res['parity']}", flush=True)

                # Multi-stream throughput sweep (512 tok/stream, 2 rounds)
                for ns in stream_counts:
                    rr = run_concurrent(ns, 512, temp=0.0, rounds=2, base_idx=ns * 10)
                    cfg_res["streams"][str(ns)] = rr
                    avg_wtps = round(sum(x["wall_tps"] for x in rr) / len(rr), 2)
                    avg_dtps = round(sum(x["decode_wall_tps"] for x in rr) / len(rr), 2)
                    avg_ms = round(sum(x["ms_per_step"] for x in rr) / len(rr), 2)
                    print(f"  {ns}s (512t x2): wall_tps={avg_wtps}  decode_wall_tps={avg_dtps}  ms/step={avg_ms}  rounds={rr}", flush=True)

                # Idle 16k conversation in slot 5 + 1s / 3s / 4s concurrent decode
                if tag in ("g0_base", "g2_byseq", "g3_byseq"):
                    p16k = make_prompt(55, approx_tokens=15000)
                    r_idle, _ = post_completion(p16k, 32, temp=0.0, seed=42, cache_prompt=True, id_slot=5)
                    cfg_res["idle_16k_n"] = r_idle["timings"]["prompt_n"]
                    cfg_res["with_idle_16k"] = {}
                    for ns in (1, 3, 4):
                        rr = run_concurrent(ns, 512, temp=0.0, rounds=1, base_idx=200 + ns * 10)
                        cfg_res["with_idle_16k"][str(ns)] = rr[0]
                        print(f"  with_idle_16k {ns}s: wall_tps={rr[0]['wall_tps']}  decode_wall_tps={rr[0]['decode_wall_tps']}  ms/step={rr[0]['ms_per_step']}", flush=True)

                # Periodic generation checkpoint test
                if do_ckpt:
                    ck = run_gen_ckpt_test()
                    cfg_res["gen_ckpt"] = ck
                    print(f"  gen_ckpt: {ck}", flush=True)

                v_end = vram_summary(get_free_vram())
                cfg_res["vram_end"] = v_end
                print(f"  VRAM end: {v_end}", flush=True)
            finally:
                stop_server(proc, lf)
                with open(log_path) as f:
                    txt = f.read()
                lanes_created = [ln for ln in txt.splitlines() if "decode lane" in ln or "decode group plan" in ln or "OOM" in ln or "failed to allocate" in ln]
                cfg_res["log_notes"] = lanes_created[-20:]
                results[tag] = cfg_res
                print(f"  Log notes: {cfg_res['log_notes']}", flush=True)

        with open("/tmp/step4_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("\nSaved /tmp/step4_results.json", flush=True)
    finally:
        print("\nRestoring nemochonk.service...", flush=True)
        subprocess.run(["sudo", "systemctl", "start", "nemochonk.service"], check=False)
        for i in range(90):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"PROD_RESTORED: HTTP 200 ({i*2}s)", flush=True)
                        return
            except Exception:
                pass
            time.sleep(2)
        print("WARNING: prod health check timed out!", flush=True)

if __name__ == "__main__":
    main()
