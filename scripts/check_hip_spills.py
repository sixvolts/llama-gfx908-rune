#!/usr/bin/env python3
"""Verify 0 VGPR and 0 SGPR spills across gfx908 kernels in custom HIP .cu.o files."""
import os
import re
import subprocess
import sys
import tempfile

OBJCOPY = "/opt/rocm/llvm/bin/llvm-objcopy"
BUNDLER = "/opt/rocm/llvm/bin/clang-offload-bundler"
READELF = "/opt/rocm/llvm/bin/llvm-readelf"


def check_object(obj_path, arch="gfx908"):
    with tempfile.TemporaryDirectory() as td:
        fb = os.path.join(td, "fb.bin")
        subprocess.run([OBJCOPY, "--dump-section", f".hip_fatbin={fb}", obj_path],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        targets = subprocess.check_output(
            [BUNDLER, "-list", "-type=o", f"-input={fb}"], text=True
        ).splitlines()
        matching = [x.strip() for x in targets if arch in x]
        if not matching:
            return 0, 0, 0, []
        co = os.path.join(td, "dev.co")
        subprocess.run([BUNDLER, "-unbundle", "-type=o", f"-targets={matching[0]}",
                        f"-input={fb}", f"-output={co}"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        notes = subprocess.check_output([READELF, "-n", co], text=True)
        spills = []
        max_v, max_s, n_k = 0, 0, 0
        cur = None
        for line in notes.splitlines():
            m = re.search(r"\.name:\s+(\S+)", line)
            if m:
                cur = m.group(1)
            m = re.search(r"\.vgpr_count:\s+(\d+)", line)
            if m:
                n_k += 1
                max_v = max(max_v, int(m.group(1)))
            m = re.search(r"\.sgpr_count:\s+(\d+)", line)
            if m:
                max_s = max(max_s, int(m.group(1)))
            m = re.search(r"\.(vgpr|sgpr)_spill_count:\s+(\d+)", line)
            if m and int(m.group(2)) > 0:
                spills.append((cur, m.group(1), int(m.group(2))))
        return n_k, max_v, max_s, spills


def main():
    args = sys.argv[1:]
    vgpr_only = False
    if "--vgpr-only" in args:
        vgpr_only = True
        args.remove("--vgpr-only")
    if len(args) < 2:
        print(f"Usage: {sys.argv[0]} [--vgpr-only] <build_dir> <cu_basename1> [cu_basename2 ...]")
        return 2
    build_dir = args[0]
    obj_root = os.path.join(build_dir, "ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/__/ggml-cuda")
    if not os.path.isdir(obj_root):
        print(f"ERROR: HIP object dir not found: {obj_root}", file=sys.stderr)
        return 2

    total_spills = 0
    total_kernels = 0
    missing = 0
    for name in args[1:]:
        obj = os.path.join(obj_root, name if name.endswith(".o") else f"{name}.o")
        if not os.path.exists(obj):
            print(f"  [FAIL] {name}: missing object file at {obj}", file=sys.stderr)
            missing += 1
            continue
        n_k, max_v, max_s, spills = check_object(obj)
        if n_k == 0:
            print(f"  [FAIL] {os.path.basename(obj):28s}: 0 gfx908 kernels found!", file=sys.stderr)
            missing += 1
            continue
        if vgpr_only:
            spills = [s for s in spills if s[1] == "vgpr"]
        total_kernels += n_k
        total_spills += len(spills)
        status = "OK" if not spills else "FAIL"
        mode = "vgpr-only" if vgpr_only else "vgpr+sgpr"
        print(f"  [{status}] {os.path.basename(obj):28s}: kernels={n_k:3d}, max_vgpr={max_v:3d}, max_sgpr={max_s:3d}, spills({mode})={len(spills)}")
        for kname, reg, cnt in spills[:10]:
            print(f"         SPILL: {kname} ({reg}_spill_count={cnt})")

    if missing > 0:
        print(f"FAIL: {missing} object(s) missing or had 0 gfx908 kernels!", file=sys.stderr)
        return 1
    if total_spills > 0:
        print(f"FAIL: {total_spills} kernel(s) with register spills across {total_kernels} kernels!", file=sys.stderr)
        return 1
    mode = "VGPR" if vgpr_only else "VGPR/SGPR"
    print(f"PASS: 0 {mode} spills across {total_kernels} gfx908 kernels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
