// Tests for common_state_blob (Linux mmap + MADV_NOHUGEPAGE, recycle pool, copy/clear/release).
#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#if defined(__linux__)
static std::string find_smaps_vmflags(const void * ptr) {
    const uintptr_t addr = (uintptr_t) ptr;
    std::ifstream f("/proc/self/smaps");
    std::string line;
    bool in_vma = false;
    while (std::getline(f, line)) {
        uintptr_t lo = 0, hi = 0;
        if (sscanf(line.c_str(), "%lx-%lx ", &lo, &hi) == 2) {
            in_vma = (addr >= lo && addr < hi);
        } else if (in_vma && line.rfind("VmFlags:", 0) == 0) {
            return line;
        }
    }
    return "";
}
#endif

int main() {
    // 1. Boundary allocations: 0, < 4 KiB, 4 KiB, 1 MiB - 1, 1 MiB, 1 MiB + 17, 16 MiB
    const size_t sizes[] = {
        0, 1, 512, 4095, 4096, 1024 * 1024 - 1, 1024 * 1024, 1024 * 1024 + 17, 16 * 1024 * 1024
    };
    for (size_t sz : sizes) {
        common_state_blob b;
        uint8_t * p = b.alloc(sz);
        CHECK(b.size() == sz);
        CHECK(b.empty() == (sz == 0));
        if (sz == 0) {
            CHECK(p == nullptr);
        } else {
            CHECK(p != nullptr);
            CHECK(b.data() == p);
            p[0] = 0xA5;
            p[sz - 1] = 0x5A;
#if defined(__linux__)
            if (sz >= 1024 * 1024) {
                const std::string flags = find_smaps_vmflags(p);
                CHECK(!flags.empty());
                CHECK(flags.find(" nh") != std::string::npos);
                CHECK(flags.find(" hg") == std::string::npos);
            }
#endif
        }
        b.clear();
        CHECK(b.empty());
        b.release();
        CHECK(b.empty());
    }

    // 2. Copy semantics + sibling isolation on alloc()
    {
        common_state_blob a;
        const size_t n = 2 * 1024 * 1024 + 33;
        uint8_t * pa = a.alloc(n);
        std::memset(pa, 0x11, n);

        common_state_blob b(a);
        CHECK(b.size() == n);
        CHECK(b.data()[0] == 0x11 && b.data()[n - 1] == 0x11);

        // Mutating 'a' via alloc() must NEVER clobber 'b'
        uint8_t * pa2 = a.alloc(n);
        CHECK(pa2 != b.data());
        std::memset(pa2, 0x22, n);
        CHECK(b.data()[0] == 0x11 && b.data()[n - 1] == 0x11);
        CHECK(a.data()[0] == 0x22 && a.data()[n - 1] == 0x22);

        // Empty-blob copy
        common_state_blob empty_src;
        empty_src.alloc(0);
        common_state_blob empty_dst(empty_src);
        CHECK(empty_dst.empty());
    }

    // 3. Recycle pool behavior (when LLAMA_CKPT_RECYCLE=1)
    if (common_state_blob::recycle()) {
        uint64_t h0 = 0, m0 = 0, h1 = 0, m1 = 0, h2 = 0, m2 = 0;
        size_t p0 = 0, p1 = 0, p2 = 0;
        common_state_blob::stats(h0, m0, p0);

        // Sub-4 KiB blobs must NOT pollute n_miss
        {
            common_state_blob tiny;
            uint8_t * pt = tiny.alloc(512);
            pt[0] = 7;
        }
        common_state_blob::stats(h1, m1, p1);
        CHECK(m1 == m0);

        // Poolable >= 1 MiB blob returned on release and reused on next matching alloc
        const size_t n = 4 * 1024 * 1024;
        {
            common_state_blob big;
            uint8_t * pb = big.alloc(n);
            pb[0] = 0x33;
        }
        common_state_blob::stats(h1, m1, p1);
        CHECK(p1 >= n);

        {
            common_state_blob reused;
            uint8_t * pr = reused.alloc(n - 1024); // within 1/8 slack -> pool hit
            CHECK(pr != nullptr);
            pr[0] = 0x44;
        }
        common_state_blob::stats(h2, m2, p2);
        CHECK(h2 == h1 + 1);
    }

    printf("test-state-blob: PASS (recycle=%d)\n", (int) common_state_blob::recycle());
    return 0;
}
