// Tests for common_state_data / common_no_init_allocator (Linux mmap + MADV_NOHUGEPAGE).
#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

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
    const size_t sizes[] = {
        0, 1, 512, 4095, 4096, 1024 * 1024 - 1, 1024 * 1024, 1024 * 1024 + 17, 16 * 1024 * 1024
    };
    for (size_t sz : sizes) {
        common_state_data b;
        b.resize(sz);
        CHECK(b.size() == sz);
        CHECK(b.empty() == (sz == 0));
        if (sz > 0) {
            b[0] = 0xA5;
            b[sz - 1] = 0x5A;
#if defined(__linux__)
            if (sz >= 1024 * 1024) {
                const std::string flags = find_smaps_vmflags(b.data());
                CHECK(!flags.empty());
                CHECK(flags.find(" nh") != std::string::npos);
                CHECK(flags.find(" hg") == std::string::npos);
            }
#endif
        }
        b.clear();
        b.shrink_to_fit();
        CHECK(b.empty());
    }

    // Copy & move across the 1 MiB threshold
    {
        common_state_data a(2 * 1024 * 1024 + 19);
        std::memset(a.data(), 0x3C, a.size());
        common_state_data b(a);
        CHECK(b.size() == a.size());
        CHECK(b.data() != a.data());
        CHECK(b[0] == 0x3C && b[b.size() - 1] == 0x3C);

        common_state_data c(std::move(b));
        CHECK(c.size() == a.size());
        CHECK(c[0] == 0x3C && c[c.size() - 1] == 0x3C);

        // Grow from < 1 MiB to >= 1 MiB (crosses heap -> mmap boundary cleanly)
        common_state_data g(4096);
        std::memset(g.data(), 0x77, g.size());
        g.resize(2 * 1024 * 1024);
        CHECK(g[0] == 0x77 && g[4095] == 0x77);
#if defined(__linux__)
        const std::string flags = find_smaps_vmflags(g.data());
        CHECK(flags.find(" nh") != std::string::npos);
        CHECK(flags.find(" hg") == std::string::npos);
#endif
    }

    printf("test-state-blob: PASS\n");
    return 0;
}
