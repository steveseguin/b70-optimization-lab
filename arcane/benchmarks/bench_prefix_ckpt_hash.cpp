// Host-only Wave 19B checkpoint file-hash probe. No model parser, device or checkpoint store.
// From the repository root (oneAPI icx can replace c++ on Windows):
//   c++ -O2 -std=c++20 -Iarcane/include/runtime arcane/benchmarks/bench_prefix_ckpt_hash.cpp -o ckpt_hash
//   ./ckpt_hash existing-file [compare|mapped|buffered] [rounds] [auto|scalar]
// compare emits ABBA samples; separate invocations allow OS working-set comparisons.
// Run with explicitly matched cold/warm file-cache conditions. No cache flushing beyond
// the existing mapped hash path's range hints. The supplied file is only opened for reading.
#define B70_SHARED_HOST_ONLY 1
#include "platform.hpp"
#include "dense_prefix_ckpt.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <exception>
#include <string_view>
#include <vector>

namespace pc = b70::pckpt;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
    const std::string_view mode = argc >= 3 ? argv[2] : "compare";
    const std::string_view backend = argc >= 5 ? argv[4] : "auto";
    int rounds = 1;
    bool valid_count = true;
    if (argc >= 4) {
        const std::string_view count = argv[3];
        const auto r = std::from_chars(count.data(), count.data() + count.size(), rounds);
        valid_count = r.ec == std::errc{} && r.ptr == count.data() + count.size();
    }
    if (argc < 2 || argc > 5 || !valid_count || rounds < 1 || rounds > 100 ||
        (mode != "compare" && mode != "mapped" && mode != "buffered") ||
        (backend != "auto" && backend != "scalar")) {
        std::fprintf(stderr, "usage: ckpt_hash file [compare|mapped|buffered] [rounds 1..100] [auto|scalar]\n");
        return 2;
    }
    const b70::MappedFile file(argv[1]);
    if (!file.data && mode != "buffered") {
        std::fprintf(stderr, "File is not mapped; use buffered mode for this platform/file.\n");
        return 2;
    }

    pc::Digest expected{};
    bool has_expected = false;
    int sample = 0;
    auto run = [&](bool mapped) {
        pc::Sha256 h(backend == "scalar");
        const auto start = Clock::now();
        double read_ms = 0.0;
        std::string err;
        if (mapped) {
            if (!pc::hash_mapped_file(h, file, err)) throw std::runtime_error(err);
        } else {
            pc::hash_u64(h, file.size);  // same v2 file component, not a standalone file SHA-256
            std::vector<uint8_t> scratch(std::min(pc::kHashChunk, file.size));
            if (scratch.empty()) throw std::runtime_error("empty file");
            for (size_t pos = 0; pos < file.size;) {
                const size_t n = std::min(scratch.size(), file.size - pos);
                const auto before = Clock::now();
                file.read_at(scratch.data(), n, pos);
                read_ms += std::chrono::duration<double, std::milli>(Clock::now() - before).count();
                h.update(scratch.data(), n);
                pos += n;
            }
        }
        const auto digest = h.finish();
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (has_expected && expected != digest) throw std::runtime_error("file component digest changed");
        expected = digest;
        has_expected = true;
        std::printf("%d,%s,%s,%zu,%.3f,", ++sample, mapped ? "mapped" : "buffered",
                    h.uses_sha_ni() ? "sha_ni" : "scalar", file.size, ms);
        // Mapped page-fault time is included in total_ms; it cannot be split out here.
        if (!mapped) std::printf("%.3f", read_ms);
        std::printf(",%s\n", pc::hex(digest.data(), digest.size()).c_str());
    };

    std::puts("sample,io,sha,bytes,total_ms,read_call_ms,v2_file_digest");
    for (int i = 0; i < rounds; ++i) {
        if (mode == "compare") {
            for (bool mapped : {true, false, false, true}) run(mapped);
        } else {
            run(mode == "mapped");
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
