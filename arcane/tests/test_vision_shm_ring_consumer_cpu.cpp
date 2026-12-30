// Wave CO (W75M5I-Host): C++20 VisionShmRingConsumer unit tests + live cross-language Python->C++ SHM helper.
// Pure host C++20 (zero SYCL, zero GPU, zero getenv()).

#ifndef B70_QWEN35_VISION_CPU_ONLY
#define B70_QWEN35_VISION_CPU_ONLY 1
#endif

#include "qwen35_tap.hpp"
#include "qwen35_vision.hpp"
#include "vision_shm_ring_consumer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            ++g_failures;                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
        }                                                                                        \
    } while (0)

template <class Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64_strict(std::string_view sv, uint64_t& out) {
    if (sv.empty() || sv.size() > 20) return false;
    uint64_t v = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = uint64_t(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        v = v * 10ull + d;
    }
    out = v;
    return true;
}

int run_unit_tests() {
    namespace vshm = b70::vision_shm;
    namespace qv = b70::q35_vision;

    // 1) Name validation
    CHECK(vshm::validate_shm_name("arc_vshm_1234_abcd1234"));
    CHECK(vshm::validate_shm_name("A"));
    CHECK(!vshm::validate_shm_name(""));
    CHECK(!vshm::validate_shm_name("/leading_slash"));
    CHECK(!vshm::validate_shm_name("has space"));
    CHECK(!vshm::validate_shm_name("has/slash"));
    CHECK(!vshm::validate_shm_name("a_name_that_is_longer_than_30_chars"));

    // 2) Geometry overflow & bounds checks
    size_t total = 0;
    CHECK(vshm::compute_total_ring_bytes(4u, 1024ull, total) && total == 64u + 4u * 64u + 4u * 1024u);
    CHECK(vshm::compute_total_ring_bytes(1u, 1ull, total) && total == 64u + 64u + 1u);
    CHECK(vshm::compute_total_ring_bytes(64u, vshm::kMaxSlotPayloadBytes, total));
    CHECK(!vshm::compute_total_ring_bytes(0u, 1024ull, total));
    CHECK(!vshm::compute_total_ring_bytes(65u, 1024ull, total));
    CHECK(!vshm::compute_total_ring_bytes(4u, 0ull, total));
    CHECK(!vshm::compute_total_ring_bytes(4u, vshm::kMaxSlotPayloadBytes + 1ull, total));

    // 3) Fail-closed attach on non-existent / invalid SHM name
    CHECK(throws_invalid_arg([] { (void)vshm::VisionShmRingConsumer::attach("invalid/name"); }));
    CHECK(throws_invalid_arg([] { (void)vshm::VisionShmRingConsumer::attach("arc_vshm_nonexistent_999999"); }));

    // 4) Zero-tempfile ScopedShmRgbSource -> q35_vision::read_rgb() bit-exact SHA-NI hash parity
    const int w = 32, h = 24;
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = uint8_t((i * 73u + 19u) & 0xFFu);

    std::vector<uint8_t> manual(rgb.size() + 4 * sizeof(uint64_t));
    std::memcpy(manual.data(), rgb.data(), rgb.size());
    const std::array<uint64_t, 4> footer{0u, 1u, uint64_t(w), uint64_t(h)};
    std::memcpy(manual.data() + rgb.size(), footer.data(), sizeof(footer));
    const std::string want_digest = qv::sha256_rgb_hex(manual.data(), manual.size(), /*force_scalar=*/true);

    CHECK(vshm::active_shm_rgb_source() == nullptr);
    {
        const std::string token = "@shm:unit_ring:0:1";
        vshm::ScopedShmRgbSource scope(rgb.data(), rgb.size(), token);
        CHECK(vshm::active_shm_rgb_source() != nullptr);

        std::string got_digest;
        double sha_ms = -1.0;
        const auto got_rgb = qv::read_rgb(token, rgb.size(), 0u, 1, w, h, got_digest, &sha_ms);
        CHECK(got_rgb == rgb);
        CHECK(got_digest == want_digest);
        CHECK(sha_ms >= 0.0);

        // Size mismatch fails closed even when token matches
        CHECK(throws_invalid_arg([&] {
            std::string d;
            (void)qv::read_rgb(token, rgb.size() + 3, 0u, 1, w, h, d);
        }));

        // Non-matching path falls through to filesystem (which does not exist -> throws)
        CHECK(throws_invalid_arg([&] {
            std::string d;
            (void)qv::read_rgb("@shm:other_ring:0:1", rgb.size(), 0u, 1, w, h, d);
        }));
    }
    CHECK(vshm::active_shm_rgb_source() == nullptr);

    // 5) Closed consumer refuses acquire/ack fail-closed
    vshm::VisionShmRingConsumer closed_ring;
    CHECK(!closed_ring.is_open());
    CHECK(throws_invalid_arg([&] { (void)closed_ring.acquire_next(1); }));
    CHECK(throws_invalid_arg([&] { closed_ring.ack(1); }));

    std::printf("VISION_SHM_RING_CONSUMER_CPU %s checks=%d failures=%d\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

int run_consume_loop(const std::string& name, uint32_t slots, uint64_t payload_bytes) {
    namespace vshm = b70::vision_shm;
    namespace qv = b70::q35_vision;
    auto consumer = vshm::VisionShmRingConsumer::attach(name, slots, payload_bytes);
    std::printf("@@SHM_OK %s %u %llu\n", consumer.name().c_str(), consumer.slot_count(),
                static_cast<unsigned long long>(consumer.slot_payload_bytes()));
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::vector<std::string> fields;
        std::string tok;
        while (iss >> tok) fields.push_back(tok);
        if (fields.empty()) continue;
        if (fields[0] == "Q" || fields[0] == "SR_CLOSE") {
            consumer.close();
            break;
        }
        if (fields[0] == "IS") {
            uint64_t key = 0, slot_idx = 0, seq = 0, w = 0, h = 0, blen = 0;
            int max_slices = 9;
            if ((fields.size() != 7 && fields.size() != 8) ||
                !parse_u64_strict(fields[1], key) || !parse_u64_strict(fields[2], slot_idx) ||
                !parse_u64_strict(fields[3], seq) || !parse_u64_strict(fields[4], w) ||
                !parse_u64_strict(fields[5], h) || !parse_u64_strict(fields[6], blen)) {
                std::printf("@@ERR bad_request IS\n");
                std::fflush(stdout);
                continue;
            }
            if (fields.size() == 8 && !b70::parse_vision_i_command_max_slices(fields[7], max_slices)) {
                std::printf("@@ERR bad_request IS max_slices\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const auto slot = consumer.acquire_next(
                    seq, static_cast<int32_t>(slot_idx), key, true,
                    static_cast<uint32_t>(w), static_cast<uint32_t>(h), blen);
                if (slot.max_slice_nums != static_cast<uint32_t>(max_slices)) {
                    throw std::invalid_argument("max_slices mismatch");
                }
                const std::string shm_token = "@shm:" + consumer.name() + ":" +
                                              std::to_string(slot.slot_index) + ":" + std::to_string(slot.seq);
                std::string digest;
                {
                    vshm::ScopedShmRgbSource scope(slot.payload_ptr, static_cast<size_t>(slot.byte_len), shm_token);
                    const auto rgb = qv::read_rgb(shm_token, static_cast<size_t>(slot.byte_len), 0u, 1,
                                                  static_cast<int>(slot.width), static_cast<int>(slot.height), digest);
                    if (rgb.size() != static_cast<size_t>(slot.byte_len)) {
                        throw std::invalid_argument("read_rgb length mismatch");
                    }
                }
                consumer.ack(slot.seq);
                std::printf("@@OK %llu %llu %u %u %llu %u %s\n",
                            static_cast<unsigned long long>(slot.seq),
                            static_cast<unsigned long long>(slot.frame_key),
                            slot.width, slot.height,
                            static_cast<unsigned long long>(slot.byte_len),
                            slot.max_slice_nums, digest.c_str());
                std::fflush(stdout);
            } catch (const std::exception& e) {
                std::printf("@@ERR %s\n", e.what());
                std::fflush(stdout);
            }
            continue;
        }
        std::printf("@@ERR unknown_cmd\n");
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--unit")) {
        return run_unit_tests();
    }
    const std::string_view mode = argv[1];
    if (mode == "--consume" && argc == 5) {
        uint64_t slots = 0, payload = 0;
        if (!parse_u64_strict(argv[3], slots) || !parse_u64_strict(argv[4], payload)) return 2;
        try {
            return run_consume_loop(argv[2], static_cast<uint32_t>(slots), payload);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "CONSUME_ERROR: %s\n", e.what());
            return 1;
        }
    }
    if (mode == "--expect-attach-fail" && argc == 5) {
        uint64_t slots = 0, payload = 0;
        if (!parse_u64_strict(argv[3], slots) || !parse_u64_strict(argv[4], payload)) return 2;
        try {
            auto c = b70::vision_shm::VisionShmRingConsumer::attach(
                argv[2], static_cast<uint32_t>(slots), payload);
            (void)c;
            std::fprintf(stderr, "UNEXPECTED_ATTACH_SUCCESS\n");
            return 1;
        } catch (const std::invalid_argument& e) {
            std::printf("REJECTED_ATTACH: %s\n", e.what());
            return 0;
        }
    }
    if (mode == "--expect-acquire-fail" && argc == 6) {
        uint64_t slots = 0, payload = 0, seq = 0;
        if (!parse_u64_strict(argv[3], slots) || !parse_u64_strict(argv[4], payload) ||
            !parse_u64_strict(argv[5], seq)) {
            return 2;
        }
        try {
            auto c = b70::vision_shm::VisionShmRingConsumer::attach(
                argv[2], static_cast<uint32_t>(slots), payload);
            (void)c.acquire_next(seq);
            std::fprintf(stderr, "UNEXPECTED_ACQUIRE_SUCCESS\n");
            return 1;
        } catch (const std::invalid_argument& e) {
            std::printf("REJECTED_ACQUIRE: %s\n", e.what());
            return 0;
        }
    }
    std::fprintf(stderr, "Usage: %s [--unit | --consume ... | --expect-attach-fail ... | --expect-acquire-fail ...]\n",
                 argv[0]);
    return 2;
}
