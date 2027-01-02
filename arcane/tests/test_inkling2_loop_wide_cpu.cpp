// CPU-only unit tests for Inkling-2 loop_alias metadata and loop-query repack helpers (no SYCL).
// Build and run:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -fsanitize=address,undefined arcane/tests/test_inkling2_loop_wide_cpu.cpp -o /tmp/ink_loop_cpu && /tmp/ink_loop_cpu
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define B70_INK_WIDE_LOOP_DETAIL_ONLY
#include "../src/models/inkling2_wide.hpp"

namespace ld = b70::ink_wide_loop_detail;

namespace {
int checks = 0;

void check(bool ok, const char* expr, int line) {
    ++checks;
    if (!ok) throw std::runtime_error("check failed at line " + std::to_string(line) + ": " + expr);
}

#define CHECK(expr) check((expr), #expr, __LINE__)

template <class F>
void check_invalid(F&& f) {
    ++checks;
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected std::invalid_argument");
}

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
void test_alias_and_prefix() {
    std::unordered_map<std::string, int64_t> legacy{
        {"inkling2.embedding_length", 2304}, {"inkling2.context_length", 131072}};
    std::unordered_map<std::string, int64_t> loop{
        {"inkling2_loop.embedding_length", 2304}, {"inkling2_loop.context_length", 262144}};
    CHECK(!ld::is_loop_alias(legacy));
    CHECK(ld::is_loop_alias(loop));
    CHECK(!ld::is_loop_alias({}));
    const std::string lp = ld::meta_prefix(ld::is_loop_alias(legacy));
    const std::string up = ld::meta_prefix(ld::is_loop_alias(loop));
    CHECK(lp == "inkling2.");
    CHECK(up == "inkling2_loop.");
    CHECK(legacy.at(lp + "context_length") == 131072);
    CHECK(loop.at(up + "context_length") == 262144);
    CHECK(!loop.contains(lp + "context_length"));
    std::unordered_map<std::string, int64_t> present_only{{"inkling2_loop.embedding_length", 0}};
    CHECK(ld::is_loop_alias(present_only));
}

void test_physical_of() {
    constexpr int expected[48] = {
        0, 1, 2, 3, 4, 5,
        6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23};
    int visits[24]{};
    for (int il = 0; il < 48; ++il) {
        CHECK(ld::physical_of(il) == expected[il]);
        ++visits[ld::physical_of(il)];
        CHECK((il % 6 != 5) == (ld::physical_of(il) % 6 != 5));
    }
    for (int p = 0; p < 24; ++p) CHECK(visits[p] == (p >= 6 && p < 18 ? 3 : 1));
}
void test_controllers() {
    constexpr const char* legacy[4] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
    constexpr const char* local_names[4] = {
        "loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"};
    for (int j = 0; j < 4; ++j) {
        const std::string a = ld::controller_stem(false, j);
        const std::string b = ld::controller_stem(true, j);
        CHECK(a == legacy[j]);
        CHECK(b == local_names[j]);
    }
}
void test_attention_arrays() {
    const std::string key_l = "inkling2_loop.attention.sliding_window_pattern";
    const std::string key_g = "inkling2.attention.sliding_window_pattern";
    std::vector<int64_t> a24(24), a48(48);
    for (int p = 0; p < 24; ++p) a24[size_t(p)] = 100 + 7 * p;
    for (int i = 0; i < 48; ++i) a48[size_t(i)] = 9000 + i;
    std::unordered_map<std::string, std::vector<int64_t>> m{{key_l, a24}, {key_g, a48}};

    for (int i = 0; i < 48; ++i) {
        const size_t pi = size_t(ld::physical_of(i));
        CHECK(ld::attention_at(m, key_l, pi, 24) == a24[pi]);
        CHECK(ld::attention_at(m, key_g, size_t(i), 48) == a48[size_t(i)]);
    }

    check_invalid([&] { (void)ld::attention_at(m, "missing.key", 0, 24); });
    for (size_t bad : {0u, 1u, 23u, 25u, 47u, 48u, 49u}) {
        std::unordered_map<std::string, std::vector<int64_t>> b{{key_l, std::vector<int64_t>(bad, 107)}};
        check_invalid([&] { (void)ld::attention_at(b, key_l, 0, 24); });
    }
    for (size_t bad : {0u, 24u, 47u, 49u}) {
        std::unordered_map<std::string, std::vector<int64_t>> b{{key_g, std::vector<int64_t>(bad, 1)}};
        check_invalid([&] { (void)ld::attention_at(b, key_g, 0, 48); });
    }
    check_invalid([&] { (void)ld::attention_at(m, key_l, 24, 24); });
    check_invalid([&] { (void)ld::attention_at(m, key_g, 48, 48); });
    // Real sliding-window pattern from loop metadata must equal expected logical pattern at every visit.
    for (int p = 0; p < 24; ++p) a24[size_t(p)] = (p % 6 != 5) ? 1 : 0;
    m[key_l] = a24;
    for (int i = 0; i < 48; ++i) {
        const int got = int(ld::attention_at(m, key_l, size_t(ld::physical_of(i)), 24));
        CHECK(got == (i % 6 != 5 ? 1 : 0));
    }
}
void test_repack_loop_queries() {
    for (size_t width : {size_t(1), size_t(7), size_t(64), size_t(2304)}) {
        std::vector<float> msg(12 * 4 * width), msg_orig;
        for (size_t i = 0; i < msg.size(); ++i) {
            uint32_t u = uint32_t(i) * 2654435761u + 0x3f000000u;
            if (i % 97 == 0) u = 0x80000000u;          // -0.0
            if (i % 211 == 0) u = 0x7fc12345u;         // NaN with payload
            if (i % 307 == 0) u = 0x7f800000u;         // +inf
            msg[i] = from_bits(u);
        }
        msg_orig = msg;
        const float sentinel = from_bits(0xdeadbeefu);
        const float canary = from_bits(0x12345678u);
        std::vector<float> q(24 * width + 1, sentinel), kv(24 * width + 1, sentinel);
        q.back() = canary;
        kv.back() = canary;

        ld::repack_loop_queries(msg.data(), q.data(), kv.data(), width);

        std::vector<float> want_q(24 * width, sentinel), want_kv(24 * width, sentinel);
        // Local rows: 0=Q, 1=K, 2=V, 3=FFN. Banks: 0=loop_query ([Q,FFN]), 1=loop_kv_query ([K,V]).
        for (int k = 0; k < 12; ++k) {
            std::memcpy(&want_q[size_t(2 * k) * width], &msg[size_t(k) * 4 * width], width * 4);
            std::memcpy(&want_q[size_t(2 * k + 1) * width], &msg[size_t(k * 4 + 3) * width], width * 4);
            std::memcpy(&want_kv[size_t(2 * k) * width], &msg[size_t(k * 4 + 1) * width], 2 * width * 4);
        }
        CHECK(std::memcmp(q.data(), want_q.data(), 24 * width * 4) == 0);
        CHECK(std::memcmp(kv.data(), want_kv.data(), 24 * width * 4) == 0);
        CHECK(q.back() == canary && kv.back() == canary);
        CHECK(std::memcmp(msg.data(), msg_orig.data(), msg.size() * 4) == 0);
    }
}
} // namespace

int main() {
    try {
        test_alias_and_prefix();
        test_physical_of();
        test_controllers();
        test_attention_arrays();
        test_repack_loop_queries();
        std::cout << "PASS: " << checks << " checks\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
