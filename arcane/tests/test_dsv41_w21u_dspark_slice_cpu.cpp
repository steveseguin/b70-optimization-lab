// g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY
//   -Iinclude/runtime -Iinclude/loaders -Iinclude/kernels/{moe,quant} tests/test_dsv41_w21u_dspark_slice_cpu.cpp
#include "../src/models/deepseek41_lossless_prefill_slice.hpp"

#include <array>
#include <cstdio>
#include <limits>

namespace {
using namespace b70;
namespace pf = b70::dsv41_lossless_pf_slice;
namespace q5 = b70::dsv41_lossless_q5k::detail;
namespace q6 = b70::dsv41_lossless_q6k::detail;
namespace q8 = b70::dsv41_lossless_q8_0::detail;

size_t checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

void schedules(int width) {
    for (int cap : {1, 6, 8}) {
        for (int m : {1, 5, 8, 9, 13, 15, 16, 17, 31, 128, 255, 256, 512, 1025}) {
            int next = 0;
            CHECK(pf::run_row_slices(m, cap, [&](int off, int s) {
                CHECK(off == next);
                CHECK(s == std::min({m - next, width, cap}));
                next += s;
            }));
            CHECK(next == m);
        }
    }
    int calls = 0;
    auto count = [&](int, int) { ++calls; return true; };
    for (int bad : {-1, 0, 9}) CHECK(!pf::run_row_slices(17, bad, count));
    for (int bad : {-1, 0}) CHECK(!pf::run_row_slices(bad, 8, count));
    CHECK(calls == 0);
    CHECK(!pf::run_row_slices(17, 8, [&](int, int) { return ++calls < 2; }));
    CHECK(calls == 2);
}

// Real arrays for pointer arithmetic. Weights are only address ranges, never read.
constexpr int max_rows = 24;
alignas(64) float input[max_rows * 32768];
alignas(64) float output[max_rows * 129280];
alignas(64) float kv_out[max_rows * 512];
enum class Op { woa, shexp, qkv, multi };
enum Slot { W, W2, X, Y, KV, Count };

struct Case {
    Op op;
    uint32_t type, other;
    int n, k, nkv, m = 17;
    size_t rb, rb2;
    float limit = 10.0f;
    bool ordered = true, q8_enabled = true;
    std::array<uintptr_t, Count> p{0x100000000ULL, 0x200000000ULL,
                                   uintptr_t(input), uintptr_t(output), uintptr_t(kv_out)};

    Case(Op op_, uint32_t type_, int n_, int k_)
        : op(op_), type(type_), other(type_), n(n_), k(k_), nkv(512),
          rb(ggml_row_bytes(type, k)), rb2(rb) {}

    int pitch() const { return op == Op::woa ? 32768 : k; }
    int cap() const { return type == GGML_Q5_K && (op == Op::qkv || op == Op::multi) ? 6 : 8; }
    std::array<size_t, Count> sizes() const {
        return {rb * n, op == Op::qkv ? rb2 * nkv : op == Op::shexp ? rb2 * n : 0,
                size_t(m) * pitch() * 4, size_t(m) * n * 4, op == Op::qkv ? size_t(m) * nkv * 4 : 0};
    }
    pf::SlicePlan plan() const {
        const auto* w = reinterpret_cast<const void*>(p[W]);
        const auto* w2 = reinterpret_cast<const void*>(p[W2]);
        auto* x = reinterpret_cast<const float*>(p[X]);
        auto* y = reinterpret_cast<float*>(p[Y]);
        auto* kv = reinterpret_cast<float*>(p[KV]);
        switch (op) {
            case Op::woa:
                return pf::plan_strided_woa(ordered, type, w, rb, k, n, x, y, m, q8_enabled);
            case Op::shexp:
                return pf::plan_dual_shexp(ordered, type, other, w, w2, rb, rb2, x, y, limit, m, n, k, q8_enabled);
            case Op::qkv:
                return pf::plan_dual_qkv(ordered, type, other, w, w2, rb, rb2, x, y, kv, m, n, nkv, k, q8_enabled);
            case Op::multi:
                return pf::plan_multirow(ordered, type, w, rb, x, y, m, n, k, q8_enabled);
        }
        std::abort();
    }

    // Check every width (including tails) against the kernel's own host validator.
    bool accepts(const float* x, float* y, float* kv, int s) const {
        const auto* w = reinterpret_cast<const void*>(p[W]);
        const auto* w2 = reinterpret_cast<const void*>(p[W2]);
        switch (op) {
            case Op::woa:
                if (type == GGML_Q5_K) return dsv41_prefill_fast::woa_1launch::valid_io(w, x, y, s);
                if (type == GGML_Q6_K) return q6::valid_woa_io(true, w, x, y, s);
                return q8::valid_woa_io(true, w, x, y, s);
            case Op::shexp:
                if (type == GGML_Q5_K)
                    return dsv41_lossless_shexp::detail::valid_io(true, w, w2, x, y, limit, s, n, k);
                return q8::valid_shexp_io(true, w, w2, x, y, limit, s, n, k);
            case Op::qkv:
                if (type == GGML_Q5_K) return q5::valid_dual_io(true, w, w2, x, y, kv, s, n, nkv, k, 1);
                if (type == GGML_Q6_K) return q6::valid_dual_io(true, w, w2, x, y, kv, s, q6::q6k_dual_cfg(s));
                return q8::valid_dual_io(true, w, w2, x, y, kv, s, q8::q8_dual_cfg(s));
            case Op::multi:
                if (type == GGML_Q5_K) return q5::valid_multi_io(true, w, x, y, s, n, k, s == 1 && k == 2304 ? 4 : 2);
                if (type == GGML_Q6_K)
                    return q6::valid_multi_io(true, w, x, y, s, n, k, pf::detail::q6k_rows(n, k, s));
                return q8::valid_multi_io(true, w, x, y, s, n, k, q8::q8_mr_cfg(n, k, s));
        }
        return false;
    }
};

void rejected(const pf::SlicePlan& plan) {
    int launches = 0;
    CHECK(!plan.run([&](const float*, float*, float*, int) { ++launches; return true; }));
    CHECK(launches == 0);
}

void guards(const Case& c) {
    const auto reject = [&](auto mutate) {
        auto bad = c;
        mutate(bad);
        rejected(bad.plan());
    };
    reject([](Case& a) { a.ordered = false; });
    reject([](Case& a) { a.type = a.other = GGML_Q8_0_P; });
    reject([](Case& a) { ++a.rb; });
    reject([](Case& a) { --a.n; });
    reject([](Case& a) { a.k = -1; });
    for (int m : {-1, 0, 1, 8}) reject([&](Case& a) { a.m = m; });
    if (c.type == GGML_Q8_0) reject([](Case& a) { a.q8_enabled = false; });
    if (c.op == Op::qkv || c.op == Op::shexp) {
        reject([](Case& a) { ++a.rb2; });
        reject([](Case& a) { a.other = a.type == GGML_Q5_K ? GGML_Q8_0 : GGML_Q5_K; });
    }
    if (c.op == Op::qkv) reject([](Case& a) { ++a.nkv; });
    if (c.op == Op::shexp)
        for (float limit : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()})
            reject([&](Case& a) { a.limit = limit; });

    const auto bytes = c.sizes();
    for (int i = 0; i < Count; ++i) {
        if (!bytes[i]) continue;
        reject([&](Case& a) { a.p[i] = 0; });
        reject([&](Case& a) { a.p[i] += i >= X ? 32 : (a.type == GGML_Q8_0 ? 1 : 8); });
        reject([&](Case& a) { a.p[i] = UINTPTR_MAX - bytes[i] + 1; });
        if (i < X) {
            auto ok = c;
            ok.p[i] += c.type == GGML_Q8_0 ? 2 : 16;
            CHECK(ok.plan().total_rows == c.m);
        }
        for (int j = 0; j < Count; ++j) {
            if (i == j || !bytes[j]) continue;
            reject([&](Case& a) { a.p[j] = a.p[i]; });
            // Overlap only the final 64 bytes, well past the first launch.
            reject([&](Case& a) { a.p[j] = a.p[i] + bytes[i] - 64; });
            auto adjacent = c;
            adjacent.p[i] = 0x400000000ULL;
            adjacent.p[j] = adjacent.p[i] + bytes[i];
            CHECK(adjacent.plan().total_rows == c.m);
        }
    }
}

void exercise(Case c, int width) {
    guards(c);
    for (c.m = 9; c.m <= max_rows; ++c.m) {
        const auto plan = c.plan();
        CHECK(plan.total_rows == c.m && plan.max_slice == c.cap());
        int off = 0;
        CHECK(plan.run([&](const float* x, float* y, float* kv, int s) {
            CHECK(x == input + size_t(off) * c.pitch());
            CHECK(y == output + size_t(off) * c.n);
            CHECK(kv == (c.op == Op::qkv ? kv_out + size_t(off) * c.nkv : nullptr));
            CHECK(s == std::min({c.m - off, c.cap(), width}));
            CHECK(dispatch_m(s) == 1);
            CHECK(c.accepts(x, y, kv, s));
            off += s;
            return true;
        }));
        CHECK(off == c.m);
    }
}
} // namespace

int main() {
    const int original = verify_chunk_width();
    if (const char* env = std::getenv("B70_VERIFY_CHUNK"); env && *env)
        CHECK(original == std::clamp(std::atoi(env), 1, 8));
    CHECK(!verify_mode_on());
    rejected(Case(Op::woa, GGML_Q5_K, 8192, 4096).plan());
    for (int width : {1, 4, 8}) {
        set_verify_chunk_width(width);
        CHECK(verify_chunk_cap(8, kVerifyChunkMax) == 8);
        VerifyScope scope;
        schedules(width);
        for (auto type : {GGML_Q5_K, GGML_Q6_K, GGML_Q8_0}) {
            exercise(Case(Op::woa, type, 8192, 4096), width);
            exercise(Case(Op::qkv, type, 1280, 5120), width);
            exercise(Case(Op::multi, type, 32768, 1280), width);
            exercise(Case(Op::multi, type, 5120, 8192), width);
            if (type != GGML_Q6_K) {
                exercise(Case(Op::shexp, type, 2304, 5120), width);
                exercise(Case(Op::multi, type, 5120, 2304), width);
                rejected(Case(Op::multi, type, 129280, 5120).plan());
            } else {
                exercise(Case(Op::multi, type, 129280, 5120), width);
                rejected(Case(Op::shexp, type, 2304, 5120).plan());
                rejected(Case(Op::multi, type, 5120, 2304).plan());
            }
            rejected(Case(Op::multi, type, 512, 5120).plan());
        }
        const Case qkv(Op::qkv, GGML_Q8_0, 1280, 5120);
        rejected(pf::plan_dual_qkv(true, qkv.type, qkv.type, reinterpret_cast<void*>(qkv.p[W]),
            reinterpret_cast<void*>(qkv.p[W2]), qkv.rb, qkv.rb, input, output, kv_out, 17, 1280, 512, 5120));
    }
    set_verify_chunk_width(original);
    CHECK(!verify_mode_on());
    std::printf("PASS %zu checks (initial B70_VERIFY_CHUNK=%d)\n", checks, original);
}
