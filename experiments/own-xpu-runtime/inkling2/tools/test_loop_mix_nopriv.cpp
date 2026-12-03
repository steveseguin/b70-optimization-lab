// test_loop_mix_nopriv.cpp: Tier-1 Plan + Resource + 0-ULP Bit-Exactness verification
// for Mega-Win #59G (src/loop_mix_nopriv.hpp — Zero-Private Loop-Mix Kernels: Scores, Out4, OutAll).
//
// Coverage:
//   - Stage 1 (pre-Device fail-fast): Exact-string negative Plan validation suite across ScoresPlan, Out4Plan,
//       and OutAllPlan (bounds, null, alignment, capacity, address wraparound, strict output disjointness).
//   - Stage 0 (GPU resource gate): Strict oneAPI 2026.1 0 B private & 0 B spill gate on ALL 3 candidate kernels:
//       lmnp::LoopMixScoresNoPrivK, lmnp::LoopMixOut4NoPrivK, lmnp::LoopMixOutAllNoPrivK
//       (+ live executable-bundle readout of incumbent fz::mix_scores_many / fz::mix_out4 / ops::mix_out).
//   - Stage 2: Fail-closed live Sysman free VRAM preflight (+256 MiB margin).
//   - Stage 3: Exact 0-ULP bit-for-bit GPU-vs-GPU parity against live incumbents (fz::mix_scores_many, fz::mix_out4,
//       ops::mix_out) AND GPU-vs-CPU parity against lmnp::eval_*_host across:
//       * Inkling-2-Mini production Pass 1/2 shapes: ns=4, nqa=24, nqb=24 (NQ=48), n=2304, M in {1,2,4,6,8,16,32}
//       * Full sel12 coverage: ns in {1, 2, 5, 11, 12}
//       * Tail branches: non-multiple-of-8/4 NQ, nqa=0 / nqb=0, non-multiple-of-256 n (1, 17, 255, 257, 2303), ld > n
//       * Query slice q0 > 0 for OutAll, aliased read-only states/queries
//       * Special values: +-0, subnormals, extreme magnitudes, and GPU-vs-GPU bit-exact NaN/Inf propagation
//       * Distinct per-arm finite poisons + 128 B physical leading/trailing canary guards + inactive tail slot checks.
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/loop_mix_nopriv.hpp"

using namespace ink;

namespace {

constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t VRAM_MARGIN = 256u * 1024u * 1024u;
constexpr size_t GUARD_F32 = 32u; // 128 B preserves 64 B alignment
constexpr uint32_t POISON_A_32 = 0x41234567u;
constexpr uint32_t POISON_B_32 = 0x41765432u;

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) {
        throw std::runtime_error("aborted after prior queue drain failure");
    }
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); }
        catch (...) {}
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: size overflow");
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try { wait_checked(*q, skip_free); }
                catch (...) { can_free = false; }
            }
            if (can_free) {
                try { sycl::free(ptr, *q); } catch (...) {}
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t tot = n * sizeof(T);
    for (size_t off = 0u; off < tot; off += UPLOAD_CHUNK) {
        const size_t chunk = std::min(UPLOAD_CHUNK, tot - off);
        wait_event_checked(q.memcpy(db + off, sb + off, chunk), skip_free);
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

template <class KN>
std::optional<std::pair<size_t, size_t>> query_kernel_res(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("[resource] %-38s args=%2u  private=%5zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-38s args=%2u  private=%5zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-38s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

void dump_incumbent_bundle_res(Device &d) {
    try {
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev});
        for (const auto &kid : kb.get_kernel_ids()) {
            const sycl::kernel k = kb.get_kernel(kid);
            const std::string fn = k.get_info<sycl::info::kernel::function_name>();
            if (fn.find("mix_scores_many") != std::string::npos ||
                fn.find("mix_out4") != std::string::npos ||
                fn.find("mix_out") != std::string::npos) {
                const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
                const size_t spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size)
                                         ? k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev)
                                         : 0u;
                std::printf("[incumbent] private=%5zu B  spill=%zu B  kernel=%s\n", priv, spill, fn.c_str());
            }
        }
    } catch (...) {}
}

void expect_exact(const char *name, const char *exact_msg, auto &&fn) {
    if (!exact_msg || exact_msg[0] == '\0') {
        throw std::runtime_error(std::string("test bug: empty exact_msg in ") + name);
    }
    try {
        fn();
    } catch (const std::invalid_argument &e) {
        if (std::string(e.what()) != exact_msg) {
            throw std::runtime_error(std::string("Plan negative test [") + name + "] got '" + e.what() +
                                     "', expected exact '" + exact_msg + "'");
        }
        return;
    }
    throw std::runtime_error(std::string("Plan negative test [") + name + "] FAILED to throw std::invalid_argument");
}

void run_stage1_plan_tests() {
    std::printf("[stage1] Running pre-Device exact-string Plan negative validation suite...\n");

    // Synthetic 64B-aligned addresses spaced 256 MiB apart so individual overlap tests never accidentally collide.
    constexpr uintptr_t S = uintptr_t(256u) << 20;
    auto mk_ptr = [](size_t idx) -> float * { return reinterpret_cast<float *>(uintptr_t(idx + 1u) * S); };
    const uintptr_t near_top = (std::numeric_limits<uintptr_t>::max() - 63u) & ~uintptr_t(3u);

    int checks = 0;

    // ---- ScoresPlan ----
    {
        auto base_sc = [&]() {
            lmnp::ScoresInput in{};
            in.ns = 4;
            in.ld = 2304;
            in.n = 2304;
            in.ntok = 4;
            for (int s = 0; s < 4; ++s) {
                in.st[static_cast<size_t>(s)] = mk_ptr(static_cast<size_t>(s));
                in.st_floats[static_cast<size_t>(s)] = 4u * 2304u;
            }
            in.qa = mk_ptr(12); in.nqa = 24; in.qa_floats = 24u * 2304u;
            in.qb = mk_ptr(13); in.nqb = 24; in.qb_floats = 24u * 2304u;
            in.inv = mk_ptr(14); in.inv_floats = 4u * 12u;
            in.sc = mk_ptr(15); in.sc_floats = 4u * 48u * 12u;
            return in;
        };
        if (!lmnp::ScoresPlan::validate(base_sc())) throw std::runtime_error("ScoresPlan baseline failed");
        const auto pl = lmnp::ScoresPlan::make(base_sc());
        if (!pl.valid() || pl.nq() != 48 || pl.ngq() != 6 || pl.total_wgs() != 96u) {
            throw std::runtime_error("ScoresPlan baseline metadata mismatch");
        }

        auto neg = [&](const char *name, const char *msg, auto mut) {
            auto in = base_sc();
            mut(in);
            const std::string full = std::string("ink::lmnp::ScoresPlan: ") + msg;
            expect_exact(name, full.c_str(), [&] { (void)lmnp::ScoresPlan::make(in); });
            std::string why;
            if (lmnp::ScoresPlan::validate(in, &why) || why != full) {
                throw std::runtime_error(std::string("ScoresPlan::validate mismatch on ") + name + ": " + why);
            }
            ++checks;
        };

        neg("sc_ns_0", "ns must be in [1, 12]", [](auto &in) { in.ns = 0; });
        neg("sc_ns_13", "ns must be in [1, 12]", [](auto &in) { in.ns = 13; });
        neg("sc_n_0", "n must be in [1, 2304]", [](auto &in) { in.n = 0; });
        neg("sc_n_over", "n must be in [1, 2304]", [](auto &in) { in.n = 2305; });
        neg("sc_ntok_0", "ntok must be in [1, 4096]", [](auto &in) { in.ntok = 0; });
        neg("sc_ntok_over", "ntok must be in [1, 4096]", [](auto &in) { in.ntok = 4097; });
        neg("sc_ld_small", "ld must be in [n, 2^24]", [](auto &in) { in.ld = 2303; });
        neg("sc_nqa_neg", "nqa and nqb must be non-negative", [](auto &in) { in.nqa = -1; });
        neg("sc_nq_zero", "nqa + nqb must be in [1, 256]", [](auto &in) { in.nqa = 0; in.nqb = 0; });
        neg("sc_nq_over", "nqa + nqb must be in [1, 256]", [](auto &in) { in.nqa = 200; in.nqb = 57; });
        neg("sc_null_st", "null state pointer st[s]", [](auto &in) { in.st[2] = nullptr; });
        neg("sc_align_st", "state pointer st[s] misaligned", [&](auto &in) {
            in.st[1] = reinterpret_cast<const float *>(reinterpret_cast<uintptr_t>(mk_ptr(1)) + 2u);
        });
        neg("sc_cap_st", "st_floats[s] capacity insufficient", [](auto &in) { in.st_floats[3] = 4u * 2304u - 1u; });
        neg("sc_wrap_st", "st[s] address range overflow", [&](auto &in) {
            in.st[0] = reinterpret_cast<const float *>(near_top);
        });
        neg("sc_null_qa", "null qa", [](auto &in) { in.qa = nullptr; });
        neg("sc_cap_qa", "qa_floats capacity insufficient", [](auto &in) { in.qa_floats = 24u * 2304u - 1u; });
        neg("sc_null_qb", "null qb", [](auto &in) { in.qb = nullptr; });
        neg("sc_cap_qb", "qb_floats capacity insufficient", [](auto &in) { in.qb_floats = 24u * 2304u - 1u; });
        neg("sc_null_inv", "null inv", [](auto &in) { in.inv = nullptr; });
        neg("sc_cap_inv", "inv_floats capacity insufficient", [](auto &in) { in.inv_floats = 4u * 12u - 1u; });
        neg("sc_null_sc", "null sc", [](auto &in) { in.sc = nullptr; });
        neg("sc_cap_sc", "sc_floats capacity insufficient", [](auto &in) { in.sc_floats = 4u * 48u * 12u - 1u; });
        neg("sc_wrap_sc", "sc address range overflow", [&](auto &in) {
            in.sc = reinterpret_cast<float *>(near_top);
        });
        neg("sc_ov_inv_sc", "inv overlaps sc", [](auto &in) { in.inv = in.sc; });
        neg("sc_ov_inv_st", "inv overlaps st[s]", [](auto &in) { in.inv = const_cast<float *>(in.st[2]); });
        neg("sc_ov_sc_st", "sc overlaps st[s]", [](auto &in) { in.sc = const_cast<float *>(in.st[1]); });
        neg("sc_ov_inv_qa", "inv overlaps qa", [](auto &in) { in.inv = const_cast<float *>(in.qa); });
        neg("sc_ov_sc_qb", "sc overlaps qb", [](auto &in) { in.sc = const_cast<float *>(in.qb); });
    }

    // ---- Out4Plan ----
    {
        auto base_o4 = [&]() {
            lmnp::Out4Input in{};
            in.ns = 4; in.ld = 2304; in.n = 2304; in.ntok = 8; in.nq_total = 48;
            in.qi = {0, 1, 24, 25};
            for (int s = 0; s < 4; ++s) {
                in.st[static_cast<size_t>(s)] = mk_ptr(static_cast<size_t>(s));
                in.st_floats[static_cast<size_t>(s)] = 8u * 2304u;
            }
            in.inv = mk_ptr(12); in.inv_floats = 8u * 12u;
            in.sc = mk_ptr(13); in.sc_floats = 8u * 48u * 12u;
            in.out0 = mk_ptr(14); in.out0_floats = 2u * 8u * 2304u;
            in.out1 = mk_ptr(15); in.out1_floats = 2u * 8u * 2304u;
            return in;
        };
        if (!lmnp::Out4Plan::validate(base_o4())) throw std::runtime_error("Out4Plan baseline failed");

        auto neg = [&](const char *name, const char *msg, auto mut) {
            auto in = base_o4();
            mut(in);
            const std::string full = std::string("ink::lmnp::Out4Plan: ") + msg;
            expect_exact(name, full.c_str(), [&] { (void)lmnp::Out4Plan::make(in); });
            std::string why;
            if (lmnp::Out4Plan::validate(in, &why) || why != full) {
                throw std::runtime_error(std::string("Out4Plan::validate mismatch on ") + name + ": " + why);
            }
            ++checks;
        };

        neg("o4_ns_0", "ns must be in [1, 12]", [](auto &in) { in.ns = 0; });
        neg("o4_n_over", "n must be in [1, 2304]", [](auto &in) { in.n = 2305; });
        neg("o4_nq_0", "nq_total must be in [1, 256]", [](auto &in) { in.nq_total = 0; });
        neg("o4_qi_neg", "qi[k] out of range [0, nq_total)", [](auto &in) { in.qi[2] = -1; });
        neg("o4_qi_oob", "qi[k] out of range [0, nq_total)", [](auto &in) { in.qi[3] = 48; });
        neg("o4_null_out0", "null out0", [](auto &in) { in.out0 = nullptr; });
        neg("o4_cap_out0", "out0_floats capacity insufficient", [](auto &in) { in.out0_floats = 2u * 8u * 2304u - 1u; });
        neg("o4_null_out1", "null out1", [](auto &in) { in.out1 = nullptr; });
        neg("o4_cap_out1", "out1_floats capacity insufficient", [](auto &in) { in.out1_floats = 2u * 8u * 2304u - 1u; });
        neg("o4_wrap_out1", "out1 address range overflow", [&](auto &in) {
            in.out1 = reinterpret_cast<float *>(near_top);
        });
        neg("o4_ov_01", "out0 overlaps out1", [](auto &in) { in.out1 = in.out0; });
        neg("o4_ov_0_inv", "out0 overlaps inv", [](auto &in) { in.out0 = const_cast<float *>(in.inv); });
        neg("o4_ov_1_sc", "out1 overlaps sc", [](auto &in) { in.out1 = const_cast<float *>(in.sc); });
        neg("o4_ov_0_st", "out0 overlaps st[s]", [](auto &in) { in.out0 = const_cast<float *>(in.st[3]); });
        neg("o4_ov_1_st", "out1 overlaps st[s]", [](auto &in) { in.out1 = const_cast<float *>(in.st[0]); });
    }

    // ---- OutAllPlan ----
    {
        auto base_oa = [&]() {
            lmnp::OutAllInput in{};
            in.ns = 4; in.ld = 2304; in.n = 2304; in.ntok = 6; in.nq = 48; in.nq_total = 48; in.q0 = 0;
            for (int s = 0; s < 4; ++s) {
                in.st[static_cast<size_t>(s)] = mk_ptr(static_cast<size_t>(s));
                in.st_floats[static_cast<size_t>(s)] = 6u * 2304u;
            }
            in.inv = mk_ptr(12); in.inv_floats = 6u * 12u;
            in.sc = mk_ptr(13); in.sc_floats = 6u * 48u * 12u;
            in.out = mk_ptr(14); in.out_floats = 48u * 6u * 2304u;
            return in;
        };
        if (!lmnp::OutAllPlan::validate(base_oa())) throw std::runtime_error("OutAllPlan baseline failed");

        auto neg = [&](const char *name, const char *msg, auto mut) {
            auto in = base_oa();
            mut(in);
            const std::string full = std::string("ink::lmnp::OutAllPlan: ") + msg;
            expect_exact(name, full.c_str(), [&] { (void)lmnp::OutAllPlan::make(in); });
            std::string why;
            if (lmnp::OutAllPlan::validate(in, &why) || why != full) {
                throw std::runtime_error(std::string("OutAllPlan::validate mismatch on ") + name + ": " + why);
            }
            ++checks;
        };

        neg("oa_ns_13", "ns must be in [1, 12]", [](auto &in) { in.ns = 13; });
        neg("oa_nq_0", "nq must be in [1, 256]", [](auto &in) { in.nq = 0; });
        neg("oa_nqt_lt", "nq_total must be in [nq, 256]", [](auto &in) { in.nq_total = 47; });
        neg("oa_q0_neg", "q0 out of range [0, nq_total - nq]", [](auto &in) { in.q0 = -1; });
        neg("oa_q0_oob", "q0 out of range [0, nq_total - nq]", [](auto &in) { in.nq = 4; in.q0 = 45; });
        neg("oa_null_out", "null out", [](auto &in) { in.out = nullptr; });
        neg("oa_cap_out", "out_floats capacity insufficient", [](auto &in) { in.out_floats = 48u * 6u * 2304u - 1u; });
        neg("oa_wrap_out", "out address range overflow", [&](auto &in) {
            in.out = reinterpret_cast<float *>(near_top);
        });
        neg("oa_ov_inv", "out overlaps inv", [](auto &in) { in.out = const_cast<float *>(in.inv); });
        neg("oa_ov_sc", "out overlaps sc", [](auto &in) { in.out = const_cast<float *>(in.sc); });
        neg("oa_ov_st", "out overlaps st[s]", [](auto &in) { in.out = const_cast<float *>(in.st[1]); });
    }

    std::printf("[stage1] PASS (%d exact-string Plan negative checks across ScoresPlan / Out4Plan / OutAllPlan)\n", checks);
}

enum class Pattern { Normal, SpecialFinite, SpecialNanInf };

struct TestCase {
    const char *name;
    int ns;
    int nqa;
    int nqb;
    int n;
    size_t ld;
    int ntok;
    int out_all_nq; // 0 => full nqa+nqb, >0 => slice starting at out_all_q0
    int out_all_q0;
    std::array<int, 4> qi;
    bool alias_st;
    bool alias_q;
    Pattern pat;
    uint64_t seed;
};

void fill_floats(std::vector<float> &v, Pattern pat, uint64_t seed, float lo, float hi) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(lo, hi);
    if (pat == Pattern::Normal) {
        for (float &x : v) x = u(rng);
    } else if (pat == Pattern::SpecialFinite) {
        static constexpr float SP[] = {0.0f, -0.0f, 1e-38f, -1e-38f, 1e-6f, -1e-6f, 0.5f, -0.5f, 1e3f, -1e3f};
        for (size_t i = 0; i < v.size(); ++i) v[i] = SP[(i + rng()) % std::size(SP)];
    } else {
        static constexpr uint32_t SP[] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
            0x3f800000u, 0xbf800000u, 0x7f800000u, 0xff800000u,
            0x7fc00123u, 0xffc00456u
        };
        for (size_t i = 0; i < v.size(); ++i) v[i] = std::bit_cast<float>(SP[(i + rng()) % std::size(SP)]);
    }
}

void verify_guards(const std::vector<float> &buf, size_t body_n, uint32_t poison, const char *tag) {
    for (size_t i = 0; i < GUARD_F32; ++i) {
        if (fbits(buf[i]) != poison) {
            throw std::runtime_error(std::string(tag) + ": leading canary corrupted at " + std::to_string(i));
        }
        if (fbits(buf[GUARD_F32 + body_n + i]) != poison) {
            throw std::runtime_error(std::string(tag) + ": trailing canary corrupted at " + std::to_string(i));
        }
    }
}

void run_case(Device &d, const TestCase &c, bool *skip_free) {
    const int nq = c.nqa + c.nqb;
    const int oa_nq = (c.out_all_nq > 0) ? c.out_all_nq : nq;
    const size_t st_n = static_cast<size_t>(c.ntok - 1) * c.ld + static_cast<size_t>(c.n);
    const size_t qa_n = static_cast<size_t>(c.nqa) * static_cast<size_t>(c.n);
    const size_t qb_n = static_cast<size_t>(c.nqb) * static_cast<size_t>(c.n);
    const size_t inv_n = static_cast<size_t>(c.ntok) * lmnp::MIX_MAX;
    const size_t sc_n = static_cast<size_t>(c.ntok) * static_cast<size_t>(nq) * lmnp::MIX_MAX;
    const size_t out4_n = static_cast<size_t>(2) * static_cast<size_t>(c.ntok) * static_cast<size_t>(c.n);
    const size_t outall_n = static_cast<size_t>(oa_nq) * static_cast<size_t>(c.ntok) * static_cast<size_t>(c.n);

    const float pa = std::bit_cast<float>(POISON_A_32);
    const float pb = std::bit_cast<float>(POISON_B_32);

    // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard.
    std::vector<std::vector<float>> hSt(static_cast<size_t>(c.ns), std::vector<float>(st_n));
    for (int s = 0; s < c.ns; ++s) {
        fill_floats(hSt[static_cast<size_t>(s)], c.pat, c.seed + static_cast<uint64_t>(s) * 17u, -0.7f, 0.7f);
    }
    std::vector<float> hQa(qa_n), hQb(qb_n);
    if (qa_n > 0) fill_floats(hQa, c.pat, c.seed + 1001u, -0.6f, 0.6f);
    if (qb_n > 0) fill_floats(hQb, c.pat, c.seed + 2002u, -0.6f, 0.6f);

    std::vector<float> hInvA(GUARD_F32 + inv_n + GUARD_F32, pa), hInvB(GUARD_F32 + inv_n + GUARD_F32, pb);
    std::vector<float> hScA(GUARD_F32 + sc_n + GUARD_F32, pa), hScB(GUARD_F32 + sc_n + GUARD_F32, pb);
    std::vector<float> hO4_0A(GUARD_F32 + out4_n + GUARD_F32, pa), hO4_0B(GUARD_F32 + out4_n + GUARD_F32, pb);
    std::vector<float> hO4_1A(GUARD_F32 + out4_n + GUARD_F32, pa), hO4_1B(GUARD_F32 + out4_n + GUARD_F32, pb);
    std::vector<float> hOAllA(GUARD_F32 + outall_n + GUARD_F32, pa), hOAllB(GUARD_F32 + outall_n + GUARD_F32, pb);

    {
        QueueDrainGuard drain{d.q, skip_free};
        std::vector<DevBuf<float>> dSt;
        dSt.reserve(static_cast<size_t>(c.ns));
        for (int s = 0; s < c.ns; ++s) {
            DevBuf<float> b(d.q, st_n, skip_free);
            upload_chunked(d.q, b.data(), hSt[static_cast<size_t>(s)].data(), st_n, skip_free);
            dSt.push_back(std::move(b));
        }
        DevBuf<float> dQa(d.q, std::max<size_t>(1u, qa_n), skip_free);
        // Pad dQb backing by +QG_SCORES * c.n so incumbent fz::mix_scores_many's inactive tail-query pointer
        // arithmetic qb + (jj - nqa) * n never forms an out-of-bounds pointer (exact qb_n capacity still passed to ScoresPlan).
        const size_t qb_alloc_n = qb_n + static_cast<size_t>(lmnp::QG_SCORES) * static_cast<size_t>(c.n);
        DevBuf<float> dQb(d.q, std::max<size_t>(1u, qb_alloc_n), skip_free);
        if (qa_n > 0) upload_chunked(d.q, dQa.data(), hQa.data(), qa_n, skip_free);
        if (qb_n > 0) upload_chunked(d.q, dQb.data(), hQb.data(), qb_n, skip_free);

        DevBuf<float> dInvA(d.q, hInvA.size(), skip_free), dInvB(d.q, hInvB.size(), skip_free);
        DevBuf<float> dScA(d.q, hScA.size(), skip_free), dScB(d.q, hScB.size(), skip_free);
        DevBuf<float> dO4_0A(d.q, hO4_0A.size(), skip_free), dO4_0B(d.q, hO4_0B.size(), skip_free);
        DevBuf<float> dO4_1A(d.q, hO4_1A.size(), skip_free), dO4_1B(d.q, hO4_1B.size(), skip_free);
        DevBuf<float> dOAllA(d.q, hOAllA.size(), skip_free), dOAllB(d.q, hOAllB.size(), skip_free);

        upload_chunked(d.q, dInvA.data(), hInvA.data(), hInvA.size(), skip_free);
        upload_chunked(d.q, dInvB.data(), hInvB.data(), hInvB.size(), skip_free);
        upload_chunked(d.q, dScA.data(), hScA.data(), hScA.size(), skip_free);
        upload_chunked(d.q, dScB.data(), hScB.data(), hScB.size(), skip_free);
        upload_chunked(d.q, dO4_0A.data(), hO4_0A.data(), hO4_0A.size(), skip_free);
        upload_chunked(d.q, dO4_0B.data(), hO4_0B.data(), hO4_0B.size(), skip_free);
        upload_chunked(d.q, dO4_1A.data(), hO4_1A.data(), hO4_1A.size(), skip_free);
        upload_chunked(d.q, dO4_1B.data(), hO4_1B.data(), hO4_1B.size(), skip_free);
        upload_chunked(d.q, dOAllA.data(), hOAllA.data(), hOAllA.size(), skip_free);
        upload_chunked(d.q, dOAllB.data(), hOAllB.data(), hOAllB.size(), skip_free);

        ops::MixArgs ma{};
        ma.ns = c.ns;
        std::array<const float *, lmnp::MIX_MAX> st_ptrs{};
        std::array<size_t, lmnp::MIX_MAX> st_caps{};
        for (int s = 0; s < c.ns; ++s) {
            const int src_s = (c.alias_st && s == 2 && c.ns > 2) ? 0 : s;
            ma.st[s] = dSt[static_cast<size_t>(src_s)].data();
            st_ptrs[static_cast<size_t>(s)] = ma.st[s];
            st_caps[static_cast<size_t>(s)] = st_n;
        }
        const float *qa_dev = (c.nqa > 0) ? dQa.data() : nullptr;
        const float *qb_dev = (c.nqb > 0) ? (c.alias_q && c.nqa >= c.nqb ? dQa.data() : dQb.data()) : nullptr;

        // 1) Scores: incumbent fz::mix_scores_many vs candidate lmnp::launch_scores
        wait_event_checked(
            fz::mix_scores_many(d.q, ma, c.ld, qa_dev, c.nqa, qb_dev, c.nqb,
                                dInvA.data() + GUARD_F32, dScA.data() + GUARD_F32, c.n, c.ntok),
            skip_free);

        lmnp::ScoresInput si{};
        si.st = st_ptrs; si.st_floats = st_caps; si.ns = c.ns; si.ld = c.ld;
        si.qa = qa_dev; si.nqa = c.nqa; si.qa_floats = qa_n;
        si.qb = qb_dev; si.nqb = c.nqb; si.qb_floats = (c.alias_q && c.nqa >= c.nqb) ? qa_n : qb_n;
        si.inv = dInvB.data() + GUARD_F32; si.inv_floats = inv_n;
        si.sc = dScB.data() + GUARD_F32; si.sc_floats = sc_n;
        si.n = c.n; si.ntok = c.ntok;
        wait_event_checked(lmnp::launch_scores(d.q, lmnp::ScoresPlan::make(si)), skip_free);

        // 2) Out4: incumbent fz::mix_out4 vs candidate lmnp::launch_out4 (both consuming candidate's bit-exact inv/sc)
        const sycl::int4 qi4{c.qi[0], c.qi[1], c.qi[2], c.qi[3]};
        wait_event_checked(
            fz::mix_out4(d.q, ma, c.ld, dInvA.data() + GUARD_F32, dScA.data() + GUARD_F32, nq, qi4,
                         dO4_0A.data() + GUARD_F32, dO4_1A.data() + GUARD_F32, c.n, c.ntok),
            skip_free);

        lmnp::Out4Input o4i{};
        o4i.st = st_ptrs; o4i.st_floats = st_caps; o4i.ns = c.ns; o4i.ld = c.ld;
        o4i.inv = dInvB.data() + GUARD_F32; o4i.inv_floats = inv_n;
        o4i.sc = dScB.data() + GUARD_F32; o4i.sc_floats = sc_n;
        o4i.nq_total = nq; o4i.qi = c.qi;
        o4i.out0 = dO4_0B.data() + GUARD_F32; o4i.out0_floats = out4_n;
        o4i.out1 = dO4_1B.data() + GUARD_F32; o4i.out1_floats = out4_n;
        o4i.n = c.n; o4i.ntok = c.ntok;
        wait_event_checked(lmnp::launch_out4(d.q, lmnp::Out4Plan::make(o4i)), skip_free);

        // 3) OutAll: incumbent ops::mix_out vs candidate lmnp::launch_out_all
        wait_event_checked(
            ops::mix_out(d.q, ma, c.ld, oa_nq, dInvA.data() + GUARD_F32, dScA.data() + GUARD_F32,
                         dOAllA.data() + GUARD_F32, c.n, c.ntok, nq, c.out_all_q0),
            skip_free);

        lmnp::OutAllInput oai{};
        oai.st = st_ptrs; oai.st_floats = st_caps; oai.ns = c.ns; oai.ld = c.ld;
        oai.nq = oa_nq; oai.nq_total = nq; oai.q0 = c.out_all_q0;
        oai.inv = dInvB.data() + GUARD_F32; oai.inv_floats = inv_n;
        oai.sc = dScB.data() + GUARD_F32; oai.sc_floats = sc_n;
        oai.out = dOAllB.data() + GUARD_F32; oai.out_floats = outall_n;
        oai.n = c.n; oai.ntok = c.ntok;
        wait_event_checked(lmnp::launch_out_all(d.q, lmnp::OutAllPlan::make(oai)), skip_free);

        download_sync(d.q, hInvA.data(), dInvA.data(), hInvA.size(), skip_free);
        download_sync(d.q, hInvB.data(), dInvB.data(), hInvB.size(), skip_free);
        download_sync(d.q, hScA.data(), dScA.data(), hScA.size(), skip_free);
        download_sync(d.q, hScB.data(), dScB.data(), hScB.size(), skip_free);
        download_sync(d.q, hO4_0A.data(), dO4_0A.data(), hO4_0A.size(), skip_free);
        download_sync(d.q, hO4_0B.data(), dO4_0B.data(), hO4_0B.size(), skip_free);
        download_sync(d.q, hO4_1A.data(), dO4_1A.data(), hO4_1A.size(), skip_free);
        download_sync(d.q, hO4_1B.data(), dO4_1B.data(), hO4_1B.size(), skip_free);
        download_sync(d.q, hOAllA.data(), dOAllA.data(), hOAllA.size(), skip_free);
        download_sync(d.q, hOAllB.data(), dOAllB.data(), hOAllB.size(), skip_free);
    }
    check_not_poisoned(skip_free);

    // Canary guard integrity on ALL 10 buffers
    verify_guards(hInvA, inv_n, POISON_A_32, c.name);
    verify_guards(hInvB, inv_n, POISON_B_32, c.name);
    verify_guards(hScA, sc_n, POISON_A_32, c.name);
    verify_guards(hScB, sc_n, POISON_B_32, c.name);
    verify_guards(hO4_0A, out4_n, POISON_A_32, c.name);
    verify_guards(hO4_0B, out4_n, POISON_B_32, c.name);
    verify_guards(hO4_1A, out4_n, POISON_A_32, c.name);
    verify_guards(hO4_1B, out4_n, POISON_B_32, c.name);
    verify_guards(hOAllA, outall_n, POISON_A_32, c.name);
    verify_guards(hOAllB, outall_n, POISON_B_32, c.name);

    // 1. Strict 0-ULP GPU-vs-GPU parity on inv (live s < ns) + poison check on inactive s >= ns
    for (int t = 0; t < c.ntok; ++t) {
        for (int s = 0; s < lmnp::MIX_MAX; ++s) {
            const size_t idx = GUARD_F32 + static_cast<size_t>(t) * lmnp::MIX_MAX + static_cast<size_t>(s);
            if (s < c.ns) {
                if (fbits(hInvA[idx]) != fbits(hInvB[idx])) {
                    throw std::runtime_error(std::string("inv 0-ULP mismatch in ") + c.name);
                }
            } else {
                if (fbits(hInvA[idx]) != POISON_A_32 || fbits(hInvB[idx]) != POISON_B_32) {
                    throw std::runtime_error(std::string("inv inactive slot clobbered in ") + c.name);
                }
            }
        }
    }

    // 2. Strict 0-ULP GPU-vs-GPU parity on sc (live s < ns) + poison check on inactive s >= ns
    for (int t = 0; t < c.ntok; ++t) {
        for (int j = 0; j < nq; ++j) {
            for (int s = 0; s < lmnp::MIX_MAX; ++s) {
                const size_t idx = GUARD_F32 +
                                   (static_cast<size_t>(t) * static_cast<size_t>(nq) + static_cast<size_t>(j)) *
                                       lmnp::MIX_MAX +
                                   static_cast<size_t>(s);
                if (s < c.ns) {
                    if (fbits(hScA[idx]) != fbits(hScB[idx])) {
                        throw std::runtime_error(std::string("sc 0-ULP mismatch in ") + c.name);
                    }
                } else {
                    if (fbits(hScA[idx]) != POISON_A_32 || fbits(hScB[idx]) != POISON_B_32) {
                        throw std::runtime_error(std::string("sc inactive slot clobbered in ") + c.name);
                    }
                }
            }
        }
    }

    // 3. Strict 0-ULP GPU-vs-GPU parity on out4 (out0 + out1) and out_all
    for (size_t i = 0; i < out4_n; ++i) {
        if (fbits(hO4_0A[GUARD_F32 + i]) != fbits(hO4_0B[GUARD_F32 + i]) ||
            fbits(hO4_1A[GUARD_F32 + i]) != fbits(hO4_1B[GUARD_F32 + i])) {
            throw std::runtime_error(std::string("out4 0-ULP mismatch in ") + c.name);
        }
    }
    for (size_t i = 0; i < outall_n; ++i) {
        if (fbits(hOAllA[GUARD_F32 + i]) != fbits(hOAllB[GUARD_F32 + i])) {
            throw std::runtime_error(std::string("out_all 0-ULP mismatch in ") + c.name);
        }
    }

    // 4. Independent CPU reference verification for finite cases (catches any shared GPU bug)
    double cpu_max_rel = 0.0;
    if (c.pat != Pattern::SpecialNanInf) {
        std::vector<float> rInv(inv_n, 0.0f), rSc(sc_n, 0.0f), rO4_0(out4_n, 0.0f), rO4_1(out4_n, 0.0f), rOAll(outall_n, 0.0f);
        std::array<const float *, lmnp::MIX_MAX> hst_p{};
        std::array<size_t, lmnp::MIX_MAX> hst_c{};
        for (int s = 0; s < c.ns; ++s) {
            const int src_s = (c.alias_st && s == 2 && c.ns > 2) ? 0 : s;
            hst_p[static_cast<size_t>(s)] = hSt[static_cast<size_t>(src_s)].data();
            hst_c[static_cast<size_t>(s)] = st_n;
        }
        const float *hqa_p = (c.nqa > 0) ? hQa.data() : nullptr;
        const float *hqb_p = (c.nqb > 0) ? (c.alias_q && c.nqa >= c.nqb ? hQa.data() : hQb.data()) : nullptr;

        lmnp::ScoresInput rsi{};
        rsi.st = hst_p; rsi.st_floats = hst_c; rsi.ns = c.ns; rsi.ld = c.ld;
        rsi.qa = hqa_p; rsi.nqa = c.nqa; rsi.qa_floats = qa_n;
        rsi.qb = hqb_p; rsi.nqb = c.nqb; rsi.qb_floats = (c.alias_q && c.nqa >= c.nqb) ? qa_n : qb_n;
        rsi.inv = rInv.data(); rsi.inv_floats = inv_n;
        rsi.sc = rSc.data(); rsi.sc_floats = sc_n;
        rsi.n = c.n; rsi.ntok = c.ntok;
        lmnp::eval_scores_host(lmnp::ScoresPlan::make(rsi));

        lmnp::Out4Input ro4{};
        ro4.st = hst_p; ro4.st_floats = hst_c; ro4.ns = c.ns; ro4.ld = c.ld;
        ro4.inv = rInv.data(); ro4.inv_floats = inv_n;
        ro4.sc = rSc.data(); ro4.sc_floats = sc_n;
        ro4.nq_total = nq; ro4.qi = c.qi;
        ro4.out0 = rO4_0.data(); ro4.out0_floats = out4_n;
        ro4.out1 = rO4_1.data(); ro4.out1_floats = out4_n;
        ro4.n = c.n; ro4.ntok = c.ntok;
        lmnp::eval_out4_host(lmnp::Out4Plan::make(ro4));

        lmnp::OutAllInput roa{};
        roa.st = hst_p; roa.st_floats = hst_c; roa.ns = c.ns; roa.ld = c.ld;
        roa.nq = oa_nq; roa.nq_total = nq; roa.q0 = c.out_all_q0;
        roa.inv = rInv.data(); roa.inv_floats = inv_n;
        roa.sc = rSc.data(); roa.sc_floats = sc_n;
        roa.out = rOAll.data(); roa.out_floats = outall_n;
        roa.n = c.n; roa.ntok = c.ntok;
        lmnp::eval_out_all_host(lmnp::OutAllPlan::make(roa));

        auto chk = [&](const float *got, const float *ref, size_t cnt, const char *what) {
            for (size_t i = 0; i < cnt; ++i) {
                if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
                    throw std::runtime_error(std::string("non-finite ") + what + " in " + c.name);
                }
                const double re = std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i])) /
                                  std::max(1.0, std::abs(static_cast<double>(ref[i])));
                if (re > cpu_max_rel) cpu_max_rel = re;
            }
        };
        chk(hO4_0B.data() + GUARD_F32, rO4_0.data(), out4_n, "out4_0");
        chk(hO4_1B.data() + GUARD_F32, rO4_1.data(), out4_n, "out4_1");
        chk(hOAllB.data() + GUARD_F32, rOAll.data(), outall_n, "out_all");
        if (cpu_max_rel > 2e-5) {
            throw std::runtime_error(std::string("CPU ref mismatch in ") + c.name +
                                     ": max_rel=" + std::to_string(cpu_max_rel));
        }
    }

    const uint64_t h_sc = fnv1a_u64(hScB.data() + GUARD_F32, sc_n * sizeof(float));
    const uint64_t h_o4 = fnv1a_u64(hO4_0B.data() + GUARD_F32, out4_n * sizeof(float));
    const uint64_t h_oa = fnv1a_u64(hOAllB.data() + GUARD_F32, outall_n * sizeof(float));
    std::printf("[PASS] %-28s ns=%2d NQ=%2d n=%4d M=%2d 0-ULP (sc/o4/oa) cpu_rel=%.2e  h=%016llx/%016llx/%016llx\n",
                c.name, c.ns, nq, c.n, c.ntok, cpu_max_rel,
                static_cast<unsigned long long>(h_sc),
                static_cast<unsigned long long>(h_o4),
                static_cast<unsigned long long>(h_oa));
}

} // namespace

int main() {
    bool skip_free = false;
    try {
        // Stage 1: Exact-string negative Plan validation BEFORE creating Device!
        run_stage1_plan_tests();

        Device d(0);
        std::printf("[device] %s\n", d.dev.get_info<sycl::info::device::name>().c_str());

        // Stage 0: Fail-hard 0 B private & 0 B spill gate on ALL 3 candidate kernels (+ incumbent readout).
        std::printf("[stage0] Checking compiled kernel private/spill resources...\n");
        dump_incumbent_bundle_res(d);
        const auto rs = query_kernel_res<lmnp::LoopMixScoresNoPrivK>(d, "candidate lmnp::LoopMixScoresNoPrivK");
        const auto r4 = query_kernel_res<lmnp::LoopMixOut4NoPrivK>(d, "candidate lmnp::LoopMixOut4NoPrivK");
        const auto ra = query_kernel_res<lmnp::LoopMixOutAllNoPrivK>(d, "candidate lmnp::LoopMixOutAllNoPrivK");
        if (!rs || !r4 || !ra) {
            std::fprintf(stderr, "FAIL: spill/private resource introspection unavailable\n");
            return 1;
        }
        if (rs->first != 0u || rs->second != 0u || r4->first != 0u || r4->second != 0u ||
            ra->first != 0u || ra->second != 0u) {
            std::fprintf(stderr, "FAIL: non-zero private/spill on candidate (Scores=%zu/%zu, Out4=%zu/%zu, OutAll=%zu/%zu)\n",
                         rs->first, rs->second, r4->first, r4->second, ra->first, ra->second);
            return 1;
        }
        std::printf("[stage0] PASS (0 B private & 0 B spill on ALL 3 candidate kernels!)\n");

        // Stage 2: Live Sysman free VRAM preflight (+256 MiB margin)
        const size_t peak_vram_bytes = 64u * 1024u * 1024u;
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "FAIL: device lacks ext_intel_free_memory for VRAM preflight\n");
            return 1;
        }
        const size_t free_vram = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        std::printf("[stage2] Sysman free VRAM = %.1f MiB (peak <= 64 MiB + 256 MiB margin)\n",
                    static_cast<double>(free_vram) / (1024.0 * 1024.0));
        if (free_vram < peak_vram_bytes + VRAM_MARGIN) {
            std::fprintf(stderr, "FAIL: insufficient free VRAM\n");
            return 1;
        }

        // Stage 3: Comprehensive 20-case 0-ULP GPU-vs-GPU + GPU-vs-CPU parity suite
        const std::vector<TestCase> cases = {
            // Live Inkling-2-Mini production shapes: ns=2 ([h11,h17] & [h23,h29]), NQ=48, E=2304, M in {1,2,4,6,8,16,32}
            {"Prod_ns2_M1",          2, 24, 24, 2304, 2304,  1,  0,  0, { 0,  1, 24, 25}, false, false, Pattern::Normal,        101},
            {"Prod_ns2_M2",          2, 24, 24, 2304, 2304,  2,  0,  0, { 2,  3, 26, 27}, false, false, Pattern::Normal,        102},
            {"Prod_ns2_M4",          2, 24, 24, 2304, 2304,  4,  0,  0, { 8,  9, 32, 33}, false, false, Pattern::Normal,        103},
            {"Prod_ns2_M6",          2, 24, 24, 2304, 2304,  6,  0,  0, {12, 13, 36, 37}, false, false, Pattern::Normal,        104},
            {"Prod_ns2_M8",          2, 24, 24, 2304, 2304,  8,  0,  0, {22, 23, 46, 47}, false, false, Pattern::Normal,        105},
            {"Prod_ns2_M16",         2, 24, 24, 2304, 2304, 16,  0,  0, {10, 11, 34, 35}, false, false, Pattern::Normal,        106},
            {"Prod_ns2_Wide_M32",    2, 24, 24, 2304, 2304, 32,  4, 20, {22, 23, 46, 47}, false, false, Pattern::Normal,        107},
            // Extra ns=4 coverage (M=1, 6, 32)
            {"Extra_ns4_M1",         4, 24, 24, 2304, 2304,  1,  0,  0, { 0,  1, 24, 25}, false, false, Pattern::Normal,        201},
            {"Extra_ns4_M6",         4, 24, 24, 2304, 2304,  6,  0,  0, {12, 13, 36, 37}, false, false, Pattern::Normal,        204},
            {"Extra_ns4_Wide_M32",   4, 24, 24, 2304, 2304, 32,  4, 20, {22, 23, 46, 47}, false, false, Pattern::Normal,        207},
            // Full sel12, tail NQ, nqa=0/nqb=0, strided ld, aliasing, special finite & NaN/Inf
            {"Edge_ns1_M4",          1,  4,  4, 2304, 2304,  4,  0,  0, { 0,  1,  4,  5}, false, false, Pattern::Normal,        108},
            {"Edge_ns12_MIXMAX_M4", 12, 24, 24, 2304, 2304,  4,  0,  0, { 0,  7, 24, 47}, false, false, Pattern::Normal,        109},
            {"Edge_ns11_TailNQ11",  11,  5,  6, 2304, 2560,  3,  5,  3, { 0,  4,  5, 10}, false, false, Pattern::Normal,        110},
            {"Edge_nqa0_nqb7",       5,  0,  7,  257,  512,  4,  0,  0, { 0,  1,  5,  6}, false, false, Pattern::Normal,        111},
            {"Edge_nqa7_nqb0",       5,  7,  0, 2303, 2560,  3,  0,  0, { 0,  2,  4,  6}, false, false, Pattern::Normal,        112},
            {"Edge_n17_strided",     4,  3,  2,   17,   64,  5,  3,  1, { 0,  1,  3,  4}, false, false, Pattern::Normal,        113},
            {"Aliased_States_Q",     4, 12, 12, 2304, 2304,  4,  0,  0, { 0,  1, 12, 13}, true,  true,  Pattern::Normal,        114},
            {"Special_Finite_ns2",   2,  8,  8, 2304, 2304,  4,  0,  0, { 0,  1,  8,  9}, false, false, Pattern::SpecialFinite, 115},
            {"Special_Finite_ns4",   4,  8,  8, 2304, 2304,  4,  0,  0, { 0,  1,  8,  9}, false, false, Pattern::SpecialFinite, 117},
            {"Special_NaN_Inf",      2,  8,  8, 2304, 2304,  2,  0,  0, { 0,  1,  8,  9}, false, false, Pattern::SpecialNanInf, 116},
        };

        std::printf("[stage3] Running %zu GPU-vs-GPU 0-ULP + GPU-vs-CPU parity cases...\n", cases.size());
        {
            for (const auto &c : cases) {
                run_case(d, c, &skip_free);
            }
        }
        if (skip_free) {
            std::fprintf(stderr, "FAIL: queue drain failure occurred during test\n");
            return 1;
        }
        std::printf("ALL_TESTS_PASSED (%zu/%zu cases 0-ULP bit-exact across Scores/Out4/OutAll, 0 B priv, 0 B spill)\n",
                    cases.size(), cases.size());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
