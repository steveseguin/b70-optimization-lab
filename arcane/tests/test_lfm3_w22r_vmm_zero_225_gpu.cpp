// Wave-22R Track B / Issue #225. Standalone host and Card-5 VMM skip-clear gate.
// GPU project-header dependencies are intentionally limited to the shared VMM pool,
// shared operators, and the LFM3-only helper (never xe2_gemv.hpp).
#include "lfm3_vmm_zero_opt.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_vmm_kv.hpp"
#include "xe2_ops.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kPlanes = 22;       // LFM3: K+V for 11 full-attention layers
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kKvDim = kKvHeads * kHeadDim;
constexpr int kMaxCtx = 32768;
constexpr size_t kPage = 2ULL << 20;
#ifndef B70_SHARED_HOST_ONLY
constexpr int kHeads = 16;
constexpr int kQDim = kHeads * kHeadDim;
constexpr int kMaxM = 256;
constexpr float kScale = 0.08838834764831845f;
#endif
size_t checks = 0;

void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

struct FakePool {
    std::array<size_t, kPlanes> mapped{};
    int fail_map = -1;
    int fail_release = -1;
    size_t maps = 0, clears = 0, releases = 0;

    size_t committed_bytes(int slot) const { return mapped.at(static_cast<size_t>(slot)); }
    size_t ensure_committed(int slot, size_t needed, bool zero_new = true) {
        const size_t target = (needed + kPage - 1) / kPage * kPage;
        size_t& current = mapped.at(static_cast<size_t>(slot));
        if (target <= current) return current;
        if (slot == fail_map) throw std::runtime_error("injected host map failure");
        ++maps;
        if (zero_new) ++clears;
        current = target;
        return current;
    }
    size_t release_slot(int slot, size_t keep = 0) {
        if (slot == fail_release) throw std::runtime_error("injected host rollback failure");
        size_t& current = mapped.at(static_cast<size_t>(slot));
        const size_t target = std::min(current, (keep + kPage - 1) / kPage * kPage);
        const size_t released = current - target;
        current = target;
        ++releases;
        return released;
    }
    void release_all_slots() { for (size_t& m : mapped) m = 0; }
};

struct Delta {
    int slot;
    size_t before, mapped;
    b70::lfm3_vmm_zero::Poison mode;
};

void host_checks() {
    using namespace b70::lfm3_vmm_zero;
    const char* prev_skip_ptr = std::getenv("B70_LFM3_SKIP_NEW_KV_CLEAR");
    const char* prev_poison_ptr = std::getenv("B70_LFM3_VMM_POISON_NEW");
    const bool had_skip = prev_skip_ptr != nullptr;
    const bool had_poison = prev_poison_ptr != nullptr;
    const std::string prev_skip = had_skip ? prev_skip_ptr : "";
    const std::string prev_poison = had_poison ? prev_poison_ptr : "";
    auto restore_env = [&]() {
        if (had_skip) ::setenv("B70_LFM3_SKIP_NEW_KV_CLEAR", prev_skip.c_str(), 1);
        else ::unsetenv("B70_LFM3_SKIP_NEW_KV_CLEAR");
        if (had_poison) ::setenv("B70_LFM3_VMM_POISON_NEW", prev_poison.c_str(), 1);
        else ::unsetenv("B70_LFM3_VMM_POISON_NEW");
    };
    struct Env { const char* skip; const char* poison; bool zero; Poison mode; };
    const std::array cases{
        Env{nullptr, nullptr, true, Poison::off}, Env{"", "", true, Poison::off},
        Env{"0", "nan", true, Poison::off}, Env{"off", "finite", true, Poison::off},
        Env{"false", "nan", true, Poison::off}, Env{"FALSE", "nan", true, Poison::off},
        Env{"true", "nan", true, Poison::off}, Env{"10", "nan", true, Poison::off},
        Env{"01", "nan", true, Poison::off}, Env{"1 ", "nan", true, Poison::off},
        Env{"1", nullptr, false, Poison::off}, Env{"1", "off", false, Poison::off},
        Env{"1", "unknown", false, Poison::off}, Env{"1", "nan", false, Poison::nan},
        Env{"1", "NaN", false, Poison::nan}, Env{"1", "finite", false, Poison::finite},
        Env{"1", "FINITE", false, Poison::finite},
    };
    for (const auto& c : cases) {
        if (c.skip) ::setenv("B70_LFM3_SKIP_NEW_KV_CLEAR", c.skip, 1);
        else ::unsetenv("B70_LFM3_SKIP_NEW_KV_CLEAR");
        if (c.poison) ::setenv("B70_LFM3_VMM_POISON_NEW", c.poison, 1);
        else ::unsetenv("B70_LFM3_VMM_POISON_NEW");
        const Config cfg = config_from_env();
        require(cfg.zero_new == c.zero && cfg.poison == c.mode, "strict environment parsing");
    }
    restore_env();

    constexpr size_t row_bytes = kKvDim * sizeof(uint16_t);
    FakePool pool;
    std::vector<Delta> deltas;
    auto poison = [&](int slot, size_t before, size_t mapped, Poison mode) {
        deltas.push_back(Delta{slot, before, mapped, mode});
        require(before == pool.committed_bytes(slot) || before < mapped, "delta before mapped prefix");
    };
    int committed = 0;
    Config cfg{false, Poison::finite};
    grow(pool, kPlanes, row_bytes, kMaxCtx, 1, committed, cfg, poison);
    require(committed == 1024 && pool.maps == kPlanes && pool.clears == 0, "first FP16 native page");
    require(deltas.size() == kPlanes, "new-byte deltas recorded for every plane");
    for (const Delta& d : deltas)
        require(d.before == 0 && d.mapped == kPage && d.mode == Poison::finite, "exact first-page delta");
    grow(pool, kPlanes, row_bytes, kMaxCtx, 1024, committed, cfg, poison);
    require(pool.maps == kPlanes && deltas.size() == kPlanes, "idempotent high-water");

    pool.fail_map = 5;
    bool threw = false;
    try { grow(pool, kPlanes, row_bytes, kMaxCtx, 1025, committed, cfg, poison); }
    catch (const std::runtime_error&) { threw = true; }
    require(threw && committed == 1024, "partial-plane failure preserves previous high-water");
    for (size_t m : pool.mapped) require(m == kPage, "partial-plane rollback restores every plane");
    require(pool.releases == 5, "only earlier successfully grown planes need rollback");

    pool.fail_map = -1;
    pool.release_all_slots();
    committed = 0;
    deltas.clear();
    grow(pool, kPlanes, row_bytes, kMaxCtx, 1025, committed, cfg, poison);
    require(committed == 2048 && deltas.size() == kPlanes, "reset and clean retry");
    for (const Delta& d : deltas)
        require(d.before == 0 && d.mapped == 2 * kPage, "clean retry delta");

    // A rollback failure must invalidate, never resurrect, the old high-water.
    FakePool broken;
    committed = 0;
    grow(broken, kPlanes, row_bytes, kMaxCtx, 1, committed, cfg, poison);
    broken.fail_map = 5;
    broken.fail_release = 2;
    threw = false;
    try { grow(broken, kPlanes, row_bytes, kMaxCtx, 1025, committed, cfg, poison); }
    catch (const std::runtime_error&) { threw = true; }
    require(threw && committed == 0, "failed rollback invalidates committed high-water");
    for (size_t slot = 0; slot < broken.mapped.size(); ++slot)
        require(broken.mapped[slot] == (slot == 2 ? 2 * kPage : kPage),
                "best-effort rollback did not attempt every grown plane");

    // Q8's native page is 2048 rows; zero_new=true never invokes the poison callback.
    FakePool q8;
    committed = 0;
    deltas.clear();
    cfg = Config{true, Poison::nan};
    grow(q8, kPlanes, size_t{kKvDim}, kMaxCtx, 2049, committed, cfg, poison);
    require(committed == 4096 && q8.clears == kPlanes && deltas.empty(), "Q8 page geometry and default clear");
    std::printf("HOST checks=%zu failures=0 env_cases=%zu rollback=PASS retry=PASS native_rows_f16=1024 q8=2048\n",
                checks, cases.size());
}

#ifndef B70_SHARED_HOST_ONLY

#ifdef B70_VMM_TEST_FAILURES
namespace injection {
inline int countdown = 0;
inline bool fired = false;
inline decltype(&zeVirtualMemMap) real_map = nullptr;

ze_result_t map(ze_context_handle_t ctx, const void* va, size_t bytes, ze_physical_mem_handle_t handle,
                size_t offset, ze_memory_access_attribute_t access) {
    const auto rc = real_map(ctx, va, bytes, handle, offset, access);
    if (countdown > 0 && --countdown == 0) {
        fired = true;
        return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;  // late failure after a real map
    }
    return rc;
}
} // namespace injection

extern "C" void* __real_dlsym(void*, const char*);
extern "C" void* __wrap_dlsym(void* lib, const char* symbol) {
    void* ptr = __real_dlsym(lib, symbol);
    if (ptr && std::string_view(symbol) == "zeVirtualMemMap") {
        injection::real_map = reinterpret_cast<decltype(injection::real_map)>(ptr);
        return reinterpret_cast<void*>(&injection::map);
    }
    return ptr;
}
#endif

struct RowProbe {
    const uint16_t* src;
    uint16_t* dst;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_global_linear_id() == 0) *dst = *src;
    }
};

size_t round_page(size_t bytes) { return (bytes + kPage - 1) / kPage * kPage; }
size_t row_bytes(bool q8) { return size_t{kKvDim} * (q8 ? 1 : sizeof(sycl::half)); }

void grow_pool(sycl::queue& q, b70::VmmKvPool& pool, int max_rows, int end, int& committed,
               const b70::lfm3_vmm_zero::Config& cfg, bool q8) {
    b70::lfm3_vmm_zero::grow(pool, kPlanes, row_bytes(q8), kMaxCtx, end, committed, cfg,
        [&](int slot, size_t before, size_t mapped, b70::lfm3_vmm_zero::Poison mode) {
            b70::lfm3_vmm_zero::poison_new(q, pool.slot_ptr(slot), before, mapped, mode);
        });
    (void)max_rows;
}

struct Pair {
    sycl::queue& q;
    bool q8;
    int max_rows;
    std::unique_ptr<b70::VmmKvPool> ref, opt;
    sycl::half *ref_sc = nullptr, *opt_sc = nullptr;
    int ref_pos = 0, opt_pos = 0;

    Pair(sycl::queue& q_, bool q8_, int rows) : q(q_), q8(q8_), max_rows(rows) {
        const size_t slot_va = static_cast<size_t>(max_rows) * row_bytes(q8);
        const size_t cap = round_page(slot_va) * kPlanes;
        ref = std::make_unique<b70::VmmKvPool>(q, kPlanes, slot_va, cap);
        opt = std::make_unique<b70::VmmKvPool>(q, kPlanes, slot_va, cap);
        if (q8) {
            const size_t count = static_cast<size_t>(kPlanes) * max_rows * (kKvDim / 32);
            ref_sc = sycl::malloc_device<sycl::half>(count, q);
            opt_sc = sycl::malloc_device<sycl::half>(count, q);
            if (!ref_sc || !opt_sc) throw std::bad_alloc();
            // Nonzero scales make the Q8 negative control sensitive to poisoned data.
            q.fill(ref_sc, sycl::half(0.03125f), count);
            q.fill(opt_sc, sycl::half(0.03125f), count);
            q.wait_and_throw();
        }
    }
    ~Pair() {
        if (ref_sc) sycl::free(ref_sc, q);
        if (opt_sc) sycl::free(opt_sc, q);
    }
    Pair(const Pair&) = delete;
    Pair& operator=(const Pair&) = delete;

    void grow(int end, b70::lfm3_vmm_zero::Poison mode) {
        grow_pool(q, *ref, max_rows, end, ref_pos, b70::lfm3_vmm_zero::Config{}, q8);
        grow_pool(q, *opt, max_rows, end, opt_pos,
                  b70::lfm3_vmm_zero::Config{false, mode}, q8);
        require(ref_pos == opt_pos, "reference/optimized high-water mismatch");
    }
    void reset() {
        ref_pos = 0;
        opt_pos = 0;
        ref->release_all_slots();
        opt->release_all_slots();
    }
    sycl::half* scales(sycl::half* base, int slot) const {
        return base + static_cast<size_t>(slot) * max_rows * (kKvDim / 32);
    }
};

float input_value(uint32_t i, uint32_t pos, uint32_t salt) {
    uint32_t x = (i + 1) * 0x9e3779b9u ^ (pos + 17) * 0x85ebca6bu ^ salt;
    x ^= x >> 16;
    const int centered = static_cast<int>((x >> 8) & 2047u) - 1024;
    return static_cast<float>(centered) * 0.0009765625f;
}

void write_layer(sycl::queue& q, b70::VmmKvPool& pool, sycl::half* scales, int max_rows,
                 bool q8, int layer, const float* dk, const float* dv, int M, int pos) {
    const int ks = 2 * layer, vs = ks + 1;
    if (q8) {
        auto* ksc = scales + static_cast<size_t>(ks) * max_rows * (kKvDim / 32);
        auto* vsc = scales + static_cast<size_t>(vs) * max_rows * (kKvDim / 32);
        b70::launch_kv_write_q8(q, dk, dv, static_cast<int8_t*>(pool.slot_ptr(ks)), ksc,
                                static_cast<int8_t*>(pool.slot_ptr(vs)), vsc, M, pos, kKvHeads, kHeadDim);
    } else {
        b70::launch_kv_write_f16(q, dk, dv, static_cast<sycl::half*>(pool.slot_ptr(ks)),
                                 static_cast<sycl::half*>(pool.slot_ptr(vs)), M, pos, kKvHeads, kHeadDim);
    }
}

void attention(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, b70::VmmKvPool& pool, sycl::half* scales, int max_rows,
               bool q8, int layer, const float* dq, float* out, int M, int pos) {
    const int ks = 2 * layer, vs = ks + 1;
    if (q8) {
        auto* ksc = scales + static_cast<size_t>(ks) * max_rows * (kKvDim / 32);
        auto* vsc = scales + static_cast<size_t>(vs) * max_rows * (kKvDim / 32);
        b70::launch_gqa_attn_impl<true>(q, dq, nullptr, nullptr,
            static_cast<int8_t*>(pool.slot_ptr(ks)), ksc,
            static_cast<int8_t*>(pool.slot_ptr(vs)), vsc,
            out, M, pos, kHeads, kKvHeads, kHeadDim, kScale, 0, nullptr, 0, &splitk_ws);
    } else {
        b70::launch_gqa_attn_impl<false>(q, dq,
            static_cast<sycl::half*>(pool.slot_ptr(ks)), static_cast<sycl::half*>(pool.slot_ptr(vs)),
            nullptr, nullptr, nullptr, nullptr,
            out, M, pos, kHeads, kKvHeads, kHeadDim, kScale, 0, nullptr, 0, &splitk_ws);
    }
}

struct Inputs {
    sycl::queue& q;
    float *dq, *dk, *dv, *out_ref, *out_opt;
    b70::GqaSplitKWorkspace splitk_ws;
    explicit Inputs(sycl::queue& q_) : q(q_) {
        dq = sycl::malloc_device<float>(size_t{kMaxM} * kQDim, q);
        dk = sycl::malloc_device<float>(size_t{kMaxM} * kKvDim, q);
        dv = sycl::malloc_device<float>(size_t{kMaxM} * kKvDim, q);
        out_ref = sycl::malloc_device<float>(size_t{kMaxM} * kQDim, q);
        out_opt = sycl::malloc_device<float>(size_t{kMaxM} * kQDim, q);
        if (!dq || !dk || !dv || !out_ref || !out_opt) throw std::bad_alloc();
    }
    ~Inputs() { for (float* p : {dq, dk, dv, out_ref, out_opt}) sycl::free(p, q); }
    Inputs(const Inputs&) = delete;
    Inputs& operator=(const Inputs&) = delete;
};

void upload(Inputs& in, int M, int pos) {
    std::vector<float> hq(static_cast<size_t>(M) * kQDim), hk(static_cast<size_t>(M) * kKvDim), hv(hk.size());
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = input_value(static_cast<uint32_t>(i), pos, 0x12345678u);
    for (size_t i = 0; i < hk.size(); ++i) {
        hk[i] = input_value(static_cast<uint32_t>(i), pos, 0x87654321u);
        hv[i] = input_value(static_cast<uint32_t>(i), pos, 0xa5a5a5a5u);
    }
    in.q.memcpy(in.dq, hq.data(), hq.size() * sizeof(float));
    in.q.memcpy(in.dk, hk.data(), hk.size() * sizeof(float));
    in.q.memcpy(in.dv, hv.data(), hv.size() * sizeof(float));
}

size_t compare_attention(Pair& p, Inputs& in, int layer, int M, int pos, bool negative) {
    attention(p.q, in.splitk_ws, *p.ref, p.ref_sc, p.max_rows, p.q8, layer, in.dq, in.out_ref, M, pos);
    attention(p.q, in.splitk_ws, *p.opt, p.opt_sc, p.max_rows, p.q8, layer, in.dq, in.out_opt, M, pos);
    std::vector<float> a(static_cast<size_t>(M) * kQDim), b(a.size());
    p.q.memcpy(a.data(), in.out_ref, a.size() * sizeof(float));
    p.q.memcpy(b.data(), in.out_opt, b.size() * sizeof(float));
    p.q.wait_and_throw();
    const int cmp = std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
    if (!negative) {
        require(cmp == 0, "causal attention read touched uninitialized newly mapped bytes");
        require(std::none_of(b.begin(), b.end(), [](float x) { return std::isnan(x); }),
                "poison NaN escaped into causal attention");
    } else {
        // Split-K merge may discard a NaN-only split; exact poison bits plus
        // changed attention bytes are the required negative-control signal.
        require(cmp != 0, "negative control failed to catch first unwritten poisoned row");
    }
    return a.size() * sizeof(float);
}

void probe_unwritten(Pair& p, int row, b70::lfm3_vmm_zero::Poison mode) {
    uint16_t* probe = sycl::malloc_device<uint16_t>(2 * kPlanes, p.q);
    if (!probe) throw std::bad_alloc();
    for (int slot = 0; slot < kPlanes; ++slot) {
        const auto address = [&](b70::VmmKvPool& pool, uint16_t* dst) {
            const auto* bytes = static_cast<const uint8_t*>(pool.slot_ptr(slot)) + static_cast<size_t>(row) * row_bytes(p.q8);
            p.q.parallel_for(sycl::nd_range<1>{64, 64}, RowProbe{reinterpret_cast<const uint16_t*>(bytes), dst});
        };
        address(*p.ref, probe + slot);
        address(*p.opt, probe + kPlanes + slot);
    }
    std::array<uint16_t, 2 * kPlanes> host{};
    p.q.memcpy(host.data(), probe, sizeof(host));
    p.q.wait_and_throw();
    sycl::free(probe, p.q);
    const uint16_t want = b70::lfm3_vmm_zero::poison_bits(mode);
    for (int slot = 0; slot < kPlanes; ++slot) {
        require(host[slot] == 0, "zero_new=true left nonzero unwritten row");
        require(host[kPlanes + slot] == want, "new-page poison pattern missing before K/V write");
    }
}

void run_suite(sycl::queue& q, bool q8, b70::lfm3_vmm_zero::Poison mode, bool recycled) {
    const int target = q8 ? 4097 : 2049;  // requested edges are target-2, target-1, target
    const size_t native = kPage / row_bytes(q8);
    Pair p(q, q8, target + 1);
    Inputs in(q);
    in.splitk_ws.reserve(q, b70::gqa_splitk_workspace_floats(8, target + 1, kHeads, kHeadDim));
    size_t creates_ref = 0, creates_opt = 0;
    if (recycled) {
        p.grow(target + 1, mode);
        for (b70::VmmKvPool* pool : {p.ref.get(), p.opt.get()})
            for (int slot = 0; slot < kPlanes; ++slot)
                b70::lfm3_vmm_zero::poison_new(q, pool->slot_ptr(slot), 0, pool->committed_bytes(slot),
                                               b70::lfm3_vmm_zero::Poison::finite);
        p.reset();
        creates_ref = p.ref->physical_create_count();
        creates_opt = p.opt->physical_create_count();
    }

    const std::array<int, 16> schedule{1, 2, 3, 7, 8, 16, 31, 32, 63, 64, 127, 128, 255, 256, 17, 239};
    std::vector<int> milestones{static_cast<int>(native) - 1, static_cast<int>(native), static_cast<int>(native) + 1,
                                target - 2, target - 1, target};
    int pos = 0, step = 0, parity_calls = 0;
    size_t compared_bytes = 0;
    while (pos < target) {
        const auto next = std::upper_bound(milestones.begin(), milestones.end(), pos);
        const int limit = next == milestones.end() ? target : std::min(target, *next);
        int M = std::min(schedule[step % schedule.size()], limit - pos);
        require(M > 0 && M <= kMaxM, "invalid chunk schedule");
        p.grow(pos + M, mode);
        upload(in, M, pos);
        for (int layer = 0; layer < kPlanes / 2; ++layer) {
            write_layer(q, *p.ref, p.ref_sc, p.max_rows, q8, layer, in.dk, in.dv, M, pos);
            write_layer(q, *p.opt, p.opt_sc, p.max_rows, q8, layer, in.dk, in.dv, M, pos);
        }
        compared_bytes += compare_attention(p, in, step % (kPlanes / 2), M, pos, false);
        ++parity_calls;
        if (pos + M == target) {
            for (int layer = 0; layer < kPlanes / 2; ++layer)
                compared_bytes += compare_attention(p, in, layer, M, pos, false);
        }
        pos += M;
        ++step;
    }
    require(pos == target && p.ref_pos >= target && p.opt_pos >= target, "requested edge coverage");
    require(std::find(milestones.begin(), milestones.end(), static_cast<int>(native)) != milestones.end(),
            "native page edge registered");

    p.grow(target + 1, mode);  // map, but never write, the negative-control row
    probe_unwritten(p, target, mode);
    compared_bytes += compare_attention(p, in, 0, 1, target, true);
    if (recycled) {
        require(p.ref->physical_create_count() == creates_ref && p.opt->physical_create_count() == creates_opt,
                "dirty reset allocated instead of recycling pages");
    }
    std::printf("PARITY kv=%s poison=%s recycle=%s native_rows=%zu requested_rows=%d,%d,%d "
                "steps=%d attention_calls=%d memcmp=0 max_ulp=0 compared_bytes=%zu negative=PASS\n",
                q8 ? "q8_0" : "fp16", mode == b70::lfm3_vmm_zero::Poison::nan ? "nan" : "finite",
                recycled ? "dirty" : "fresh", native, target - 2, target - 1, target,
                step, parity_calls + (parity_calls ? kPlanes / 2 : 0), compared_bytes);
}

void partial_plane_gpu(sycl::queue& q) {
#ifdef B70_VMM_TEST_FAILURES
    constexpr int rows = 2049;
    const size_t slot_va = rows * row_bytes(false);
    b70::VmmKvPool pool(q, kPlanes, slot_va, round_page(slot_va) * kPlanes);
    int committed = 0;
    grow_pool(q, pool, rows, 1, committed, b70::lfm3_vmm_zero::Config{}, false);
    require(committed == 1024, "GPU failure test initial high-water");
    injection::countdown = 6;  // plane 5, after planes 0..4 grew
    injection::fired = false;
    bool threw = false;
    try {
        grow_pool(q, pool, rows, 1025, committed,
                  b70::lfm3_vmm_zero::Config{false, b70::lfm3_vmm_zero::Poison::finite}, false);
    } catch (const std::exception&) { threw = true; }
    require(threw && injection::fired && committed == 1024, "injected plane failure/high-water");
    for (int slot = 0; slot < kPlanes; ++slot)
        require(pool.committed_bytes(slot) == kPage, "GPU transaction rollback plane prefix");
    pool.release_all_slots();
    committed = 0;
    grow_pool(q, pool, rows, 1025, committed, b70::lfm3_vmm_zero::Config{}, false);
    require(committed == 2048, "GPU reset and clean retry high-water");
    for (int slot = 0; slot < kPlanes; ++slot)
        require(pool.committed_bytes(slot) == 2 * kPage, "GPU clean retry plane prefix");
    std::printf("PARTIAL_PLANE injected_slot=5 rollback=PASS reset=PASS clean_retry=PASS\n");
#else
    (void)q;
    throw std::runtime_error("build with -DB70_VMM_TEST_FAILURES and -Wl,--wrap=dlsym");
#endif
}

double percentile(std::vector<double> values, double p) {
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(std::ceil(p * values.size())) - 1;
    return values.at(index);
}

void bench(sycl::queue& q, bool q8, int rows) {
    require(rows == 1 || rows == 8192 || rows == 32768, "unsupported ABBA row count");
    const size_t slot_va = static_cast<size_t>(rows) * row_bytes(q8);
    b70::VmmKvPool pool(q, kPlanes, slot_va, round_page(slot_va) * kPlanes);
    const auto cfg = b70::lfm3_vmm_zero::config_from_env();
    require(cfg.poison == b70::lfm3_vmm_zero::Poison::off, "ABBA must not include test-only poison");
    int committed = 0;
    auto iteration = [&] {
        committed = 0;
        pool.release_all_slots();
        q.wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        grow_pool(q, pool, rows, rows, committed, cfg, q8);
        q.wait_and_throw();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    (void)iteration();  // compile and populate the retained physical-page pool
    std::vector<double> samples;
    for (int i = 0; i < 7; ++i) samples.push_back(iteration());
    std::printf("BENCH kv=%s rows=%d zero_new=%d p50_ms=%.6f p95_ms=%.6f mapped_bytes=%zu physical_bytes=%zu "
                "physical_creates=%zu samples=7 recycled=1\n",
                q8 ? "q8_0" : "fp16", rows, cfg.zero_new ? 1 : 0,
                percentile(samples, 0.50), percentile(samples, 0.95), pool.total_committed_bytes(),
                pool.total_physical_allocated_bytes(), pool.physical_create_count());
}

sycl::queue card5_queue() {
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    require(mask && std::string_view(mask) == "5", "requires ZE_AFFINITY_MASK=5");
    sycl::device dev([](const sycl::device& d) {
        return d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero ? 1 : -1;
    });
    const std::string name = dev.get_info<sycl::info::device::name>();
    require(name.find("B70") != std::string::npos, "selected device is not B70");
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(pci == "0000:e3:00.0", "selected device is not Card 5");
    auto errors = [](const sycl::exception_list& es) { for (const auto& e : es) std::rethrow_exception(e); };
    sycl::queue q(sycl::context(dev), dev, errors, sycl::property::queue::in_order{});
    require(q.is_in_order(), "Card 5 queue must be in order");
    std::printf("DEVICE card=5 pci=%s name=%s driver=%s\n", pci.c_str(), name.c_str(),
                dev.get_info<sycl::info::device::driver_version>().c_str());
    return q;
}
#endif

} // namespace

int main(int argc, char** argv) try {
    host_checks();
#ifndef B70_SHARED_HOST_ONLY
    sycl::queue q = card5_queue();
    if (argc == 4 && std::string_view(argv[1]) == "--bench") {
        const bool q8 = std::string_view(argv[2]) == "q8_0";
        bench(q, q8, std::stoi(argv[3]));
        return 0;
    }
    require(argc == 2 && std::string_view(argv[1]) == "--gpu-suite", "use --gpu-suite or --bench fp16|q8_0 ROWS");
    partial_plane_gpu(q);
    for (bool q8 : {false, true})
        for (bool recycled : {false, true})
            for (auto mode : {b70::lfm3_vmm_zero::Poison::nan, b70::lfm3_vmm_zero::Poison::finite})
                run_suite(q, q8, mode, recycled);
    std::printf("W22R_GPU_PASS checks=%zu parity_suites=8 ulp=0 negative_controls=8 partial_plane=PASS\n", checks);
#else
    (void)argc;
    (void)argv;
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
