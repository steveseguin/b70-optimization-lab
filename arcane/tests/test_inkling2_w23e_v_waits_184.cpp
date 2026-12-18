// #184. CPU runs the production queue helpers and rank methods on deferred work.
// The SYCL binary calls the same two grouped helpers on Card 4.
#include "inkling2_cache.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>

using namespace b70;
using Words = std::vector<uint16_t>;

#ifdef B70_SHARED_HOST_ONLY
using Ids = std::vector<int32_t>;
constexpr int positions = 4101; // split-rank snapshot fixture from #195
enum class Failure { none, second_submit, async_wait };
namespace sycl {
template<int> struct nd_item {
    size_t i;
    size_t get_global_linear_id() const { return i; }
};
template<int> struct nd_range { size_t global, local; };
struct queue {
    bool ordered = true;
    int waits = 0, drains = 0;
    Failure fail = Failure::none;
    std::vector<std::function<void()>> pending;
    bool is_in_order() const { return ordered; }
    void submit(std::function<void()> work) {
        if (!pending.empty()) {
            assert(ordered && pending.size() == 1);
            if (fail == Failure::second_submit) throw fail;
        }
        pending.push_back(std::move(work));
    }
    void memcpy(void* dst, const void* src, size_t n) {
        submit([=] { std::memcpy(dst, src, n); });
    }
    template<class Kernel> void parallel_for(nd_range<1> r, Kernel kernel) {
        submit([=] {
            for (size_t i = 0; i < r.global; ++i) kernel({i});
        });
    }
    void finish() {
        for (auto& work : pending) work();
        pending.clear();
    }
    void wait_and_throw() {
        ++waits;
        if (fail == Failure::async_wait && pending.size() == 2) throw fail;
        finish();
    }
    void wait() { ++drains; finish(); }
};
}

// @snapshot_fixture

// Intercept the actual PageAlignedBuffer deallocation. Both the rank's inner
// guard and the graph's outer guards must have run before the first free.
// Checking after restore_state catches would miss a too-late drain_all().
static Graph* watching = nullptr;
static int frees = 0;
extern "C" void __real__ZdlPvSt11align_val_t(void*, std::align_val_t);
extern "C" void __wrap__ZdlPvSt11align_val_t(void* p, std::align_val_t a) {
    if (watching) {
        auto& devs = watching->devs;
        assert(devs[0].q.drains >= 2 && devs[1].q.drains >= 1);
        for (auto& d : devs) assert(d.q.pending.empty());
        ++frees;
    }
    __real__ZdlPvSt11align_val_t(p, a);
}

static void test_unwind() {
    for (bool restore : {false, true}) {
        for (auto failure : {Failure::second_submit, Failure::async_wait}) {
            Subject s;
            s.snapshots = false;
            Ids ids(positions, 3);
            ids[2] = ink_state::picture_id0;
            assert(s.prefill(ids) == 7);
            auto& g = s.g;
            auto st = g.capture_state(ids);
            auto& q = g.devs[0].q;
            assert(!q.drains && g.usable);
            q.fail = failure;
            frees = 0;
            watching = &g;
            try {
                if (restore) g.restore_state(st);
                else g.capture_state(ids);
                std::abort();
            } catch (Failure caught) {
                assert(caught == failure);
            }
            watching = nullptr;
            assert(frees >= 2 && g.usable == !restore);
            q.fail = Failure::none;
            assert(g.restore_state(st) == 7 && g.usable);
        }
    }
    std::puts("UNWIND_PASS capture=2 restore=2 drained_before_free=4 poisoned_restores=2 recovery=4");
}

namespace matrix {
// Reduce the head width for the CPU sweep. Preserve the 48-layer layout,
// 4,096-row pieces and 4,608 rows of staging available at batch 256.
struct Inkling2Rank {
    static constexpr int applications = 48, window = 1024, conv_stride = 16;
    static constexpr int kv_heads = 8, head_width = 1, kv_width = kv_heads * head_width;
    int nkv = kv_heads, kvh0 = 0, scratch_rows = 4608;
    Device dc;
    bool split_layer[applications]{};
    struct { uint16_t loop_messages[4608 * kv_width]; } bs;
    struct { uint16_t *key, *value; int stride, mask; } history[applications];
    static int physical_of(int il) { return il; }
    bool paged_history(int) const { return false; }
    void copy_kv_rows(const uint16_t*, uint16_t*, size_t, size_t, size_t, size_t) { std::abort(); }
    size_t state_scratch_halfs() const { return size_t(scratch_rows) * nkv; }
    // @kv
};

struct Layout {
    uint64_t model_id = 1, arith_id = 2;
    int vocab = 8, position = 0;
    std::vector<ink_state::PictureSlot> fed_pictures;
    Inkling2Rank rank;
    Inkling2Rank* ranks[1]{&rank};
    int state_tap_rows() const { return 0; }
    // @state_header
};

void counts() {
    Layout layout;
    auto& r = layout.rank;
    auto& q = r.dc.q;
    Words key(32769 * r.kv_width), value(key.size()), k(key.size()), v(key.size());
    PageAlignedBuffer<uint16_t> part;
    for (int il = 0; il < r.applications; ++il) {
        const bool full = il % 6 == 5;
        r.history[il] = {key.data(), value.data(), full ? 32769 : 2048,
                         full ? std::numeric_limits<int>::max() : 2047};
    }
    for (int tail : {0, 1}) {
        ::setenv("B70_INK_SWA_SNAPSHOT_TAIL", tail ? "1" : "0", 1);
        struct Point { int n, legacy, grouped; };
        for (auto [n, legacy, grouped] : {Point{2048, 144, 96}, Point{8192, 168, 112},
                                         Point{32768, 312, 208}, Point{32769, 376, 264},
                                         Point{3088, tail ? 144 : 184, tail ? 96 : 136}}) {
            layout.position = n;
            const auto h = layout.state_header();
            auto measure = [&](bool group, bool ordered) {
                ::setenv("B70_INK_GROUP_V_STATE_WAITS", group ? "1" : "0", 1);
                q.ordered = ordered;
                q.waits = 0;
                for (int il = 0; il < r.applications; ++il) {
                    const int len = int(h.count[il]);
                    r.kv_rows(il, n - len, len, k.data(), v.data(), part);
                    assert(q.pending.empty());
                }
                const int capture = q.waits;
                q.waits = 0;
                for (int il = 0; il < r.applications; ++il) {
                    const int len = int(h.count[il]);
                    r.kv_load(il, n - len, len, k.data(), v.data(), part);
                    assert(q.pending.empty());
                }
                assert(q.waits == capture && !q.drains);
                return capture;
            };
            const int before = measure(false, true), after = measure(true, true);
            assert(before == legacy && after == grouped && measure(true, false) == legacy);
            std::printf("WAITS tail=%d n=%d capture=restore=%d->%d out_of_order=%d\n", tail, n, before, after, legacy);
        }
    }
    ::unsetenv("B70_INK_GROUP_V_STATE_WAITS");
    ::unsetenv("B70_INK_SWA_SNAPSHOT_TAIL");
}

void parity() {
    std::mt19937 rng(184);
    Inkling2Rank r;
    PageAlignedBuffer<uint16_t> part;
    constexpr int width = Inkling2Rank::kv_width;
    int wrapped = 0, partial = 0;
    for (int i = 0; i < 3000; ++i) {
        const int slots = 1 << (3 + rng() % 6), start = rng() % 65536, n = 1 + rng() % slots;
        const int kd = 1 << (rng() % 4), col = (rng() % (width / kd)) * kd;
        const int stride = slots + rng() % 9;
        r.nkv = kd;
        r.kvh0 = col;
        r.split_layer[0] = kd != width;
        r.scratch_rows = 1 + rng() % 33;
        wrapped += (start % slots) + n > slots;
        partial += n % r.scratch_rows != 0;
        Words key(slots * kd), value(stride * kd);
        std::generate(key.begin(), key.end(), std::ref(rng));
        std::generate(value.begin(), value.end(), std::ref(rng));
        r.history[0] = {key.data(), value.data(), stride, slots - 1};
        Words k(n * width, 0xaaaa), v(n * width, 0x5555), want_k = k, want_v = v;
        Words restored_k(key.size(), 0xdead), restored_v(value.size(), 0xbeef);
        for (int p = 0; p < n; ++p) {
            const int slot = (start + p) % slots;
            for (int c = 0; c < kd; ++c) {
                const int j = p * width + col + c;
                want_k[j] = restored_k[slot * kd + c] = key[slot * kd + c];
                want_v[j] = restored_v[c * stride + slot] = value[c * stride + slot];
            }
        }
        part.resize(r.kv_part_halfs(0, n));
        std::fill_n(r.bs.loop_messages, r.state_scratch_halfs(), 0x7e00);
        r.kv_rows(0, start, n, k.data(), v.data(), part);
        assert(k == want_k && v == want_v);
        std::fill(key.begin(), key.end(), 0xdead);
        std::fill(value.begin(), value.end(), 0xbeef);
        std::fill_n(r.bs.loop_messages, r.state_scratch_halfs(), 0xfc00);
        r.kv_load(0, start, n, k.data(), v.data(), part);
        assert(key == restored_k && value == restored_v);
    }
    std::printf("CPU_PARITY_PASS seed=184 cases=3000 wrapped=%d partial=%d dirty_scratch=3000 mismatches=0\n",
                wrapped, partial);
}
} // namespace matrix

int main() {
    matrix::counts();
    assert(Inkling2Rank::group_v_state_waits_enabled());
    matrix::parity();
    test_unwind();
}
#else
static sycl::queue rank_queue(const sycl::device& dev, bool discard) {
    // Exercise the same legacy property as DeviceContext::make_queue_props.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    using Discard = sycl::ext::oneapi::property::queue::discard_events;
    const sycl::property::queue::in_order ordered;
    sycl::queue q(dev, discard ? sycl::property_list{ordered, Discard{}} : sycl::property_list{ordered});
    assert(q.is_in_order() && q.has_property<Discard>() == discard);
#pragma clang diagnostic pop
    return q;
}

static int gpu_cases(sycl::queue& q, bool discard) {
    constexpr int slots = 2048, max_elements = slots * 1024;
    auto release = [&](uint16_t* p) { sycl::free(p, q); };
    std::unique_ptr<uint16_t, decltype(release)> storage(sycl::malloc_device<uint16_t>(2 * max_elements, q), release);
    if (!storage) throw std::bad_alloc();
    auto* vt = storage.get();
    auto* scratch = vt + max_elements;
    std::mt19937 rng(184);
    int cases = 0;
    for (int kd : {17, 128, 512, 1024}) {
        Words image(slots * kd), checked(image.size());
        std::generate(image.begin(), image.end(), std::ref(rng));
        const size_t bytes = image.size() * sizeof(uint16_t);
        ink_state::copy_wait(q, vt, image.data(), bytes);
        q.memset(scratch, 0xff, bytes);
        q.wait_and_throw();
        struct Span { int start, n; };
        for (auto [start, n] : {Span{0, 2048}, Span{2047, 1}, Span{2047, 17}, Span{32768 - 1039, 1040},
                                Span{4090, 256}, Span{3088, 1040}, Span{32769, 2048}, Span{13, 3}}) {
            // Reuse dirty scratch across both operations and all spans. Compare
            // the whole transposed allocation, including all untouched slots.
            Words rows(n * kd + 2, 0xbeef), expected = rows;
            ink_state::DrainOnThrow drain(q);
            for (int i = 0; i < n * kd; ++i)
                expected[1 + i] = image[(i % kd) * slots + (start + i / kd) % slots];
            ink_state::value_rows_copy_wait(q, vt, kd, slots, slots - 1, start, n, scratch, rows.data() + 1);
            assert(std::memcmp(rows.data(), expected.data(), rows.size() * sizeof(uint16_t)) == 0);
            for (int i = 0; i < n * kd; ++i)
                image[(i % kd) * slots + (start + i / kd) % slots] = rows[1 + i] ^= 0x5a5a;
            ink_state::copy_value_scatter_wait(q, rows.data() + 1, scratch, kd, slots, slots - 1, start, n, vt);
            ink_state::copy_wait(q, checked.data(), vt, bytes);
            assert(std::memcmp(checked.data(), image.data(), bytes) == 0);
            ++cases;
        }
    }
    std::printf("GPU_PARITY_PASS in_order=1 discard_events=%d cases=%d memcmp=0\n", int(discard), cases);
    return cases;
}

int main() {
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devices.size() != 1) throw std::runtime_error("expected only Card 4");
    const auto& dev = devices.front();
    const auto bdf = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("DEVICE name=%s bdf=%s\n", dev.get_info<sycl::info::device::name>().c_str(), bdf.c_str());
    if (bdf != "0000:a3:00.0" || dev.get_backend() != sycl::backend::ext_oneapi_level_zero)
        throw std::runtime_error("refusing to launch outside Card 4");
    for (bool discard : {true, false}) {
        auto q = rank_queue(dev, discard);
        if (gpu_cases(q, discard) != 32) return 1;
    }
}
#endif
