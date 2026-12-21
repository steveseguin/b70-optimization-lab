// Wave-25J Track A: host checks for the 192-slot inline EP direct-combine map (EpDirectSlotMap192).
// Covers slots = 6, 96, 97, 102, 192, 193, empty slots (zero-weight skips), HalfWire = false/true and the
// B70_DSV41_EP_SLOTMAP192 toggle. The combine is replayed on the host twice, once through the inline map's get()
// (the device kernel's read) and once through the pageable uint16 map (the pointer kernel's read), in the same
// left-to-right FP32 order; the outputs must match bit for bit.
// g++ -std=c++20 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer
//     -DB70_SHARED_HOST_ONLY -Iarcane/include arcane/tests/test_w25j_dsv41_slotmap192_cpu.cpp -o /tmp/w25j_slotmap192
#include "runtime/dsv41_ep.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace b70::dsv41_ep;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

static_assert(sizeof(EpDirectSlotMap96) == 192 && sizeof(EpDirectSlotMap192) == 384);
static_assert(alignof(EpDirectSlotMap192) == 8 && std::is_trivially_copyable_v<EpDirectSlotMap192>);
// Kernel argument budget: six rank pointers, shexp, out, the map, n_items and D stay far below 2 KiB.
static_assert(8 * sizeof(void*) + sizeof(EpDirectSlotMap192) + sizeof(size_t) + 2 * sizeof(int) <= 512);

int g_checks = 0;

void check_flag() {
    const char* name = "B70_DSV41_EP_SLOTMAP192";
    // Default off (Card-4 isolated A/B lost); "1" opts in, "0" keeps the pageable map.
    CHECK(unsetenv(name) == 0);
    CHECK(!env_flag_with_fallback(name, false));
    CHECK(setenv(name, "0", 1) == 0);
    CHECK(!env_flag_with_fallback(name, false));
    CHECK(setenv(name, "1", 1) == 0);
    CHECK(env_flag_with_fallback(name, false));
    CHECK(unsetenv(name) == 0);
    for (bool on : {false, true}) {
        CHECK(!epn_direct_inline_map192(6, on));
        CHECK(!epn_direct_inline_map192(96, on));
        CHECK(epn_direct_inline_map192(97, on) == on);
        CHECK(epn_direct_inline_map192(102, on) == on);
        CHECK(epn_direct_inline_map192(192, on) == on);
        CHECK(!epn_direct_inline_map192(193, on));
        g_checks += 6;
    }
}

// Byte layout equals std::array<uint16_t, 192> on this little-endian host.
void check_layout() {
    EpDirectSlotMap192 map{};
    for (int s = 0; s < 192; ++s) map.set(s, uint16_t(s * 37 + 5));
    map.set(-1, 1);
    map.set(192, 1);  // out of range: ignored
    std::array<uint16_t, 192> flat{};
    std::memcpy(flat.data(), &map, sizeof(map));
    for (int s = 0; s < 192; ++s) {
        CHECK(flat[size_t(s)] == uint16_t(s * 37 + 5));
        CHECK(map.get(s) == flat[size_t(s)]);
        g_checks += 2;
    }
}

template <bool HalfWire>
using Wire = std::conditional_t<HalfWire, _Float16, float>;

// Host replay of Dsv41EpDirectCombineKernel / Dsv41EpDirectCombinePtrKernel (scalar path), exact FP32 order.
template <int TopK, bool HalfWire, class Get>
std::vector<float> combine(const std::array<std::vector<Wire<HalfWire>>, kEpRanks>& hit, const float* shexp,
                           int M, int D, Get get) {
    std::vector<float> out(size_t(M) * D);
    for (int m = 0; m < M; ++m)
        for (int d = 0; d < D; ++d) {
            const auto load = [&](int slot) -> float {
                const uint16_t e = get(slot);
                if (e == kEmptyDirectSlot) return 0.0f;
                const auto& rows = hit[size_t(e & 7u)];
                const size_t idx = size_t(e >> 3) * size_t(D) + size_t(d);
                if (idx >= rows.size()) throw std::runtime_error("hit index outside the rank export");
                return static_cast<float>(rows[idx]);
            };
            float acc = load(m * TopK);
            for (int k = 1; k < TopK; ++k) acc = acc + load(m * TopK + k);
            acc = shexp ? acc + shexp[size_t(m) * D + d] : acc + 0.0f;
            out[size_t(m) * D + d] = acc;
        }
    return out;
}

template <int TopK, bool HalfWire>
void check_slots(int slots, bool empty, bool flag) {
    CHECK(slots % TopK == 0);
    const int M = slots / TopK, D = 24;
    std::vector<int32_t> ids(static_cast<size_t>(slots));
    std::vector<float> w(static_cast<size_t>(slots), 0.5f);
    for (int s = 0; s < slots; ++s) {
        ids[size_t(s)] = (s * 97 + 11) % (TopK == kTopK ? kTotalExperts : kDsparkTotalExperts);
        if (empty && s % 5 == 2) w[size_t(s)] = 0.0f;  // skipped hit -> empty slot
    }
    const auto plan = TopK == kTopK ? build_ep6_route_plan(ids.data(), w.data(), M, nullptr, empty)
                                   : build_dspark_ep6_route_plan(ids.data(), w.data(), M);
    CHECK(!empty || size_t(plan.total_hits()) < size_t(slots));
    constexpr bool peers[kEpRanks] = {true, true, true, true, true, true};
    CHECK(ep6_direct_hits_readable(plan, 0, peers));

    // Pageable map, exactly as exchange_impl's pack_host_map / upload path builds it.
    std::vector<uint16_t> host(static_cast<size_t>(slots));
    build_direct_slot_map<TopK>(plan, size_t(slots), host.data());

    const bool inline192 = epn_direct_inline_map192(size_t(slots), flag);
    const bool large = slots > kDirectCombineMaxSlots && !inline192;
    CHECK(inline192 == (flag && slots > 96 && slots <= 192));

    std::array<std::vector<Wire<HalfWire>>, kEpRanks> hit;
    uint32_t seed = 0x9E3779B9u ^ uint32_t(slots * 7 + int(empty) * 3 + int(HalfWire));
    for (int r = 0; r < kEpRanks; ++r) {
        hit[size_t(r)].resize(plan.rank_hits[size_t(r)].size() * size_t(D));
        for (auto& v : hit[size_t(r)]) {
            seed = seed * 1664525u + 1013904223u;
            v = Wire<HalfWire>(float(int32_t(seed >> 8) % 20011) * 1.37e-3f);
        }
    }
    std::vector<float> shexp(size_t(M) * D);
    for (size_t i = 0; i < shexp.size(); ++i) shexp[i] = float(int(i % 977) - 488) * 3.1e-3f;

    const auto ref = combine<TopK, HalfWire>(hit, shexp.data(), M, D, [&](int s) { return host[size_t(s)]; });
    const auto ref_ns = combine<TopK, HalfWire>(hit, nullptr, M, D, [&](int s) { return host[size_t(s)]; });
    std::vector<float> got, got_ns;
    if (slots <= kDirectCombineMaxSlots) {
        const auto map = build_direct_slot_map96<TopK>(plan, size_t(slots));
        got = combine<TopK, HalfWire>(hit, shexp.data(), M, D, [&](int s) { return map.get(s); });
        got_ns = combine<TopK, HalfWire>(hit, nullptr, M, D, [&](int s) { return map.get(s); });
    } else if (inline192) {
        // Mirror exchange_impl: start every slot empty only when hits are missing, then pack.
        EpDirectSlotMap192 map{};
        if (size_t(plan.total_hits()) < size_t(slots))
            for (int s = 0; s < slots; ++s) map.set(s, kEmptyDirectSlot);
        pack_ep6_direct_slots<TopK>(plan, [&](int s, uint16_t e) { map.set(s, e); });
        const auto built = build_direct_slot_map192<TopK>(plan, size_t(slots));
        for (int s = 0; s < slots; ++s) CHECK(map.get(s) == host[size_t(s)] && built.get(s) == host[size_t(s)]);
        got = combine<TopK, HalfWire>(hit, shexp.data(), M, D, [&](int s) { return map.get(s); });
        got_ns = combine<TopK, HalfWire>(hit, nullptr, M, D, [&](int s) { return map.get(s); });
    } else {
        CHECK(large);
        bool threw = false;
        try { (void)build_direct_slot_map192<TopK>(plan, size_t(slots)); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw == (slots > 192));
        // Large path reads the pageable map itself and the diagnostic gather replays it.
        const auto replay = detail::ep6_gather_plan_from_slots(host.data(), M, TopK);
        CHECK(replay.total_hits() == plan.total_hits());
        got = ref;
        got_ns = ref_ns;
    }
    CHECK(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(got_ns.data(), ref_ns.data(), ref_ns.size() * sizeof(float)) == 0);
    g_checks += 2;
    std::printf("slots=%3d TopK=%d M=%2d empty=%d half=%d flag=%d -> %s 0-ULP\n", slots, TopK, M, int(empty),
                int(HalfWire), int(flag), slots <= 96 ? "inline96" : inline192 ? "inline192" : "pageable");
}
}  // namespace

int main() try {
    check_flag();
    check_layout();
    for (bool flag : {false, true})
        for (bool empty : {false, true})
            for (int slots : {6, 96, 102, 192, 198}) {
                check_slots<kTopK, false>(slots, empty, flag);
                check_slots<kTopK, true>(slots, empty, flag);
            }
    // Slot counts are multiples of TopK, so 97 and 193 are probed through the predicate; 99/195 are the nearest
    // DSpark top-3 shapes on each side of the 96/192 bounds.
    for (bool flag : {false, true})
        for (int slots : {6, 96, 99, 192, 195}) {
            check_slots<kDsparkTopK, false>(slots, false, flag);
            check_slots<kDsparkTopK, true>(slots, false, flag);
        }
    // Direct boundary probes at exactly 97 and 193 for the slot-count predicate and the builder bound.
    CHECK(epn_direct_inline_map192(97, true) && !epn_direct_inline_map192(193, true));
    {
        EpDirectSlotMap192 m{};
        m.set(96, 7);
        m.set(191, 9);
        CHECK(m.get(96) == 7 && m.get(191) == 9 && m.lo.get(95) == 0 && m.hi.get(0) == 7);
    }
    std::printf("W25J_SLOTMAP192_CPU_PASS checks=%d\n", g_checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
