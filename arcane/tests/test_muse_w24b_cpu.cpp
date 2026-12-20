// Host-only checks for the production Muse quality, prompt and ring state.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#ifdef __SYCL_DEVICE_ONLY__
#include <sycl/sycl.hpp> // gemma4_softcap_value uses sycl::tanh in the device syntax pass
#endif
#include "muse_glimmer_graph.hpp"
#include <array>
#include <cstdio>

using namespace b70;
namespace df = b70::muse::df2;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(std::string("line ") + \
    std::to_string(__LINE__) + " failed: " #expr); } while (0)

static_assert(df::window == 2048 && df::ring == 4096);

// Tag each simulated write with its absolute RoPE position. Poison represents
// both uninitialized memory and stale rows left behind by a skipped prefix.
static void prompt(int start, int rows, int chunk, int expected_skip) {
    df::PrefillWindow plan;
    df::History h;
    std::array<int, df::ring> tags;
    tags.fill(-1);
    h.align(start);
    plan.prepare(start, rows);
    const int end = start + rows;
    int skipped = 0;
    for (int pos = start; pos < end; ) {
        const int n = std::min(chunk, end - pos);
        if (plan.skip(pos, n, pos + n == end)) {
            CHECK(pos == start + skipped);
            skipped += n;
            h.align(pos + n);
        } else {
            h.align(pos);
            const int slot = h.slot(pos);
            const int first = std::min(n, df::ring - slot);
            for (int i = 0; i < n; ++i)
                tags.at(i < first ? slot + i : i - first) = pos + i;
            h.appended(n);
        }
        pos += n;
        plan.advance(pos);
        CHECK(h.committed_ == pos);
        CHECK(h.lower_bound() == std::max(start + skipped, pos - df::window + 1));
        for (int j = h.lower_bound(); j < pos; ++j) CHECK(tags[j % df::ring] == j);
    }
    CHECK(skipped == expected_skip);
    CHECK(plan.prefill_target_end_ == -1);
    for (int j = std::max(start, end - df::window); j < end; ++j)
        CHECK(tags[j % df::ring] == j);
}

static void windows() {
    unsetenv("B70_MUSE_DF2_PREFILL_SKIP");
    prompt(0, 128, 128, 0);
    prompt(0, 2048, 2048, 0);
    prompt(0, 2048, 256, 0);
    prompt(0, 4096, 256, 2048);
    prompt(0, 8192, 256, 6144);
    prompt(0, 4095, 256, 1792); // keep the entire chunk straddling row 2047
    prompt(67, 8192, 213, 28 * 213); // nonzero append, retained chunk wraps
    setenv("B70_MUSE_DF2_PREFILL_SKIP", "0", 1);
    prompt(0, 8192, 256, 0);
    setenv("B70_MUSE_DF2_PREFILL_SKIP", "1", 1);

    df::PrefillWindow p;
    df::History h;
    CHECK(!p.skip(0, 1, false));
    p.prepare(0, 8192);
    CHECK(p.skip(0, 256, false));
    h.align(256);
    CHECK(h.lower_bound() == 256); // immediately drafting has no history
    CHECK(!p.skip(256, 3, true));   // early logits stop the prefill
    CHECK(!p.skip(259, 256, false));
    h.align(256);
    h.appended(3);
    CHECK(h.lower_bound() == 256 && h.committed_ == 259);
    p.prepare(259, 4096);
    CHECK(p.skip(259, 256, false));
    h.align(515);
    p.reset(); // finish_request or decode_step_mtp preserves the hole
    CHECK(!p.skip(515, 1, false));
    CHECK(h.lower_bound() == 515);
    h.align(600); // caller advanced without committing
    CHECK(h.lower_bound() == 600);
    h.appended(1);
    CHECK(h.lower_bound() == 600 && h.committed_ == 601);
    bool rejected = false;
    try { h.align(599); } catch (const std::logic_error&) { rejected = true; }
    CHECK(rejected);
    h.reset();
    CHECK(h.committed_ == 0 && h.lower_bound() == 0);
    p.prepare(0, 4096);
    p.advance(4096); // even without logits
    CHECK(p.prefill_target_end_ == -1);
}

static void quality() {
    set_verify_chunk_width(8);
    for (const char* flag : {"0", "1"}) {
        setenv("B70_MUSE_XMX", flag, 1);
        muse::Quality q;
        CHECK(q.mode == QualityMode::Lossless && !q.q8_kv);
        CHECK(!q.set(-1) && !q.set(3));
        for (auto mode : {QualityMode::Balanced, QualityMode::Speed, QualityMode::Lossless}) {
            CHECK(q.set(int(mode)) && q.mode == mode);
            CHECK(!q.use_dpas_verify(4, true));
            VerifyScope verify;
            for (int m = 0; m <= 9; ++m) {
                CHECK(!q.use_dpas_verify(m, false));
                CHECK(q.use_dpas_verify(m, true) ==
                      (mode != QualityMode::Lossless && *flag == '1' && m >= 1 && m <= 8));
            }
            set_verify_chunk_width(1);
            CHECK(!q.use_dpas_verify(4, true));
            set_verify_chunk_width(8);
        }
    }
    unsetenv("B70_MUSE_XMX");
    muse::Quality compressed(true);
    CHECK(compressed.mode == QualityMode::Balanced && compressed.q8_kv);
    CHECK(compressed.set(int(QualityMode::Speed)));
    CHECK(!compressed.set(int(QualityMode::Lossless)) && compressed.mode == QualityMode::Speed);
    ModelConfig cfg{};
    cfg.n_layers = 2;
    cfg.swa_window = 2048;
    cfg.layer_is_swa = {true, false};
    muse::Layout shard{};
    shard.heads.kv_dim_loc = 128;
    const size_t elems = (gemma4_ring::ring_rows(2048) + 8192) * 128;
    CHECK(muse::kv_bytes(cfg, shard, 8192) == 4 * elems);
    CHECK(muse::kv_bytes(cfg, shard, 8192, true) == 2 * (elems / 32) * 34);
}

int main() {
    windows();
    quality();
    std::puts("MUSE_W24B_CPU_PASS");
}
