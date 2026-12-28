// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// arcane/tests/test_minimax_h3_duet_pingpong_cpu.cpp — Wave-62 host-only gate for the two-clip ping-pong of MiniMaxH3DitPipeline::
// denoise_pair(): the schedule template it runs, the thread helper and the argument checks. No SYCL, no GPU, no environment reads.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/src/models
//     arcane/tests/test_minimax_h3_duet_pingpong_cpu.cpp -o test_minimax_h3_duet_pingpong_cpu -pthread && ./test_minimax_h3_duet_pingpong_cpu
//
// The two "cards" below are plain structs that hold one clip's state at a time, like the real ones: a missing upload, a hop at the wrong
// moment or a stage on the wrong slot changes the result. The Level Zero and SYCL side is not covered here.

#include "minimax_h3_pipeline.hpp"

#include <chrono>
#include <deque>
#include <iostream>
#include <mutex>
#include <system_error>

namespace {

namespace h3 = b70::minimax_h3;
namespace vid = b70::kernels::video;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& label, const std::string& extra = "") {
    ++g_checks;
    g_failures += !ok;
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << label << (extra.empty() ? "" : "  (" + extra + ")") << '\n';
}

// The message of the exception fn throws, or an empty string.
template <class Fn>
std::string error_of(Fn&& fn) {
    try {
        fn();
        return {};
    } catch (const std::exception& e) {
        return e.what();
    }
}

bool contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
bool same_bits(const h3::MiniMaxH3Latents& a, const h3::MiniMaxH3Latents& b) { return same_bits(a.video, b.video) && same_bits(a.audio, b.audio); }

// ---------------------------------------------------------------------------------------------------------------------
// A small random model, 4 blocks
// ---------------------------------------------------------------------------------------------------------------------
std::vector<uint16_t> random_bf16(std::mt19937_64& gen, size_t n, float scale, float bias = 0.0f) {
    std::vector<uint16_t> v(n);
    for (uint16_t& e : v) e = vid::f32_to_bf16(bias + scale * static_cast<float>(static_cast<double>(gen() >> 11) * 0x1p-52 - 1.0));
    return v;
}

struct Model {
    h3::MiniMaxH3PipelineConfig c;
    h3::MiniMaxH3PipelineWeights w;
    std::deque<std::vector<uint16_t>> u16;      // stable addresses
    std::deque<std::vector<float>> f32;

    explicit Model(uint64_t seed) {
        h3::MiniMaxH3DitConfig& d = c.dit;
        d.hidden = 48;
        d.heads = 2;
        d.head_dim = 64;
        d.inner = 128;
        d.ffn = 80;
        d.blocks = 4;
        d.refiner_blocks = 2;
        d.text_dim = 40;
        d.rope_freq_dim = 8;
        d.adaln_table_rows = 17;
        c.video_channels = 3;
        c.audio_channels = 5;
        std::mt19937_64 gen(seed);
        const auto fill = [&](const std::string& name, const std::vector<int64_t>& shape, bool f16, const uint16_t** slot16, const float** slot32) {
            size_t n = 1;
            for (const int64_t s : shape) n *= static_cast<size_t>(s);
            const float scale = shape.size() == 2 ? 1.7f / std::sqrt(static_cast<float>(shape[1])) : 0.2f;
            std::vector<uint16_t> bits = random_bf16(gen, n, scale, name.find("norm") != std::string::npos ? 1.0f : 0.0f);
            if (slot32) {
                std::vector<float>& v = f32.emplace_back(n);
                std::transform(bits.begin(), bits.end(), v.begin(), [](uint16_t b) { return vid::bf16_to_f32(b); });
                *slot32 = v.data();
                return;
            }
            // F16 in [-1, 1]: a random sign and mantissa at exponent -2.
            if (f16)
                for (uint16_t& b : bits) b = static_cast<uint16_t>((gen() & 0x83FFu) | 0x3400u);
            *slot16 = u16.emplace_back(std::move(bits)).data();
        };
        for (const auto& t : h3::minimax_h3_head_tensors(c, w.head)) fill(t.name, t.shape, false, t.slot16, t.slot32);
        for (const auto& t : h3::minimax_h3_tail_tensors(c, w.tail)) fill(t.name, t.shape, t.dtype == h3::StDtype::F16, t.slot16, t.slot32);
        w.blocks.resize(static_cast<size_t>(d.blocks));
        for (auto& b : w.blocks)
            for (const auto& t : h3::minimax_h3_block_tensors(d, b)) fill(t.name, t.shape(), t.f16, t.slot, nullptr);
    }
};

struct Clip {
    h3::MiniMaxH3PackedLayout layout;
    std::vector<uint16_t> states;
    h3::MiniMaxH3Latents noise;

    Clip(const Model& m, const h3::MiniMaxH3Geometry& g, int text_rows, uint64_t seed) : layout(h3::build_minimax_h3_layout(m.c, g, text_rows)) {
        std::mt19937_64 gen(seed);
        states = random_bf16(gen, static_cast<size_t>(text_rows * m.c.dit.text_dim), 1.5f);
        noise = h3::minimax_h3_noise(m.c, g, seed);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// What happened, in order
// ---------------------------------------------------------------------------------------------------------------------
struct Event {
    std::string what;       // "stage0", "hop", "stage1", "finalize": begin and end; "step": once
    int slot, step;
    bool begin;
    std::thread::id thread;
};

class Trace {
public:
    void add(const char* what, int slot, int step, bool begin) {
        const std::lock_guard<std::mutex> lock(mu_);
        events_.push_back({what, slot, step, begin, std::this_thread::get_id()});
    }
    // Position of the event; -1 when it did not happen exactly once.
    int at(const std::string& what, int slot, int step, bool begin) const {
        int found = -1;
        for (size_t i = 0; i < events_.size(); ++i) {
            const Event& e = events_[i];
            if (e.what != what || e.slot != slot || e.step != step || e.begin != begin) continue;
            if (found >= 0) return -1;
            found = static_cast<int>(i);
        }
        return found;
    }
    const std::vector<Event>& events() const { return events_; }

private:
    std::mutex mu_;
    std::vector<Event> events_;
};

// ---------------------------------------------------------------------------------------------------------------------
// denoise_pair() on two host "cards"
// ---------------------------------------------------------------------------------------------------------------------
struct HostCard {
    std::vector<uint16_t> x, text;
    const h3::MiniMaxH3PackedLayout* rows = nullptr;        // whose row indices and RoPE table the card holds
    h3::MiniMaxH3Rope rope;
    int slot = 0;
};

void run_pair_cpu(const Model& m, int split, const h3::MiniMaxH3PairClip& a, const h3::MiniMaxH3PairClip& b, const h3::MiniMaxH3Scheduler& scheduler,
                  Trace* trace = nullptr, const std::function<void(int, int)>& on_step = {}) {
    const std::vector<float> sv = scheduler.video_sigmas(), sa = scheduler.audio_sigmas();
    struct Slot {
        h3::MiniMaxH3PairClip clip;
        std::vector<uint16_t> text;
        h3::MiniMaxH3RowTimesteps rt;
        std::vector<float> v, a;
    };
    std::array<Slot, 2> slots;
    for (size_t i = 0; i < 2; ++i) {
        const h3::MiniMaxH3PairClip& c = i == 0 ? a : b;
        slots[i] = {c, h3::run_minimax_h3_text_cpu_ref(m.c, m.w.head, c.text_states), {}, std::vector<float>(c.latents->video.size()),
                    std::vector<float>(c.latents->audio.size())};
    }
    const bool same = h3::minimax_h3_same_layout(*a.layout, *b.layout);
    HostCard head, tail;
    const auto place = [&](HostCard& c, const Slot& s) {
        c.rows = s.clip.layout;
        c.rope = h3::build_minimax_h3_rope(m.c.dit, s.clip.layout->positions_f32());
    };
    place(head, slots[0]);
    place(tail, slots[0]);
    head.text = slots[0].text;
    const auto blocks = [&](HostCard& c, const Slot& s, int first, int end) {
        const auto segments = h3::minimax_h3_segments(s.rt.adaln_indices);
        for (int i = first; i < end; ++i)
            h3::run_minimax_h3_block_cpu_ref(m.c.dit, m.w.blocks[static_cast<size_t>(i)], {c.rows->tokens, c.x.data(), s.rt.timesteps, segments},
                                             m.w.tail.t_table, c.rope);
    };
    const auto traced = [&](const char* what, int slot, int step, auto&& fn) {
        if (trace) trace->add(what, slot, step, true);
        fn();
        if (trace) trace->add(what, slot, step, false);
    };
    const size_t D = static_cast<size_t>(m.c.dit.hidden);
    h3::minimax_h3_denoise_pair_schedule(
        scheduler,
        [&](int slot, int step) {
            traced("stage0", slot, step, [&] {
                Slot& s = slots[static_cast<size_t>(slot)];
                if (head.slot != slot) {
                    head.text = s.text;
                    if (!same) place(head, s);
                    head.slot = slot;
                }
                const size_t k = static_cast<size_t>(step);
                s.rt = h3::minimax_h3_row_timesteps(*s.clip.layout, 1.0f - sv[k], 1.0f - sa[k]);
                head.x.assign(static_cast<size_t>(head.rows->tokens) * D, 0);
                h3::MiniMaxH3PipelineCpuOps ops;
                h3::run_minimax_h3_embed(ops, m.c, m.w.head, head.text.data(), s.clip.latents->video.data(), s.clip.latents->audio.data(),
                                         h3::minimax_h3_rows(*head.rows), head.x.data());
                blocks(head, s, 0, split);
            });
        },
        [&](int slot, int step) {
            traced("stage1", slot, step, [&] {
                Slot& s = slots[static_cast<size_t>(slot)];
                if (tail.slot != slot) {
                    if (!same) place(tail, s);
                    tail.slot = slot;
                }
                blocks(tail, s, split, m.c.dit.blocks);
                std::vector<uint16_t> modulation(s.rt.timesteps.size() * 2 * D);
                h3::MiniMaxH3PipelineCpuOps ops;
                h3::run_minimax_h3_final(ops, m.c, m.w.tail, s.rt.timesteps, h3::minimax_h3_segments(s.rt.timestep_indices),
                                         h3::minimax_h3_rows(*tail.rows), tail.x.data(), modulation.data(), s.v.data(), s.a.data());
            });
        },
        [&](int slot, int step) {
            traced("hop", slot, step, [&] {
                tail.x = head.x;
                std::fill(head.x.begin(), head.x.end(), uint16_t{0x7FC0});     // NaN: nothing may read it again
            });
        },
        [&](int slot, int step) {
            traced("finalize", slot, step, [&] {
                Slot& s = slots[static_cast<size_t>(slot)];
                h3::minimax_h3_apply_velocity(static_cast<size_t>(step), sv, sa, s.clip.latents->video, s.clip.latents->audio, s.v, s.a);
            });
        },
        [&](int step, int steps) {
            if (trace) trace->add("step", -1, step, true);
            if (on_step) on_step(step, steps);
        });
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------------
void test_exact() {
    std::cout << "Bits against run_minimax_h3_pipeline_cpu_ref, one clip at a time\n";
    const Model m(20261228);
    const h3::MiniMaxH3Geometry g{2, 4, 6, 5};
    struct Case {
        const char* name;
        int text_a, text_b;
        bool same_layout;
        h3::MiniMaxH3Scheduler scheduler;
        int split;
    };
    for (const Case& t : {Case{"equal layouts, 5 steps, shifts 12 and 3", 4, 4, true, {5, 12.0f, 3.0f}, 2},
                          Case{"4 and 7 text rows, 5 steps, shifts 12 and 3", 4, 7, false, {5, 12.0f, 3.0f}, 2},
                          Case{"9 and 1 text rows, 4 steps, shifts 7 and 1.5, split 1", 9, 1, false, {4, 7.0f, 1.5f}, 1},
                          Case{"equal layouts, 2 steps, equal shifts, split 3", 3, 3, true, {2, 5.0f, 5.0f}, 3},
                          Case{"4 and 7 text rows, a single step", 4, 7, false, {1, 12.0f, 3.0f}, 2}}) {
        const Clip a(m, g, t.text_a, 11), b(m, g, t.text_b, 4242);
        h3::MiniMaxH3Latents want_a = a.noise, want_b = b.noise, got_a = a.noise, got_b = b.noise, back_a = a.noise, back_b = b.noise;
        h3::run_minimax_h3_pipeline_cpu_ref(m.c, m.w, a.layout, a.states, t.scheduler, want_a);
        h3::run_minimax_h3_pipeline_cpu_ref(m.c, m.w, b.layout, b.states, t.scheduler, want_b);
        run_pair_cpu(m, t.split, {&a.layout, a.states, &got_a}, {&b.layout, b.states, &got_b}, t.scheduler);
        run_pair_cpu(m, t.split, {&b.layout, b.states, &back_b}, {&a.layout, a.states, &back_a}, t.scheduler);
        check(h3::minimax_h3_same_layout(a.layout, b.layout) == t.same_layout && same_bits(got_a, want_a) && same_bits(got_b, want_b) &&
                  same_bits(back_a, want_a) && same_bits(back_b, want_b) && !same_bits(want_a, want_b) && !same_bits(want_a, a.noise) &&
                  !same_bits(want_b, b.noise),
              std::string(t.name) + ": both clips, in both slot orders");
    }
}

void test_order() {
    std::cout << "Order\n";
    const Model m(7);
    const h3::MiniMaxH3Geometry g{2, 4, 6, 5};
    const Clip a(m, g, 4, 1), b(m, g, 6, 2);
    for (const int nfe : {1, 2, 5}) {
        h3::MiniMaxH3Latents la = a.noise, lb = b.noise;
        Trace t;
        run_pair_cpu(m, 2, {&a.layout, a.states, &la}, {&b.layout, b.states, &lb}, {nfe, 12.0f, 3.0f}, &t);
        bool chain = true, alone = true, reported = true, threads = true;
        for (int step = 0; step < nfe; ++step) {
            for (int slot = 0; slot < 2; ++slot) {
                // Every position must exist (-1 fails the first comparison) and increase.
                int last = -1;
                for (const char* what : {"stage0", "hop", "stage1", "finalize"})
                    for (const bool begin : {true, false}) {
                        const int at = t.at(what, slot, step, begin);
                        chain &= at > last;
                        last = at;
                    }
                if (step + 1 < nfe) chain &= t.at("stage0", slot, step + 1, true) > last;
                reported &= t.at("step", -1, step, true) > last;
            }
        }
        // Nothing may be running while a hop or on_step runs.
        int open = 0;
        for (const Event& e : t.events()) {
            if (e.what == "step") {
                alone &= open == 0;
                continue;
            }
            if (e.what == "hop" && e.begin) alone &= open == 0;
            open += e.begin ? 1 : -1;
            if (e.what == "hop" && !e.begin) alone &= open == 0;
            // All but the overlapped stage0 calls stay on the calling thread.
            threads &= (e.thread == std::this_thread::get_id()) == !(e.what == "stage0" && !(e.slot == 0 && e.step == 0));
        }
        const std::string n = std::to_string(nfe) + " step(s): ";
        check(chain && t.events().size() == static_cast<size_t>(nfe) * (2 * 4 * 2 + 1),
              n + "stage0(k), hop(k), stage1(k), finalize(k), stage0(k + 1) for each clip, once each");
        check(alone && reported && open == 0 && threads, n + "hop and on_step run alone, on_step after both clips, stage1 on the calling thread");
    }

    // The overlap is real: each side waits until the other one has started, which a sequential schedule never does.
    std::atomic<int> started[2][8][2] = {};
    std::atomic<int> overlaps{0}, lonely{0};
    const auto meet = [&](std::atomic<int>& mine, std::atomic<int>& other) {
        mine = 1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!other && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        ++(other ? overlaps : lonely);
    };
    const auto none = [](int, int) {};
    constexpr int kSteps = 6;
    h3::minimax_h3_denoise_pair_schedule(
        h3::MiniMaxH3Scheduler{kSteps, 12.0f, 3.0f},
        [&](int slot, int step) {
            if (slot == 1) meet(started[1][step][0], started[0][step][1]);                  // with stage1(0, step)
            else if (step > 0) meet(started[0][step][0], started[1][step - 1][1]);          // with stage1(1, step - 1)
        },
        [&](int slot, int step) {
            if (slot == 0) meet(started[0][step][1], started[1][step][0]);
            else if (step + 1 < kSteps) meet(started[1][step][1], started[0][step + 1][0]);
        },
        none, none);
    check(lonely == 0 && overlaps == 2 * (2 * kSteps - 1), "6 steps: 11 of the 12 stage-1 calls overlap a stage 0 of the other clip",
          std::to_string(overlaps.load() / 2) + " pairs met");
}

struct NoThread {
    template <class Fn>
    explicit NoThread(Fn&&) {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "no thread");
    }
    void join() {}
};

void test_failures() {
    std::cout << "Failures\n";
    using std::runtime_error;
    std::atomic<int> done{0};
    const auto slow = [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ++done;
    };
    const std::string worker = error_of([&] { h3::minimax_h3_run_parallel([] { throw runtime_error("worker"); }, slow); });
    const int after_worker = done;
    const std::string caller = error_of([&] { h3::minimax_h3_run_parallel(slow, [] { throw runtime_error("caller"); }); });
    check(worker == "worker" && after_worker == 1 && caller == "caller" && done == 2, "a failure on either thread is rethrown after both are done");
    std::atomic<bool> thrown{false};
    std::atomic<int> both_done{0};
    const std::string first = error_of([&] {
        h3::minimax_h3_run_parallel(
            [&] {
                while (!thrown) std::this_thread::yield();
                both_done.fetch_add(1, std::memory_order_acq_rel);
                throw runtime_error("second");
            },
            [&] {
                thrown = true;
                both_done.fetch_add(1, std::memory_order_acq_rel);
                throw runtime_error("first");
            });
    });
    check((first == "first" || first == "second") && both_done == 2, "of two failures one is rethrown after both threads complete");
    int ran = 0;
    const std::string no_thread = error_of([&] { h3::minimax_h3_run_parallel<NoThread>([&] { ++ran; }, [&] { ++ran; }); });
    check(contains(no_thread, "no thread") && ran == 0, "a thread that does not start is reported, and neither side runs");

    // Whatever call of whatever stage fails: the exception arrives, nothing runs after it returns, and nothing of a later step ran.
    const h3::MiniMaxH3Scheduler scheduler{3, 12.0f, 3.0f};
    bool all = true;
    int cases = 0;
    for (const std::string bad : {"stage0", "hop", "stage1", "finalize", "step"})
        for (int slot = 0; slot < (bad == "step" ? 1 : 2); ++slot)
            for (int step = 0; step < 3; ++step) {
                std::atomic<int> active{0}, latest{0};
                const auto call = [&](const char* what) {
                    return [&, what](int s, int k) {
                        ++active;
                        for (int now = latest; now < k && !latest.compare_exchange_weak(now, k);) {}
                        std::this_thread::yield();
                        --active;
                        if (bad == what && s == slot && k == step) throw runtime_error(bad + " failed");
                    };
                };
                const std::string got = error_of([&] {
                    h3::minimax_h3_denoise_pair_schedule(scheduler, call("stage0"), call("stage1"), call("hop"), call("finalize"), [&](int k, int) {
                        if (bad == "step" && k == step) throw runtime_error("step failed");
                    });
                });
                all &= got == bad + " failed" && active == 0 && latest <= step + 1;
                ++cases;
            }
    check(all, "a failure in any stage, slot and step, or in on_step, ends the schedule with no thread left", std::to_string(cases) + " cases");

    const Model m(3);
    const h3::MiniMaxH3Geometry g{2, 4, 6, 5};
    const Clip a(m, g, 4, 1), b(m, g, 6, 2);
    // Both clips, through the real graph: a bias that is not finite reaches the video or the audio velocity.
    for (const bool video : {true, false}) {
        Model broken(3);
        const std::vector<float> nan(64, video ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity());
        (video ? broken.w.tail.video_b : broken.w.tail.audio_b) = nan.data();
        h3::MiniMaxH3Latents la = a.noise, lb = b.noise;
        const std::string got = error_of([&] { run_pair_cpu(broken, 2, {&a.layout, a.states, &la}, {&b.layout, b.states, &lb}, scheduler); });
        check(contains(got, "step 0 has a velocity that is not finite") && same_bits(la, a.noise) && same_bits(lb, b.noise),
              std::string("a ") + (video ? "video" : "audio") + " velocity that is not finite is refused before it touches the latents");
    }
    h3::MiniMaxH3Latents la = a.noise, lb = b.noise;
    int calls = 0;
    const std::string cancelled = error_of([&] {
        run_pair_cpu(m, 2, {&a.layout, a.states, &la}, {&b.layout, b.states, &lb}, scheduler, nullptr, [&](int step, int) {
            ++calls;
            if (step == 1) throw runtime_error("cancelled");
        });
    });
    check(cancelled == "cancelled" && calls == 2, "on_step can cancel");
    check(!error_of([&] {
               const auto none = [](int, int) {};
               h3::minimax_h3_denoise_pair_schedule(h3::MiniMaxH3Scheduler{0, 12.0f, 3.0f}, none, none, none, none);
           }).empty(),
          "a schedule without steps is refused");
}

void test_arguments() {
    std::cout << "Arguments\n";
    const Model m(5);
    const h3::MiniMaxH3Geometry g{2, 4, 6, 5};
    const Clip a(m, g, 4, 1), b(m, g, 6, 2);
    h3::MiniMaxH3Latents la = a.noise, lb = b.noise;
    h3::MiniMaxH3PipelineLimits limits;
    limits.text_rows = 6;
    limits.video_rows = g.video_rows(m.c);
    limits.audio_rows = g.audio_rows(m.c);
    const h3::MiniMaxH3PairClip ca{&a.layout, a.states, &la}, cb{&b.layout, b.states, &lb};
    const auto refused = [&](const h3::MiniMaxH3PairClip& x, const h3::MiniMaxH3PairClip& y, const h3::MiniMaxH3PipelineLimits& l, const char* why) {
        return contains(error_of([&] { h3::check_minimax_h3_pair(m.c, l, x, y); }), why);
    };
    check(error_of([&] { h3::check_minimax_h3_pair(m.c, limits, ca, cb); }).empty(), "a good pair is accepted");
    check(refused({nullptr, a.states, &la}, cb, limits, "lacks") && refused(ca, {&b.layout, b.states, nullptr}, limits, "lacks") &&
              refused({}, {}, limits, "lacks"),
          "a missing layout or latents is refused");
    check(refused(ca, {&b.layout, b.states, &la}, limits, "overlap"), "both clips on the same latents are refused");
    check(refused({&a.layout, b.states, &la}, cb, limits, "text states") && refused(ca, {&b.layout, {}, &lb}, limits, "text states"),
          "text states of another length are refused");
    h3::MiniMaxH3Latents cut = b.noise;
    cut.audio.pop_back();
    check(refused(ca, {&b.layout, b.states, &cut}, limits, "do not match the layout"), "latents of another size are refused");
    bool over = true;
    for (int h3::MiniMaxH3PipelineLimits::*field :
         {&h3::MiniMaxH3PipelineLimits::text_rows, &h3::MiniMaxH3PipelineLimits::video_rows, &h3::MiniMaxH3PipelineLimits::audio_rows}) {
        h3::MiniMaxH3PipelineLimits small = limits;
        --(small.*field);
        over &= refused(ca, cb, small, "limits");
    }
    check(over, "a clip over any limit is refused");
    h3::MiniMaxH3PackedLayout bad = b.layout;
    std::swap(bad.video_indices[0], bad.text_indices[0]);
    check(refused(ca, {&bad, b.states, &lb}, limits, "bad row index"), "a layout with wrong indices is refused");

    // Each field alone makes two layouts different.
    bool differ = h3::minimax_h3_same_layout(a.layout, a.layout);
    for (int field = 0; field < 6; ++field) {
        h3::MiniMaxH3PackedLayout x = a.layout;
        if (field == 0) ++x.tokens;
        if (field == 1) ++x.token_tags.back();
        if (field == 2) x.position_ids.back() += 1.0;
        if (field == 3) std::swap(x.video_indices[0], x.video_indices[1]);
        if (field == 4) std::swap(x.audio_indices[0], x.audio_indices[1]);
        if (field == 5) std::swap(x.text_indices[0], x.text_indices[1]);
        differ &= !h3::minimax_h3_same_layout(a.layout, x) && !h3::minimax_h3_same_layout(x, a.layout);
    }
    check(differ, "layouts are equal only when every field is");
}

} // namespace

int main() {
    std::cout << "MiniMax-H3 duet ping-pong CPU gate (Wave-62, host-only)\n";
    try {
        test_exact();
        test_order();
        test_failures();
        test_arguments();
    } catch (const std::exception& e) {
        std::cout << "  FAIL  unexpected exception: " << e.what() << '\n';
        ++g_failures;
    }
    std::cout << "\nSUMMARY: checks=" << g_checks << " fail=" << g_failures << (g_failures ? " -> FAIL" : " -> PASS") << '\n';
    return g_failures ? 1 : 0;
}
