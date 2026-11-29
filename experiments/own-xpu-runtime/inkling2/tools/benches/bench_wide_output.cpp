// bench_wide_output: standalone Tier-1 screen for the real Q6_K output projection (201,024 x 2,304).
// Production incumbent: engine.hpp mm() -- gemv_v Tune{2,2,false,8,true} in an 8-token block plus remainder for
// 9..15 tokens, dense_gather + dense_t DenseT<1> (R=1, sgw=1) for 16..32. Candidates share the same planar K_Q6_KP
// weight: DenseT<1/2/4> at every size and DenseT2<1/2/4> at 17..32. No Q6_KU copy or second weight layout.
//
// Exactness reads every raw FP32 logit (before softcap) and compares bits, leading/trailing red zones, and all padded
// token rows. Both destination allocations are refilled with distinct quiet-NaN words before every exact or timed run.
// FNV-1a/64 digests cover exactly ntok * 201,024 logits in token-major byte order for the FMA / INK_NO_FMA cross-build.
// Timing is unprofiled wall time in ABBA/BAAB blocks: isolated projection chain, then the same chain followed by a
// checksummed 16 MiB all-subgroup read. Four follower buffers rotate globally across arms and iterations.
//
//   scripts/build.sh bench_wide_output /tmp/bench_wide_output
//   INK_PROF=0 /tmp/bench_wide_output <model.gguf> <card>       (BENCH_ROUNDS=4, BENCH_ITERS=3)
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_wide_output /tmp/bench_wide_output_nofma
//   bench_wide_output --mode                                    (no model or device opened)
#include "../../src/tok_tiles.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
constexpr int ROWS = 201024, COLS = 2304, BMAX = 32;
constexpr size_t GUARD = 64;
constexpr size_t YWORDS = (size_t)BMAX * ROWS;
constexpr size_t YRAW = YWORDS + 2 * GUARD;
constexpr uint32_t P_REF = 0x7fc000a5u, P_ARM = 0x7fc0015au; // distinct quiet NaNs, including every guard word
constexpr int BS[] = {9, 15, 16, 17, 31, 32};

std::vector<std::string> async_errors;
void on_async(sycl::exception_list el) {
    for (const std::exception_ptr &e : el) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception &x) {
            async_errors.emplace_back(x.what());
        } catch (...) {
            async_errors.emplace_back("(not a std::exception)");
        }
    }
}
void async_check() {
    if (async_errors.empty()) return;
    const std::string m = "SYCL asynchronous error (" + std::to_string(async_errors.size()) + " recorded), first: " + async_errors.front();
    async_errors.clear();
    throw std::runtime_error(m);
}
void drain(sycl::queue &q) { q.wait_and_throw(); async_check(); }
void drain(sycl::event e) { e.wait_and_throw(); async_check(); }
template <class T> void get_w(sycl::queue &q, T *dst, const T *src, size_t n) { drain(q.memcpy(dst, src, n * sizeof(T))); }

void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("bench_wide_output: " + what);
}
int envi(const char *name, int def) {
    const char *s = std::getenv(name);
    if (!s || !*s) return def;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    need(end && *end == 0 && v >= 1 && v <= 1000, std::string(name) + " must be an integer in 1..1000");
    return (int)v;
}
double median(std::vector<double> v) {
    need(!v.empty(), "median of no samples");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
uint64_t fnv1a64(const uint32_t *words, size_t n) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(words);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n * sizeof(uint32_t); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// family is explicit for the incumbent so the digest labels identify the production path at each size.
enum class Family { GEMV, DENSE, DENSE2 };
struct Arm { std::string name; Family family; int R; };
Arm incumbent(int B) {
    return B < 16 ? Arm{"incumbent-gemv_v", Family::GEMV, 0} : Arm{"incumbent-DenseT1", Family::DENSE, 1};
}
std::vector<Arm> candidates(int B) {
    std::vector<Arm> v;
    for (int R : {1, 2, 4}) v.push_back({"DenseT" + std::to_string(R), Family::DENSE, R});
    if (B >= 17)
        for (int R : {1, 2, 4}) v.push_back({"DenseT2-" + std::to_string(R), Family::DENSE2, R});
    return v;
}

void launch_arm(Device &d, const WView &w, int B, const float *x, float *Xd, float *y, const Arm &a) {
    if (a.family == Family::GEMV) {
        need(B >= 9 && B < 16, "gemv_v incumbent requested outside 9..15 tokens");
        // engine.hpp tune_m(K_Q6_KP), nfull/rem and x/y offsets, in the same launch order as mm().
        Tune tm{2, 2, false, 8, true};
        const int nfull = B / tm.mr * tm.mr;
        if (nfull) gemv_v(d.q, w, x, COLS, y, ROWS, nfull, tm);
        const int rem = B - nfull;
        if (rem) {
            Tune tr = tm;
            tr.mr = rem;
            gemv_v(d.q, w, x + (size_t)nfull * COLS, COLS, y + (size_t)nfull * ROWS, ROWS, rem, tr);
        }
        return;
    }
    dense_gather(d.q, x, COLS, B, COLS, Xd);
    dense_t(d.q, w, B, Xd, y, ROWS, DTune{a.R, 1, a.family == Family::DENSE2});
}

void poison(Device &d, float *raw, uint32_t word) {
    // queue::fill count is in uint32_t words, not bytes; the whole allocation includes both red zones and padding.
    drain(d.q.fill(static_cast<void *>(raw), word, YRAW));
}
void run_read(Device &d, const WView &w, int B, const float *x, float *Xd, float *raw, float *y,
              const Arm &a, uint32_t p, std::vector<uint32_t> &h) {
    poison(d, raw, p);
    launch_arm(d, w, B, x, Xd, y, a);
    drain(d.q);
    get_w(d.q, h.data(), reinterpret_cast<const uint32_t *>(raw), YRAW);
}
struct Comparison {
    size_t diff = 0, ref_poison = 0, arm_poison = 0, first = SIZE_MAX;
    uint32_t want = 0, got = 0;
    size_t faults() const { return diff + ref_poison + arm_poison; }
};
Comparison compare_raw(const std::vector<uint32_t> &ref, const std::vector<uint32_t> &arm, int B) {
    need(ref.size() == YRAW && arm.size() == YRAW, "internal comparison size");
    const size_t live = (size_t)B * ROWS;
    Comparison c;
    for (size_t i = 0; i < YRAW; ++i) {
        const bool is_live = i >= GUARD && i < GUARD + live;
        const uint32_t a = ref[i], b = arm[i];
        bool bad = false;
        if (is_live) {
            if (a != b) { ++c.diff; bad = true; }
        } else {
            if (a != P_REF) { ++c.ref_poison; bad = true; }
            if (b != P_ARM) { ++c.arm_poison; bad = true; }
        }
        if (bad && c.first == SIZE_MAX) { c.first = i; c.want = a; c.got = b; }
    }
    return c;
}
void print_first_fault(int B, const Comparison &c) {
    if (c.first == SIZE_MAX) return;
    if (c.first >= GUARD && c.first < GUARD + (size_t)B * ROWS) {
        const size_t j = c.first - GUARD;
        std::printf("    first DIFF token=%zu row=%zu ref=%08x arm=%08x\n", j / ROWS, j % ROWS, c.want, c.got);
    } else {
        std::printf("    first poison fault raw_word=%zu ref=%08x arm=%08x\n", c.first, c.want, c.got);
    }
}

// The lab's plain 16 MiB read: each of 16,384 subgroups reads 1,024 bytes and writes a checksum.
struct Follower {
    static constexpr size_t FN = (size_t)4 << 20; // uint32_t words = 16 MiB
    static constexpr size_t NSG = FN / 256;
    Device &d;
    std::array<uint32_t *, 4> buf{};
    uint32_t *out = nullptr;
    uint64_t serial = 0;
    explicit Follower(Device &dev) : d(dev) {
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = d.alloc<uint32_t>(FN);
            drain(d.q.memset(buf[i], (int)(i + 1), FN * sizeof(uint32_t)));
        }
        out = d.alloc<uint32_t>(NSG);
        verify();
    }
    sycl::event one(int i) {
        const uint32_t *src = buf[i & 3];
        uint32_t *const dst = out;
        return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)),
                                [src, dst](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
            uint32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += src[base + k * 16 + sg.get_local_id()[0]];
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
            if (sg.leader()) dst[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
        });
    }
    sycl::event run() { return one((int)(serial++ & 3)); }
    void verify() {
        std::vector<uint32_t> h(NSG);
        for (int i = 0; i < 4; ++i) {
            drain(d.q.memset(out, 0, NSG * sizeof(uint32_t)));
            drain(one(i));
            get_w(d.q, h.data(), out, NSG);
            const uint32_t expected = (uint32_t)(i + 1) * 0x01010101u * 256u;
            const size_t bad = (size_t)std::count_if(h.begin(), h.end(), [&](uint32_t v) { return v != expected; });
            need(bad == 0, "16 MiB follower checksum, buffer " + std::to_string(i) + ": " + std::to_string(bad) + " bad subgroups");
        }
        std::printf("FOLLOWER 16 MiB x 4 buffers: %zu/%zu subgroup checksums exact per buffer\n", NSG, NSG);
    }
};
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) {
        std::printf("bench_wide_output build: %s\n", BUILD_MODE);
        return 0;
    }
    if (argc != 3) {
        std::fprintf(stderr, "usage: bench_wide_output <model.gguf> <card> | --mode\n");
        return 2;
    }
    try {
        need(!std::getenv("INK_PROF") || !std::atoi(std::getenv("INK_PROF")), "timing is unprofiled; set INK_PROF=0");
        const int rounds = envi("BENCH_ROUNDS", 4), iters = envi("BENCH_ITERS", 3);
        need(rounds >= 2 && rounds % 2 == 0, "BENCH_ROUNDS must be even and at least 2 for ABBA/BAAB");

        // Validate the complete tensor metadata before opening a card.
        GGUF gf(argv[1]);
        const Tensor *t = gf.find("output.weight");
        need(t != nullptr, "GGUF has no output.weight");
        need(t->n_dims == 2 && t->ne.size() == 4 && t->ne[0] == COLS && t->ne[1] == ROWS && t->ne[2] == 1 && t->ne[3] == 1 &&
                 t->rows() == ROWS,
             "output.weight must have shape [2304,201024,1,1]");
        need(t->type == G_Q6_K, "output.weight must be Q6_K, got " + std::string(type_name(t->type)));
        need(t->row_bytes() == 1890 && t->bytes == (uint64_t)ROWS * t->row_bytes(), "output.weight Q6_K byte shape");
        need(planar_kind(*t) == K_Q6_KP, "output.weight does not select K_Q6_KP");
        const size_t prb = planar_stride(*t);
        need(prb == pl::Q6_KP::stride(t->row_bytes()) && prb == 1904, "unexpected K_Q6_KP row stride");

        Device d(std::atoi(argv[2]));
        // Same context/device and in-order semantics as Device, but with an explicit asynchronous error handler.
        d.q = sycl::queue(d.ctx, d.dev, on_async, sycl::property_list{sycl::property::queue::in_order{}});
        uint8_t *file = d.alloc<uint8_t>(t->bytes);
        Weights weights;
        weights.fetch(d, gf, *t, file);
        drain(d.q);
        uint8_t *planar = d.alloc<uint8_t>(prb * (size_t)ROWS);
        drain(planar_repack(d.q, *t, file, planar)); // the engine's Q6_K -> K_Q6_KP repack, including padded stride
        d.release(file);                            // no benchmark arm reads the file-layout copy after repack
        const WView w{t, planar, prb, K_Q6_KP};
        std::printf("MODEL output.weight: %d rows x %d cols, %s, file_rb=%zu planar_rb=%zu, planar=%.3f MiB, build=%s\n",
                    ROWS, COLS, type_name(t->type), t->row_bytes(), prb, prb * (double)ROWS / 1048576.0, BUILD_MODE);

        // Exact-power-of-two scaling makes the host-generated input bits independent of the two build modes.
        std::vector<float> hx((size_t)BMAX * COLS);
        uint32_t rng = 0x6d2b79f5u;
        for (float &v : hx) {
            rng = rng * 1664525u + 1013904223u;
            v = (float)(int)((rng >> 16) & 1023u) - 512.0f;
            v *= 1.0f / 256.0f;
        }
        float *x = d.alloc<float>(hx.size());
        drain(d.q.memcpy(x, hx.data(), hx.size() * sizeof(float)));
        float *Xd = d.alloc<float>((size_t)2 * COLS * 16);
        float *yr0 = d.alloc<float>(YRAW), *yr1 = d.alloc<float>(YRAW);
        float *y0 = yr0 + GUARD, *y1 = yr1 + GUARD;

        // A. Every candidate, every raw logit, all padded rows and both red zones. One reference run per size.
        size_t exact_faults = 0;
        std::vector<uint32_t> hr(YRAW), ha(YRAW);
        for (int B : BS) {
            const Arm ref = incumbent(B);
            run_read(d, w, B, x, Xd, yr0, y0, ref, P_REF, hr);
            std::printf("DIGEST ntok=%d arm=%s fnv1a64=%016llx\n", B, ref.name.c_str(),
                        (unsigned long long)fnv1a64(hr.data() + GUARD, (size_t)B * ROWS));
            for (const Arm &a : candidates(B)) {
                run_read(d, w, B, x, Xd, yr1, y1, a, P_ARM, ha);
                std::printf("DIGEST ntok=%d arm=%s fnv1a64=%016llx\n", B, a.name.c_str(),
                            (unsigned long long)fnv1a64(ha.data() + GUARD, (size_t)B * ROWS));
                const Comparison c = compare_raw(hr, ha, B);
                exact_faults += c.faults();
                std::printf("EXACT ntok=%d arm=%s diff=%zu ref_poison=%zu arm_poison=%zu result=%s\n", B, a.name.c_str(),
                            c.diff, c.ref_poison, c.arm_poison, c.faults() ? "FAIL" : "PASS");
                print_first_fault(B, c);
            }
        }
        if (exact_faults) {
            std::printf("RESULT EXACTNESS FAIL: %zu differing words or poison faults\n", exact_faults);
            return 1;
        }
        std::printf("RESULT EXACTNESS PASS: all ntok x arms, raw logits, padded rows, and red zones\n");

        // B. Fresh destination poison is outside each measured interval; launch chain (+ follower) and throwing drain
        // are inside it. Each sample averages `iters` individually poisoned, individually drained runs.
        Follower follower(d);
        auto measure = [&](const Arm &a, int B, bool with_follower, float *raw, float *y, uint32_t p) {
            double seconds = 0.0;
            for (int i = 0; i < iters; ++i) {
                poison(d, raw, p);
                const double t0 = now_s();
                launch_arm(d, w, B, x, Xd, y, a);
                if (with_follower) follower.run();
                drain(d.q);
                seconds += now_s() - t0;
            }
            return seconds / iters * 1e3; // ms per complete chain
        };
        std::printf("SPEED protocol: %d ABBA/BAAB rounds x %d runs per arm sample; isolated and +16 MiB follower; ms/chain\n",
                    rounds, iters);
        for (int B : BS) {
            const Arm ref = incumbent(B);
            for (const Arm &a : candidates(B)) {
                for (int mode = 0; mode < 2; ++mode) {
                    const bool full = mode != 0;
                    std::vector<double> rt, at, gains;
                    int wins = 0;
                    for (int r = 0; r < rounds; ++r) {
                        double rs[2], as[2];
                        if (!(r & 1)) { // A B B A
                            rs[0] = measure(ref, B, full, yr0, y0, P_REF);
                            as[0] = measure(a, B, full, yr1, y1, P_ARM);
                            as[1] = measure(a, B, full, yr1, y1, P_ARM);
                            rs[1] = measure(ref, B, full, yr0, y0, P_REF);
                        } else { // B A A B
                            as[0] = measure(a, B, full, yr1, y1, P_ARM);
                            rs[0] = measure(ref, B, full, yr0, y0, P_REF);
                            rs[1] = measure(ref, B, full, yr0, y0, P_REF);
                            as[1] = measure(a, B, full, yr1, y1, P_ARM);
                        }
                        const double rm = 0.5 * (rs[0] + rs[1]), am = 0.5 * (as[0] + as[1]);
                        rt.push_back(rm); at.push_back(am); gains.push_back(rm - am);
                        wins += am < rm;
                    }
                    const double rm = median(rt), am = median(at), gain = median(gains);
                    std::printf(
                        "SPEED ntok=%d arm=%s chain=%s ref=%s ref_min=%.4f ref_med=%.4f arm_min=%.4f arm_med=%.4f "
                        "paired_gain=%+.4f ms (%+.2f%%) wins=%d/%d\n",
                        B, a.name.c_str(), full ? "follower16MiB" : "isolated", ref.name.c_str(),
                        *std::min_element(rt.begin(), rt.end()), rm, *std::min_element(at.begin(), at.end()), am, gain,
                        100.0 * gain / rm, wins, rounds);
                }
            }
        }
        follower.verify();
        drain(d.q);
        std::printf("RESULT SPEED SCREEN COMPLETE: exact outputs; no speed threshold applied\n");
        return 0;
    } catch (const sycl::exception &e) {
        std::fprintf(stderr, "bench_wide_output: SYCL: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_wide_output: %s\n", e.what());
        return 1;
    }
}
