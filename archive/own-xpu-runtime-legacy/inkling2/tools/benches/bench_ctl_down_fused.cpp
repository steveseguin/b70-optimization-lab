// bench_ctl_down_fused: standalone Tier-1 qualification for fused 1-row ctl_norm + loop_down (src/ctl_down_fused.hpp)
// on the 12 physical loop layers of Inkling-2 (24 core applications/step = 24 x 3-mod Attn + 24 x 1-mod MLP = 48
// control invocations/step, certified K_F32H).
//
// Strict exit-2 admission BEFORE opening GGUF or constructing Device:
//   - Requires <Inkling-2-Mini-UD-IQ4_XS.gguf> and card 0 ONLY (argc == 3; --mode exits 0 without opening anything)
//   - Rejects --synthetic, BENCH_PROF != 0, INK_PROF != 0, card != 0, ZE_AFFINITY_MASK (other than unset/"0"),
//     ONEAPI_DEVICE_SELECTOR (other than unset/"level_zero:0"), BENCH_ROUNDS < 8 or odd.
//   - All GGUF open/parse/descriptor/read/certification/joint-kind checks run inside a pre-Device admission boundary
//     returning exit 2 on any non-qualifying model or mixed gain/forget kind.
//
// Exit codes:
//   0 = bit-exact + at least one arm passes Tier-1 (gain - |A/A| >= 12 us/plain step and >= 3/4 wins on BOTH isolated
//       and follower/chain, evaluated per-RWG without displacing passing RWGs)
//   1 = exactness mismatch, guard/poison fault, or runtime/SYCL error
//   2 = non-qualifying CLI/env/GGUF/certification/joint-kind admission failure
//   3 = bit-exact, but Tier-1 KILL (no arm clears the speed gate)
//
//   scripts/build.sh bench_ctl_down_fused /tmp/bench_ctl_down_fused
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_ctl_down_fused /tmp/bench_ctl_down_fused_nofma
//   /tmp/bench_ctl_down_fused <Inkling-2-Mini-UD-IQ4_XS.gguf> 0
#include "../../src/ctl_down_fused.hpp"
#include "../../src/model.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ink;

namespace {

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

constexpr int N_LOOP_PHYS = 12;
constexpr int N_LOOP_APPS = 24;   // passes 1 and 2 over the 12 physical loop layers
constexpr int N_MODS = 4;         // 0=attn, 1=k, 2=v, 3=mlp
constexpr int E = cdf::E;         // 2304
constexpr int COLS = cdf::COLS;   // 4608
constexpr int ROWS = cdf::ROWS;   // 64
constexpr float EPS = cdf::DEFAULT_EPS;
constexpr size_t GUARD = 64;
constexpr uint32_t P_REF = 0x7fc000a5u;
constexpr uint32_t P_ARM = 0x7fc0015au;
constexpr double TIER1_MIN_GAIN_US = 12.0;
constexpr int RWGS[3] = {2, 4, 8};

struct AdmitError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::vector<std::string> async_errors;
void on_async(sycl::exception_list el) {
    for (const std::exception_ptr &e : el) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception &x) {
            async_errors.emplace_back(x.what());
        } catch (...) {
            async_errors.emplace_back("(non-std exception)");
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
    if (!ok) throw std::runtime_error("bench_ctl_down_fused: " + what);
}
void admit(bool ok, const std::string &what) {
    if (!ok) throw AdmitError("bench_ctl_down_fused: non-qualifying: " + what);
}

bool parse_strict_long(const char *s, long &out) {
    if (!s || !*s) return false;
    char *end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    out = v;
    return true;
}

int parse_env_int(const char *name, int def, int lo, int hi) {
    const char *s = std::getenv(name);
    if (!s) return def;
    long v = 0;
    admit(parse_strict_long(s, v) && v >= lo && v <= hi,
          std::string(name) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got '" + s + "'");
    return static_cast<int>(v);
}

double median(std::vector<double> v) {
    need(!v.empty(), "median of empty samples");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

uint64_t fnv1a64_init() { return 14695981039346656037ull; }
uint64_t fnv1a64_add(uint64_t h, const uint32_t *words, size_t n) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(words);
    for (size_t i = 0; i < n * sizeof(uint32_t); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

float fb(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::string mode_tag(int mode_idx) {
    if (mode_idx < 0) return "inc";
    return "rwg" + std::to_string(RWGS[mode_idx]);
}

std::string chain_label(int attn_mode, int mlp_mode) {
    return "chain48_a" + mode_tag(attn_mode) + "_m" + mode_tag(mlp_mode);
}

// 16 MiB plain L2 follower across 4 rotating buffers (verified before and after speed trials).
struct Follower {
    static constexpr size_t FN = (size_t)4 << 20; // 16 MiB of uint32_t words
    static constexpr size_t NSG = FN / 256;
    Device &d;
    std::array<uint32_t *, 4> buf{};
    uint32_t *out = nullptr;
    uint64_t serial = 0;

    explicit Follower(Device &dev) : d(dev) {
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = d.alloc<uint32_t>(FN);
            drain(d.q.memset(buf[i], static_cast<int>(i + 1), FN * sizeof(uint32_t)));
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

    sycl::event run() { return one(static_cast<int>(serial++ & 3)); }

    void verify() {
        std::vector<uint32_t> h(NSG);
        for (int i = 0; i < 4; ++i) {
            drain(d.q.memset(out, 0, NSG * sizeof(uint32_t)));
            drain(one(i));
            get_w(d.q, h.data(), out, NSG);
            const uint32_t expected = static_cast<uint32_t>(i + 1) * 0x01010101u * 256u;
            const size_t bad = static_cast<size_t>(std::count_if(h.begin(), h.end(), [&](uint32_t v) { return v != expected; }));
            need(bad == 0, "follower checksum failed on buffer " + std::to_string(i) + ": " + std::to_string(bad) + " bad SGs");
        }
        std::printf("FOLLOWER 16 MiB x 4 buffers: %zu/%zu subgroup checksums exact per buffer\n", NSG, NSG);
    }
};

struct LoopLayerWeights {
    int phys = 0;
    WView down[N_MODS];
    WView gain[N_MODS];
    WView forget[N_MODS];
};

struct AppDesc {
    int il = 0;
    int loop_idx = 0; // 0..11
    bool swa = false;
};

struct GuardedBuf {
    float *raw = nullptr;
    float *live = nullptr;
    size_t live_n = 0;
    size_t raw_n = 0;

    void init(Device &d, size_t n) {
        live_n = n;
        raw_n = n + 2 * GUARD;
        raw = d.alloc<float>(raw_n);
        live = raw + GUARD;
    }
    void poison(sycl::queue &q, uint32_t word) const {
        drain(q.fill(static_cast<void *>(raw), word, raw_n));
    }
};

struct CmpResult {
    size_t diff = 0;
    size_t ref_guard = 0;
    size_t arm_guard = 0;
    size_t first_idx = SIZE_MAX;
    uint32_t want = 0, got = 0;
    size_t faults() const { return diff + ref_guard + arm_guard; }
};

CmpResult compare_guarded(const std::vector<uint32_t> &ref, const std::vector<uint32_t> &arm, size_t live_n) {
    need(ref.size() == live_n + 2 * GUARD && arm.size() == live_n + 2 * GUARD, "guarded compare size mismatch");
    CmpResult r{};
    for (size_t i = 0; i < ref.size(); ++i) {
        const bool is_live = i >= GUARD && i < GUARD + live_n;
        bool bad = false;
        if (is_live) {
            if (ref[i] != arm[i]) { ++r.diff; bad = true; }
        } else {
            if (ref[i] != P_REF) { ++r.ref_guard; bad = true; }
            if (arm[i] != P_ARM) { ++r.arm_guard; bad = true; }
        }
        if (bad && r.first_idx == SIZE_MAX) {
            r.first_idx = i;
            r.want = ref[i];
            r.got = arm[i];
        }
    }
    return r;
}

struct SpeedSummary {
    double ref_med_us = 0.0;
    double arm_med_us = 0.0;
    double gain_med_us = 0.0;
    double ref_min_us = 0.0;
    double arm_min_us = 0.0;
    int wins = 0;
    int rounds = 0;
};

template <class FnA, class FnB>
SpeedSummary run_abba_baab(int rounds, FnA &&measure_a, FnB &&measure_b) {
    std::vector<double> ta, tb, gains;
    ta.reserve(rounds);
    tb.reserve(rounds);
    gains.reserve(rounds);
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        double a0 = 0.0, a1 = 0.0, b0 = 0.0, b1 = 0.0;
        if ((r & 1) == 0) { // A B B A
            a0 = measure_a();
            b0 = measure_b();
            b1 = measure_b();
            a1 = measure_a();
        } else { // B A A B
            b0 = measure_b();
            a0 = measure_a();
            a1 = measure_a();
            b1 = measure_b();
        }
        const double am = 0.5 * (a0 + a1);
        const double bm = 0.5 * (b0 + b1);
        ta.push_back(am);
        tb.push_back(bm);
        gains.push_back(am - bm);
        if (bm < am) ++wins;
    }
    SpeedSummary s{};
    s.ref_med_us = median(ta);
    s.arm_med_us = median(tb);
    s.gain_med_us = median(gains);
    s.ref_min_us = *std::min_element(ta.begin(), ta.end());
    s.arm_min_us = *std::min_element(tb.begin(), tb.end());
    s.wins = wins;
    s.rounds = rounds;
    return s;
}

void fill_real_inputs(std::vector<float> &buf, uint32_t seed) {
    // Power-of-two scaling ensures identical FP32 input bits across fma and INK_NO_FMA builds.
    uint32_t rng = seed;
    for (float &v : buf) {
        rng = rng * 1664525u + 1013904223u;
        const int s = static_cast<int>((rng >> 16) & 1023u) - 512;
        v = static_cast<float>(s) * (1.0f / 256.0f);
    }
}

void fill_edge_inputs(std::vector<float> &buf, int variant) {
    const size_t n = buf.size();
    switch (variant % 8) {
    case 0: // all +0.0f
        std::fill(buf.begin(), buf.end(), 0.0f);
        break;
    case 1: // all -0.0f
        std::fill(buf.begin(), buf.end(), -0.0f);
        break;
    case 2: // mixed +-0.0f and tiny subnormals
        for (size_t i = 0; i < n; ++i) {
            if ((i & 3u) == 0) buf[i] = 0.0f;
            else if ((i & 3u) == 1) buf[i] = -0.0f;
            else if ((i & 3u) == 2) buf[i] = std::ldexp(1.0f, -140);
            else buf[i] = -std::ldexp(1.0f, -149);
        }
        break;
    case 3: // massive cancellation + FMA vs non-FMA witness values
        for (size_t i = 0; i < n; ++i) {
            if ((i % 4) == 0) buf[i] = std::ldexp(1.0f, 40);
            else if ((i % 4) == 1) buf[i] = -std::ldexp(1.0f, 40);
            else if ((i % 4) == 2) buf[i] = 1.0f + std::ldexp(1.0f, -23);
            else buf[i] = -(1.0f - std::ldexp(1.0f, -23));
        }
        break;
    case 4: // +Inf / -Inf mixed with normal values
        fill_real_inputs(buf, 0x13579bdfu + static_cast<uint32_t>(variant));
        buf[0] = std::numeric_limits<float>::infinity();
        buf[257] = -std::numeric_limits<float>::infinity();
        buf[E - 1] = -0.0f;
        break;
    case 5: // default quiet NaN and distinct NaN payloads
        fill_real_inputs(buf, 0x2468ace0u + static_cast<uint32_t>(variant));
        buf[7] = fb(0x7fc00000u);
        buf[263] = fb(0x7fc12345u);
        buf[519] = fb(0x7fd54321u);
        buf[1024] = fb(0xffc0cafeu);
        break;
    case 6: // single-lane signaling NaN payload + subnormal cancellation
        for (size_t i = 0; i < n; ++i) buf[i] = ((i & 1u) ? 1.0f : -1.0f) * std::ldexp(1.0f, -135);
        buf[13] = fb(0x7fa01234u);
        break;
    default: // large-magnitude mixed with subnormals
        for (size_t i = 0; i < n; ++i) {
            buf[i] = (i % 17 == 0) ? std::ldexp(1.0f, 55) : ((i % 17 == 1) ? -std::ldexp(1.0f, 55) : std::ldexp(1.0f, -126));
        }
        break;
    }
}

void check_admission_before_io(int argc, char **argv, int &rounds_out, int &iters_out) {
    for (int i = 1; i < argc; ++i) {
        admit(std::strcmp(argv[i], "--synthetic") != 0, "--synthetic is forbidden");
    }
    admit(argc == 3, "usage: bench_ctl_down_fused <Inkling-2-Mini-UD-IQ4_XS.gguf> 0 | --mode");

    long card = -1;
    admit(parse_strict_long(argv[2], card) && card == 0, std::string("card must be 0, got '") + argv[2] + "'");

    if (const char *bp = std::getenv("BENCH_PROF")) {
        admit(std::strcmp(bp, "0") == 0, std::string("BENCH_PROF must be unset or 0, got '") + bp + "'");
    }
    if (const char *ip = std::getenv("INK_PROF")) {
        admit(std::strcmp(ip, "0") == 0, std::string("INK_PROF must be unset or 0, got '") + ip + "'");
    }
    if (const char *ze = std::getenv("ZE_AFFINITY_MASK")) {
        admit(std::strcmp(ze, "0") == 0, std::string("ZE_AFFINITY_MASK must be unset or 0, got '") + ze + "'");
    }
    if (const char *ods = std::getenv("ONEAPI_DEVICE_SELECTOR")) {
        admit(std::strcmp(ods, "level_zero:0") == 0,
              std::string("ONEAPI_DEVICE_SELECTOR must be unset or level_zero:0, got '") + ods + "'");
    }

    const int rounds = parse_env_int("BENCH_ROUNDS", 8, 8, 1000);
    admit((rounds % 2) == 0, "BENCH_ROUNDS must be even and >= 8, got " + std::to_string(rounds));
    const int iters = parse_env_int("BENCH_ITERS", 4, 1, 1000);
    rounds_out = rounds;
    iters_out = iters;
}

// Pre-scan the GGUF v3 header KV table BEFORE constructing ink::GGUF so malformed files (invalid magic/version,
// truncated KV entries, unknown value types, or general.alignment == 0) are rejected cleanly with exit 2 and can
// never trigger division-by-zero in gguf.hpp:206.
void prescan_gguf_header_kv(const char *path) {
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } g;
    g.fd = ::open(path, O_RDONLY);
    admit(g.fd >= 0, std::string("cannot open GGUF: ") + path);
    const off_t end_off = ::lseek(g.fd, 0, SEEK_END);
    admit(end_off >= 24, std::string("GGUF file too small or unreadable: ") + path);
    const uint64_t fsize = static_cast<uint64_t>(end_off);

    std::vector<uint8_t> buf(65536);
    uint64_t pos = 0;
    size_t bpos = 0, blen = 0;

    auto read_raw = [&](void *dst, size_t n) {
        admit(n <= fsize - pos, "truncated GGUF header");
        uint8_t *out = static_cast<uint8_t *>(dst);
        size_t rem = n;
        while (rem > 0) {
            if (bpos == blen) {
                const size_t want = static_cast<size_t>(std::min<uint64_t>(buf.size(), fsize - pos));
                const ssize_t got = ::pread(g.fd, buf.data(), want, static_cast<off_t>(pos));
                admit(got > 0, "GGUF header read failed");
                bpos = 0;
                blen = static_cast<size_t>(got);
            }
            const size_t take = std::min(rem, blen - bpos);
            std::memcpy(out, buf.data() + bpos, take);
            out += take;
            bpos += take;
            pos += take;
            rem -= take;
        }
    };
    auto skip_raw = [&](uint64_t n) {
        admit(n <= fsize - pos, "truncated GGUF header");
        const size_t avail = blen - bpos;
        if (n <= avail) {
            bpos += static_cast<size_t>(n);
            pos += n;
        } else {
            pos += n;
            bpos = 0;
            blen = 0;
        }
    };
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; read_raw(&v, 4); return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; read_raw(&v, 8); return v; };

    auto scalar_bytes = [](uint32_t t) -> uint64_t {
        switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    };
    auto rd_int_val = [&](uint32_t t) -> int64_t {
        switch (t) {
        case 0: { uint8_t v = 0; read_raw(&v, 1); return static_cast<int64_t>(v); }
        case 1: { int8_t v = 0; read_raw(&v, 1); return static_cast<int64_t>(v); }
        case 2: { uint16_t v = 0; read_raw(&v, 2); return static_cast<int64_t>(v); }
        case 3: { int16_t v = 0; read_raw(&v, 2); return static_cast<int64_t>(v); }
        case 4: { uint32_t v = 0; read_raw(&v, 4); return static_cast<int64_t>(v); }
        case 5: { int32_t v = 0; read_raw(&v, 4); return static_cast<int64_t>(v); }
        case 10: { uint64_t v = 0; read_raw(&v, 8); return static_cast<int64_t>(v); }
        case 11: { int64_t v = 0; read_raw(&v, 8); return v; }
        default: admit(false, "non-integer type for general.alignment"); return 0;
        }
    };

    char magic[4] = {};
    read_raw(magic, 4);
    admit(std::memcmp(magic, "GGUF", 4) == 0, "bad GGUF magic");
    const uint32_t ver = rd_u32();
    admit(ver == 3, "unsupported GGUF version (need 3)");
    (void)rd_u64(); // n_tensors
    const uint64_t n_kv = rd_u64();
    admit(n_kv <= (fsize - pos) / 12, "GGUF n_kv exceeds file size");

    for (uint64_t k = 0; k < n_kv; ++k) {
        const uint64_t klen = rd_u64();
        admit(klen <= fsize - pos, "truncated GGUF KV key");
        bool is_align = false;
        if (klen == 17) {
            char kbuf[17];
            read_raw(kbuf, 17);
            is_align = (std::memcmp(kbuf, "general.alignment", 17) == 0);
        } else {
            skip_raw(klen);
        }
        const uint32_t vt = rd_u32();
        if (is_align) {
            const int64_t av = rd_int_val(vt);
            const uint32_t al = static_cast<uint32_t>(av);
            admit(av > 0 && static_cast<uint64_t>(av) <= (1ull << 24) && al != 0,
                  "invalid general.alignment (must be positive and <= 16 MiB)");
            continue;
        }
        if (vt == 8) {
            skip_raw(rd_u64());
        } else if (vt == 9) {
            const uint32_t at = rd_u32();
            const uint64_t cnt = rd_u64();
            if (at == 8) {
                admit(cnt <= (fsize - pos) / 8, "GGUF string array count exceeds file size");
                for (uint64_t j = 0; j < cnt; ++j) skip_raw(rd_u64());
            } else {
                const uint64_t sw = scalar_bytes(at);
                admit(sw != 0, "unknown GGUF array element type");
                admit(cnt <= (fsize - pos) / sw, "GGUF scalar array exceeds file size");
                skip_raw(cnt * sw);
            }
        } else {
            const uint64_t sw = scalar_bytes(vt);
            admit(sw != 0, "unknown GGUF KV value type");
            skip_raw(sw);
        }
    }
}

void validate_inkling2_head_arrays(const GGUF &gf) {
    for (const char *key : {"inkling2.attention.head_count",
                            "inkling2.attention.head_count_kv",
                            "inkling2.attention.sliding_window_pattern"}) {
        const auto it = gf.kv.find(key);
        admit(it != gf.kv.end(), std::string("missing GGUF metadata key: ") + key);
        const auto *vec = std::get_if<std::vector<int64_t>>(&it->second);
        admit(vec != nullptr && !vec->empty(), std::string("GGUF metadata key must be a non-empty int64 array: ") + key);
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) {
        std::printf("bench_ctl_down_fused build: %s\n", BUILD_MODE);
        return 0;
    }

    int rounds = 8, iters = 4;
    try {
        // 1. Strict CLI/env admission BEFORE opening GGUF or constructing Device.
        check_admission_before_io(argc, argv, rounds, iters);

        // 2. Pre-Device GGUF open, metadata/descriptor validation, tensor read, certification, and joint-kind checks.
        // Any failure in this entire admission boundary exits 2 (non-qualifying) BEFORE touching Device.
        std::unique_ptr<GGUF> gf_ptr;
        HParams hp{};
        std::array<std::array<const Tensor *, N_MODS>, N_LOOP_PHYS> t_down{};
        std::array<std::array<const Tensor *, N_MODS>, N_LOOP_PHYS> t_gain{};
        std::array<std::array<const Tensor *, N_MODS>, N_LOOP_PHYS> t_forget{};
        std::vector<AppDesc> apps;
        std::vector<std::vector<uint16_t>> down_hi16(N_LOOP_PHYS * N_MODS);
        std::vector<std::vector<uint8_t>> gain_buf(N_LOOP_PHYS * N_MODS), forget_buf(N_LOOP_PHYS * N_MODS);
        std::vector<bool> gf_is_hi16(N_LOOP_PHYS * N_MODS, false);
        int n_down_cert = 0, n_gf_cert = 0;

        try {
            prescan_gguf_header_kv(argv[1]);
            gf_ptr = std::make_unique<GGUF>(argv[1]);
            const GGUF &gf = *gf_ptr;
            validate_inkling2_head_arrays(gf);
            hp.load(gf);
            admit(hp.n_embd == E, "n_embd must be 2304");
            admit(hp.gate_rank == ROWS, "gate_rank must be 64");
            admit(hp.n_app == 48 && hp.n_phys == 24 && hp.passes == 3, "unexpected Inkling-2 loop schedule");
            admit(hp.loop_len() == N_LOOP_PHYS, "loop_len must be 12");

            static const char *const mod_names[N_MODS] = {"attn", "k", "v", "mlp"};
            for (int li = 0; li < N_LOOP_PHYS; ++li) {
                const int phys = hp.core_start + li;
                for (int m = 0; m < N_MODS; ++m) {
                    const std::string base = "blk." + std::to_string(phys) + ".loop_" + mod_names[m];
                    const Tensor *td = gf.find(base + "_down.weight");
                    const Tensor *tg = gf.find(base + "_gain.weight");
                    const Tensor *tf = gf.find(base + "_forget.weight");
                    admit(td != nullptr && tg != nullptr && tf != nullptr, "missing loop tensor for " + base);

                    admit(td->type == G_F32 && td->n_dims == 2 && td->ne.size() == 4 &&
                              td->ne[0] == COLS && td->ne[1] == ROWS && td->ne[2] == 1 && td->ne[3] == 1 &&
                              td->rows() == ROWS && td->bytes == static_cast<uint64_t>(ROWS) * COLS * sizeof(float),
                          "invalid loop_down descriptor: " + td->name);
                    const cert::Extent ed = cert::f32_extent(td->ne.data(), td->ne.size(), td->bytes);
                    admit(ed.ok && ed.cols == COLS && ed.rows == ROWS, "f32_extent failed for " + td->name);

                    admit(tg->type == G_F32 && tf->type == G_F32 && tg->n_dims == 2 && tf->n_dims == 2 &&
                              tg->ne.size() == 4 && tf->ne.size() == 4 &&
                              tg->ne[0] == ROWS && tg->ne[1] == E && tg->ne[2] == 1 && tg->ne[3] == 1 &&
                              tf->ne[0] == ROWS && tf->ne[1] == E && tf->ne[2] == 1 && tf->ne[3] == 1,
                          "invalid gain/forget descriptor for " + base);
                    const std::string pwhy = cert::inkling2::pair_check(
                        true, tg->ne.data(), tg->ne.size(), tg->bytes,
                        true, tf->ne.data(), tf->ne.size(), tf->bytes, ROWS, E);
                    admit(pwhy.empty(), "pair_check failed for " + base + ": " + pwhy);

                    t_down[li][m] = td;
                    t_gain[li][m] = tg;
                    t_forget[li][m] = tf;
                }
            }

            apps.reserve(N_LOOP_APPS);
            for (int il = 0; il < hp.n_app; ++il) {
                if (hp.in_core(il) && hp.pass(il) > 0) {
                    apps.push_back(AppDesc{il, hp.phys(il) - hp.core_start, hp.swa[il]});
                }
            }
            admit(static_cast<int>(apps.size()) == N_LOOP_APPS, "expected 24 active loop applications");

            constexpr size_t down_elems = static_cast<size_t>(ROWS) * COLS;
            constexpr size_t gf_elems = static_cast<size_t>(E) * ROWS;
            std::vector<std::vector<uint8_t>> down_raw(N_LOOP_PHYS * N_MODS);
            std::vector<std::string> d_names;
            std::vector<const void *> d_srcs;
            std::vector<size_t> d_ns, d_dst_ns;
            std::vector<void *> d_dsts;
            d_names.reserve(N_LOOP_PHYS * N_MODS);
            d_srcs.reserve(N_LOOP_PHYS * N_MODS);
            d_ns.reserve(N_LOOP_PHYS * N_MODS);
            d_dsts.reserve(N_LOOP_PHYS * N_MODS);
            d_dst_ns.reserve(N_LOOP_PHYS * N_MODS);

            for (int li = 0; li < N_LOOP_PHYS; ++li) {
                for (int m = 0; m < N_MODS; ++m) {
                    const size_t idx = static_cast<size_t>(li * N_MODS + m);
                    const Tensor &td = *t_down[li][m];
                    down_raw[idx].resize(td.bytes);
                    gf.read_at(down_raw[idx].data(), td.bytes, gf.data_off + td.off);
                    down_hi16[idx].resize(down_elems);
                    d_names.push_back(td.name);
                    d_srcs.push_back(down_raw[idx].data());
                    d_ns.push_back(down_elems);
                    d_dsts.push_back(down_hi16[idx].data());
                    d_dst_ns.push_back(down_elems);
                }
            }
            const auto down_certs = cert::certify_group_f32_hi16(d_names, d_srcs, d_ns, d_dsts, d_dst_ns, true);
            for (const auto &c : down_certs) {
                admit(c.check.ok && c.layout == cert::Layout::F32_HI16,
                      "loop_down tensor failed F32_HI16 certification: " + c.name);
                ++n_down_cert;
            }
            down_raw.clear();
            down_raw.shrink_to_fit();

            // Certify gain/forget pairs per module AND verify joint 3-mod attention compatibility BEFORE Device!
            for (int li = 0; li < N_LOOP_PHYS; ++li) {
                const int phys = hp.core_start + li;
                for (int m = 0; m < N_MODS; ++m) {
                    const size_t idx = static_cast<size_t>(li * N_MODS + m);
                    const Tensor &tg = *t_gain[li][m], &tf = *t_forget[li][m];
                    std::vector<uint8_t> rg(tg.bytes), rf(tf.bytes);
                    gf.read_at(rg.data(), tg.bytes, gf.data_off + tg.off);
                    gf.read_at(rf.data(), tf.bytes, gf.data_off + tf.off);
                    std::vector<uint16_t> hg(gf_elems), hf(gf_elems);
                    const auto cs = cert::certify_group_f32_hi16(
                        {tg.name, tf.name}, {rg.data(), rf.data()}, {gf_elems, gf_elems},
                        {hg.data(), hf.data()}, {gf_elems, gf_elems}, true);
                    if (cs[0].layout == cert::Layout::F32_HI16 && cs[1].layout == cert::Layout::F32_HI16) {
                        gf_is_hi16[idx] = true;
                        ++n_gf_cert;
                        gain_buf[idx].resize(gf_elems * sizeof(uint16_t));
                        forget_buf[idx].resize(gf_elems * sizeof(uint16_t));
                        std::memcpy(gain_buf[idx].data(), hg.data(), gain_buf[idx].size());
                        std::memcpy(forget_buf[idx].data(), hf.data(), forget_buf[idx].size());
                    } else {
                        gain_buf[idx] = std::move(rg);
                        forget_buf[idx] = std::move(rf);
                    }
                }
                // multi.hpp ctl_add requires all 3 attention gain/forget pairs in a layer to share one weight kind!
                const size_t base = static_cast<size_t>(li * N_MODS);
                admit(gf_is_hi16[base + 0] == gf_is_hi16[base + 1] && gf_is_hi16[base + 0] == gf_is_hi16[base + 2],
                      "mixed gain/forget certification kind across attn modules 0..2 in blk." + std::to_string(phys));
            }
        } catch (const AdmitError &) {
            throw;
        } catch (const std::exception &e) {
            throw AdmitError(std::string("bench_ctl_down_fused: non-qualifying GGUF/metadata: ") + e.what());
        }

        // 3. Open card 0 with an explicit asynchronous error handler and upload certified tensors.
        Device d(0);
        d.q = sycl::queue(d.ctx, d.dev, on_async, sycl::property_list{sycl::property::queue::in_order{}});

        std::array<LoopLayerWeights, N_LOOP_PHYS> layers{};
        for (int li = 0; li < N_LOOP_PHYS; ++li) {
            layers[li].phys = hp.core_start + li;
            for (int m = 0; m < N_MODS; ++m) {
                const size_t idx = static_cast<size_t>(li * N_MODS + m);
                uint8_t *dw = d.alloc<uint8_t>(cdf::W_BYTES_F32H);
                drain(d.q.memcpy(dw, down_hi16[idx].data(), cdf::W_BYTES_F32H));
                layers[li].down[m] = WView{t_down[li][m], dw, cdf::ROW_BYTES_F32H, K_F32H};

                const size_t gbytes = gain_buf[idx].size();
                uint8_t *gw = d.alloc<uint8_t>(gbytes);
                uint8_t *fw = d.alloc<uint8_t>(gbytes);
                drain(d.q.memcpy(gw, gain_buf[idx].data(), gbytes));
                drain(d.q.memcpy(fw, forget_buf[idx].data(), gbytes));
                const int gkind = gf_is_hi16[idx] ? K_F32H : K_RAW;
                const size_t grb = gf_is_hi16[idx] ? static_cast<size_t>(ROWS) * 2 : static_cast<size_t>(ROWS) * 4;
                layers[li].gain[m] = WView{t_gain[li][m], gw, grb, gkind};
                layers[li].forget[m] = WView{t_forget[li][m], fw, grb, gkind};
            }
        }
        down_hi16.clear();
        gain_buf.clear();
        forget_buf.clear();

        std::printf("MODEL %s: 12 loop layers (blk.%d..blk.%d), %d/%d loop_down certified K_F32H (%.2f MiB), "
                    "%d/%d gain|forget pairs K_F32H, build=%s, card=0\n",
                    argv[1], hp.core_start, hp.core_end - 1, n_down_cert, N_LOOP_PHYS * N_MODS,
                    (double)(N_LOOP_PHYS * N_MODS * cdf::W_BYTES_F32H) / 1048576.0,
                    n_gf_cert, N_LOOP_PHYS * N_MODS, BUILD_MODE);

        // 4. Allocate per-application input sets (Set 0 = real-magnitude, Set 1 = crafted edges) and guarded outputs.
        struct AppInputs {
            float *attn_a[3] = {nullptr, nullptr, nullptr};
            float *attn_b[3] = {nullptr, nullptr, nullptr};
            float *mlp_a = nullptr;
            float *mlp_b = nullptr;
        };
        std::array<std::array<AppInputs, N_LOOP_APPS>, 2> dev_in{};
        std::vector<float> htmp(E);
        for (int s = 0; s < 2; ++s) {
            for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                auto alloc_fill = [&](uint32_t seed, int evar) -> float * {
                    if (s == 0) fill_real_inputs(htmp, seed);
                    else fill_edge_inputs(htmp, evar);
                    float *p = d.alloc<float>(E);
                    drain(d.q.memcpy(p, htmp.data(), E * sizeof(float)));
                    return p;
                };
                for (int j = 0; j < 3; ++j) {
                    dev_in[s][ai].attn_a[j] = alloc_fill(0x100001u + static_cast<uint32_t>(ai * 16 + j), ai + j);
                    dev_in[s][ai].attn_b[j] = alloc_fill(0x200001u + static_cast<uint32_t>(ai * 16 + j), ai + j + 3);
                }
                dev_in[s][ai].mlp_a = alloc_fill(0x300001u + static_cast<uint32_t>(ai * 16), ai + 1);
                dev_in[s][ai].mlp_b = alloc_fill(0x400001u + static_cast<uint32_t>(ai * 16), ai + 5);
            }
        }

        float *ctl_h3 = d.alloc<float>(3 * COLS);
        GuardedBuf z_ref_mlp, z_arm_mlp;
        z_ref_mlp.init(d, ROWS);
        z_arm_mlp.init(d, ROWS);

        std::array<GuardedBuf, 3> z_ref_attn, z_arm_attn;
        for (int j = 0; j < 3; ++j) {
            z_ref_attn[j].init(d, ROWS);
            z_arm_attn[j].init(d, ROWS);
        }

        std::array<GuardedBuf, 3> y_ref_attn, y_arm_attn;
        for (int j = 0; j < 3; ++j) {
            y_ref_attn[j].init(d, E);
            y_arm_attn[j].init(d, E);
        }
        GuardedBuf y_ref_mlp, y_arm_mlp;
        y_ref_mlp.init(d, E);
        y_arm_mlp.init(d, E);

        auto get_attn_a = [&](int set_idx, int ai, int j) -> const float * {
            return apps[ai].swa ? dev_in[set_idx][ai].attn_a[0] : dev_in[set_idx][ai].attn_a[j];
        };

        auto run_incumbent_mlp = [&](int set_idx, int ai, float *z_out) {
            const LoopLayerWeights &lw = layers[apps[ai].loop_idx];
            const float *a = dev_in[set_idx][ai].mlp_a;
            const float *b = dev_in[set_idx][ai].mlp_b;
            const fz::NormJob jobs[2] = {{a, ctl_h3, nullptr, E, COLS, nullptr}, {b, ctl_h3 + E, nullptr, E, COLS, nullptr}};
            fz::rms_norm_multi(d.q, jobs, 2, E, 1, EPS);
            SplitJobs sj{};
            split_add(sj, lw.down[3], ctl_h3, z_out);
            gemv_split(d.q, sj);
        };

        auto run_incumbent_attn = [&](int set_idx, int ai, float *const z_out[3]) {
            const LoopLayerWeights &lw = layers[apps[ai].loop_idx];
            fz::NormJob jobs[6];
            MultiJobs mj{};
            for (int j = 0; j < 3; ++j) {
                const float *a = get_attn_a(set_idx, ai, j);
                const float *b = dev_in[set_idx][ai].attn_b[j];
                float *hj = ctl_h3 + static_cast<size_t>(j) * COLS;
                jobs[2 * j] = {a, hj, nullptr, E, COLS, nullptr};
                jobs[2 * j + 1] = {b, hj + E, nullptr, E, COLS, nullptr};
                multi_add(mj, lw.down[j], hj, z_out[j], 1, COLS, ROWS);
            }
            fz::rms_norm_multi(d.q, jobs, 6, E, 1, EPS);
            gemv_multi(d.q, mj, 2);
        };

        auto run_ctl_out_mlp = [&](int set_idx, int ai, const float *z_in, float *y_out) {
            const LoopLayerWeights &lw = layers[apps[ai].loop_idx];
            CtlJobs cj{};
            ctl_add(cj, lw.gain[3], lw.forget[3], z_in, CtlOp{dev_in[set_idx][ai].mlp_a, dev_in[set_idx][ai].mlp_b, y_out, E});
            cj.j[0].ldx = ROWS;
            cj.nt = 1;
            ctl_rows(d.q, cj);
        };

        auto run_ctl_out_attn = [&](int set_idx, int ai, const float *const z_in[3], float *const y_out[3]) {
            const LoopLayerWeights &lw = layers[apps[ai].loop_idx];
            CtlJobs cj{};
            for (int j = 0; j < 3; ++j) {
                ctl_add(cj, lw.gain[j], lw.forget[j], z_in[j],
                        CtlOp{get_attn_a(set_idx, ai, j), dev_in[set_idx][ai].attn_b[j], y_out[j], E});
                cj.j[j].ldx = ROWS;
            }
            cj.nt = 1;
            ctl_rows(d.q, cj);
        };

        auto make_mlp_plan = [&](int set_idx, int ai, int rwg, float *z_out) {
            const LoopLayerWeights &lw = layers[apps[ai].loop_idx];
            const std::array<cdf::ModuleInput, 1> in1 = {
                cdf::from_wview(lw.down[3], dev_in[set_idx][ai].mlp_a, E, dev_in[set_idx][ai].mlp_b, E,
                                cdf::W_BYTES_F32H, z_out, ROWS)
            };
            return cdf::Plan<1>::make(in1, rwg, EPS);
        };
        auto make_attn_plan = [&](int set_idx, int ai, int rwg, float *const z_out[3]) {
            const LoopLayerWeights &lw = layers[apps[ai].loop_idx];
            const std::array<cdf::ModuleInput, 3> in3 = {
                cdf::from_wview(lw.down[0], get_attn_a(set_idx, ai, 0), E, dev_in[set_idx][ai].attn_b[0], E,
                                cdf::W_BYTES_F32H, z_out[0], ROWS),
                cdf::from_wview(lw.down[1], get_attn_a(set_idx, ai, 1), E, dev_in[set_idx][ai].attn_b[1], E,
                                cdf::W_BYTES_F32H, z_out[1], ROWS),
                cdf::from_wview(lw.down[2], get_attn_a(set_idx, ai, 2), E, dev_in[set_idx][ai].attn_b[2], E,
                                cdf::W_BYTES_F32H, z_out[2], ROWS),
            };
            return cdf::Plan<3>::make(in3, rwg, EPS);
        };

        // Guarded chain48 bit-exactness verifier for an arbitrary list of (attn_mode, mlp_mode) pairs on BOTH sets!
        auto verify_chain48_pairs = [&](const char *phase, const std::vector<std::pair<int, int>> &pairs) -> size_t {
            size_t total_faults = 0;
            static const char *const set_names[2] = {"real", "edge"};
            std::vector<uint32_t> hy_arm(E + 2 * GUARD);
            float *zref3[3] = {z_ref_attn[0].live, z_ref_attn[1].live, z_ref_attn[2].live};
            float *zarm3[3] = {z_arm_attn[0].live, z_arm_attn[1].live, z_arm_attn[2].live};
            const float *czref3[3] = {z_ref_attn[0].live, z_ref_attn[1].live, z_ref_attn[2].live};
            const float *czarm3[3] = {z_arm_attn[0].live, z_arm_attn[1].live, z_arm_attn[2].live};
            float *yref3[3] = {y_ref_attn[0].live, y_ref_attn[1].live, y_ref_attn[2].live};
            float *yarm3[3] = {y_arm_attn[0].live, y_arm_attn[1].live, y_arm_attn[2].live};

            for (int s = 0; s < 2; ++s) {
                // Capture incumbent chain48 reference once per set
                std::array<std::array<std::vector<uint32_t>, 3>, N_LOOP_APPS> ref_y_attn;
                std::array<std::vector<uint32_t>, N_LOOP_APPS> ref_y_mlp;
                uint64_t h_ref_ch = fnv1a64_init();
                for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                    for (int j = 0; j < 3; ++j) { z_ref_attn[j].poison(d.q, P_REF); y_ref_attn[j].poison(d.q, P_REF); }
                    run_incumbent_attn(s, ai, zref3);
                    run_ctl_out_attn(s, ai, czref3, yref3);
                    z_ref_mlp.poison(d.q, P_REF); y_ref_mlp.poison(d.q, P_REF);
                    run_incumbent_mlp(s, ai, z_ref_mlp.live);
                    run_ctl_out_mlp(s, ai, z_ref_mlp.live, y_ref_mlp.live);
                    drain(d.q);
                    for (int j = 0; j < 3; ++j) {
                        ref_y_attn[ai][j].resize(y_ref_attn[j].raw_n);
                        get_w(d.q, ref_y_attn[ai][j].data(), reinterpret_cast<const uint32_t *>(y_ref_attn[j].raw), y_ref_attn[j].raw_n);
                        h_ref_ch = fnv1a64_add(h_ref_ch, ref_y_attn[ai][j].data() + GUARD, E);
                    }
                    ref_y_mlp[ai].resize(y_ref_mlp.raw_n);
                    get_w(d.q, ref_y_mlp[ai].data(), reinterpret_cast<const uint32_t *>(y_ref_mlp.raw), y_ref_mlp.raw_n);
                    h_ref_ch = fnv1a64_add(h_ref_ch, ref_y_mlp[ai].data() + GUARD, E);
                }
                std::printf("DIGEST phase=%s build=%s set=%s group=chain48 arm=chain48_ainc_minc fnv1a64=%016llx\n",
                            phase, BUILD_MODE, set_names[s], static_cast<unsigned long long>(h_ref_ch));

                for (const auto &[a_mode, m_mode] : pairs) {
                    const std::string lbl = chain_label(a_mode, m_mode);
                    uint64_t h_arm_ch = fnv1a64_init();
                    size_t diff = 0, rg = 0, ag = 0;
                    for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                        for (int j = 0; j < 3; ++j) { z_arm_attn[j].poison(d.q, P_ARM); y_arm_attn[j].poison(d.q, P_ARM); }
                        if (a_mode < 0) run_incumbent_attn(s, ai, zarm3);
                        else cdf::launch(d.q, make_attn_plan(s, ai, RWGS[a_mode], zarm3));
                        run_ctl_out_attn(s, ai, czarm3, yarm3);

                        z_arm_mlp.poison(d.q, P_ARM); y_arm_mlp.poison(d.q, P_ARM);
                        if (m_mode < 0) run_incumbent_mlp(s, ai, z_arm_mlp.live);
                        else cdf::launch(d.q, make_mlp_plan(s, ai, RWGS[m_mode], z_arm_mlp.live));
                        run_ctl_out_mlp(s, ai, z_arm_mlp.live, y_arm_mlp.live);
                        drain(d.q);

                        for (int j = 0; j < 3; ++j) {
                            get_w(d.q, hy_arm.data(), reinterpret_cast<const uint32_t *>(y_arm_attn[j].raw), y_arm_attn[j].raw_n);
                            h_arm_ch = fnv1a64_add(h_arm_ch, hy_arm.data() + GUARD, E);
                            const CmpResult c = compare_guarded(ref_y_attn[ai][j], hy_arm, E);
                            if (c.faults() && diff + rg + ag == 0) {
                                std::printf("  FIRST FAULT %s set=%s app=%d attn_mod=%d raw_idx=%zu want=%08x got=%08x\n",
                                            lbl.c_str(), set_names[s], ai, j, c.first_idx, c.want, c.got);
                            }
                            diff += c.diff; rg += c.ref_guard; ag += c.arm_guard;
                        }
                        get_w(d.q, hy_arm.data(), reinterpret_cast<const uint32_t *>(y_arm_mlp.raw), y_arm_mlp.raw_n);
                        h_arm_ch = fnv1a64_add(h_arm_ch, hy_arm.data() + GUARD, E);
                        const CmpResult c = compare_guarded(ref_y_mlp[ai], hy_arm, E);
                        if (c.faults() && diff + rg + ag == 0) {
                            std::printf("  FIRST FAULT %s set=%s app=%d mlp raw_idx=%zu want=%08x got=%08x\n",
                                        lbl.c_str(), set_names[s], ai, c.first_idx, c.want, c.got);
                        }
                        diff += c.diff; rg += c.ref_guard; ag += c.arm_guard;
                    }
                    total_faults += diff + rg + ag;
                    std::printf("DIGEST phase=%s build=%s set=%s group=chain48 arm=%s fnv1a64=%016llx\n",
                                phase, BUILD_MODE, set_names[s], lbl.c_str(), static_cast<unsigned long long>(h_arm_ch));
                    std::printf("EXACT phase=%s build=%s set=%s group=chain48 arm=%s apps=48 diff=%zu ref_guard=%zu arm_guard=%zu result=%s\n",
                                phase, BUILD_MODE, set_names[s], lbl.c_str(), diff, rg, ag,
                                (diff + rg + ag) ? "FAIL" : "PASS");
                }
            }
            return total_faults;
        };

        // 5. Exactness gate: ALL 48 invocations (24 x mlp1 + 24 x attn3) x RWG {2, 4, 8} x {real, edge} + chain48 pairs.
        auto run_exactness = [&](const char *phase, const std::vector<std::pair<int, int>> &chain_pairs) -> size_t {
            size_t total_faults = 0;
            std::vector<uint32_t> h_arm(ROWS + 2 * GUARD);
            static const char *const set_names[2] = {"real", "edge"};

            for (int s = 0; s < 2; ++s) {
                // (a) 1-mod MLP across all 24 invocations
                std::array<std::vector<uint32_t>, N_LOOP_APPS> ref_mlp_saved;
                uint64_t h_inc_mlp = fnv1a64_init();
                for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                    z_ref_mlp.poison(d.q, P_REF);
                    run_incumbent_mlp(s, ai, z_ref_mlp.live);
                    drain(d.q);
                    ref_mlp_saved[ai].resize(z_ref_mlp.raw_n);
                    get_w(d.q, ref_mlp_saved[ai].data(), reinterpret_cast<const uint32_t *>(z_ref_mlp.raw), z_ref_mlp.raw_n);
                    h_inc_mlp = fnv1a64_add(h_inc_mlp, ref_mlp_saved[ai].data() + GUARD, ROWS);
                }
                std::printf("DIGEST phase=%s build=%s set=%s group=mlp1 arm=incumbent fnv1a64=%016llx\n",
                            phase, BUILD_MODE, set_names[s], static_cast<unsigned long long>(h_inc_mlp));

                for (int rwg : RWGS) {
                    uint64_t h_arm_mlp = fnv1a64_init();
                    size_t diff = 0, rg = 0, ag = 0;
                    for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                        z_arm_mlp.poison(d.q, P_ARM);
                        cdf::launch(d.q, make_mlp_plan(s, ai, rwg, z_arm_mlp.live));
                        drain(d.q);
                        get_w(d.q, h_arm.data(), reinterpret_cast<const uint32_t *>(z_arm_mlp.raw), z_arm_mlp.raw_n);
                        h_arm_mlp = fnv1a64_add(h_arm_mlp, h_arm.data() + GUARD, ROWS);
                        const CmpResult c = compare_guarded(ref_mlp_saved[ai], h_arm, ROWS);
                        if (c.faults() && diff + rg + ag == 0) {
                            std::printf("  FIRST FAULT mlp1 set=%s rwg=%d app=%d raw_idx=%zu want=%08x got=%08x\n",
                                        set_names[s], rwg, ai, c.first_idx, c.want, c.got);
                        }
                        diff += c.diff; rg += c.ref_guard; ag += c.arm_guard;
                    }
                    total_faults += diff + rg + ag;
                    std::printf("DIGEST phase=%s build=%s set=%s group=mlp1 arm=fused_rwg%d fnv1a64=%016llx\n",
                                phase, BUILD_MODE, set_names[s], rwg, static_cast<unsigned long long>(h_arm_mlp));
                    std::printf("EXACT phase=%s build=%s set=%s group=mlp1 arm=fused_rwg%d apps=%d diff=%zu ref_guard=%zu arm_guard=%zu result=%s\n",
                                phase, BUILD_MODE, set_names[s], rwg, N_LOOP_APPS, diff, rg, ag,
                                (diff + rg + ag) ? "FAIL" : "PASS");
                }

                // (b) 3-mod Attn across all 24 invocations (preserving SWA shared a vs full-attn distinct a)
                std::array<std::array<std::vector<uint32_t>, 3>, N_LOOP_APPS> ref_attn_saved;
                uint64_t h_inc_attn = fnv1a64_init();
                float *zref3[3] = {z_ref_attn[0].live, z_ref_attn[1].live, z_ref_attn[2].live};
                float *zarm3[3] = {z_arm_attn[0].live, z_arm_attn[1].live, z_arm_attn[2].live};
                for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                    for (int j = 0; j < 3; ++j) z_ref_attn[j].poison(d.q, P_REF);
                    run_incumbent_attn(s, ai, zref3);
                    drain(d.q);
                    for (int j = 0; j < 3; ++j) {
                        ref_attn_saved[ai][j].resize(z_ref_attn[j].raw_n);
                        get_w(d.q, ref_attn_saved[ai][j].data(), reinterpret_cast<const uint32_t *>(z_ref_attn[j].raw), z_ref_attn[j].raw_n);
                        h_inc_attn = fnv1a64_add(h_inc_attn, ref_attn_saved[ai][j].data() + GUARD, ROWS);
                    }
                }
                std::printf("DIGEST phase=%s build=%s set=%s group=attn3 arm=incumbent fnv1a64=%016llx\n",
                            phase, BUILD_MODE, set_names[s], static_cast<unsigned long long>(h_inc_attn));

                for (int rwg : RWGS) {
                    uint64_t h_arm_attn = fnv1a64_init();
                    size_t diff = 0, rg = 0, ag = 0;
                    for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                        for (int j = 0; j < 3; ++j) z_arm_attn[j].poison(d.q, P_ARM);
                        cdf::launch(d.q, make_attn_plan(s, ai, rwg, zarm3));
                        drain(d.q);
                        for (int j = 0; j < 3; ++j) {
                            get_w(d.q, h_arm.data(), reinterpret_cast<const uint32_t *>(z_arm_attn[j].raw), z_arm_attn[j].raw_n);
                            h_arm_attn = fnv1a64_add(h_arm_attn, h_arm.data() + GUARD, ROWS);
                            const CmpResult c = compare_guarded(ref_attn_saved[ai][j], h_arm, ROWS);
                            if (c.faults() && diff + rg + ag == 0) {
                                std::printf("  FIRST FAULT attn3 set=%s rwg=%d app=%d mod=%d raw_idx=%zu want=%08x got=%08x\n",
                                            set_names[s], rwg, ai, j, c.first_idx, c.want, c.got);
                            }
                            diff += c.diff; rg += c.ref_guard; ag += c.arm_guard;
                        }
                    }
                    total_faults += diff + rg + ag;
                    std::printf("DIGEST phase=%s build=%s set=%s group=attn3 arm=fused_rwg%d fnv1a64=%016llx\n",
                                phase, BUILD_MODE, set_names[s], rwg, static_cast<unsigned long long>(h_arm_attn));
                    std::printf("EXACT phase=%s build=%s set=%s group=attn3 arm=fused_rwg%d apps=%d diff=%zu ref_guard=%zu arm_guard=%zu result=%s\n",
                                phase, BUILD_MODE, set_names[s], rwg, N_LOOP_APPS, diff, rg, ag,
                                (diff + rg + ag) ? "FAIL" : "PASS");
                }
            }

            // (c) Full 48-invocation chain across all requested (attn_mode, mlp_mode) pairs on BOTH real & edge sets
            total_faults += verify_chain48_pairs(phase, chain_pairs);
            return total_faults;
        };

        // Pre-speed exactness covers all 3 mlp-only, all 3 attn-only, and all 3 diagonal both chain pairs on BOTH sets!
        const std::vector<std::pair<int, int>> pre_chain_pairs = {
            {-1, 0}, {-1, 1}, {-1, 2},
            {0, -1}, {1, -1}, {2, -1},
            {0, 0}, {1, 1}, {2, 2},
        };
        if (const size_t faults = run_exactness("pre", pre_chain_pairs); faults != 0) {
            std::printf("RESULT EXACTNESS FAIL: %zu differing words or guard faults\n", faults);
            return 1;
        }
        std::printf("RESULT EXACTNESS PASS: all 48 invocations x RWG {2,4,8} x {real,edge} + 9 chain48 pairs x {real,edge} (0 differing words)\n");

        // 6. Speed gate: unprofiled reciprocal ABBA/BAAB with A/A control, rotating 12-layer weights, + 16 MiB L2 follower.
        Follower follower(d);

        float *z_mlp_dst = z_arm_mlp.live;
        float *z_attn_dst[3] = {z_arm_attn[0].live, z_arm_attn[1].live, z_arm_attn[2].live};
        const float *cz_attn_dst[3] = {z_arm_attn[0].live, z_arm_attn[1].live, z_arm_attn[2].live};
        float *y_attn_dst[3] = {y_arm_attn[0].live, y_arm_attn[1].live, y_arm_attn[2].live};

        std::array<std::vector<cdf::Plan<1>>, 3> plans_mlp;
        std::array<std::vector<cdf::Plan<3>>, 3> plans_attn;
        for (int ri = 0; ri < 3; ++ri) {
            plans_mlp[ri].reserve(N_LOOP_APPS);
            plans_attn[ri].reserve(N_LOOP_APPS);
            for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                plans_mlp[ri].push_back(make_mlp_plan(0, ai, RWGS[ri], z_mlp_dst));
                plans_attn[ri].push_back(make_attn_plan(0, ai, RWGS[ri], z_attn_dst));
            }
        }

        // Warmup GPU clocks cleanly before ABBA/BAAB.
        for (int w = 0; w < 2; ++w) {
            for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                run_incumbent_attn(0, ai, z_attn_dst);
                run_incumbent_mlp(0, ai, z_mlp_dst);
            }
            follower.run();
            drain(d.q);
        }

        auto measure_mlp_step = [&](int mode_idx, bool with_follower) -> double {
            const double t0 = now_s();
            for (int it = 0; it < iters; ++it) {
                for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                    if (mode_idx < 0) run_incumbent_mlp(0, ai, z_mlp_dst);
                    else cdf::launch(d.q, plans_mlp[mode_idx][ai]);
                }
                if (with_follower) follower.run();
            }
            drain(d.q);
            return (now_s() - t0) / static_cast<double>(iters) * 1e6;
        };

        auto measure_attn_step = [&](int mode_idx, bool with_follower) -> double {
            const double t0 = now_s();
            for (int it = 0; it < iters; ++it) {
                for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                    if (mode_idx < 0) run_incumbent_attn(0, ai, z_attn_dst);
                    else cdf::launch(d.q, plans_attn[mode_idx][ai]);
                }
                if (with_follower) follower.run();
            }
            drain(d.q);
            return (now_s() - t0) / static_cast<double>(iters) * 1e6;
        };

        auto measure_chain48_step = [&](int attn_mode, int mlp_mode, bool with_follower) -> double {
            const double t0 = now_s();
            for (int it = 0; it < iters; ++it) {
                for (int ai = 0; ai < N_LOOP_APPS; ++ai) {
                    if (attn_mode < 0) run_incumbent_attn(0, ai, z_attn_dst);
                    else cdf::launch(d.q, plans_attn[attn_mode][ai]);
                    run_ctl_out_attn(0, ai, cz_attn_dst, y_attn_dst);

                    if (mlp_mode < 0) run_incumbent_mlp(0, ai, z_mlp_dst);
                    else cdf::launch(d.q, plans_mlp[mlp_mode][ai]);
                    run_ctl_out_mlp(0, ai, z_mlp_dst, y_arm_mlp.live);
                }
                if (with_follower) follower.run();
            }
            drain(d.q);
            return (now_s() - t0) / static_cast<double>(iters) * 1e6;
        };

        auto print_speed = [](const char *group, const char *arm, const char *mode, const SpeedSummary &s, double aa_abs) {
            const double net = s.gain_med_us - aa_abs;
            std::printf("SPEED group=%-7s arm=%-20s mode=%-13s ref_med=%8.2f arm_med=%8.2f gain=%+7.2f us/step "
                        "aa_abs=%5.2f net=%+7.2f us/step wins=%d/%d\n",
                        group, arm, mode, s.ref_med_us, s.arm_med_us, s.gain_med_us, aa_abs, net, s.wins, s.rounds);
        };

        std::printf("SPEED protocol: %d ABBA/BAAB rounds x %d steps/sample, rotating 12 loop layers (24 apps/step), "
                    "A/A control, isolated + 16 MiB follower; Tier-1 bar: net >= %.1f us/step and wins >= %d/%d\n",
                    rounds, iters, TIER1_MIN_GAIN_US, (3 * rounds + 3) / 4, rounds);

        auto passes_bar = [&](const SpeedSummary &s, double aa_abs) -> bool {
            return (s.gain_med_us - aa_abs) >= TIER1_MIN_GAIN_US && (s.wins * 4 >= 3 * s.rounds);
        };

        // ---- (a) 1-mod MLP (24 invocations/step): evaluate EVERY RWG independently ----
        const SpeedSummary aa_mlp_iso = run_abba_baab(rounds, [&] { return measure_mlp_step(-1, false); }, [&] { return measure_mlp_step(-1, false); });
        const SpeedSummary aa_mlp_fol = run_abba_baab(rounds, [&] { return measure_mlp_step(-1, true); }, [&] { return measure_mlp_step(-1, true); });
        const double aa_mlp_iso_abs = std::fabs(aa_mlp_iso.gain_med_us);
        const double aa_mlp_fol_abs = std::fabs(aa_mlp_fol.gain_med_us);
        print_speed("mlp1", "AA_control", "isolated", aa_mlp_iso, 0.0);
        print_speed("mlp1", "AA_control", "follower16MiB", aa_mlp_fol, 0.0);

        std::array<SpeedSummary, 3> mlp_iso{}, mlp_fol{};
        std::array<bool, 3> mlp_iso_fol_ok{false, false, false};
        for (int ri = 0; ri < 3; ++ri) {
            mlp_iso[ri] = run_abba_baab(rounds, [&] { return measure_mlp_step(-1, false); }, [&] { return measure_mlp_step(ri, false); });
            mlp_fol[ri] = run_abba_baab(rounds, [&] { return measure_mlp_step(-1, true); }, [&] { return measure_mlp_step(ri, true); });
            mlp_iso_fol_ok[ri] = passes_bar(mlp_iso[ri], aa_mlp_iso_abs) && passes_bar(mlp_fol[ri], aa_mlp_fol_abs);
            const std::string nm = "fused_rwg" + std::to_string(RWGS[ri]);
            print_speed("mlp1", nm.c_str(), "isolated", mlp_iso[ri], aa_mlp_iso_abs);
            print_speed("mlp1", nm.c_str(), "follower16MiB", mlp_fol[ri], aa_mlp_fol_abs);
            std::printf("ELIGIBLE group=mlp1 rwg=%d iso_fol_pass=%s\n", RWGS[ri], mlp_iso_fol_ok[ri] ? "YES" : "NO");
        }

        // ---- (b) 3-mod Attn (24 invocations/step): evaluate EVERY RWG independently ----
        const SpeedSummary aa_attn_iso = run_abba_baab(rounds, [&] { return measure_attn_step(-1, false); }, [&] { return measure_attn_step(-1, false); });
        const SpeedSummary aa_attn_fol = run_abba_baab(rounds, [&] { return measure_attn_step(-1, true); }, [&] { return measure_attn_step(-1, true); });
        const double aa_attn_iso_abs = std::fabs(aa_attn_iso.gain_med_us);
        const double aa_attn_fol_abs = std::fabs(aa_attn_fol.gain_med_us);
        print_speed("attn3", "AA_control", "isolated", aa_attn_iso, 0.0);
        print_speed("attn3", "AA_control", "follower16MiB", aa_attn_fol, 0.0);

        std::array<SpeedSummary, 3> attn_iso{}, attn_fol{};
        std::array<bool, 3> attn_iso_fol_ok{false, false, false};
        for (int ri = 0; ri < 3; ++ri) {
            attn_iso[ri] = run_abba_baab(rounds, [&] { return measure_attn_step(-1, false); }, [&] { return measure_attn_step(ri, false); });
            attn_fol[ri] = run_abba_baab(rounds, [&] { return measure_attn_step(-1, true); }, [&] { return measure_attn_step(ri, true); });
            attn_iso_fol_ok[ri] = passes_bar(attn_iso[ri], aa_attn_iso_abs) && passes_bar(attn_fol[ri], aa_attn_fol_abs);
            const std::string nm = "fused_rwg" + std::to_string(RWGS[ri]);
            print_speed("attn3", nm.c_str(), "isolated", attn_iso[ri], aa_attn_iso_abs);
            print_speed("attn3", nm.c_str(), "follower16MiB", attn_fol[ri], aa_attn_fol_abs);
            std::printf("ELIGIBLE group=attn3 rwg=%d iso_fol_pass=%s\n", RWGS[ri], attn_iso_fol_ok[ri] ? "YES" : "NO");
        }

        // ---- (c) Full 48-invocation chain (ctl_norm + down -> ctl_out): per-RWG gating without displacement! ----
        const SpeedSummary aa_ch_iso = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, false); }, [&] { return measure_chain48_step(-1, -1, false); });
        const SpeedSummary aa_ch_fol = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, true); }, [&] { return measure_chain48_step(-1, -1, true); });
        const double aa_ch_iso_abs = std::fabs(aa_ch_iso.gain_med_us);
        const double aa_ch_fol_abs = std::fabs(aa_ch_fol.gain_med_us);
        print_speed("chain48", "AA_control", "isolated", aa_ch_iso, 0.0);
        print_speed("chain48", "AA_control", "follower16MiB", aa_ch_fol, 0.0);

        std::vector<std::pair<int, int>> timed_chain_pairs;
        auto record_pair = [&](int a_mode, int m_mode) {
            const std::pair<int, int> pr{a_mode, m_mode};
            if (std::find(timed_chain_pairs.begin(), timed_chain_pairs.end(), pr) == timed_chain_pairs.end()) {
                timed_chain_pairs.push_back(pr);
            }
        };

        auto pick_best_ri = [](const std::array<bool, 3> &ok, const std::array<SpeedSummary, 3> &fol) {
            int best = -1;
            for (int ri = 0; ri < 3; ++ri) {
                if (ok[ri] && (best < 0 || fol[ri].gain_med_us > fol[best].gain_med_us)) best = ri;
            }
            if (best >= 0) return best;
            best = 0;
            for (int ri = 1; ri < 3; ++ri) {
                if (fol[ri].gain_med_us > fol[best].gain_med_us) best = ri;
            }
            return best;
        };

        // Evaluate EVERY iso+fol passing MLP RWG in chain48 (or fastest diagnostic if none passed iso+fol).
        std::array<bool, 3> mlp_arm_pass{false, false, false};
        int mlp_pass_rwg = -1;
        double mlp_pass_net = -1e9;
        bool any_mlp_elig = mlp_iso_fol_ok[0] || mlp_iso_fol_ok[1] || mlp_iso_fol_ok[2];
        const int diag_mlp_ri = pick_best_ri(mlp_iso_fol_ok, mlp_fol);
        for (int ri = 0; ri < 3; ++ri) {
            if (!mlp_iso_fol_ok[ri] && (any_mlp_elig || ri != diag_mlp_ri)) continue;
            record_pair(-1, ri);
            const SpeedSummary c_iso = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, false); }, [&] { return measure_chain48_step(-1, ri, false); });
            const SpeedSummary c_fol = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, true); }, [&] { return measure_chain48_step(-1, ri, true); });
            const std::string lbl = chain_label(-1, ri);
            print_speed("chain48", lbl.c_str(), "isolated", c_iso, aa_ch_iso_abs);
            print_speed("chain48", lbl.c_str(), "follower16MiB", c_fol, aa_ch_fol_abs);
            if (mlp_iso_fol_ok[ri] && passes_bar(c_iso, aa_ch_iso_abs) && passes_bar(c_fol, aa_ch_fol_abs)) {
                mlp_arm_pass[ri] = true;
                const double net = c_fol.gain_med_us - aa_ch_fol_abs;
                if (net > mlp_pass_net) { mlp_pass_net = net; mlp_pass_rwg = RWGS[ri]; }
            }
        }

        // Evaluate EVERY iso+fol passing Attn RWG in chain48 (or fastest diagnostic if none passed iso+fol).
        std::array<bool, 3> attn_arm_pass{false, false, false};
        int attn_pass_rwg = -1;
        double attn_pass_net = -1e9;
        bool any_attn_elig = attn_iso_fol_ok[0] || attn_iso_fol_ok[1] || attn_iso_fol_ok[2];
        const int diag_attn_ri = pick_best_ri(attn_iso_fol_ok, attn_fol);
        for (int ri = 0; ri < 3; ++ri) {
            if (!attn_iso_fol_ok[ri] && (any_attn_elig || ri != diag_attn_ri)) continue;
            record_pair(ri, -1);
            const SpeedSummary c_iso = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, false); }, [&] { return measure_chain48_step(ri, -1, false); });
            const SpeedSummary c_fol = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, true); }, [&] { return measure_chain48_step(ri, -1, true); });
            const std::string lbl = chain_label(ri, -1);
            print_speed("chain48", lbl.c_str(), "isolated", c_iso, aa_ch_iso_abs);
            print_speed("chain48", lbl.c_str(), "follower16MiB", c_fol, aa_ch_fol_abs);
            if (attn_iso_fol_ok[ri] && passes_bar(c_iso, aa_ch_iso_abs) && passes_bar(c_fol, aa_ch_fol_abs)) {
                attn_arm_pass[ri] = true;
                const double net = c_fol.gain_med_us - aa_ch_fol_abs;
                if (net > attn_pass_net) { attn_pass_net = net; attn_pass_rwg = RWGS[ri]; }
            }
        }

        // Evaluate combined (attn, mlp) candidate pairs: preferred eligible pair + any pair whose combined isolated &
        // follower net gains could clear the 12 us bar.
        std::vector<std::pair<int, int>> both_cands;
        auto add_both_cand = [&](int a_ri, int m_ri) {
            const std::pair<int, int> pr{a_ri, m_ri};
            if (std::find(both_cands.begin(), both_cands.end(), pr) == both_cands.end()) both_cands.push_back(pr);
        };
        add_both_cand(diag_attn_ri, diag_mlp_ri);
        for (int a_ri = 0; a_ri < 3; ++a_ri) {
            for (int m_ri = 0; m_ri < 3; ++m_ri) {
                const double sum_iso = (attn_iso[a_ri].gain_med_us - aa_attn_iso_abs) + (mlp_iso[m_ri].gain_med_us - aa_mlp_iso_abs);
                const double sum_fol = (attn_fol[a_ri].gain_med_us - aa_attn_fol_abs) + (mlp_fol[m_ri].gain_med_us - aa_mlp_fol_abs);
                if ((attn_iso_fol_ok[a_ri] && mlp_iso_fol_ok[m_ri]) ||
                    (sum_iso >= TIER1_MIN_GAIN_US && sum_fol >= TIER1_MIN_GAIN_US)) {
                    add_both_cand(a_ri, m_ri);
                }
            }
        }

        bool both_pass = false;
        int both_pass_a_rwg = -1, both_pass_m_rwg = -1;
        double both_pass_net = -1e9;
        for (const auto &[a_ri, m_ri] : both_cands) {
            record_pair(a_ri, m_ri);
            const SpeedSummary c_iso = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, false); }, [&] { return measure_chain48_step(a_ri, m_ri, false); });
            const SpeedSummary c_fol = run_abba_baab(rounds, [&] { return measure_chain48_step(-1, -1, true); }, [&] { return measure_chain48_step(a_ri, m_ri, true); });
            const std::string lbl = chain_label(a_ri, m_ri);
            print_speed("chain48", lbl.c_str(), "isolated", c_iso, aa_ch_iso_abs);
            print_speed("chain48", lbl.c_str(), "follower16MiB", c_fol, aa_ch_fol_abs);
            if (passes_bar(c_iso, aa_ch_iso_abs) && passes_bar(c_fol, aa_ch_fol_abs)) {
                both_pass = true;
                const double net = c_fol.gain_med_us - aa_ch_fol_abs;
                if (net > both_pass_net) {
                    both_pass_net = net;
                    both_pass_a_rwg = RWGS[a_ri];
                    both_pass_m_rwg = RWGS[m_ri];
                }
            }
        }

        // 7. Post-speed integrity checks: follower checksums + bit-exactness of ALL timed chain pairs on BOTH sets!
        follower.verify();
        if (const size_t faults = run_exactness("post", timed_chain_pairs); faults != 0) {
            std::printf("RESULT POST-SPEED EXACTNESS FAIL: %zu differing words or guard faults\n", faults);
            return 1;
        }

        const bool mlp_pass = mlp_arm_pass[0] || mlp_arm_pass[1] || mlp_arm_pass[2];
        const bool attn_pass = attn_arm_pass[0] || attn_arm_pass[1] || attn_arm_pass[2];

        std::printf("VERDICT mlp1(pass_rwg=%d)=%s attn3(pass_rwg=%d)=%s chain48_both(a=%d,m=%d)=%s\n",
                    mlp_pass_rwg, mlp_pass ? "PASS" : "KILL",
                    attn_pass_rwg, attn_pass ? "PASS" : "KILL",
                    both_pass_a_rwg, both_pass_m_rwg, both_pass ? "PASS" : "KILL");

        if (mlp_pass || attn_pass || both_pass) {
            std::printf("RESULT TIER1 PASS (build=%s)\n", BUILD_MODE);
            return 0;
        }
        std::printf("RESULT TIER1 KILL (exact, no arm cleared %.1f us/step + >=3/4 wins on isolated & follower/chain)\n",
                    TIER1_MIN_GAIN_US);
        return 3;
    } catch (const AdmitError &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    } catch (const sycl::exception &e) {
        std::fprintf(stderr, "bench_ctl_down_fused: SYCL: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_ctl_down_fused: %s\n", e.what());
        return 1;
    }
}
