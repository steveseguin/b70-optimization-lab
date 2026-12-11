// isa_mix_live: R16 Rank #1's machine-code probe for src/mix_live_opt.hpp. Compiles the incumbent depth mix
// (fz::mix_fused -> mix_fused_v<9> and <12>, engine labels mix_norm / mix_out / mix_save) and the arms' twelve kernels
// mlo::MixLiveK<NS, KIND> (NS = 2..5 live states; KIND 0 = mix_out with direct float4 stores (both arms), 1 = mix_norm
// through the float4 sums and the local-memory transpose (MIX_NS_EXACT), 2 = mix_norm with lane-owned channels
// (MIX_NS_RMS)) for IGC_ShaderDumpEnable. Every launch site is a valid call on real card buffers with run-time
// arguments (isa_probe_calls: no constant shape, no null output), so every kernel is reached and emitted.
//   isa_mix_live --mode              the build mode (fma / INK_NO_FMA), nothing opened
//   isa_mix_live --list              the kernels and the mangled-name fragments --scan looks for
//   isa_mix_live --probe <card>      runs the valid calls once (19 launches: the 12 MixLiveK<NS, KIND> through
//       mlo::mix_live with each MixLivePath checked, KIND 0 in both arms; a save role through mix_live's fallback;
//       mix_fused_v<9> and <12> directly), waits for them, then asks the runtime for each MixLiveK's
//       private and spill bytes (kernel_device_specific::private_mem_size, ext_intel spill_memory_size). Exit 0: every
//       call took its kernel and every kernel has 0 private and 0 spill bytes; 1: a call or a kernel is wrong;
//       4: the runtime did not report a size (DIAGNOSTIC); 2: usage
//   isa_mix_live --refuse <card>     malformed calls (n 0, a null current state, yp of 2 tokens, a slot past the table,
//       a null warm range) in every arm: each must throw before submission, and the poisoned outputs must be untouched
//   isa_mix_live --scan <dump dir>   reads every .asm under the dump (IGC_DumpToCustomDir) and prints, per dump found:
//       numGRF, //.instCount, sends (global .ugm / local .slm / gateway .gtwy), sync.bar count, the spill / scratch /
//       private evidence lines. Numbers read by std::strtoull(token, &end, 0): decimal or 0x hex ("//.scratch size
//       0x20" is 32), the whole token or unreadable. Recognized fields (header comments, any case, the number after
//       the field name, an optional '=' / ':'): spill / scratch sizes ("spill size", "spill memory size", "scratch
//       size", "scratch memory size", "scratch space size") and private memory sizes ("private memory size", "private
//       size"). Exit 1 (FAIL) if, in ANY dump of an arm kernel: numGRF != 128; a positive value of a recognized field
//       or any positive number on another spill / scratch / private header line; a spilling register allocator
//       (//.RA type ...SPILL...); an instruction whose comment says spill / scratch; a Scratch[ operand on any line;
//       sync.bar != 2 (KIND 0) / 4 (KIND 1) / 3 (KIND 2, the transpose's barrier gone); or, at some NS, a KIND 2 dump
//       without fewer local-memory sends than every KIND 1 dump (the 9,216-byte write and read gone). Exit 4
//       (DIAGNOSTIC) otherwise if a kernel, //.kernel, //.instCount or numGRF is missing, no dump has a sync.bar or a
//       local-memory send (the format is not the one assumed), a recognized field's value is missing or unreadable, or
//       an arm dump has no recognized spill / scratch size field reading 0 (no affirmative evidence: a private memory
//       size of 0 alone is not; IGC may leave //.spill size out when it is 0, so a clean dump can give 4 here: run
//       --probe for the runtime's bytes). Exit 0 (ISA PASS) only with all of it present and clean. Precedence:
//       FAIL > DIAGNOSTIC > PASS. Reported, not gated: the incumbent's dumps (one
//       kernel holding every role and path) and the arms' global sends per extra live state (expected +5 for KIND 0 /
//       1: three float4 chunk reads and two table entries; +11 for KIND 2: nine scalar reads and two table entries).
// Build / dump (the Coordinator):
//   D=/tmp/orch-r16/isa_mix_live; rm -rf $D; IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=$D scripts/build.sh isa_mix_live <out>
//   <out> --scan $D; <out> --probe 0; <out> --refuse 0
//   INK_CFLAGS=-DINK_NO_FMA: the same into a second directory (mac() lowers to a mul + add there)
#ifndef ISA_SCAN_ONLY // (the host build of the scanner alone: g++ -std=c++20 -DISA_SCAN_ONLY)
#include <cmath>
#include "../../src/mix_live_opt.hpp"
#endif
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef ISA_SCAN_ONLY
// the launches: externally visible and not inlined, every argument from the caller at run time (as isa_mix.cpp)
__attribute__((noinline)) sycl::event isa_mix_incumbent(sycl::queue &q, ink::fz::MixF a, size_t ld, float *out, const ink::fz::NormOut *no,
                                                        int n, int ntok, ink::fz::Warm wm) {
    return ink::fz::mix_fused(q, a, ld, out, no, 1e-6f, n, ntok, wm, 1); // mix_fused_v<9> and <12>
}
__attribute__((noinline)) sycl::event isa_mix_live(sycl::queue &q, int arm, ink::fz::MixF a, int slot_cap, size_t ld, float *out,
                                                   const ink::fz::NormOut *no, int n, int ntok, ink::fz::Warm wm,
                                                   ink::mlo::MixLivePath *path) {
    return ink::mlo::mix_live(q, arm, a, slot_cap, ld, out, no, 1e-6f, n, ntok, wm, 1, path); // MixLiveK<2..5, 0..2>
}
namespace {
using namespace ink;
// the probe's card buffers: real allocations for every pointer a call reads or writes (n up to 3072, 5 states, 3
// queries, T table rows of SLOTS slots, NQA query rows)
struct Bufs {
    static constexpr int NMAX = 3072, T = 4, NQA = 8, SLOTS = 8;
    static constexpr size_t WARM = (size_t)1 << 20;
    float *st[mlo::NS_MAX] = {}, *query = nullptr, *w = nullptr, *tinv = nullptr, *tsc = nullptr, *out = nullptr;
    float *y[3] = {}, *yl[3] = {};
    uint16_t *yp[3] = {};
    uint64_t *qall = nullptr;
    uint8_t *warm = nullptr;
    uint32_t *sink = nullptr;
    size_t out_n = 0;
    explicit Bufs(Device &d) {
        const size_t sn = (size_t)T * NMAX;
        std::vector<float> h(std::max(sn, (size_t)NQA * NMAX));
        uint32_t s = 0x2545f491u;
        auto fill = [&](float *p, size_t n, float lo, float hi) {
            for (size_t i = 0; i < n; ++i) {
                s = s * 1664525u + 1013904223u;
                h[i] = lo + (hi - lo) * (float)(s >> 8) * (1.0f / 16777216.0f);
            }
            d.q.memcpy(p, h.data(), n * sizeof(float)).wait_and_throw();
        };
        for (auto &p : st) { p = d.alloc<float>(sn); fill(p, sn, -2.0f, 2.0f); }
        query = d.alloc<float>((size_t)NQA * NMAX); fill(query, (size_t)NQA * NMAX, -1.0f, 1.0f);
        w = d.alloc<float>((size_t)3 * NMAX); fill(w, (size_t)3 * NMAX, 0.5f, 1.5f);
        tinv = d.alloc<float>((size_t)SLOTS * T); fill(tinv, (size_t)SLOTS * T, 0.01f, 0.05f);
        tsc = d.alloc<float>((size_t)SLOTS * T * NQA); fill(tsc, (size_t)SLOTS * T * NQA, -40.0f, 40.0f);
        out_n = (size_t)3 * NMAX;
        out = d.alloc<float>(out_n);
        for (int j = 0; j < 3; ++j) {
            y[j] = d.alloc<float>(NMAX);
            yl[j] = d.alloc<float>(xlane_floats(NMAX));
            yp[j] = d.alloc<uint16_t>((size_t)3 * NMAX);
        }
        std::vector<uint64_t> qa(NQA);
        for (int k = 0; k < NQA; ++k) qa[k] = (uint64_t)(uintptr_t)(query + (size_t)k * NMAX);
        qall = d.alloc<uint64_t>(NQA);
        d.q.memcpy(qall, qa.data(), NQA * sizeof(uint64_t)).wait_and_throw();
        warm = d.alloc<uint8_t>(WARM);
        d.q.memset(warm, 1, WARM).wait_and_throw();
        sink = d.alloc<uint32_t>(4);
        d.q.memset(sink, 0, 16).wait_and_throw();
    }
};
// one call's structs: ns states (blocks 0 .. ns - 2 at slots 1 .. ns - 1, the current state last), nq queries from
// query row qi0, rows t0 .. t0 + ntok - 1
fz::MixF mixf(const Bufs &b, int ns, int nq, int qi0, int t0) {
    fz::MixF a{};
    for (int s = 0; s + 1 < ns; ++s) { a.st[s] = b.st[s]; a.slot[s] = s + 1; }
    a.st[ns - 1] = b.st[mlo::NS_MAX - 1];
    a.ns = ns;
    a.query = b.query + (size_t)qi0 * Bufs::NMAX; a.nq = nq; a.qi0 = qi0;
    a.tinv = b.tinv; a.tsc = b.tsc; a.T = Bufs::T; a.NQA = Bufs::NQA; a.t0 = t0; a.mk_slot = -1; a.qall = b.qall;
    return a;
}
fz::NormOut normout(const Bufs &b, int nq, int n, bool yp) {
    fz::NormOut no{};
    for (int j = 0; j < nq; ++j) { no.y[j] = b.y[j]; no.w[j] = b.w + (size_t)j * n; no.yl[j] = b.yl[j]; no.yp[j] = yp ? b.yp[j] : nullptr; }
    return no;
}
fz::Warm warm_of(const Bufs &b, int nwg) {
    fz::Warm wm{};
    wm.s.add(b.warm, Bufs::WARM);
    wm.nwg = nwg;
    wm.sink = b.sink;
    return wm;
}
// the valid calls: every (NS, KIND) through mlo::mix_live (MixLivePath checked), the incumbent through mix_live's
// fallback (a save role) and fz::mix_fused at n 2304 and 3072. Shapes from run time (vn ... volatile). Returns the
// number of calls that did not take the expected path
int isa_probe_calls(Device &d, const Bufs &b, int &ncalls) {
    volatile int vn = mlo::E, vntok = 1, vt0 = 1, vnq3 = 3, vqi0 = 1, vnwg = 12, vn12 = 3072;
    const int n = vn, ntok = vntok, t0 = vt0, nq3 = vnq3, qi0 = vqi0, nwg = vnwg, n12 = vn12;
    int bad = 0;
    for (int kind = mlo::KIND_OUT; kind <= mlo::KIND_NORM_RMS; ++kind)
        for (int ns = mlo::NS_MIN; ns <= mlo::NS_MAX; ++ns) {
            const int arms[2] = {kind == mlo::KIND_NORM_RMS ? (int)mlo::MIX_NS_RMS : (int)mlo::MIX_NS_EXACT,
                                 kind == mlo::KIND_OUT ? (int)mlo::MIX_NS_RMS : -1};
            for (int arm : arms) {
                if (arm < 0) continue;
                const bool norm = kind != mlo::KIND_OUT;
                const int nq = norm ? nq3 : 1;
                const fz::MixF a = mixf(b, ns, nq, qi0, t0);
                const fz::NormOut no = normout(b, nq, n, true);
                mlo::MixLivePath p;
                isa_mix_live(d.q, arm, a, Bufs::SLOTS, (size_t)n, norm ? nullptr : b.out, norm ? &no : nullptr, n, ntok, warm_of(b, nwg), &p);
                ++ncalls;
                const bool ok = p.live && p.ns == ns && p.kind == kind;
                if (!ok) ++bad;
                std::printf("  call %-13s NS %d %-26s -> %s%s%s\n", mlo::arm_name(arm), ns, mlo::kind_name(kind),
                            p.live ? "MixLiveK" : "fz::mix_fused", ok ? "" : " WRONG PATH: ", ok ? "" : (p.why ? p.why : "?"));
            }
        }
    { // mix_live's fallback: a save role (slot SLOTS - 1) with mix_norm, run by fz::mix_fused (mix_fused_v<9>)
        fz::MixF a = mixf(b, 3, 1, qi0, t0);
        a.mk_slot = Bufs::SLOTS - 1;
        const fz::NormOut no = normout(b, 1, n, true);
        mlo::MixLivePath p;
        isa_mix_live(d.q, mlo::MIX_NS_EXACT, a, Bufs::SLOTS, (size_t)n, nullptr, &no, n, ntok, warm_of(b, nwg), &p);
        ++ncalls;
        const bool ok = !p.live && p.route == mlo::ROUTE_FALLBACK;
        bad += !ok;
        std::printf("  call MIX_NS_EXACT  NS 3 save role (fallback)     -> %s (%s)%s\n", p.live ? "MixLiveK" : "fz::mix_fused", p.why ? p.why : "-",
                    ok ? "" : " WRONG PATH");
    }
    { // the incumbent directly: mix_fused_v<9> (n 2304, mix_out) and mix_fused_v<12> (n 3072, mix_norm)
        isa_mix_incumbent(d.q, mixf(b, 4, 1, qi0, t0), (size_t)n, b.out, nullptr, n, ntok, warm_of(b, nwg));
        const fz::NormOut no = normout(b, 1, n12, true);
        isa_mix_incumbent(d.q, mixf(b, 5, 1, qi0, t0), (size_t)n12, nullptr, &no, n12, ntok, fz::Warm{});
        ncalls += 2;
        std::printf("  call incumbent     mix_fused_v<9> (n %d) and mix_fused_v<12> (n %d)\n", n, n12);
    }
    d.q.wait_and_throw();
    return bad;
}
// the runtime's private / spill bytes of MixLiveK<NS, KIND>: 0 both zero, 1 one non-zero, 4 not reported
template <int NS, int KIND> int kinfo(Device &d) {
    using KN = mlo::MixLiveK<NS, KIND>;
    std::printf("  MixLiveK<%d, %d> (%s):", NS, KIND, mlo::kind_name(KIND));
    int r = 0;
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        try {
            const size_t pv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
            std::printf(" private %zu B", pv);
            if (pv) r = 1;
        } catch (const std::exception &) { std::printf(" private n/a"); r = r ? r : 4; }
        try {
            if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
                const size_t sp = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
                std::printf(", spill %zu B", sp);
                if (sp) r = 1;
            } else { std::printf(", spill n/a (no ext_intel_spill_memory_size)"); r = r ? r : 4; }
        } catch (const std::exception &) { std::printf(", spill n/a"); r = r ? r : 4; }
    } catch (const std::exception &e) { std::printf(" kernel query failed (%s)", e.what()); r = 4; }
    std::printf("%s\n", r == 0 ? "" : r == 1 ? "  FAIL" : "  DIAGNOSTIC");
    return r;
}
template <int NS> void kinfo_ns(Device &d, int &fail, int &unknown) {
    for (int r : {kinfo<NS, 0>(d), kinfo<NS, 1>(d), kinfo<NS, 2>(d)}) { fail += r == 1; unknown += r == 4; }
}
int probe(int card) {
    Device d(card);
    Bufs b(d);
    int ncalls = 0;
    const int bad = isa_probe_calls(d, b, ncalls);
    std::printf("isa_mix_live --probe: %d calls on card %d, %d on the wrong path\n", ncalls, card, bad);
    int fail = 0, unknown = 0;
    std::printf("  the runtime's bytes per kernel (the arms' gate: 0 private, 0 spill):\n");
    kinfo_ns<2>(d, fail, unknown);
    kinfo_ns<3>(d, fail, unknown);
    kinfo_ns<4>(d, fail, unknown);
    kinfo_ns<5>(d, fail, unknown);
    if (bad || fail) { std::printf("PROBE FAIL (%d wrong paths, %d kernels with private / spill bytes)\n", bad, fail); return 1; }
    if (unknown) { std::printf("PROBE DIAGNOSTIC: %d kernels without a reported private / spill size\n", unknown); return 4; }
    std::printf("PROBE PASS: 12 MixLiveK kernels taken on their paths, 0 private and 0 spill bytes each\n");
    return 0;
}
// malformed calls through the same entry points: each must throw before submission; the outputs keep their poison
int refuse(int card) {
    Device d(card);
    Bufs b(d);
    d.q.memset(b.out, 0xff, b.out_n * sizeof(float)).wait_and_throw();
    for (int j = 0; j < 3; ++j) d.q.memset(b.y[j], 0xff, Bufs::NMAX * sizeof(float)).wait_and_throw();
    volatile int vn = mlo::E, vzero = 0, vtwo = 2;
    const int n = vn, zero = vzero, two = vtwo;
    struct Bad { const char *what; int n, ntok; bool norm, null_cur, slot_out, warm_null; };
    const Bad cases[] = {
        {"n 0", zero, 1, false, false, false, false},
        {"a null current state", n, 1, false, true, false, false},
        {"yp of 2 tokens", n, two, true, false, false, false},
        {"a block slot past the table", n, 1, false, false, true, false},
        {"a null warm range", n, 1, true, false, false, true},
    };
    int nthrow = 0, ntry = 0;
    for (const Bad &c : cases)
        for (int arm : {(int)mlo::MIX_INCUMBENT, (int)mlo::MIX_NS_EXACT, (int)mlo::MIX_NS_RMS}) {
            fz::MixF a = mixf(b, 4, 1, 1, 1);
            if (c.null_cur) a.st[a.ns - 1] = nullptr;
            if (c.slot_out) a.slot[1] = Bufs::SLOTS;
            const fz::NormOut no = normout(b, 1, n, true);
            fz::Warm wm = warm_of(b, 12);
            if (c.warm_null) wm.s.p[0] = nullptr;
            mlo::MixLivePath p;
            ++ntry;
            try {
                isa_mix_live(d.q, arm, a, Bufs::SLOTS, (size_t)n, c.norm ? nullptr : b.out, c.norm ? &no : nullptr, c.n, c.ntok, wm, &p);
                std::printf("  %-28s arm %d: NOT refused\n", c.what, arm);
            } catch (const std::exception &e) {
                ++nthrow;
                std::printf("  %-28s arm %d: refused (%s)\n", c.what, arm, e.what());
            }
        }
    ++ntry; // and fz::mix_fused itself on n 0
    try { isa_mix_incumbent(d.q, mixf(b, 3, 1, 1, 1), 0, b.out, nullptr, zero, 1, fz::Warm{}); }
    catch (const std::exception &) { ++nthrow; }
    d.q.wait_and_throw();
    std::vector<uint32_t> h(b.out_n);
    d.q.memcpy(h.data(), b.out, b.out_n * 4).wait_and_throw();
    long touched = 0;
    for (uint32_t v : h) touched += v != 0xffffffffu;
    for (int j = 0; j < 3; ++j) {
        std::vector<uint32_t> hy(Bufs::NMAX);
        d.q.memcpy(hy.data(), b.y[j], Bufs::NMAX * 4).wait_and_throw();
        for (uint32_t v : hy) touched += v != 0xffffffffu;
    }
    const bool ok = nthrow == ntry && touched == 0;
    std::printf("isa_mix_live --refuse: %d of %d malformed calls refused before submission, %ld output words written: %s\n", nthrow, ntry,
                touched, ok ? "ok" : "NO");
    return ok ? 0 : 1;
}
} // namespace
#endif

namespace {
// role 0: the incumbent; role 1: an arm kernel (ns, kind)
struct Probe { int role, ns, kind; std::string frag; };
std::vector<Probe> probes() {
    std::vector<Probe> v;
    v.push_back({0, 9, -1, "mix_fused_vILi9E"});
    v.push_back({0, 12, -1, "mix_fused_vILi12E"});
    for (int kind = 0; kind < 3; ++kind)
        for (int ns = 2; ns <= 5; ++ns)
            v.push_back({1, ns, kind, "8MixLiveKILi" + std::to_string(ns) + "ELi" + std::to_string(kind) + "EE"});
    return v;
}
const char *kind_short[3] = {"out", "norm-v4", "norm-rms"};
std::string probe_name(const Probe &p) {
    char b[96];
    if (p.role == 0) std::snprintf(b, sizeof b, "incumbent mix_fused_v<%d>", p.ns);
    else std::snprintf(b, sizeof b, "MixLiveK<%d, %d> (%s)", p.ns, p.kind, kind_short[p.kind]);
    return b;
}
struct Asm {
    std::string file, kernel;
    long inst = -1, grf = -1, sends = 0, ugm = 0, slm = 0, gtwy = 0, bars = 0;
    std::vector<std::string> ev_lines;   // header lines on spill / scratch / private memory (reported)
    long ev_spill0 = 0;                  // recognized spill / scratch size fields that read 0 (the affirmative evidence)
    long ev_priv0 = 0;                   // recognized private memory size fields that read 0 (reported: not evidence alone)
    long ev_bad = 0;                     // unreadable evidence: a recognized field without a readable value, or a number
                                         // token on one of those lines that does not read whole
    bool ev_nz = false;                  // a positive number on one of those lines (decimal, 0x hex, octal)
    std::string ra;                      // the //.RA type line
    bool ra_spill = false;               // a spilling register allocator (...SPILL... in //.RA type)
    long spill_insn = 0;                 // instructions whose comment says spill or scratch
    long scratch_ref = 0;                // lines with a Scratch[ operand (any case; option lines apart)
};
// a number starts at s[i]: a digit not inside a name, a register like r12 or a dotted field like 0.5
bool num_start(const std::string &s, size_t i) {
    return i < s.size() && std::isdigit((unsigned char)s[i]) && !(i > 0 && (std::isalnum((unsigned char)s[i - 1]) || s[i - 1] == '_' || s[i - 1] == '.'));
}
// the numeric token at s[i] (letters, digits, '_' and '.' up to the next other character) read by std::strtoull(tok,
// &end, 0): decimal, 0x hex ("0x20" is 32) or 0 octal. ok only if the whole token is the number (not "0x", "12ab",
// "1.5", "09" or out of range); end: the token's end
struct Num { bool ok = false; unsigned long long v = 0; size_t end = 0; };
Num read_num(const std::string &s, size_t i) {
    Num r;
    size_t e = i;
    while (e < s.size() && (std::isalnum((unsigned char)s[e]) || s[e] == '_' || s[e] == '.')) ++e;
    r.end = e;
    const std::string tok = s.substr(i, e - i);
    if (tok.empty() || !std::isdigit((unsigned char)tok[0])) return r;
    errno = 0;
    char *pe = nullptr;
    const unsigned long long v = std::strtoull(tok.c_str(), &pe, 0);
    if (errno == ERANGE || pe != tok.c_str() + tok.size()) return r;
    r.ok = true;
    r.v = v;
    return r;
}
// every number on a line (num_start): any positive (*pos), any token that does not read whole (*bad)
void scan_numbers(const std::string &s, bool &pos, bool &bad) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (!num_start(s, i)) continue;
        const Num n = read_num(s, i);
        pos |= n.ok && n.v > 0;
        bad |= !n.ok;
        i = n.end;
    }
}
std::string lower(std::string s) {
    for (auto &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
long number_after(const std::string &s, size_t from) { // the first number at or after from (read_num); -1 if none / unreadable
    while (from < s.size() && !num_start(s, from)) ++from;
    if (from >= s.size()) return -1;
    const Num n = read_num(s, from);
    return n.ok && n.v <= (unsigned long long)std::numeric_limits<long>::max() ? (long)n.v : -1;
}
// the recognized size fields of an IGC header comment (lowercase): spill / scratch (the affirmative evidence when 0) and
// private memory (reported; positive fails; never evidence on its own)
constexpr const char *SPILL_FIELDS[] = {"spill memory size", "spill size", "scratch memory size", "scratch space size", "scratch size"};
constexpr const char *PRIV_FIELDS[] = {"private memory size", "private size"};
// the value attached to the field at lo[at, at + len): blanks, an optional '=' or ':', blanks, then one number token
Num field_value(const std::string &lo, size_t at, size_t len) {
    size_t i = at + len;
    while (i < lo.size() && (lo[i] == ' ' || lo[i] == '\t')) ++i;
    if (i < lo.size() && (lo[i] == '=' || lo[i] == ':')) ++i;
    while (i < lo.size() && (lo[i] == ' ' || lo[i] == '\t')) ++i;
    if (!num_start(lo, i)) return Num{};
    return read_num(lo, i);
}
// an instruction line's opcode: the first token that is not a predicate "(W)", "(W&f0.0)", "(~f1.0)"
std::string opcode(const std::string &code) {
    std::istringstream is(code);
    std::string t;
    while (is >> t)
        if (t[0] != '(') return t;
    return {};
}
Asm parse(const std::filesystem::path &f) {
    Asm a;
    a.file = f.string();
    std::ifstream in(f);
    std::string ln;
    while (std::getline(in, ln)) {
        const size_t p = ln.find_first_not_of(" \t");
        if (p == std::string::npos) continue;
        const std::string lo = lower(ln);
        const bool is_comment = ln.compare(p, 2, "//") == 0;
        // compiler-option header comments only (strict prefix match at p, never a substring inside another header/instruction)
        const bool opts = is_comment && (lo.compare(p, 9, "//.option") == 0 || lo.compare(p, 19, "// compiler options") == 0 ||
                                         lo.compare(p, 18, "//compiler options") == 0 || lo.compare(p, 16, "// build options") == 0 ||
                                         lo.compare(p, 15, "//build options") == 0 || lo.compare(p, 10, "// options") == 0 ||
                                         lo.compare(p, 9, "//options") == 0);
        if (!opts && lo.find("scratch[") != std::string::npos) ++a.scratch_ref; // a scratch-space operand: spill / private use
        if (is_comment) {
            if (a.kernel.empty() && ln.compare(p, 9, "//.kernel") == 0) {
                std::istringstream is(ln.substr(p + 9));
                is >> a.kernel;
            }
            if (a.inst < 0 && ln.compare(p, 12, "//.instCount") == 0) a.inst = number_after(ln, p + 12);
            if (const size_t g = ln.find("numGRF"); a.grf < 0 && g != std::string::npos) a.grf = number_after(ln, g + 6);
            if (opts) continue;
            if (lo.find("//.ra type") != std::string::npos) {
                a.ra = ln.substr(p);
                a.ra_spill |= lo.find("spill") != std::string::npos;
            }
            const bool sp = lo.find("spill") != std::string::npos || lo.find("scratch") != std::string::npos;
            const bool pv = lo.find("private") != std::string::npos && (lo.find("size") != std::string::npos || lo.find("memory") != std::string::npos);
            if (!sp && !pv) continue;
            a.ev_lines.push_back(ln.substr(p));
            // parse EVERY recognized field occurrence on the line (strtoull, base 0); 0 is evidence (spill / scratch only),
            // positive fails, missing / non-numeric value records unreadable evidence
            auto field = [&](const char *name, bool spill_field) {
                const size_t nlen = std::strlen(name);
                for (size_t pos = 0; (pos = lo.find(name, pos)) != std::string::npos; pos += nlen) {
                    const Num v = field_value(lo, pos, nlen);
                    if (!v.ok) { ++a.ev_bad; continue; }
                    if (v.v > 0) a.ev_nz = true;
                    else if (spill_field) ++a.ev_spill0;
                    else ++a.ev_priv0;
                }
            };
            for (const char *nm : SPILL_FIELDS) field(nm, true);
            for (const char *nm : PRIV_FIELDS) field(nm, false);
            // any other number on the line (an unrecognized spill / scratch / private line too): positive fails, a token
            // that does not read is unreadable evidence
            bool pos = false, bad = false;
            scan_numbers(ln, pos, bad);
            a.ev_nz |= pos;
            a.ev_bad += bad;
            continue;
        }
        const size_t cm = ln.find("//");
        if (cm != std::string::npos) {
            const std::string lc = lower(ln.substr(cm));
            a.spill_insn += lc.find("spill") != std::string::npos || lc.find("scratch") != std::string::npos;
        }
        const std::string op = opcode(ln.substr(0, cm)); // the trailing comment (the message) apart
        const size_t dot = op.find('.');
        const std::string base = op.substr(0, dot), suf = dot == std::string::npos ? std::string() : op.substr(dot + 1);
        if (base == "send" || base == "sendc" || base == "sendg" || base == "sendgc" || base == "sends" || base == "sendsc") {
            ++a.sends;
            a.ugm += suf == "ugm" || suf == "ugml";
            a.slm += suf == "slm";
            a.gtwy += suf == "gtwy";
        } else if (base == "sync" && suf.compare(0, 3, "bar") == 0) {
            ++a.bars;
        }
    }
    return a;
}
int scan(const std::string &dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) { std::fprintf(stderr, "isa_mix_live --scan: %s is not a directory\n", dir.c_str()); return 2; }
    const auto P = probes();
    std::vector<std::vector<Asm>> found(P.size());
    long nasm = 0;
    for (auto it = fs::recursive_directory_iterator(dir, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file() || it->path().extension() != ".asm") continue;
        ++nasm;
        std::ifstream in(it->path());
        std::string head, ln;
        for (int i = 0; i < 400 && std::getline(in, ln); ++i) head += ln + "\n";
        const std::string fn = it->path().filename().string();
        const bool maybe = head.find("MixLiveK") != std::string::npos || head.find("mix_fused_v") != std::string::npos ||
                           fn.find("MixLiveK") != std::string::npos || fn.find("mix_fused_v") != std::string::npos;
        if (!maybe) continue;
        Asm a = parse(it->path());
        if (a.kernel.empty()) continue;
        for (size_t i = 0; i < P.size(); ++i)
            if (a.kernel.find(P[i].frag) != std::string::npos) found[i].push_back(a);
    }
    std::printf("isa_mix_live --scan %s: %ld .asm files\n", dir.c_str(), nasm);
    std::vector<std::string> diag; // why the result is DIAGNOSTIC (not FAIL, not PASS)
    bool bad = false, any_bar = false, any_slm = false;
    std::map<std::pair<int, int>, std::vector<const Asm *>> arm; // (kind, ns) -> every dump of the kernel
    for (size_t i = 0; i < P.size(); ++i) {
        if (found[i].empty()) {
            std::printf("  %-34s NOT FOUND (fragment %s)\n", probe_name(P[i]).c_str(), P[i].frag.c_str());
            diag.push_back(probe_name(P[i]) + " not found");
            continue;
        }
        for (const Asm &a : found[i]) {
            const std::string fn = fs::path(a.file).filename().string();
            std::printf("  %-34s %s: numGRF %ld, instCount %ld, sends %ld (ugm %ld, slm %ld, gtwy %ld), sync.bar %ld, spill evidence %s "
                        "(%ld spill / scratch fields at 0, %ld private at 0, %ld unreadable)%s\n",
                        probe_name(P[i]).c_str(), fn.c_str(), a.grf, a.inst, a.sends, a.ugm, a.slm, a.gtwy, a.bars,
                        a.ev_nz ? "POSITIVE" : a.ev_bad ? "UNREADABLE" : a.ev_spill0 ? "all 0" : "NONE", a.ev_spill0, a.ev_priv0, a.ev_bad,
                        a.ra_spill ? ", spilling RA" : "");
            for (auto &l : a.ev_lines) std::printf("      %s\n", l.c_str());
            if (!a.ra.empty()) std::printf("      %s\n", a.ra.c_str());
            if (a.spill_insn) std::printf("      %ld instructions with a spill / scratch comment\n", a.spill_insn);
            if (a.scratch_ref) std::printf("      %ld lines with a Scratch[ operand\n", a.scratch_ref);
            any_bar |= a.bars > 0;
            if (P[i].role != 1) continue; // (the incumbent's: reported only)
            any_slm |= a.slm > 0;
            if (a.inst < 0 || a.grf < 0) diag.push_back(fn + ": //.instCount or numGRF missing");
            if (a.grf >= 0 && a.grf != 128) { std::printf("      FAIL: numGRF %ld, not 128\n", a.grf); bad = true; }
            if (a.ev_nz || a.ra_spill || a.spill_insn || a.scratch_ref) { std::printf("      FAIL: spill / scratch / private memory\n"); bad = true; }
            else if (a.ev_bad) diag.push_back(fn + ": a spill / scratch / private value that does not read (unreadable evidence)");
            else if (!a.ev_spill0)
                diag.push_back(fn + ": no recognized spill / scratch size field reading 0 (no affirmative evidence; private memory alone is not)");
            arm[{P[i].kind, P[i].ns}].push_back(&a);
        }
    }
    static const int want_bar[3] = {2, 4, 3};
    if (!any_bar) diag.push_back("no sync.bar in any dump (the barrier form is not the one assumed)");
    if (!any_slm) diag.push_back("no local-memory (.slm) send in any arm dump (the send form is not the one assumed)");
    std::printf("  checks on every dump (barriers out 2 / norm-v4 4 / norm-rms 3; each norm-rms dump has fewer local sends than each norm-v4 one):\n");
    for (int ns = 2; ns <= 5; ++ns) {
        for (int kind = 0; kind < 3 && any_bar; ++kind) {
            auto it = arm.find({kind, ns});
            if (it == arm.end()) continue;
            for (const Asm *a : it->second)
                if (a->bars != want_bar[kind]) {
                    std::printf("    NS %d %s %s: sync.bar %ld, want %d: FAIL\n", ns, kind_short[kind], fs::path(a->file).filename().string().c_str(),
                                a->bars, want_bar[kind]);
                    bad = true;
                }
        }
        auto k1 = arm.find({1, ns}), k2 = arm.find({2, ns});
        if (!any_slm || k1 == arm.end() || k2 == arm.end()) continue;
        for (const Asm *a2 : k2->second)
            for (const Asm *a1 : k1->second) {
                const bool ok = a2->slm < a1->slm;
                std::printf("    NS %d: local-memory sends norm-v4 %ld -> norm-rms %ld (%s), barriers %ld -> %ld, instCount %ld -> %ld, global sends %ld -> %ld\n",
                            ns, a1->slm, a2->slm, ok ? "fewer: ok" : "NOT FEWER: FAIL", a1->bars, a2->bars, a1->inst, a2->inst, a1->ugm, a2->ugm);
                bad |= !ok;
            }
    }
    std::printf("  global sends per extra live state (reported; first dumps; expected +5 for out / norm-v4, +11 for norm-rms):\n");
    for (int kind = 0; kind < 3; ++kind) {
        std::string row;
        for (int ns = 3; ns <= 5; ++ns) {
            auto a = arm.find({kind, ns}), b = arm.find({kind, ns - 1});
            char buf[64];
            if (a != arm.end() && b != arm.end()) std::snprintf(buf, sizeof buf, " NS %d->%d %+ld", ns - 1, ns, a->second[0]->ugm - b->second[0]->ugm);
            else std::snprintf(buf, sizeof buf, " NS %d->%d ?", ns - 1, ns);
            row += buf;
        }
        std::printf("    %-9s%s\n", kind_short[kind], row.c_str());
    }
    if (bad) { std::printf("ISA FAIL\n"); return 1; }
    if (!diag.empty()) {
        std::printf("ISA DIAGNOSTIC (%zu):\n", diag.size());
        for (const std::string &s : diag) std::printf("  %s\n", s.c_str());
        return 4;
    }
    std::printf("ISA PASS\n");
    return 0;
}
} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "fma";
#endif
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) { std::printf("isa_mix_live build: %s\n", mode); return 0; }
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const auto &p : probes()) std::printf("%-9s %-34s %s\n", p.role ? "arm" : "incumbent", probe_name(p).c_str(), p.frag.c_str());
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--scan") == 0) return scan(argv[2]);
#ifndef ISA_SCAN_ONLY
    if (argc == 3 && (std::strcmp(argv[1], "--probe") == 0 || std::strcmp(argv[1], "--refuse") == 0)) {
        char *e = nullptr;
        const long card = std::strtol(argv[2], &e, 10);
        if (!argv[2][0] || *e || card < 0 || card > 15) { std::fprintf(stderr, "isa_mix_live: bad card '%s'\n", argv[2]); return 2; }
        try {
            return std::strcmp(argv[1], "--probe") == 0 ? probe((int)card) : refuse((int)card);
        } catch (const std::exception &ex) {
            std::fprintf(stderr, "isa_mix_live %s: %s\n", argv[1], ex.what());
            return 1;
        }
    }
#endif
    std::fprintf(stderr, "usage: isa_mix_live --mode | --list | --scan <dump dir> | --probe <card> | --refuse <card>   (exit 2: usage)\n");
    return 2;
}
