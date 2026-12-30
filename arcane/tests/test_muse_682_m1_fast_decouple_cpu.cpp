// Issue #682 CPU guard: B70_MUSE_GQA16_M1_FAST does not depend on B70_MUSE_GQA16_Q8_SLM_V2, and SLM_V2 (Roles) is opt-in.
// Runs the predicates that the Muse graph runs (src/models/muse_glimmer_gqa16_policy.hpp). No SYCL, no GPU, no model.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Iarcane/include -Iarcane/include/runtime -Iarcane/src/models
//       arcane/tests/test_muse_682_m1_fast_decouple_cpu.cpp -o /tmp/test_muse_682_m1_fast_decouple_cpu
//
//   parse      every spelling of SLM_V2
//   kernels    which kernel a step takes, by SLM_V2, M1_FAST and the older switches
//   agreement  banner against dispatch, over every combination of their inputs
//   env        the getters, which read the environment once: a forked child for each environment
//   source     the dispatch and the banner call these predicates, and do not ask for SLM_V2 themselves
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1   // kernel_plan_config.hpp without device headers
#endif
#include "kernel_plan_config.hpp"
#include "muse_glimmer_gqa16_policy.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace mu = b70::muse;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 40) std::fprintf(stderr, "FAIL %s\n", what.c_str());
}
std::string show(const char* v) { return v ? "\"" + std::string(v) + "\"" : "unset"; }

constexpr mu::Gqa16M1Switches kAllOn{true, true, true, true, true};
static_assert(kAllOn.on());
static_assert(mu::gqa16_m1_fast_takes_step(kAllOn, true, false, 1, false, 2));
static_assert(mu::gqa16_m1_fast_reachable(kAllOn, false, true, 1, true, true, true));

void parse_tests() {
    for (const char* v : {"1", "true", "on", "yes", "TRUE", "True", "tRuE", "ON", "On", "oN", "YES", "Yes", "yEs"})
        check(mu::gqa16_q8_slm_v2_from_env(v), "SLM_V2 " + show(v) + " is on");
    const char* const off[] = {nullptr, "", "0", "false", "off", "no", "FALSE", "Off", "NO", "2", "11", "10", "01", "-1", " 1", "1 ", "\n", "tru",
                               "truee", "o", "onn", "ye", "yess", "y", "t", "enabled", "auto", "default", "garbage", "\xff\xfe", "1\n"};
    for (const char* v : off) check(!mu::gqa16_q8_slm_v2_from_env(v), "SLM_V2 " + show(v) + " is off");
}

// The order of try_launch_gqa16_xmx_q8_as() and submit_gqa16_xmx_q8_s8().
enum class Kernel { M1Fast, Roles, Other };
Kernel kernel_of(const mu::Gqa16M1Switches& sw, bool slm_v2, int M, bool wide = false, bool tree = false, int kv = 2) {
    if (mu::gqa16_m1_fast_takes_step(sw, true, wide, M, tree, kv)) return Kernel::M1Fast;
    if (!sw.splitk) return Kernel::Other;
    return mu::gqa16_q8_roles_selected(sw.s8_v2, sw.slm, sw.slm_twg, slm_v2, kv) ? Kernel::Roles : Kernel::Other;
}

void kernel_tests() {
    for (const bool slm_v2 : {false, true}) {
        const std::string at = std::string(" SLM_V2=") + (slm_v2 ? "1" : "0");
        const Kernel rows = slm_v2 ? Kernel::Roles : Kernel::Other;
        check(kernel_of(kAllOn, slm_v2, 1) == Kernel::M1Fast, "one linear row takes the M1 kernel" + at);
        check(kernel_of(kAllOn, slm_v2, 1, false, true) == rows, "one row of a tree does not" + at);
        check(kernel_of(kAllOn, slm_v2, 1, true) == rows, "one row on the wide path does not" + at);
        for (int M : {2, 4, 8, 9, 16, 17, 32})
            check(kernel_of(kAllOn, slm_v2, M, M > 16) == rows, "Roles by SLM_V2 alone at M=" + std::to_string(M) + at);
        auto sw = kAllOn;
        sw.m1_fast = false;
        check(kernel_of(sw, slm_v2, 1) == rows, "M1_FAST=0: the kernel of the other row counts" + at);
        check(kernel_of(kAllOn, slm_v2, 1, false, false, 1) == Kernel::Other, "one K/V head: neither" + at);
        for (bool mu::Gqa16M1Switches::*off : {&mu::Gqa16M1Switches::s8_v2, &mu::Gqa16M1Switches::slm, &mu::Gqa16M1Switches::slm_twg}) {
            sw = kAllOn;
            sw.*off = false;
            check(kernel_of(sw, slm_v2, 1) == Kernel::Other && kernel_of(sw, slm_v2, 8) == Kernel::Other, "an older switch turns both off" + at);
        }
        sw = kAllOn;
        sw.splitk = false;
        check(kernel_of(sw, slm_v2, 1) != Kernel::M1Fast, "SPLITK=0 turns M1_FAST off" + at);
    }
}

// The banner says "on" exactly when some step of the graph takes a one-row kernel.
void agreement_tests() {
    long steps = 0, wrong_dispatch = 0, wrong_banner = 0;
    for (int bits = 0; bits < 1 << 10; ++bits) {
        const auto bit = [bits](int i) { return (bits >> i & 1) != 0; };
        const mu::Gqa16M1Switches sw{bit(0), bit(1), bit(2), bit(3), bit(4)};
        const bool global_fp4 = bit(5), q8_kv = bit(6), xmx = bit(7), xmx_q8 = bit(8), s8 = bit(9);
        for (const int tp : {1, 2, 4}) {
            bool reached = false;
            for (const int kv : {1, 2, 4})
                for (const int M : {1, 2, 3, 4, 8, 16, 17, 32})
                    for (const bool wide : {false, true})
                        for (const bool tree : {false, true}) {
                            const bool takes = mu::gqa16_m1_fast_takes_step(sw, s8, wide, M, tree, kv);
                            const bool one_row = M == 1 && !wide && !tree;
                            // Written out, not taken from the header.
                            const bool want = bit(0) && bit(1) && bit(2) && bit(3) && bit(4) && s8 && one_row && kv == 2;
                            wrong_dispatch += takes != want;
                            // attend() and attend_fp4() of the graph, whose target has two K/V heads per card at tp = 1.
                            if (kv == 2) reached |= global_fp4 ? one_row && sw.m1_fast : q8_kv && tp == 1 && xmx && xmx_q8 && takes;
                            ++steps;
                        }
            wrong_banner += mu::gqa16_m1_fast_reachable(sw, global_fp4, q8_kv, tp, xmx, xmx_q8, s8) != reached;
        }
    }
    check(steps == 1024L * 3 * 3 * 8 * 4, "agreement: every combination visited");
    check(wrong_dispatch == 0, "agreement: dispatch differs from its definition in " + std::to_string(wrong_dispatch) + " steps");
    check(wrong_banner == 0, "agreement: banner differs from the dispatch in " + std::to_string(wrong_banner) + " graphs");
}

struct Env { const char *m1_fast, *splitk, *s8_v2, *slm, *slm_twg, *slm_v2; };
void put(const char* name, const char* v) {
    if (v) ::setenv(name, v, 1);
    else ::unsetenv(name);
}
// In a child: 0, or the number of the first wrong answer.
int env_child(const Env& e) {
    put("B70_MUSE_GQA16_M1_FAST", e.m1_fast);
    put("B70_GQA_SPLITK", e.splitk);
    put("B70_MUSE_GQA16_Q8_S8_V2", e.s8_v2);
    put("B70_MUSE_GQA16_Q8_SLM", e.slm);
    put("B70_MUSE_GQA16_Q8_SLM_TWG", e.slm_twg);
    put("B70_MUSE_GQA16_Q8_SLM_V2", e.slm_v2);
    const auto zero = [](const char* v) { return v && std::string(v) == "0"; };
    const bool m1_fast = !zero(e.m1_fast), slm_v2 = e.slm_v2 && *e.slm_v2 && !zero(e.slm_v2);
    const bool older = !zero(e.s8_v2) && !zero(e.slm) && !zero(e.slm_twg), all = m1_fast && !zero(e.splitk) && older;
    const auto read = [] { return mu::gqa16_m1_switches(mu::gqa16_m1_fast_enabled(), b70::detail::gqa_splitk_enabled()); };
    const auto sw = read();
    const bool got_v2 = mu::gqa16_q8_slm_v2_from_env(std::getenv("B70_MUSE_GQA16_Q8_SLM_V2"));
    if (sw.m1_fast != m1_fast) return 1;
    if (sw.on() != all) return 2;
    if (got_v2 != slm_v2) return 3;
    if (mu::gqa16_m1_fast_reachable(sw, false, true, 1, true, true, true) != all) return 4;
    if ((kernel_of(sw, got_v2, 1) == Kernel::M1Fast) != all) return 5;
    if ((kernel_of(sw, got_v2, 8) == Kernel::Roles) != (sw.splitk && older && slm_v2)) return 6;
    // Read once: a later setenv changes nothing.
    for (const char* name : {"B70_MUSE_GQA16_M1_FAST", "B70_GQA_SPLITK", "B70_MUSE_GQA16_Q8_S8_V2", "B70_MUSE_GQA16_Q8_SLM", "B70_MUSE_GQA16_Q8_SLM_TWG"})
        put(name, all ? "0" : "1");
    return read().on() == all ? 0 : 7;
}
void env_tests() {
    // This process never calls a getter, so every child reads its own environment.
    for (const char* m1 : {(const char*)nullptr, "", "0", "1"})
        for (const char* v2 : {(const char*)nullptr, "", "0", "1", "On"})
            for (int off = 0; off < 16; ++off) {
                const auto sw = [off](int i) { return off >> i & 1 ? "0" : nullptr; };
                const Env e{m1, sw(0), sw(1), sw(2), sw(3), v2};
                std::fflush(nullptr);
                const pid_t pid = ::fork();
                if (pid == 0) ::_exit(env_child(e));
                int status = 0;
                pid_t w = -1;
                if (pid > 0) do { w = ::waitpid(pid, &status, 0); } while (w < 0 && errno == EINTR);
                check(pid > 0 && w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                      "env M1_FAST=" + show(m1) + " SLM_V2=" + show(v2) + " SPLITK=" + show(e.splitk) + " S8_V2=" + show(e.s8_v2) + " SLM=" +
                          show(e.slm) + " SLM_TWG=" + show(e.slm_twg) + " status=" + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
            }
}

// A source file without comments and whitespace. String literals stay.
std::string code_of(const std::string& name) {
    const std::string here = __FILE__;
    std::ifstream in(here.substr(0, here.find_last_of('/') + 1) + "../src/models/" + name);
    const std::string s{std::istreambuf_iterator<char>(in), {}};
    check(!s.empty(), "source " + name + " read (run from the directory of the build command)");
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 2, "//") == 0) i = std::min(s.find('\n', i), s.size());
        else if (s.compare(i, 2, "/*") == 0) {
            const size_t end = s.find("*/", i + 2);
            i = end == std::string::npos ? s.size() : end + 2;
        } else if (s[i] == '"') {
            const size_t from = i++;
            while (i < s.size() && s[i] != '"') i += s[i] == '\\' ? 2 : 1;
            i = std::min(i + 1, s.size());
            out.append(s, from, i - from);
        } else {
            if (!std::isspace(static_cast<unsigned char>(s[i]))) out += s[i];
            ++i;
        }
    }
    return out;
}
int count(const std::string& s, const std::string& what) {
    int n = 0;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
    return n;
}
// The body of the only function whose declaration starts with `head`.
std::string body_of(const std::string& code, const std::string& head) {
    check(count(code, head) == 1, "source: one " + head);
    const size_t at = code.find(head);
    if (at == std::string::npos) return {};
    // The parameter list first: it has {} among its defaults.
    int depth = 0;
    size_t i = code.find('(', at);
    for (; i < code.size(); ++i) {
        depth += (code[i] == '(') - (code[i] == ')');
        if (!depth) break;
    }
    const size_t open = code.find('{', i);
    for (i = open, depth = 0; i < code.size(); ++i) {
        depth += (code[i] == '{') - (code[i] == '}');
        if (!depth) return code.substr(open, i + 1 - open);
    }
    return {};
}

void source_tests() {
    const std::string decode = code_of("muse_glimmer_gqa16_decode.hpp"), graph = code_of("muse_glimmer_graph.hpp"),
                      policy = code_of("muse_glimmer_gqa16_policy.hpp");
    const std::string include = "#include\"muse_glimmer_gqa16_policy.hpp\"", getter = "gqa16_q8_slm_v2_enabled";
    check(count(decode, include) == 1 && count(graph, include) == 1, "source: both include the policy header");
    check(!policy.empty() && count(policy, "sycl") == 0 && count(policy, "#include\"") == 0, "source: the policy header has standard includes only");

    const std::string dispatch = body_of(decode, "booltry_launch_gqa16_xmx_q8_as("), banner = body_of(graph, "boolgqa16_m1_fast_active(");
    check(count(dispatch, "try_launch_gqa16_m1_s8(") == 1 && count(dispatch, "submit_gqa16_xmx_q8_s8<") == 1, "source: the whole dispatch found");
    check(count(dispatch, "gqa16_m1_fast_takes_step(gqa16_m1_switches(") == 1, "source: the dispatch asks gqa16_m1_fast_takes_step()");
    check(count(banner, "muse::gqa16_m1_fast_reachable(muse::gqa16_m1_switches(") == 1, "source: the banner asks gqa16_m1_fast_reachable()");
    for (const std::string& body : {dispatch, banner})
        check(!body.empty() && count(body, getter) == 0 && count(body, "slm_v2") == 0 && count(body, "SLM_V2") == 0,
              "source: neither dispatch nor banner of M1_FAST looks at SLM_V2");

    check(count(body_of(decode, "bool" + getter + "("), "gqa16_q8_slm_v2_from_env(std::getenv(\"B70_MUSE_GQA16_Q8_SLM_V2\"))") == 1,
          "source: the getter of SLM_V2 parses with gqa16_q8_slm_v2_from_env()");
    const std::string submit = body_of(decode, "boolsubmit_gqa16_xmx_q8_s8(");
    check(count(submit, "gqa16_q8_roles_selected(") == 1 && count(submit, getter + "()") == 1, "source: Roles stay behind SLM_V2");
    check(count(decode, getter) == 2 && count(graph, getter) == 0, "source: SLM_V2 has no other reader");
}
} // namespace

int main() {
    parse_tests();
    kernel_tests();
    agreement_tests();
    env_tests();
    source_tests();
    std::printf("CPU_MUSE_682_M1_FAST_DECOUPLE %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
