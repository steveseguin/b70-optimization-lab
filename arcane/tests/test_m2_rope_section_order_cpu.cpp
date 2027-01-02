// test_m2_rope_section_order_cpu.cpp — Pure host C++17 unit tests for gguf_m2_rope_policy.hpp (M2 / llama.cpp#35686).
//
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined arcane/tests/test_m2_rope_section_order_cpu.cpp -o /tmp/test_m2_rope_section_order_cpu
//   /tmp/test_m2_rope_section_order_cpu

#include "../include/runtime/gguf_m2_rope_policy.hpp"

#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using b70::m2_rope::SectionOrderResult;
using b70::m2_rope::SectionOrderStatus;
using b70::m2_rope::check_m2_rope_section_order;
using b70::m2_rope::is_m2_rope_order_arch;
using b70::m2_rope::is_valid_ident_str;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool cond, const char* label) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL (check #%d): %s\n", g_checks, label);
    }
}

static void expect_status(const SectionOrderResult& r, SectionOrderStatus want,
                          const char* label, bool expect_message) {
    check(r.status == want, label);
    check(expect_message ? !r.message.empty() : r.message.empty(), label);
}

static void test_arch_matching() {
    check(is_m2_rope_order_arch("qwen35"), "arch qwen35 matches");
    check(is_m2_rope_order_arch("qwen35moe"), "arch qwen35moe matches");
    check(is_m2_rope_order_arch("minicpmo5_5"), "arch minicpmo5_5 matches");
    check(is_m2_rope_order_arch("zyxt"), "arch zyxt matches");
    check(is_m2_rope_order_arch("minicpmo5"), "arch minicpmo5 matches");
    check(is_m2_rope_order_arch("qwen4exp"), "arch qwen4exp matches");
    check(is_m2_rope_order_arch("qwen3_5"), "arch qwen3_5 matches");
    check(is_m2_rope_order_arch("qwen3_5_moe"), "arch qwen3_5_moe matches");
    check(is_m2_rope_order_arch("qwen36"), "arch qwen36 matches");
    check(is_m2_rope_order_arch("qwen36moe"), "arch qwen36moe matches");
    check(is_m2_rope_order_arch("qwen38"), "arch qwen38 matches");
    check(is_m2_rope_order_arch("qwen38moe"), "arch qwen38moe matches");

    check(!is_m2_rope_order_arch("llama"), "arch llama does not match");
    check(!is_m2_rope_order_arch("gemma4"), "arch gemma4 does not match");
    check(!is_m2_rope_order_arch("qwen3"), "arch qwen3 does not match");
    check(!is_m2_rope_order_arch(""), "empty arch does not match");
    check(!is_m2_rope_order_arch("Qwen35"), "case-mismatched arch does not match");
}

static void test_ident_validation() {
    check(is_valid_ident_str("zyxt"), "ident zyxt valid");
    check(is_valid_ident_str("a"), "ident single char valid");
    check(is_valid_ident_str("A-Z_0.9-x"), "ident allowed charset valid");
    check(is_valid_ident_str(std::string(64, 'q')), "ident length 64 valid");

    check(!is_valid_ident_str(""), "empty string invalid");
    check(!is_valid_ident_str(std::string(65, 'q')), "length 65 invalid");
    check(!is_valid_ident_str(" zyxt"), "leading space invalid");
    check(!is_valid_ident_str("zyxt "), "trailing space invalid");
    check(!is_valid_ident_str("zy\txt"), "tab invalid");
    check(!is_valid_ident_str("zyxt\n"), "trailing newline invalid");
    check(!is_valid_ident_str("zyxt\r\n"), "CRLF invalid");
    check(!is_valid_ident_str(std::string("zy\0xt", 5)), "embedded NUL invalid");
    check(!is_valid_ident_str("\x01zyxt"), "control byte 0x01 invalid");
    check(!is_valid_ident_str("\x7f"), "DEL byte invalid");
    check(!is_valid_ident_str("\x1b[31m"), "ANSI escape invalid");
    check(!is_valid_ident_str("zyxt;id"), "shell semicolon invalid");
    check(!is_valid_ident_str("../zyxt"), "slash invalid");
    check(!is_valid_ident_str("zyxt=1"), "equals invalid");
    check(!is_valid_ident_str("\"zyxt\""), "double quote invalid");
    check(!is_valid_ident_str("'zyxt'"), "single quote invalid");
    check(!is_valid_ident_str("\xC3\xA9"), "non-ASCII UTF-8 invalid");
    check(!is_valid_ident_str(std::string(1, static_cast<char>(0xFF))), "byte 0xFF invalid");
}

static void test_section_order_policy() {
    const std::vector<int> sections4 = {16, 24, 24, 0};
    const std::vector<int> sections2 = {32, 32};
    const std::vector<int> empty_sections;

    // 1. Missing section_order with non-empty rope_sections on matching arch -> WarnDefaultZyxt.
    {
        const std::unordered_map<std::string, std::string> meta;
        for (const char* arch : {"qwen35", "qwen35moe", "minicpmo5", "minicpmo5_5", "zyxt", "qwen4exp"}) {
            const auto r = check_m2_rope_section_order(arch, sections4, meta);
            expect_status(r, SectionOrderStatus::WarnDefaultZyxt, "missing section_order warns", true);
            check(r.message.find("defaulting to zyxt") != std::string::npos, "warn message mentions zyxt default");
        }
        // Looked-up key uses arch prefix verbatim.
        const std::unordered_map<std::string, std::string> wrong_prefix_meta = {
            {"qwen35.rope.section_order", "zyxt"}
        };
        const auto r_alias = check_m2_rope_section_order("minicpmo5", sections4, wrong_prefix_meta);
        expect_status(r_alias, SectionOrderStatus::WarnDefaultZyxt, "minicpmo5 checks its own metadata prefix", true);
    }

    // 2. Explicit section_order == "zyxt" -> Ok with empty message.
    {
        const std::unordered_map<std::string, std::string> meta = {
            {"qwen35.rope.section_order", "zyxt"},
            {"qwen35moe.rope.section_order", "zyxt"},
            {"minicpmo5.rope.section_order", "zyxt"},
            {"minicpmo5_5.rope.section_order", "zyxt"},
            {"qwen4exp.rope.section_order", "zyxt"},
        };
        for (const char* arch : {"qwen35", "qwen35moe", "minicpmo5", "minicpmo5_5", "qwen4exp"}) {
            expect_status(check_m2_rope_section_order(arch, sections4, meta), SectionOrderStatus::Ok,
                          "explicit zyxt is Ok", false);
        }
        // Non-empty sections of other sizes still accepted when zyxt.
        expect_status(check_m2_rope_section_order("qwen35moe", sections2, meta), SectionOrderStatus::Ok,
                      "qwen35moe 2-element sections with zyxt Ok", false);
    }

    // 3. Conflict: valid identifier string != "zyxt" -> Conflict.
    {
        for (const std::string& bad_val : {std::string("xyzt"), std::string("zyxw"), std::string("ABCD"),
                                          std::string("1"), std::string(64, 'z')}) {
            const std::unordered_map<std::string, std::string> meta = {{"qwen35.rope.section_order", bad_val}};
            const auto r = check_m2_rope_section_order("qwen35", sections4, meta);
            expect_status(r, SectionOrderStatus::Conflict, "non-zyxt valid ident conflicts", true);
        }
    }

    // 4. Invalid strings -> InvalidString (including empty value, >64 chars, injection chars).
    {
        std::vector<std::string> invalid_values = {
            "", std::string(65, 'a'), "zyxt\n", "zyxt\nrm -rf", "zyxt\t", " zyxt", "zyxt ",
            std::string("zy\0xt", 5), "a/b", "a;b", "a=b", "\x1b[0m", "z\"y", std::string(1, '\0')
        };
        for (const auto& val : invalid_values) {
            const std::unordered_map<std::string, std::string> meta = {{"minicpmo5.rope.section_order", val}};
            const auto r = check_m2_rope_section_order("minicpmo5", sections4, meta);
            expect_status(r, SectionOrderStatus::InvalidString, "malformed section_order is InvalidString", true);
        }
        // 64-char exact boundary of valid chars is valid identifier (hence Conflict, not InvalidString).
        const std::unordered_map<std::string, std::string> meta64 = {
            {"qwen35.rope.section_order", std::string("zyxt") + std::string(60, '_')}
        };
        expect_status(check_m2_rope_section_order("qwen35", sections4, meta64), SectionOrderStatus::Conflict,
                      "64-char valid ident is Conflict not InvalidString", true);
        // Newline after zyxt specifically must not be treated as zyxt.
        const std::unordered_map<std::string, std::string> meta_nl = {{"qwen35.rope.section_order", "zyxt\n"}};
        expect_status(check_m2_rope_section_order("qwen35", sections4, meta_nl), SectionOrderStatus::InvalidString,
                      "zyxt plus newline is InvalidString", true);
    }

    // 5. Empty rope_sections or non-matching arch -> Ok regardless of metadata presence/value.
    {
        const std::unordered_map<std::string, std::string> conflict_meta = {
            {"qwen35.rope.section_order", "xyzt"},
            {"qwen35moe.rope.section_order", "zyxt\n"},
            {"llama.rope.section_order", "xyzt"},
            {"gemma4.rope.section_order", "xyzt"},
        };
        expect_status(check_m2_rope_section_order("qwen35", empty_sections, conflict_meta),
                      SectionOrderStatus::Ok, "empty rope_sections skips check even with conflict metadata", false);
        expect_status(check_m2_rope_section_order("qwen35", empty_sections, {}),
                      SectionOrderStatus::Ok, "empty rope_sections missing metadata Ok", false);
        expect_status(check_m2_rope_section_order("llama", sections4, conflict_meta),
                      SectionOrderStatus::Ok, "llama with rope_sections and bad metadata Ok", false);
        expect_status(check_m2_rope_section_order("gemma4", sections4, conflict_meta),
                      SectionOrderStatus::Ok, "gemma4 with rope_sections and bad metadata Ok", false);
        expect_status(check_m2_rope_section_order("llama", sections4, {}),
                      SectionOrderStatus::Ok, "llama missing metadata Ok", false);
        expect_status(check_m2_rope_section_order("gemma4", sections4, {}),
                      SectionOrderStatus::Ok, "gemma4 missing metadata Ok", false);
    }
}

int main() {
    std::printf("=== M2 rope.section_order policy CPU unit tests ===\n");
    test_arch_matching();
    test_ident_validation();
    test_section_order_policy();
    std::printf("Summary: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures != 0) {
        std::printf("FAILED: M2_ROPE_SECTION_ORDER_CPU_FAIL\n");
        return 1;
    }
    std::printf("PASSED: M2_ROPE_SECTION_ORDER_CPU_PASS\n");
    return 0;
}
