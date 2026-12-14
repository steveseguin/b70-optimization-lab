#!/usr/bin/env python3
"""Host-only #405 gate. Run directly for unittest, or with --bench for CSV.

Each tokenizer and parse mode has its own mode-0 oracle. Sizes are calibrated
in tokens, except short controls (bytes). Timing excludes calibration, segment
inspection, environment changes and ID checks. Each round rotates A/B/C.
Use --bench --quick for just the 8K and short cells, still 31 rounds each.
"""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

INCLUDE = Path(__file__).resolve().parents[1] / "include"
MODELS = Path("/mnt/fast-ai/llm-models")
GGUF = MODELS / "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
HF = MODELS / "Qwen4-35B-A3B-XeBit4"

CPP = r"""
#include "tokenizer.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <unordered_set>

using Tok = b70::GGUFTokenizer;
using Ids = std::vector<int32_t>;
using namespace std::literals;

static void mode(int m) {
    if (m < 0) {
        if (unsetenv("ARCANE_TOK_SEGMENT_MEMO"))
            throw std::runtime_error("unsetenv failed");
    } else if (setenv("ARCANE_TOK_SEGMENT_MEMO", std::to_string(m).c_str(), 1)) {
        throw std::runtime_error("setenv failed");
    }
}

constexpr auto code = R"(export function resolveUser(request: Request, cache: UserCache): User {
    const userId = request.session.userId;
    const user = cache.get(userId) ?? loadUser(userId);
    cache.set(userId, user);
    return user;
}
std::optional<User> findUser(const UserCache& cache, const UserId& userId) {
    const auto entry = cache.find(userId);
    if (entry == cache.end()) return std::nullopt;
    return entry->second;
}
)"sv;
constexpr auto tool = R"(<|im_start|>assistant
<tool_call>
{"name":"search_catalog","arguments":{"query":"waterproof hiking boots","limit":10,"filters":{"in_stock":true,"size":"42"}}}
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
{"results":[{"item":"Alpine Trail","price":128,"currency":"CAD"}]}
</tool_response><|im_end|>
)"sv;
constexpr auto prose = R"(On Tuesday the first ferry left the harbour before sunrise. The crew had spent the night checking the ropes and clearing ice from the deck. By the time the ferry reached the island, the wind had changed direction.

A few passengers walked up the hill to the village. Others stayed near the dock to help unload the mail. The next boat was due at noon, but no one knew whether the weather would hold.

)"sv;
constexpr auto mixed = "東京駅で次の電車を待ちます。 北京的咖啡馆今天开门吗？ 한글과 漢字。 "
                       "Montréal, café, cafe\u0301, São Paulo, Straße, Ångström, A\u030a. 👩🏽‍💻 🌿\n"sv;

static std::string records(std::string_view family, size_t count) {
    std::mt19937 rng(405);
    std::string s;
    for (size_t i = 0; i < count; ++i) {
        if (family == "repeated_code") s += code;
        else if (family == "tool_wrappers") s += tool;
        else if (family == "prose") s += prose;
        else if (family == "cjk_unicode") s += mixed;
        else if (family == "suffix") {
            s += code;
            s += R"({"event":"userLookup","status":"ok","source":"cache"})";
            s += '\n';
        } else if (family == "header") {
            // Random hexadecimal trace IDs, no special tokens at the join.
            for (int k = 0; k < 32; ++k) s += "0123456789abcdef"[rng() % 16];
            s += '\n';
        } else if (family == "random_unique_ids") {
            // Letters only: Qwen splits numeric suffixes digit by digit.
            s += ' ';
            for (int k = 0; k < 8; ++k) s += char('a' + rng() % 26);
            size_t n = i;
            for (int k = 0; k < 4; ++k, n /= 26) s += char('a' + n % 26);
            if (n) throw std::logic_error("identifier overflow");
        } else throw std::logic_error("unknown family");
    }
    return s;
}

static std::string sized(const Tok& t, bool parse, std::string_view family, size_t target) {
    mode(0);
    const size_t sample = t.encode(records(family, 64), false, parse).size();
    if (!sample) throw std::logic_error("empty calibration");
    return records(family, (target * 64 + sample / 2) / sample);
}

// Untimed. Inspect the tokenizer's real special buckets and pretokenizer via
// -fno-access-control. Both Qwen4 loaders use the non-normalizing GPT2 path.
// Replay the #405 probe policy to distinguish backoff from an actual retry.
struct Stats {
    size_t segments = 0, large = 0, large_bytes = 0, longest = 0;
    size_t spans = 0, large_spans = 0, eligible = 0, backoffs = 0, retry_hits = 0;

    void segment(const Tok& t, std::string_view s, bool unique) {
        if (s.empty()) return;
        ++segments;
        longest = std::max(longest, s.size());
        std::vector<std::pair<size_t, size_t>> words;
        t.pretokenize_qwen(s, words);
        spans += words.size();
        if (s.size() < 4096) return;
        ++large;
        large_bytes += s.size();
        large_spans += words.size();
        std::array<std::string_view, 64> memo{};
        std::unordered_set<std::string_view> seen;
        size_t resume = 0, probes = 0, hits = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            auto [a, b] = words[i];
            auto piece = s.substr(a, b - a);
            if (unique && !seen.insert(piece).second) throw std::logic_error("duplicate ID");
            if (piece.size() < 3 || piece.size() > 16) continue;
            ++eligible;
            if (i < resume) continue;
            auto& slot = memo[Tok::SvHash{}(piece) % memo.size()];
            if (slot == piece) {
                ++hits;
                if (resume) ++retry_hits;
            }
            slot = piece;
            if (++probes == 128) {
                if (hits < 16) {
                    resume = i + 1 + 1024;
                    ++backoffs;
                }
                hits = probes = 0;
            }
        }
    }

    Stats(const Tok& t, std::string_view s, bool parse, bool unique) {
        size_t start = 0;
        if (parse) {
            for (size_t pos = 0; pos < s.size();) {
                size_t len = 0;
                for (const auto& sp : t.special_by_first_[static_cast<unsigned char>(s[pos])]) {
                    if (s.substr(pos).starts_with(sp.text)) {
                        len = sp.text.size();
                        break;
                    }
                }
                if (!len) { ++pos; continue; }
                segment(t, s.substr(start, pos - start), unique);
                pos += len;
                start = pos;
            }
        }
        segment(t, s.substr(start), unique);
    }
};

static void cell(const Tok& t, const std::string& backend, bool parse, std::string_view family,
                 size_t target, const std::string& prompt, bool bench) {
    using Clock = std::chrono::steady_clock;
    const std::string label = backend + (parse ? " E " : " E0 ") + std::string(family)
                              + " " + std::to_string(target);
    mode(0);
    const Ids expected = t.encode(prompt, false, parse);
    const Stats st(t, prompt, parse, family == "random_unique_ids");
    if (family == "short_controls") {
        if (prompt.size() != target || st.large) throw std::logic_error(label + " control size");
    } else {
        if (expected.size() < target * 95 / 100 || expected.size() > target * 105 / 100)
            throw std::logic_error(label + " unexpected token count " + std::to_string(expected.size()));
        if (family == "tool_wrappers" && (parse ? st.segments <= 1 || st.large : !st.large))
            throw std::logic_error(label + " wrapper split");
        if (!(parse && family == "tool_wrappers") && !st.eligible)
            throw std::logic_error(label + " memo not exercised");
        if (family == "diverse_prefix_rep_suffix" && (!st.backoffs || !st.retry_hits))
            throw std::logic_error(label + " missing adaptive retry");
    }

    constexpr int rounds = 31;
    std::array<std::array<double, rounds>, 3> ms{};
    for (int r = 0; r < (bench ? rounds : 1); ++r) {
        for (int j = 0; j < 3; ++j) {
            const int m = (j + r) % 3;
            if (!bench && m == 0) continue;  // already have the oracle
            mode(m);
            const auto begin = Clock::now();
            auto ids = t.encode(prompt, false, parse);
            const auto end = Clock::now();
            ms[m][r] = std::chrono::duration<double, std::milli>(end - begin).count();
            if (ids != expected) {
                auto diff = std::mismatch(ids.begin(), ids.end(), expected.begin(), expected.end());
                throw std::runtime_error(label + " mode " + std::to_string(m) +
                                         " mismatch at ID " + std::to_string(diff.first - ids.begin()));
            }
        }
    }
    if (!bench) return;
    for (int m = 0; m < 3; ++m) {
        auto& v = ms[m];
        std::sort(v.begin(), v.end());
        std::cout << backend << ',' << (parse ? "E" : "E0") << ',' << family << ',' << target
                  << ',' << prompt.size() << ',' << expected.size() << ',' << st.segments
                  << ',' << st.large << ',' << st.large_bytes << ',' << st.longest
                  << ',' << st.spans << ',' << st.large_spans << ',' << st.eligible
                  << ',' << st.backoffs << ',' << st.retry_hits
                  << ',' << m << ',' << rounds << ',' << std::fixed << std::setprecision(6)
                  << v[15] << ',' << v[29] << '\n';  // nearest ranks 16 and 30 of 31
    }
    std::cout.flush();
}

int main(int argc, char** argv) try {
    if (argc != 4) return 2;
    const std::string backend = argv[1], action = argv[3];
    const bool bench = action == "bench" || action == "bench-quick";
    const bool quick = action == "quick" || action == "bench-quick";
    // Qwen4 tokenizer.json has no normalizer. The Qwen3.5 NFC profile rejects it.
    const auto t = backend == "GGUF" ? Tok::from_gguf(argv[2]) : Tok::from_hf_dir(argv[2]);
    std::cerr << backend << " arch=" << t.arch << " pre=" << t.pre_type << " vocab=" << t.vocab_size() << '\n';
    if (t.arch != "qwen4exp" || t.pre_type != "qwen4" || t.model_type != "gpt2"
        || t.tiktoken_mode_ || t.qwen35_unicode_ || t.merges_.empty())
        throw std::logic_error("expected Qwen4 GPT2 BPE");
    int cells = 0;
    for (bool parse : {false, true}) {
        for (size_t k : {8, 32, 128}) {
            if (quick && k != 8) continue;
            const size_t target = k * 1024;
            for (std::string_view family : {"repeated_code", "tool_wrappers", "prose", "cjk_unicode",
                                            "diverse_prefix_rep_suffix", "random_unique_ids"}) {
                std::string prompt;
                if (family == "diverse_prefix_rep_suffix") {
                    // Leave room for a retry even in the smallest cell.
                    const size_t prefix = (k == 8 ? 6 : 8) * 1024;
                    prompt = sized(t, parse, "header", prefix) + sized(t, parse, "suffix", target - prefix);
                } else prompt = sized(t, parse, family, target);
                cell(t, backend, parse, family, target, prompt, bench);
                ++cells;
            }
        }
        for (size_t bytes : {64, 256, 1024}) {
            std::string s = "Summarize the following notes in three points. Keep dates intact.\n";
            while (s.size() < bytes) s += prose;
            s.resize(bytes);
            cell(t, backend, parse, "short_controls", bytes, s, bench);
            ++cells;
        }
    }
    if (!bench) {
        const std::string p8k = sized(t, false, "repeated_code", 8192);
        mode(0);
        const Ids ref = t.encode(p8k, false, false);
        for (const char* v : {static_cast<const char*>(nullptr), "", "false"}) {
            if (!v) mode(-1);
            else if (setenv("ARCANE_TOK_SEGMENT_MEMO", v, 1)) throw std::runtime_error("setenv failed");
            if (t.encode(p8k, false, false) != ref)
                throw std::runtime_error(backend + " default/empty/false env mismatch");
        }
        mode(0);
    }
    std::cerr << backend << ' ' << action << " exact cells=" << cells << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
"""


def compile_probe(directory, sanitize=False):
    binary = Path(directory) / ("memo-san" if sanitize else "memo")
    flags = ["-std=c++20", "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off", "-fno-access-control",
             "-I", str(INCLUDE / "loaders"), "-I", str(INCLUDE / "runtime")]
    if sanitize:
        flags += ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                  "-fno-sanitize-recover=all", "-no-pie"]
    else:
        flags += ["-O2"]
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), *flags, "-x", "c++", "-",
                    "-o", str(binary)], input=CPP, text=True, check=True)
    return binary


class TestSegmentMemo405(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.binaries = {}

    def gate(self, backend, path, sanitize=False):
        if not path.exists():
            self.skipTest(f"missing {path}")
        if sanitize not in self.binaries:
            self.binaries[sanitize] = compile_probe(self.temp.name, sanitize)
        env = os.environ.copy()
        if sanitize:
            # LeakSanitizer cannot inspect threads under ptrace in sandboxed CI.
            env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        subprocess.run([self.binaries[sanitize], backend, path, "quick" if sanitize else "check"],
                       env=env, check=True)

    def test_gguf(self):
        self.gate("GGUF", GGUF)

    def test_hf(self):
        self.gate("HF", HF)

    def test_gguf_sanitized(self):
        self.gate("GGUF", GGUF, True)

    def test_hf_sanitized(self):
        self.gate("HF", HF, True)


def benchmark(quick=False):
    for path in (GGUF, HF):
        if not path.exists():
            raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory() as directory:
        binary = compile_probe(directory)
        print("backend,parse,family,target_tokens_or_control_bytes,bytes,tokens,segments,"
              "segments_ge4096,bytes_ge4096,max_segment_bytes,spans,spans_in_large_segments,eligible_spans,"
              "sim_backoffs,sim_hits_after_backoff,mode,rounds,p50_ms,p95_ms", flush=True)
        for backend, path in (("GGUF", GGUF), ("HF", HF)):
            subprocess.run([binary, backend, path, "bench-quick" if quick else "bench"], check=True)


if __name__ == "__main__":
    if sys.argv[1:] in (["--bench"], ["--bench", "--quick"]):
        benchmark(quick="--quick" in sys.argv)
    else:
        unittest.main()
