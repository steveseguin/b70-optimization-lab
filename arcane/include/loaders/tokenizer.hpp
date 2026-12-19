#pragma once
// shared/tokenizer.hpp — Native Zero-Dependency GGUF BPE / SentencePiece Tokenizer
// Supports Qwen4 (qwen4exp), Qwen3.5/3.6/3.8, Qwen2/3, Llama-3, Gemma-4, Llama-2, Phi-3, Inkling-2, DeepSeek 4.1 and Muse Glimmer.
//
// Host-only safe (pure C++20 STL + shared/platform.hpp; zero SYCL, zero llama.cpp, zero external deps).
// Reads only GGUF header metadata (stops before tensor table; never touches shard 2 or GPU).

#include "platform.hpp"
#include "safetensors.hpp"
#include "tokenizer_unicode_classes.hpp"
#include "tokenizer_nfc.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

// -----------------------------------------------------------------------------
// Incremental UTF-8 Streaming Decoder (handles multi-byte chars split across tokens)
// -----------------------------------------------------------------------------
class Utf8StreamDecoder {
public:
    std::string push(std::string_view raw) {
        buf_.append(raw.data(), raw.size());
        std::string out;
        out.reserve(buf_.size());
        size_t i = 0;
        const size_t n = buf_.size();
        while (i < n) {
            const uint8_t c0 = static_cast<uint8_t>(buf_[i]);
            if (c0 < 0x80u) {
                out.push_back(static_cast<char>(c0));
                ++i;
                continue;
            }
            size_t need = 0;
            uint32_t min_cp = 0;
            if ((c0 & 0xE0u) == 0xC0u) { need = 2; min_cp = 0x80u; }
            else if ((c0 & 0xF0u) == 0xE0u) { need = 3; min_cp = 0x800u; }
            else if ((c0 & 0xF8u) == 0xF0u) { need = 4; min_cp = 0x10000u; }
            else {
                // Invalid leading/continuation byte: emit U+FFFD and advance 1 byte
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            if (i + need > n) {
                // Check if bytes we DO have so far are valid continuations; if not, recover now
                bool prefix_ok = true;
                for (size_t k = 1; i + k < n; ++k) {
                    if ((static_cast<uint8_t>(buf_[i + k]) & 0xC0u) != 0x80u) {
                        prefix_ok = false;
                        break;
                    }
                }
                if (prefix_ok) break; // Valid incomplete trailing sequence: wait for next token
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            bool ok = true;
            uint32_t cp = c0 & ((need == 2) ? 0x1Fu : (need == 3 ? 0x0Fu : 0x07u));
            for (size_t k = 1; k < need; ++k) {
                const uint8_t ck = static_cast<uint8_t>(buf_[i + k]);
                if ((ck & 0xC0u) != 0x80u) {
                    ok = false;
                    break;
                }
                cp = (cp << 6) | (ck & 0x3Fu);
            }
            if (!ok || cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            out.append(buf_, i, need);
            i += need;
        }
        buf_.erase(0, i);
        return out;
    }

    std::string flush() {
        std::string out;
        if (!buf_.empty()) {
            out.append("\xEF\xBF\xBD", 3);
            buf_.clear();
        }
        return out;
    }

    void reset() { buf_.clear(); }
    bool has_pending() const { return !buf_.empty(); }

private:
    std::string buf_;
};

// -----------------------------------------------------------------------------
// Chat Message Struct
// -----------------------------------------------------------------------------
struct ChatMessage {
    std::string role;
    std::string content;
};

// Wave-8G: Qwen4 (qwen4exp) official reasoning efforts (chat_template.jinja: off | low | high | xhigh).
// Accepts the universal_server.py aliases (case-insensitive, surrounding blanks ignored):
//   none/off/disabled/false/0/no -> off, minimal/low -> low, medium/high/on/true/1/yes/enabled -> high,
//   xhigh/max/ultra -> xhigh. Returns nullptr for anything else.
inline const char* normalize_reasoning_effort(std::string_view v) noexcept {
    auto is_blank = [](char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (!v.empty() && is_blank(v.front())) v.remove_prefix(1);
    while (!v.empty() && is_blank(v.back())) v.remove_suffix(1);
    if (v.empty() || v.size() > 16) return nullptr;
    char low[17] = {};
    for (size_t i = 0; i < v.size(); ++i) {
        const char c = v[i];
        low[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    }
    const std::string_view s(low, v.size());
    static constexpr std::string_view kOff[]   = {"none", "off", "disabled", "false", "0", "no"};
    static constexpr std::string_view kLow[]   = {"minimal", "low"};
    static constexpr std::string_view kHigh[]  = {"medium", "high", "on", "true", "1", "yes", "enabled"};
    static constexpr std::string_view kXhigh[] = {"xhigh", "max", "ultra"};
    for (auto a : kOff)   if (s == a) return "off";
    for (auto a : kLow)   if (s == a) return "low";
    for (auto a : kHigh)  if (s == a) return "high";
    for (auto a : kXhigh) if (s == a) return "xhigh";
    return nullptr;
}

// DeepSeek 4.1 uses whole-number reasoning budgets. Zero here denotes the
// named chat-only setting. A literal "0" is not a valid budget.
inline int deepseek41_effort_budget(std::string_view v) noexcept {
    const auto first = v.find_first_not_of(" \t\r\n");
    if (first == v.npos) return 75;
    v = v.substr(first, v.find_last_not_of(" \t\r\n") - first + 1);
    if (v.size() <= 3 && v.find_first_not_of("0123456789") == v.npos) {
        int budget = 0;
        for (const char c : v) budget = 10 * budget + c - '0';
        return budget >= 1 && budget <= 100 ? budget : -1;
    }
    auto is = [&](std::string_view key) {
        return v.size() == key.size() && std::equal(v.begin(), v.end(), key.begin(),
            [](unsigned char c, char lower) { return (c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c) == lower; });
    };
    if (is("none") || is("off") || is("disabled")) return 0;
    if (is("low") || is("minimal")) return 50;
    if (is("medium") || is("high") || is("xhigh")) return 75;
    if (is("max")) return 100;
    return -1;
}

// -----------------------------------------------------------------------------
// GPT-4o pre-tokenizer (tokenizer.ggml.pre gpt-4o, llama4, inkling, inkling2)
// -----------------------------------------------------------------------------
// The checkpoint's reference tokenizer (llama.cpp b12588, which the Inkling-2-Mini GGUF was made with and its
// tokhelper runs) splits text with one regular expression, evaluated by std::regex (ECMAScript, leftmost alternative,
// backtracking) over a "collapsed" copy of the text: ASCII as is, every other code point replaced by one class byte
// (shared/tokenizer_unicode_classes.hpp: 0x0B White_Space, 0xD1 number, 0xD2 letter, 0xD3 punctuation, 0xD4 mark,
// 0xD5 symbol, 0xD0 other), with \p{L} = [\xD2A-Za-z], \p{N} = [\xD10-9], \p{M} = [\xD4]:
//   A1 [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
//   A2 [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|...)?
//   A3 \p{N}{1,3}     A4  ?[^\s\p{L}\p{N}]+[\r\n/]*     A5 \s*[\r\n]+     A6 \s+(?!\S)     A7 \s+
// split_collapsed() is that expression's match sequence written out (the first alternative that matches at a
// position, each quantifier's first successful choice in backtracking order); test_shared_cpu checks it against
// std::regex on random collapsed text and the whole tokenizer against tokhelper's ids. Code points come from the
// reference's UTF-8 rules (an invalid byte is one U+FFFD; surrogates are accepted), and each word's bytes are
// re-encoded from its code points, as the reference does.
namespace gpt4o {
inline uint8_t code_point_class(uint32_t cp) noexcept {
    if (cp < 0x80u) return uint8_t(cp);
    if (cp >= 0x110000u) return 0xD0;
    unsigned lo = 0, hi = unicode_classes::count;   // last range with first <= cp
    while (hi - lo > 1) {
        const unsigned mid = (lo + hi) / 2;
        if (unicode_classes::ranges[mid].first <= cp) lo = mid;
        else hi = mid;
    }
    return unicode_classes::ranges[lo].cls;
}
// The reference's UTF-8 decoder: an invalid or truncated sequence yields U+FFFD and consumes one byte.
inline std::vector<uint32_t> code_points(std::string_view s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    const auto u = [&](size_t i) { return uint32_t(uint8_t(s[i])); };
    size_t i = 0;
    while (i < s.size()) {
        const uint32_t b0 = u(i);
        auto cont = [&](size_t k) { return i + k < s.size() && (u(i + k) & 0xC0u) == 0x80u; };
        if (b0 < 0x80u) { out.push_back(b0); i += 1; continue; }
        uint32_t cp = 0;
        size_t len = 0;
        if ((b0 & 0x40u) == 0) {
            len = 0;
        } else if ((b0 & 0x20u) == 0) {
            if (cont(1)) {
                cp = ((b0 & 0x1Fu) << 6) | (u(i + 1) & 0x3Fu);
                len = cp >= 0x80u ? 2 : 0;
            }
        } else if ((b0 & 0x10u) == 0) {
            if (cont(1) && cont(2)) {
                cp = ((b0 & 0x0Fu) << 12) | ((u(i + 1) & 0x3Fu) << 6) | (u(i + 2) & 0x3Fu);
                len = cp >= 0x800u ? 3 : 0;
            }
        } else if ((b0 & 0x08u) == 0) {
            if (cont(1) && cont(2) && cont(3)) {
                cp = ((b0 & 0x07u) << 18) | ((u(i + 1) & 0x3Fu) << 12) | ((u(i + 2) & 0x3Fu) << 6) | (u(i + 3) & 0x3Fu);
                len = cp >= 0x10000u && cp <= 0x10FFFFu ? 4 : 0;
            }
        }
        if (!len) { out.push_back(0xFFFDu); i += 1; continue; }
        out.push_back(cp);
        i += len;
    }
    return out;
}
inline void append_utf8(uint32_t cp, std::string &out) {
    if (cp < 0x80u) {
        out.push_back(char(cp));
    } else if (cp < 0x800u) {
        out.push_back(char(0xC0u | (cp >> 6)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(char(0xE0u | (cp >> 12)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(char(0xF0u | (cp >> 18)));
        out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(char(0x80u | (cp & 0x3Fu)));
    }
}
inline std::string collapse(const std::vector<uint32_t> &cps) {
    std::string c(cps.size(), '\0');
    for (size_t i = 0; i < cps.size(); ++i) c[i] = char(code_point_class(cps[i]));
    return c;
}
// Word lengths (in collapsed characters = code points) of one text fragment.
inline void split_collapsed(std::string_view text, std::vector<size_t> &lens) {
    const size_t n = text.size();
    auto at = [&](size_t i) { return uint8_t(text[i]); };
    auto lower = [](uint8_t x) { return x >= 'a' && x <= 'z'; };
    auto upper = [](uint8_t x) { return x >= 'A' && x <= 'Z'; };
    auto letter = [&](uint8_t x) { return x == 0xD2 || lower(x) || upper(x); };
    auto number = [](uint8_t x) { return x == 0xD1 || (x >= '0' && x <= '9'); };
    auto space = [](uint8_t x) { return x == ' ' || (x >= '\t' && x <= '\r'); };   // \s in the C locale
    auto newline = [](uint8_t x) { return x == '\r' || x == '\n'; };
    auto prefix = [&](uint8_t x) { return !newline(x) && !letter(x) && !number(x); };    // [^\r\n\p{L}\p{N}]
    auto U = [&](uint8_t x) { return (letter(x) || x == 0xD4) && !lower(x); };        // (?=[\p{L}\p{M}])[^a-z]
    auto W = [&](uint8_t x) { return (letter(x) || x == 0xD4) && !upper(x); };        // (?=[\p{L}\p{M}])[^A-Z]
    auto sym = [&](uint8_t x) { return !space(x) && !letter(x) && !number(x); };       // [^\s\p{L}\p{N}]
    auto run = [&](size_t x, auto &&pred) {
        size_t k = 0;
        while (x + k < n && pred(at(x + k))) ++k;
        return k;
    };
    auto contraction = [&](size_t e) -> size_t {
        if (e + 1 >= n || at(e) != '\'') return 0;
        const uint8_t a = at(e + 1) | 0x20u;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if (e + 2 >= n) return 0;
        const uint8_t b = at(e + 2) | 0x20u;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        return 0;
    };
    auto match = [&](size_t i) -> size_t {
        const int first_p = prefix(at(i)) ? 1 : 0;
        for (int p = first_p; p >= 0; --p) {   // A1
            const size_t x = i + size_t(p);
            const size_t k = run(x, U);
            for (size_t j = k + 1; j-- > 0;)
                if (x + j < n && W(at(x + j))) {
                    const size_t e = x + j + run(x + j, W);
                    return e + contraction(e);
                }
        }
        for (int p = first_p; p >= 0; --p) {   // A2
            const size_t x = i + size_t(p);
            const size_t k = run(x, U);
            if (k) {
                const size_t e = x + k + run(x + k, W);
                return e + contraction(e);
            }
        }
        if (number(at(i))) return i + std::min<size_t>(3, run(i, number));   // A3
        {   // A4
            const size_t x = at(i) == ' ' ? i + 1 : i;
            if (x < n && sym(at(x))) {
                size_t e = x + run(x, sym);
                while (e < n && (newline(at(e)) || at(e) == '/')) ++e;
                return e;
            }
        }
        if (space(at(i))) {   // A5 / A6 / A7
            size_t e = i, last = n;
            while (e < n && space(at(e))) {
                if (newline(at(e))) last = e;
                ++e;
            }
            if (last < n) return last + 1;
            if (e == n) return n;
            return e - i >= 2 ? e - 1 : e;
        }
        return i;   // no alternative (not reachable: every character matches one)
    };
    for (size_t i = 0; i < n;) {
        size_t e = match(i);
        if (e <= i) e = i + 1;
        lens.push_back(e - i);
        i = e;
    }
}
// The words of one fragment as UTF-8 re-encoded from its code points.
inline std::vector<std::string> words(std::string_view text) {
    const auto cps = code_points(text);
    std::vector<size_t> lens;
    split_collapsed(collapse(cps), lens);
    std::vector<std::string> out;
    out.reserve(lens.size());
    size_t at = 0;
    for (size_t len : lens) {
        std::string w;
        for (size_t k = 0; k < len; ++k) append_utf8(cps[at + k], w);
        out.push_back(std::move(w));
        at += len;
    }
    return out;
}
} // namespace gpt4o

// Inkling-2 chat template "Thinking effort level" for an effort name (the template's effort_map: none 0, minimal 0.1,
// low 0.2, medium 0.7, high 0.9, xhigh / max 0.99, printed as the template prints them; "" is the template default 0.9).
// The CLI aliases off / disabled (none) and ultra (max) are accepted too. nullptr for anything else.
inline const char* inkling_effort_level(std::string_view v) noexcept {
    auto is_blank = [](char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (!v.empty() && is_blank(v.front())) v.remove_prefix(1);
    while (!v.empty() && is_blank(v.back())) v.remove_suffix(1);
    if (v.empty()) return "0.9";
    if (v.size() > 16) return nullptr;
    char low[17] = {};
    for (size_t i = 0; i < v.size(); ++i) low[i] = (v[i] >= 'A' && v[i] <= 'Z') ? char(v[i] - 'A' + 'a') : v[i];
    const std::string_view s(low, v.size());
    if (s == "none" || s == "off" || s == "disabled") return "0";
    if (s == "minimal") return "0.1";
    if (s == "low") return "0.2";
    if (s == "medium") return "0.7";
    if (s == "high") return "0.9";
    if (s == "xhigh" || s == "max" || s == "ultra") return "0.99";
    return nullptr;
}

// -----------------------------------------------------------------------------
// Native Zero-Dependency GGUF Tokenizer (GPT-2 Byte-BPE + SentencePiece/Gemma4)
// -----------------------------------------------------------------------------
class GGUFTokenizer {
public:
    static constexpr int32_t TOK_TYPE_NORMAL       = 1;
    static constexpr int32_t TOK_TYPE_UNKNOWN      = 2;
    static constexpr int32_t TOK_TYPE_CONTROL      = 3;
    static constexpr int32_t TOK_TYPE_USER_DEFINED = 4;
    static constexpr int32_t TOK_TYPE_UNUSED       = 5;
    static constexpr int32_t TOK_TYPE_BYTE         = 6;

    std::string arch;
    std::string model_name;
    std::string model_type = "gpt2"; // "gpt2", "gemma4", "llama"
    std::string pre_type;            // "qwen4", "qwen35", "qwen2", "llama-bpe", ...
    std::string chat_template;

    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t eot_id = -1;
    int32_t pad_id = -1;
    int32_t unk_id = -1;

    bool add_bos = false;
    bool add_eos = false;
    bool add_space_prefix = false;
    bool has_add_space_prefix = false;

    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<float> scores;

    static GGUFTokenizer from_gguf(const std::string& path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_directory(path, ec)) {
            const fs::path root(path);
            // Follow HF cache symlinks, but distinguish dangling links and stat failures from absence.
            auto probe = [&](const fs::path& file, std::string& issue) {
                ec.clear();
                if (fs::is_regular_file(file, ec)) return true;
                if (!ec) issue = "is not a regular file";
                else if (ec != std::errc::no_such_file_or_directory) issue = "cannot be checked: " + ec.message();
                else if (fs::is_symlink(fs::symlink_status(file, ec))) issue = "is a dangling symlink";
                return false;
            };
            std::string json_issue, model_issue;
            const bool has_tokenizer_json = probe(root / "tokenizer.json", json_issue);
            const bool has_tiktoken_model = probe(root / "tiktoken.model", model_issue);
            if (!has_tokenizer_json && !has_tiktoken_model && json_issue.empty() && model_issue.empty())
                throw std::runtime_error("GGUFTokenizer: directory missing tokenizer.json and tiktoken.model: " + path);
            if (!has_tiktoken_model && model_issue.empty()) model_issue = "is missing";
            if (has_tokenizer_json) {
                try {
                    return from_hf_dir(path);
                } catch (const std::exception& e) {
                    if (!has_tiktoken_model)
                        throw std::runtime_error("GGUFTokenizer: tokenizer.json is present but failed to load (" +
                                                 std::string(e.what()) + "), tiktoken.model " + model_issue + ": " + path);
                }
            }
            // A failed JSON load may already have populated IDs and token tables. Start fresh.
            if (has_tiktoken_model) return from_tiktoken_dir(path);
            if (json_issue.empty()) json_issue = "is missing";
            throw std::runtime_error("GGUFTokenizer: tokenizer.json " + json_issue +
                                     ", tiktoken.model " + model_issue + ": " + path);
        }
        if (ec) throw std::runtime_error("GGUFTokenizer: cannot inspect " + path + ": " + ec.message());
        GGUFTokenizer tok;
        tok.init_gpt2_tables();
        tok.load_from_gguf(path);
        return tok;
    }

    // Steve Seguin, PR #283 (a24d39a8ff). Retain both explicit profiles, including
    // strict recipe validation. Only directory loads can select the profile from metadata.
    enum class HfProfile { legacy, qwen35_unicode_15_1, automatic };

    static GGUFTokenizer from_hf_dir(const std::string& dir_path, HfProfile profile = HfProfile::automatic) {
        GGUFTokenizer tok;
        tok.init_gpt2_tables();
        tok.load_from_hf_dir(dir_path, profile);
        return tok;
    }

    static GGUFTokenizer from_tiktoken_dir(const std::string& dir_path) {
        GGUFTokenizer tok;
        tok.init_gpt2_tables();
        tok.load_tiktoken_model(dir_path);
        return tok;
    }

    int32_t vocab_size() const { return static_cast<int32_t>(tokens.size()); }

    int32_t token_id(std::string_view piece) const {
        auto it = token_to_id_.find(std::string(piece));
        return (it == token_to_id_.end()) ? -1 : it->second;
    }

    int32_t token_type(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= tokens.size()) return TOK_TYPE_UNKNOWN;
        if (static_cast<size_t>(id) < token_types.size()) return token_types[static_cast<size_t>(id)];
        return TOK_TYPE_NORMAL;
    }

    bool is_special(int32_t id) const {
        int32_t t = token_type(id);
        return (t == TOK_TYPE_CONTROL || t == TOK_TYPE_USER_DEFINED || t == TOK_TYPE_UNUSED);
    }

    // Raw decoded bytes for a single token ID (may contain partial UTF-8 sequence).
    std::string piece_bytes(int32_t id, bool skip_special = false) const {
        if (id < 0 || static_cast<size_t>(id) >= tokens.size()) return {};
        int32_t tt = token_type(id);
        if (tt == TOK_TYPE_UNUSED) return {};
        if (tt == TOK_TYPE_CONTROL || tt == TOK_TYPE_USER_DEFINED) {
            return skip_special ? std::string{} : tokens[static_cast<size_t>(id)];
        }
        if (tt == TOK_TYPE_BYTE) {
            int b = parse_hex_byte_token(tokens[static_cast<size_t>(id)]);
            if (b >= 0) return std::string(1, static_cast<char>(b));
        }
        return decoded_pieces_[static_cast<size_t>(id)];
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        Utf8StreamDecoder dec;
        std::string out;
        out.reserve(ids.size() * 4u);
        for (int32_t id : ids) {
            out += dec.push(piece_bytes(id, skip_special));
        }
        out += dec.flush();
        return out;
    }

    std::vector<int32_t> encode(std::string_view text, bool add_special = false, bool parse_special = true) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3u + 8u);
        if (add_special && add_bos && bos_id >= 0) {
            out.push_back(bos_id);
        }

        if ((!parse_special && !qwen35_unicode_) || special_count_ == 0) {
            encode_segment(text, out, true);
        } else {
            size_t pos = 0;
            size_t seg_start = 0;
            const size_t n = text.size();
            bool first_seg = true;
            while (pos < n) {
                const auto& bucket = special_by_first_[static_cast<uint8_t>(text[pos])];
                int32_t matched_id = -1;
                size_t matched_len = 0;
                for (const SpecialTok& sp : bucket) {
                    // The Unicode HF profile follows the artifact: E0 makes special
                    // markers literal but still recognizes ordinary added vocabulary.
                    if (!parse_special && token_type(sp.id) == TOK_TYPE_CONTROL) continue;
                    if (pos + sp.text.size() <= n &&
                        std::memcmp(text.data() + pos, sp.text.data(), sp.text.size()) == 0) {
                        matched_id = sp.id;
                        matched_len = sp.text.size();
                        break; // bucket sorted by descending length
                    }
                }
                if (matched_id >= 0) {
                    if (pos > seg_start) {
                        encode_segment(text.substr(seg_start, pos - seg_start), out, first_seg);
                        first_seg = false;
                    }
                    out.push_back(matched_id);
                    pos += matched_len;
                    seg_start = pos;
                    first_seg = false;
                } else {
                    ++pos;
                }
            }
            if (seg_start < n) {
                encode_segment(text.substr(seg_start, n - seg_start), out, first_seg);
            }
        }

        if (add_special && add_eos && eos_id >= 0) {
            out.push_back(eos_id);
        }
        return out;
    }

    std::vector<int32_t> default_stop_ids() const {
        std::vector<int32_t> stops;
        auto add_id = [&](int32_t id) {
            if (id < 0) return;
            for (int32_t s : stops) if (s == id) return;
            stops.push_back(id);
        };
        add_id(eos_id);
        add_id(eot_id);
        if (is_qwen_chat_arch() || is_minicpm5_chat() || is_lfm3_chat() || is_lfm2_chat() || is_smollm_chat()) {
            add_id(token_id("<|im_end|>"));
            add_id(token_id("<|endoftext|>"));
        } else if (arch == "gemma4") {
            add_id(token_id("<turn|>"));
            add_id(token_id("<eos>"));
        } else if (arch == "phi3") {
            add_id(token_id("<|end|>"));
            add_id(token_id("<|endoftext|>"));
        } else if (is_inkling_arch()) {
            // The reference's end-of-generation set: EOS = EOT, <|content_model_end_sampling|>, <|endoftext|>.
            add_id(token_id("<|content_model_end_sampling|>"));
            add_id(token_id("<|endoftext|>"));
        } else if (arch == "deepseek41") {
            add_id(token_id("<｜end▁of▁sentence｜>"));
        } else if (is_muse_arch()) {
            add_id(token_id("<|eot|>"));
            // ATEM uses EOM between messages within one generated turn.
            add_id(token_id("<|end_of_text|>"));
        } else {
            add_id(token_id("<|eot_id|>"));
            add_id(token_id("<|end_of_text|>"));
        }
        return stops;
    }

    // Inkling-2 (inkling2 / inkling2_loop GGUFs): the official chat_template.jinja (the GGUF's tokenizer.chat_template).
    bool is_inkling_arch() const { return arch == "inkling2" || arch == "inkling2_loop"; }
    bool is_muse_arch() const { return arch == "muse-glimmer"; }
    // The generation prompt already ends with "assistant". Only text for
    // the user and commentary belong in the CLI's TEXT line.
    static std::string muse_reply_text(std::string_view turn) {
        std::string result;
        constexpr std::string_view start = "<|start|>assistant", message = "<|message|>", end = "<|eom|>";
        while (!turn.empty()) {
            if (turn.starts_with(start)) turn.remove_prefix(start.size());
            const auto boundary = turn.find(end);
            const auto part = turn.substr(0, boundary);
            const auto body = part.find(message);
            if (body != part.npos) {
                const auto header = part.substr(0, body);
                if (header.empty() || header == " to=user" || header == " to=commentary")
                    result += part.substr(body + message.size());
            }
            if (boundary == turn.npos) break;
            turn.remove_prefix(boundary + end.size());
        }
        return result;
    }
    bool is_lfm3_chat() const { return arch == "lfm3"; }
    // Wave-16C: LFM2 / LFM2.5 dense (lfm2) and MoE (lfm2moe) GGUF chat template.
    bool is_lfm2_chat() const { return arch == "lfm2" || arch == "lfm2moe"; }
    // The LFM2.5 template's generation prompt is "<|im_start|>assistant\n<think>" unconditionally; older LFM2
    // templates stop at "assistant\n". Read from the GGUF's own tokenizer.chat_template (Jinja source escapes).
    bool lfm2_template_opens_think() const {
        return chat_template.find("<|im_start|>assistant\\n<think>") != std::string::npos ||
               chat_template.find("<|im_start|>assistant\n<think>") != std::string::npos;
    }
    bool is_smollm_chat() const {
        return pre_type == "smollm" &&
               (chat_template.find("<|im_start|>") != std::string::npos ||
                (chat_template.empty() && token_id("<|im_start|>") >= 0 && token_id("<|im_end|>") >= 0));
    }
    const char* native_text_chat_family() const {
        if (is_muse_arch()) return "muse-glimmer";
        if (is_smollm_chat()) return "smollm";
        return is_lfm3_chat() ? "lfm3" : is_lfm2_chat() ? "lfm2" : is_minicpm5_chat() ? "minicpm5" : nullptr;
    }
    // Pre-tokenizer types that the reference splits with the GPT-4o expression (gpt4o::split_collapsed).
    bool uses_gpt4o_pre() const {
        return pre_type == "gpt-4o" || pre_type == "llama4" || pre_type == "inkling" || pre_type == "inkling2";
    }

    // Inkling-2 chat prompt, text-only subset of the official template: system / user / assistant / tool messages
    // (other roles throw, as the template raises), the "Thinking effort level" system turn before the first
    // non-system message (or at the end), no generation prompt (the model writes <|message_model|> itself).
    // effort: an inkling_effort_level() name, "" = the template default 0.9. Framing tokens are special, message text
    // is not (a control token's text inside a message stays text); for any message free of control-token text the
    // ids equal the reference's tokenization of the rendered template.
    std::vector<int32_t> encode_inkling_chat(const std::vector<ChatMessage>& msgs, std::string_view effort,
                                             std::vector<int32_t>* out_stop_ids = nullptr) const {
        const auto segs = inkling_chat_segments(msgs, effort);
        if (out_stop_ids) *out_stop_ids = default_stop_ids();
        std::vector<int32_t> out;
        for (const auto& seg : segs) {
            if (seg.first.empty()) continue;
            auto ids = encode(seg.first, false, seg.second);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        return out;
    }
    std::string format_inkling_chat(const std::vector<ChatMessage>& msgs, std::string_view effort,
                                    std::vector<int32_t>* out_stop_ids = nullptr) const {
        const auto segs = inkling_chat_segments(msgs, effort);
        if (out_stop_ids) *out_stop_ids = default_stop_ids();
        std::string s;
        for (const auto& seg : segs) s += seg.first;
        return s;
    }

    // Preserve model-specific effort levels before applying Qwen4 aliases (medium maps to high there).
    std::string format_chat_effort(const std::vector<ChatMessage>& msgs, std::string_view effort,
                                   std::vector<int32_t>* out_stop_ids = nullptr) const {
        if (is_inkling_arch()) return format_inkling_chat(msgs, effort, out_stop_ids);
        if (is_muse_arch() || arch == "deepseek41") {
            if (out_stop_ids) *out_stop_ids = default_stop_ids();
            std::string s;
            auto append = [&](std::string_view piece, bool) { s += piece; };
            if (is_muse_arch()) muse_chat_segments(msgs, effort, append);
            else deepseek41_chat_segments(msgs, effort, append);
            return s;
        }
        const char* eff = require_effort(effort);
        if (arch != "qwen4exp") return format_chat(msgs, std::string_view(eff) != "off", out_stop_ids);
        if (out_stop_ids) *out_stop_ids = default_stop_ids();
        std::string s;
        for (const auto& seg : qwen4_chat_segments(msgs, eff)) s += seg.first;
        return s;
    }

    std::vector<int32_t> encode_chat_effort(const std::vector<ChatMessage>& msgs, std::string_view effort,
                                            std::vector<int32_t>* out_stop_ids = nullptr) const {
        if (is_inkling_arch()) return encode_inkling_chat(msgs, effort, out_stop_ids);
        if (is_muse_arch() || arch == "deepseek41") {
            if (out_stop_ids) *out_stop_ids = default_stop_ids();
            std::vector<int32_t> out;
            auto append = [&](std::string_view piece, bool framing) {
                if (piece.empty()) return;
                auto ids = encode(piece, false, framing);  // Both templates supply their own BOS.
                out.insert(out.end(), ids.begin(), ids.end());
            };
            if (is_muse_arch()) muse_chat_segments(msgs, effort, append);
            else deepseek41_chat_segments(msgs, effort, append);
            return out;
        }
        const char* eff = require_effort(effort);
        if (arch != "qwen4exp") return encode_chat(msgs, std::string_view(eff) != "off", out_stop_ids);
        if (out_stop_ids) *out_stop_ids = default_stop_ids();
        std::vector<int32_t> out;
        for (const auto& seg : qwen4_chat_segments(msgs, eff)) {
            if (seg.first.empty()) continue;
            auto ids = encode(seg.first, false, seg.second);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        return out;
    }

    // Format messages into a flat chat prompt string (plus optional stop token IDs).
    // qwen4exp: enable_thinking false/true = effort off/high of the official Qwen4 template.
    std::string format_chat(const std::vector<ChatMessage>& msgs,
                            bool enable_thinking = false,
                            std::vector<int32_t>* out_stop_ids = nullptr) const {
        if (arch == "qwen4exp" || arch == "deepseek41")
            return format_chat_effort(msgs, enable_thinking ? "high" : "off", out_stop_ids);
        if (is_inkling_arch()) return format_inkling_chat(msgs, enable_thinking ? "high" : "none", out_stop_ids);
        if (is_muse_arch()) return format_chat_effort(msgs, enable_thinking ? "high" : "", out_stop_ids);
        if (out_stop_ids) *out_stop_ids = default_stop_ids();
        std::string s;
        if (is_smollm_chat()) {
            smollm_chat_parts(msgs, [&](std::string_view piece, bool) { s += piece; });
            return s;
        }
        if (is_lfm3_chat()) {
            lfm3_chat_parts(msgs, enable_thinking, [&](std::string_view piece, bool) { s += piece; });
            return s;
        }
        if (is_lfm2_chat()) {
            lfm2_chat_parts(msgs, enable_thinking, [&](std::string_view piece, bool) { s += piece; });
            return s;
        }
        if (is_qwen_chat_arch() || is_minicpm5_chat()) {
            if (is_minicpm5_chat() && bos_id >= 0 && bos_id < vocab_size()) {
                s += tokens[static_cast<size_t>(bos_id)];
            }
            for (const auto& m : msgs) {
                std::string role = (m.role == "developer") ? "system" : m.role;
                s += "<|im_start|>";
                s += role;
                s += "\n";
                if (is_minicpm5_chat() && role == "assistant" &&
                    m.content.find("<think>") == std::string::npos &&
                    m.content.find("</think>") == std::string::npos) {
                    s += "<think>\n\n</think>\n\n";
                    size_t p = 0;
                    while (p < m.content.size() && m.content[p] == '\n') ++p;
                    s.append(m.content, p, std::string::npos);
                } else {
                    s += m.content;
                }
                s += "<|im_end|>\n";
            }
            s += "<|im_start|>assistant\n";
            if (is_thinking_qwen_arch() || is_minicpm5_chat()) {
                if (enable_thinking) {
                    s += "<think>\n";
                } else {
                    s += "<think>\n\n</think>\n\n";
                }
            }
            return s;
        }
        if (arch == "gemma4") {
            s += "<bos>";
            std::string sys_txt;
            for (const auto& m : msgs) {
                if (m.role == "system" || m.role == "developer") {
                    sys_txt += m.content + "\n\n";
                } else if (m.role == "user") {
                    s += "<|turn>user\n" + sys_txt + m.content + "<turn|>\n";
                    sys_txt.clear();
                } else if (m.role == "assistant") {
                    s += "<|turn>model\n" + m.content + "<turn|>\n";
                }
            }
            s += "<|turn>model\n";
            return s;
        }
        if (arch == "phi3") {
            for (const auto& m : msgs) {
                s += "<|" + m.role + "|>" + m.content + "<|end|>";
            }
            s += "<|assistant|>";
            return s;
        }
        // Default Llama-3 style
        s += "<|begin_of_text|>";
        for (const auto& m : msgs) {
            s += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
        }
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return s;
    }

    // Parse special tokens in framing and MiniCPM5 assistant history. User content stays literal.
    std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& msgs,
                                     bool enable_thinking = false,
                                     std::vector<int32_t>* out_stop_ids = nullptr) const {
        if (arch == "qwen4exp" || arch == "deepseek41")
            return encode_chat_effort(msgs, enable_thinking ? "high" : "off", out_stop_ids);
        if (is_inkling_arch()) return encode_inkling_chat(msgs, enable_thinking ? "high" : "none", out_stop_ids);
        if (is_muse_arch()) return encode_chat_effort(msgs, enable_thinking ? "high" : "", out_stop_ids);
        if (out_stop_ids) *out_stop_ids = default_stop_ids();
        std::vector<int32_t> out;
        auto append = [&](std::string_view piece, bool allow_special) {
            auto ids = encode(piece, false, allow_special);
            out.insert(out.end(), ids.begin(), ids.end());
        };
        if (is_smollm_chat()) {
            smollm_chat_parts(msgs, append);
            return out;
        }
        if (is_lfm3_chat()) {
            lfm3_chat_parts(msgs, enable_thinking, append);
            return out;
        }
        if (is_lfm2_chat()) {
            lfm2_chat_parts(msgs, enable_thinking, append);
            return out;
        }
        if (is_qwen_chat_arch() || is_minicpm5_chat()) {
            if (is_minicpm5_chat() && bos_id >= 0 && bos_id < vocab_size()) out.push_back(bos_id);
            for (const auto& m : msgs) {
                std::string role = (m.role == "developer") ? "system" : m.role;
                append("<|im_start|>", true);
                append(role + "\n", false);
                const bool assistant_history = is_minicpm5_chat() && role == "assistant";
                if (assistant_history &&
                    m.content.find("<think>") == std::string::npos &&
                    m.content.find("</think>") == std::string::npos) {
                    append("<think>", true);
                    append("\n\n", false);
                    append("</think>", true);
                    size_t p = 0;
                    while (p < m.content.size() && m.content[p] == '\n') ++p;
                    append("\n\n" + m.content.substr(p), true);
                } else {
                    append(m.content, assistant_history);
                }
                append("<|im_end|>", true);
                append("\n", false);
            }
            append("<|im_start|>", true);
            append("assistant\n", false);
            if (is_thinking_qwen_arch() || is_minicpm5_chat()) {
                if (enable_thinking) {
                    append("<think>", true);
                    append("\n", false);
                } else {
                    append("<think>", true);
                    append("\n\n", false);
                    append("</think>", true);
                    append("\n\n", false);
                }
            }
            return out;
        }
        if (arch == "gemma4") {
            if (bos_id >= 0) out.push_back(bos_id);
            std::string sys_txt;
            for (const auto& m : msgs) {
                if (m.role == "system" || m.role == "developer") {
                    sys_txt += m.content + "\n\n";
                } else if (m.role == "user") {
                    append("<|turn>", true);
                    append("user\n" + sys_txt + m.content, false);
                    append("<turn|>", true);
                    append("\n", false);
                    sys_txt.clear();
                } else if (m.role == "assistant") {
                    append("<|turn>", true);
                    append("model\n" + m.content, false);
                    append("<turn|>", true);
                    append("\n", false);
                }
            }
            append("<|turn>", true);
            append("model\n", false);
            return out;
        }
        if (arch == "phi3") {
            for (const auto& m : msgs) {
                append("<|" + m.role + "|>", true);
                append(m.content, false);
                append("<|end|>", true);
            }
            append("<|assistant|>", true);
            return out;
        }
        // Llama-3 default
        append("<|begin_of_text|>", true);
        for (const auto& m : msgs) {
            append("<|start_header_id|>", true);
            append(m.role, false);
            append("<|end_header_id|>", true);
            append("\n\n" + m.content, false);
            append("<|eot_id|>", true);
        }
        append("<|start_header_id|>", true);
        append("assistant", false);
        append("<|end_header_id|>", true);
        append("\n\n", false);
        return out;
    }

private:
    struct MergeEntry {
        uint32_t rank;
        int32_t merged_id;
    };

    struct SpecialTok {
        std::string text;
        int32_t id;
    };

    struct SvHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };
    struct SvEq {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
    };

    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<uint64_t, MergeEntry> merges_;
    std::unordered_map<std::string, int32_t, SvHash, SvEq> tiktoken_bytes_to_id_;
    bool tiktoken_mode_ = false;
    bool qwen35_unicode_ = false;
    std::array<std::vector<SpecialTok>, 256> special_by_first_;
    size_t special_count_ = 0;

    std::array<std::string, 256> byte_to_utf8_{};
    std::array<int32_t, 256> byte_to_id_{};
    std::array<int16_t, 324> cp_to_byte_{};
    std::vector<std::string> decoded_pieces_;

    bool is_qwen_chat_arch() const {
        return arch == "qwen4exp" || arch == "qwen35" || arch == "qwen35moe" ||
               arch == "qwen3" || arch == "qwen3moe" || arch == "qwen2";
    }

    bool is_thinking_qwen_arch() const {
        return arch == "qwen4exp" || arch == "qwen35" || arch == "qwen35moe";
    }

    bool is_minicpm5_chat() const {
        return pre_type == "minicpm5";
    }

    std::string smollm_default_system_prompt() const {
        if (chat_template.empty()) return "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
        for (std::string_view prefix : {"<|im_start|>system\n", "<|im_start|>system\\n"}) {
            const auto pos = chat_template.find(prefix);
            if (pos == std::string::npos) continue;
            const auto start = pos + prefix.size();
            const auto end = chat_template.find("<|im_end|>", start);
            if (end == std::string::npos) continue;
            std::string prompt = chat_template.substr(start, end - start);
            for (size_t i = 0; (i = prompt.find("\\n", i)) != std::string::npos; ++i)
                prompt.replace(i, 2, 1, '\n');
            return prompt;
        }
        return {};
    }

    template<class Append>
    void smollm_chat_parts(const std::vector<ChatMessage>& msgs, Append append) const {
        auto turn = [&](const std::string& role, const std::string& content) {
            append("<|im_start|>", true);
            append(role + "\n" + content, false);
            append("<|im_end|>", true);
            append("\n", false);
        };
        if (msgs.empty() || msgs.front().role != "system") {
            const auto default_sys = smollm_default_system_prompt();
            if (!default_sys.empty()) turn("system", default_sys);
        }
        for (const auto& m : msgs) turn(m.role, m.content);
        append("<|im_start|>", true);
        append("assistant\n", false);
    }

    // Text-only branches of the LFM3 GGUF chat template. Only the template can emit control tokens.
    template<class Append>
    void lfm3_chat_parts(const std::vector<ChatMessage>& msgs, bool thinking, Append append) const {
        if (bos_id < 0 || bos_id >= vocab_size()) throw std::runtime_error("LFM3 BOS outside vocabulary");
        append(tokens[static_cast<size_t>(bos_id)], true);
        size_t last_user = msgs.size();
        for (size_t i = 0; i < msgs.size(); ++i) if (msgs[i].role == "user") last_user = i;
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (i == 0 && m.role == "system" && m.content.empty()) continue;
            append("<|im_start|>", true);
            if (m.role == "assistant") {
                append("assistant\n", false);
                std::string_view body = m.content;
                constexpr std::string_view close = "</think>";
                const size_t end = body.rfind(close);
                if (i < last_user && last_user != msgs.size()) {
                    if (end != body.npos) {
                        body.remove_prefix(end + close.size());
                        const auto first = body.find_first_not_of(" \n\r\t\v\f");
                        if (first == body.npos) body = {};
                        else body = body.substr(first, body.find_last_not_of(" \n\r\t\v\f") - first + 1);
                    }
                    append("<think></think>", true);
                } else if (end == body.npos) {
                    append("<think></think>", true);
                } else {
                    if (body.starts_with("<think>")) {
                        append("<think>", true);
                        body.remove_prefix(7);
                    }
                    const auto closing = body.rfind(close);
                    append(body.substr(0, closing), false);
                    append(close, true);
                    body.remove_prefix(closing + close.size());
                }
                append(body, false);
            } else if (m.role == "tool" && m.content.find("<tool_response>") == std::string::npos) {
                append("tool\n<tool_response>\n" + m.content + "\n</tool_response>", false);
            } else {
                append(m.role + "\n" + m.content, false);
            }
            append("<|im_end|>", true);
            append("\n", false);
        }
        append("<|im_start|>", true);
        append("assistant\n", false);
        append(thinking ? "<think>" : "<think></think>", true);
    }

    // Text-only branches of the LFM2.5 GGUF chat template (tokenizer.chat_template of LFM2.5-2.6B):
    //   {bos}[<|im_start|>system\n{system}<|im_end|>\n]{<|im_start|>{role}\n{content}<|im_end|>\n}*
    //   <|im_start|>assistant\n[<think>]
    // An empty leading system turn is dropped. Assistant turns before the last user turn keep only the text after
    // their final </think> (trimmed); later ones keep their <think>...</think> block. No empty <think></think> pair
    // is ever emitted: the generation prompt opens <think> when the template does or thinking is requested.
    template<class Append>
    void lfm2_chat_parts(const std::vector<ChatMessage>& msgs, bool thinking, Append append) const {
        if (bos_id < 0 || bos_id >= vocab_size()) throw std::runtime_error("LFM2 BOS outside vocabulary");
        append(tokens[static_cast<size_t>(bos_id)], true);
        size_t first = 0;
        if (!msgs.empty() && msgs[0].role == "system") {
            first = 1;
            if (!msgs[0].content.empty()) {
                append("<|im_start|>", true);
                append("system\n" + msgs[0].content, false);
                append("<|im_end|>", true);
                append("\n", false);
            }
        }
        size_t last_user = msgs.size();
        for (size_t i = first; i < msgs.size(); ++i) if (msgs[i].role == "user") last_user = i;
        constexpr std::string_view ws = " \n\r\t\v\f";
        constexpr std::string_view open = "<think>", close = "</think>";
        for (size_t i = first; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            append("<|im_start|>", true);
            if (m.role != "assistant") {
                append(m.role + "\n" + m.content, false);
            } else {
                append("assistant\n", false);
                std::string_view body = m.content;
                const size_t end = body.rfind(close);
                const bool keep_thinking = last_user == msgs.size() || i > last_user;
                if (!keep_thinking && end != body.npos) {
                    body.remove_prefix(end + close.size());
                    const auto lo = body.find_first_not_of(ws);
                    body = lo == body.npos ? std::string_view{} : body.substr(lo, body.find_last_not_of(ws) - lo + 1);
                } else if (end != body.npos && body.starts_with(open)) {
                    append(open, true);
                    append(body.substr(open.size(), end - open.size()), false);
                    append(close, true);
                    body.remove_prefix(end + close.size());
                }
                append(body, false);
            }
            append("<|im_end|>", true);
            append("\n", false);
        }
        append("<|im_start|>", true);
        append("assistant\n", false);
        if (thinking || lfm2_template_opens_think()) append(open, true);
    }

    static const char* require_effort(std::string_view effort) {
        const char* eff = normalize_reasoning_effort(effort);
        if (!eff) {
            throw std::invalid_argument("unsupported reasoning effort '" + std::string(effort) +
                                        "' (expected off, low, high or xhigh)");
        }
        return eff;
    }

    // Official Qwen4 chat_template.jinja (text-only subset, matching universal_server.py _format_qwen4_segments)
    // as (text, allow_special) segments. Role header + body share one non-special segment so the ids equal the
    // tokenization of the flat template string. Assistant history renders <think></think>{content} with the
    // content trimmed of ASCII whitespace (ChatMessage carries no reasoning).
    static std::vector<std::pair<std::string, bool>> qwen4_chat_segments(const std::vector<ChatMessage>& msgs,
                                                                         const char* eff) {
        std::vector<std::pair<std::string, bool>> segs;
        segs.reserve(4 * msgs.size() + 8);
        auto turn = [&](std::string body) {
            segs.emplace_back("<|im_start|>", true);
            segs.emplace_back(std::move(body), false);
            segs.emplace_back("<|im_end|>", true);
            segs.emplace_back("\n", false);
        };
        auto trim = [](std::string_view v) {
            auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
            while (!v.empty() && ws(v.front())) v.remove_prefix(1);
            while (!v.empty() && ws(v.back())) v.remove_suffix(1);
            return std::string(v);
        };
        turn(std::string("system\nReasoning effort is set to ") + eff + ".");
        for (const auto& m : msgs) {
            const std::string role = (m.role == "developer") ? std::string("system") : m.role;
            if (role == "system" || role == "user") {
                turn(role + "\n" + m.content);
            } else if (role == "assistant") {
                segs.emplace_back("<|im_start|>", true);
                segs.emplace_back("assistant\n", false);
                segs.emplace_back("<think>", true);
                segs.emplace_back("</think>", true);
                segs.emplace_back(trim(m.content), false);
                segs.emplace_back("<|im_end|>", true);
                segs.emplace_back("\n", false);
            } else if (role == "tool") {
                turn("tool\n" + m.content + "\n");
            } else {
                throw std::invalid_argument("unexpected chat role '" + m.role +
                                            "' (expected system, developer, user, assistant or tool)");
            }
        }
        segs.emplace_back("<|im_start|>", true);
        segs.emplace_back("assistant\n", false);
        segs.emplace_back("<think>", true);
        if (std::string_view(eff) == "off") segs.emplace_back("</think>", true);
        return segs;
    }

    // Text-only ChatMessage subset of universal_server._format_deepseek41_segments.
    // Serve still uses the full template (including DSML tools and reasoning history).
    // Keep the same segment boundaries so message text cannot inject special tokens.
    template<class Append>
    static void deepseek41_chat_segments(const std::vector<ChatMessage>& msgs, std::string_view effort, Append append) {
        const int budget = deepseek41_effort_budget(effort);
        if (budget < 0) throw std::invalid_argument("invalid DeepSeek 4.1 reasoning effort");
        const bool think = budget > 0;
        auto role = [&](size_t i) -> std::string_view {
            if (i == msgs.size()) return {};
            return msgs[i].role == "developer" ? std::string_view("system") : std::string_view(msgs[i].role);
        };
        // Earlier assistant turns contain no reasoning field. The server drops
        // their thinking markers whenever a later user turn is present.
        size_t after_last_user = 0;
        for (size_t i = 0; i < msgs.size(); ++i)
            if (role(i) == "user" || (i && role(i) == "system")) after_last_user = i + 1;
        append("<｜begin▁of▁sentence｜>", true);
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto r = role(i);
            if (r == "system" || (i == 0 && think)) append("<｜System｜>", true);
            if (i == 0 && think)
                append("Reasoning Effort: " + std::to_string(budget) +
                       " (range 1-100, the higher the value, the more thorough the reasoning)\n\n", true);
            if (r == "user") {
                if (i && role(i - 1) == "user") append("\n\n", false);
                else append("<｜User｜>", true);
            } else if (r == "assistant") {
                if (think && i >= after_last_user) append("</think>", true);
            } else if (r != "system") {
                throw std::invalid_argument("unsupported DeepSeek 4.1 text role '" + msgs[i].role + "'");
            }
            append(msgs[i].content, false);
            if (r == "assistant") append("<｜end▁of▁sentence｜>", true);
            if ((r == "user" || (i && r == "system")) && (i + 1 == msgs.size() || role(i + 1) == "assistant"))
                append(think && i + 1 >= after_last_user ? "<｜Assistant｜><think>" : "<｜Assistant｜></think>", true);
        }
    }

    static const char* muse_strength(std::string_view effort) {
        const auto start = effort.find_first_not_of(" \t\r\n");
        if (start == effort.npos) return "512";  // Template default: xhigh.
        effort = effort.substr(start, effort.find_last_not_of(" \t\r\n") - start + 1);
        // Preserve medium, then apply the CLI aliases. ATEM has no "off", so use its lowest strength.
        if (effort.size() == 6 && std::equal(effort.begin(), effort.end(), "medium",
                [](unsigned char c, char lower) { return ascii_lower(c) == lower; })) return "32";
        const char* normalized = normalize_reasoning_effort(effort);
        if (!normalized)
            throw std::invalid_argument("unsupported Muse reasoning effort '" + std::string(effort) +
                                        "' (expected low, medium, high or xhigh)");
        const std::string_view level = normalized;
        if (level == "xhigh") return "512";
        if (level == "high") return "256";
        return "8";
    }

    // GGUF tokenizer.chat_template (ATEM), text ChatMessage fields, add_generation_prompt=true.
    // As in Jinja without strftime_now, omit the optional clock-dependent current date.
    template<class Append>
    void muse_chat_segments(const std::vector<ChatMessage>& msgs, std::string_view effort, Append append) const {
        const char* strength = muse_strength(effort);
        auto escape = [](std::string_view text, bool instructions = false) {
            std::string out;
            out.reserve(text.size());
            while (!text.empty()) {
                // Only the initial instructions get these four case-sensitive substitutions.
                if (instructions && (text.front() == 'R' || text.front() == 'r')) {
                    const char* rewrite = text.starts_with("Reasoning effort") ? "Reasoning strength" :
                                          text.starts_with("Reasoning Effort") ? "Reasoning Strength" :
                                          text.starts_with("reasoning effort") ? "reasoning strength" :
                                          text.starts_with("REASONING EFFORT") ? "REASONING STRENGTH" : nullptr;
                    if (rewrite) {
                        out += rewrite;
                        text.remove_prefix(std::string_view("Reasoning effort").size());
                        continue;
                    }
                }
                const char c = text.front();
                text.remove_prefix(1);
                out += c;
                if (c == '<' && (text.starts_with('|') || text.starts_with("image>") || text.starts_with("video>")))
                    out += ' ';
            }
            return out;
        };
        auto turn = [&](std::string_view header, std::string_view body) {
            append("<|start|>", true);
            append(header, false);
            append("<|message|>", true);
            append(body, false);
            append("<|eot|>", true);
        };
        std::string system = "You are an open source large language model trained by Meta Superintelligence Labs"
                             "\n\nKnowledge cutoff: 2026-02-28.";
        size_t first = 0;
        bool has_strength = false;
        if (!msgs.empty() && (msgs.front().role == "system" || msgs.front().role == "developer")) {
            ++first;
            const auto instructions = escape(msgs.front().content, true);
            if (!instructions.empty()) system += "\n\n" + instructions;
            constexpr std::string_view key = "reasoning strength:";
            has_strength = std::search(instructions.begin(), instructions.end(), key.begin(), key.end(),
                [](unsigned char c, char lower) { return ascii_lower(c) == lower; }) != instructions.end();
        }
        if (!has_strength) {
            system += "\n\nReasoning strength: ";
            system += strength;
            system += '.';
        }
        system += "\n\nUse the appropriate recipient for each message:\n\n"
                  "- \"self\": private reasoning and tool planning.\n"
                  "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
                  "including messages sent to the user before or between tool calls.\n"
                  "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
                  "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
                  "\n# Valid recipients: \"self\", \"commentary\", \"user\".";

        if (bos_id < 0 || bos_id >= vocab_size()) throw std::runtime_error("Muse BOS outside vocabulary");
        append(tokens[static_cast<size_t>(bos_id)], true);
        turn("system", system);
        for (size_t i = first; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.role == "assistant") turn("assistant to=user", escape(m.content));
            else if (m.role == "system" || m.role == "developer" || m.role == "user") turn(m.role, escape(m.content));
            else throw std::invalid_argument("unsupported Muse text chat role '" + m.role +
                                             "' (expected system, developer, user or assistant)");
        }
        append("<|start|>", true);
        append("assistant", false);
    }

    // The official Inkling-2 chat_template.jinja for text messages as (text, allow_special) segments.
    static std::vector<std::pair<std::string, bool>> inkling_chat_segments(const std::vector<ChatMessage>& msgs,
                                                                           std::string_view effort) {
        const char* level = inkling_effort_level(effort);
        if (!level)
            throw std::invalid_argument("unsupported Inkling reasoning effort '" + std::string(effort) +
                                        "' (expected none, minimal, low, medium, high, xhigh or max)");
        std::vector<std::pair<std::string, bool>> segs;
        segs.reserve(4 * msgs.size() + 8);
        auto effort_turn = [&] {
            segs.emplace_back("<|message_system|>", true);
            segs.emplace_back("<|content_text|>", true);
            segs.emplace_back(std::string("Thinking effort level: ") + level, false);
            segs.emplace_back("<|end_message|>", true);
        };
        bool effort_emitted = false;
        for (const auto& m : msgs) {
            const char* role_token = m.role == "system" ? "<|message_system|>"
                                   : m.role == "user" ? "<|message_user|>"
                                   : m.role == "assistant" ? "<|message_model|>"
                                   : m.role == "tool" ? "<|message_tool|>" : nullptr;
            if (!role_token)
                throw std::invalid_argument("unexpected Inkling chat role '" + m.role +
                                            "' (expected system, user, assistant or tool)");
            if (!effort_emitted && m.role != "system") {
                effort_turn();
                effort_emitted = true;
            }
            segs.emplace_back(role_token, true);
            segs.emplace_back("<|content_text|>", true);
            segs.emplace_back(m.content, false);
            segs.emplace_back("<|end_message|>", true);
            if (m.role == "assistant") segs.emplace_back("<|content_model_end_sampling|>", true);
        }
        if (!effort_emitted) effort_turn();
        return segs;
    }

    bool uses_joyai_pre() const {
        return pre_type == "joyai-llm" || pre_type == "deepseek-v3" ||
               pre_type == "hunyuan-dense" || pre_type == "hy-v4";
    }

    int pre_max_digits() const {
        if (pre_type == "llama-bpe" || pre_type == "llama3" || pre_type == "deepseek-llm" ||
            uses_joyai_pre() || pre_type == "gpt-4o" || pre_type == "smaug-bpe" ||
            pre_type == "minicpm5" || pre_type == "lfm2") {
            return 3;
        }
        // Qwen2 / Qwen3 / Qwen3.5 / Qwen4 split digits 1-by-1
        return 1;
    }

    static uint64_t pair_key(int32_t a, int32_t b) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    static std::string encode_utf8_cp(uint32_t cp) {
        std::string s;
        if (cp < 0x80u) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return s;
    }

    static uint32_t decode_utf8_cp(const char* s, size_t len, size_t& pos) noexcept {
        const uint8_t c0 = static_cast<uint8_t>(s[pos]);
        if (c0 < 0x80u) { ++pos; return c0; }
        size_t need = 0;
        uint32_t cp = 0;
        if ((c0 & 0xE0u) == 0xC0u) { need = 2; cp = c0 & 0x1Fu; }
        else if ((c0 & 0xF0u) == 0xE0u) { need = 3; cp = c0 & 0x0Fu; }
        else if ((c0 & 0xF8u) == 0xF0u) { need = 4; cp = c0 & 0x07u; }
        else { ++pos; return 0xFFFDu; }
        if (pos + need > len) { ++pos; return 0xFFFDu; }
        for (size_t k = 1; k < need; ++k) {
            const uint8_t ck = static_cast<uint8_t>(s[pos + k]);
            if ((ck & 0xC0u) != 0x80u) { ++pos; return 0xFFFDu; }
            cp = (cp << 6) | (ck & 0x3Fu);
        }
        pos += need;
        return cp;
    }

    static int parse_hex_byte_token(std::string_view s) noexcept {
        // Matches "<0xAB>"
        if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        int hi = hex(s[3]), lo = hex(s[4]);
        if (hi < 0 || lo < 0) return -1;
        return (hi << 4) | lo;
    }

    static bool is_unicode_ws(uint32_t cp) noexcept {
        if (cp == ' ' || (cp >= 0x09u && cp <= 0x0Du)) return true;
        if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
            (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
            cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
            return true;
        }
        return false;
    }

    static bool is_unicode_number(uint32_t cp) noexcept {
        if (cp >= '0' && cp <= '9') return true;
        if (cp < 0x80u) return false;
        if (cp == 0xB2u || cp == 0xB3u || cp == 0xB9u || (cp >= 0xBCu && cp <= 0xBEu)) return true;
        if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u) ||
            (cp >= 0x0966u && cp <= 0x096Fu) || (cp >= 0x0E50u && cp <= 0x0E59u) ||
            (cp >= 0x2150u && cp <= 0x2189u) || (cp >= 0x2460u && cp <= 0x249Bu) ||
            (cp >= 0xFF10u && cp <= 0xFF19u)) {
            return true;
        }
        return false;
    }

    // Matches Unicode \p{L} and \p{M} (letters & combining marks) cleanly without external ICU.
    static bool is_unicode_letter_or_mark(uint32_t cp) noexcept {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80u) return false;
        if (is_unicode_ws(cp) || is_unicode_number(cp)) return false;
        // Latin-1 Supplement letters
        if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
            (cp >= 0x00F8u && cp <= 0x00FFu)) return true;
        // Latin Extended A/B, IPA, Spacing Modifiers, Combining Diacritical Marks, Greek, Cyrillic, Armenian
        if (cp >= 0x0100u && cp <= 0x058Fu) {
            if (cp == 0x037Eu || cp == 0x0387u || (cp >= 0x0482u && cp <= 0x0489u) ||
                (cp >= 0x055Au && cp <= 0x055Fu) || cp == 0x0589u || cp == 0x058Au) return false;
            return true;
        }
        // Hebrew, Arabic, Syriac, Thaana, Devanagari..Malayalam, Thai, Lao, Tibetan, Myanmar, Georgian
        if (cp >= 0x0590u && cp <= 0x10FFu) {
            if (cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu || cp == 0x066Au ||
                cp == 0x066Bu || cp == 0x066Cu || cp == 0x0964u || cp == 0x0965u) return false;
            return true;
        }
        // Hangul Jamo, Ethiopic, Cherokee, Latin Extended Additional, Greek Extended
        if ((cp >= 0x1100u && cp <= 0x167Fu) || (cp >= 0x1681u && cp <= 0x1FFFu)) return true;
        // Combining Diacritical Marks for Symbols
        if (cp >= 0x20D0u && cp <= 0x20FFu) return true;
        // CJK Hiragana, Katakana, Bopomofo, Hangul Compatibility Jamo
        if ((cp >= 0x3041u && cp <= 0x309Fu) || (cp >= 0x30A1u && cp <= 0x30FFu && cp != 0x30FBu) ||
            (cp >= 0x3105u && cp <= 0x318Eu) || (cp >= 0x31F0u && cp <= 0x31FFu)) return true;
        // CJK Unified Ideographs Extension A, CJK Unified Ideographs, Yi, Hangul Syllables
        if ((cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
            (cp >= 0xA000u && cp <= 0xA48Cu) || (cp >= 0xAC00u && cp <= 0xD7A3u)) return true;
        // CJK Compatibility Ideographs, Alphabetic/Arabic Presentation Forms, Combining Half Marks
        if ((cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0xFB00u && cp <= 0xFDFFu) ||
            (cp >= 0xFE20u && cp <= 0xFE2Fu) || (cp >= 0xFE70u && cp <= 0xFEFCu)) return true;
        // Fullwidth Latin letters & Halfwidth Katakana
        if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au) ||
            (cp >= 0xFF66u && cp <= 0xFFDCu)) return true;
        // CJK Unified Ideographs Extensions B-G (Plane 2 & 3)
        if (cp >= 0x20000u && cp <= 0x323AFu) return true;
        return false;
    }

    static char ascii_lower(uint32_t cp) noexcept {
        if (cp >= 'A' && cp <= 'Z') return static_cast<char>(cp + ('a' - 'A'));
        if (cp < 0x80u) return static_cast<char>(cp);
        return '\0';
    }

    void init_gpt2_tables() {
        cp_to_byte_.fill(-1);
        byte_to_id_.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;

        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            int cp = direct[static_cast<size_t>(b)] ? b : next_cp++;
            byte_to_utf8_[static_cast<size_t>(b)] = encode_utf8_cp(static_cast<uint32_t>(cp));
            if (cp >= 0 && cp < static_cast<int>(cp_to_byte_.size())) {
                cp_to_byte_[static_cast<size_t>(cp)] = static_cast<int16_t>(b);
            }
        }
    }

    std::string decode_gpt2_piece(std::string_view tok) const {
        std::string out;
        out.reserve(tok.size());
        size_t pos = 0;
        const size_t n = tok.size();
        while (pos < n) {
            size_t prev = pos;
            uint32_t cp = decode_utf8_cp(tok.data(), n, pos);
            if (cp < cp_to_byte_.size() && cp_to_byte_[cp] >= 0) {
                out.push_back(static_cast<char>(cp_to_byte_[cp]));
            } else {
                out.append(tok.data() + prev, pos - prev);
            }
        }
        return out;
    }

    static std::string decode_spm_piece(std::string_view tok) {
        // Replace U+2581 (\xE2\x96\x81) with ASCII space ' '
        std::string out;
        out.reserve(tok.size());
        for (size_t i = 0; i < tok.size(); ) {
            if (i + 2 < tok.size() &&
                static_cast<uint8_t>(tok[i])     == 0xE2u &&
                static_cast<uint8_t>(tok[i + 1]) == 0x96u &&
                static_cast<uint8_t>(tok[i + 2]) == 0x81u) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(tok[i]);
                ++i;
            }
        }
        return out;
    }

    // llama.cpp src/llama-vocab.cpp, JOYAI_LLM / DEEPSEEK3_LLM / HUNYUAN_DENSE / HY_V4.
    // All three stages refine pieces sequentially (llama.cpp bpe_offsets / HF isolated splits):
    // Stage 1 splits \p{N}{1,3}, Stage 2 isolates CJK/Kana runs, and Stage 3 runs inside every
    // non-number segment (including CJK/Kana runs containing katakana middle dots/marks).
    void pretokenize_joyai(std::string_view text, std::vector<std::pair<size_t, size_t>>& spans) const {
        enum Kind : uint8_t { number, ascii_letter, letter, mark, ascii_punct, punct_symbol,
                              space, newline, whitespace, other };
        auto classify = [](uint32_t cp) {
            if (cp < 0x80) {
                if (cp >= '0' && cp <= '9') return number;
                if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return ascii_letter;
                if (cp >= '!' && cp <= '~') return ascii_punct;
                if (cp == ' ') return space;
                if (cp == '\r' || cp == '\n') return newline;
                return is_unicode_ws(cp) ? whitespace : other;
            }
            switch (gpt4o::code_point_class(cp)) {
                case 0xD1: return number;
                case 0xD2: return letter;
                case 0xD4: return mark;
                case 0xD3: case 0xD5: return punct_symbol;
                case 0x0B: return whitespace;
                default: return other;
            }
        };
        std::vector<Kind> kind;
        std::vector<uint8_t> cjk;
        std::vector<size_t> offs;
        kind.reserve(text.size());
        cjk.reserve(text.size());
        offs.reserve(text.size() + 1);
        for (size_t pos = 0; pos < text.size();) {
            offs.push_back(pos);
            const uint32_t cp = decode_utf8_cp(text.data(), text.size(), pos);
            kind.push_back(classify(cp));
            cjk.push_back((cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x30FF) ? 1 : 0);
        }
        offs.push_back(text.size());

        auto word = [](Kind k) { return k == ascii_letter || k == letter || k == mark; };
        auto symbol = [](Kind k) { return k == ascii_punct || k == punct_symbol; };
        auto ws = [](Kind k) { return k == space || k == newline || k == whitespace; };
        auto emit = [&](size_t begin, size_t end) { spans.emplace_back(offs[begin], offs[end]); };
        const size_t max_digits = pre_max_digits();
        const size_t n = kind.size();
        for (size_t i = 0; i < n;) {
            if (kind[i] == number) {
                const size_t start = i++;
                while (i < n && kind[i] == number && i - start < max_digits) ++i;
                emit(start, i);
                continue;
            }
            const uint8_t seg_cjk = cjk[i];
            size_t end = i + 1;
            while (end < n && kind[end] != number && cjk[end] == seg_cjk) ++end;
            size_t pending = i;
            while (i < end) {
                const Kind k = kind[i];
                size_t j = i + 1;
                if (k == ascii_punct && j < end && kind[j] == ascii_letter) {
                    while (j < end && kind[j] == ascii_letter) ++j;
                } else if (word(k) || (k != newline && !symbol(k) && j < end && word(kind[j]))) {
                    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
                    while (j < end && word(kind[j])) ++j;
                } else if (symbol(k) || (k == space && j < end && symbol(kind[j]))) {
                    while (j < end && symbol(kind[j])) ++j;
                    while (j < end && kind[j] == newline) ++j;
                } else if (ws(k)) {
                    // \s*[\r\n]+ | \s+(?!\S) | \s+
                    size_t after_nl = k == newline ? j : i;
                    while (j < end && ws(kind[j])) {
                        if (kind[j] == newline) after_nl = j + 1;
                        ++j;
                    }
                    if (after_nl > i) j = after_nl;
                    else if (j < end && j - i > 1) --j;
                } else {
                    ++i;  // Preserve a run of unmatched controls as one gap.
                    continue;
                }
                if (pending < i) emit(pending, i);
                emit(i, j);
                pending = i = j;
            }
            if (pending < end) emit(pending, end);
        }
    }

    void pretokenize_qwen(std::string_view text, std::vector<std::pair<size_t, size_t>>& spans) const {
        if (uses_joyai_pre()) return pretokenize_joyai(text, spans);
        // Decode UTF-8 into codepoints + byte offsets
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(text.size());
        offs.reserve(text.size() + 1u);
        size_t bp = 0;
        while (bp < text.size()) {
            offs.push_back(bp);
            cps.push_back(decode_utf8_cp(text.data(), text.size(), bp));
        }
        offs.push_back(text.size());

        const size_t N = cps.size();
        const int max_digits = pre_max_digits();
        // lfm2 uses the Llama-3 expression: Unicode letters exclude combining marks.
        const bool lfm2 = pre_type == "lfm2";
        const bool qwen35 = qwen35_unicode_;
        const auto letter = [lfm2, qwen35](uint32_t c) {
            if (!lfm2 && !qwen35) return is_unicode_letter_or_mark(c);
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
            if (c < 0x80u) return false;
            const auto cls = gpt4o::code_point_class(c);
            return cls == 0xD2 || (qwen35 && cls == 0xD4);
        };
        const auto number = [lfm2, qwen35](uint32_t c) {
            if (!lfm2 && !qwen35) return is_unicode_number(c);
            return (c >= '0' && c <= '9') || gpt4o::code_point_class(c) == 0xD1;
        };

        size_t i = 0;
        while (i < N) {
            const uint32_t cp = cps[i];

            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp == '\'' && i + 1 < N) {
                // The Qwen regex's case-insensitive 's also matches long s.
                char c1 = qwen35 && cps[i + 1] == 0x017Fu ? 's' : ascii_lower(cps[i + 1]);
                if (i + 2 < N) {
                    char c2 = ascii_lower(cps[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        spans.emplace_back(offs[i], offs[i + 3]);
                        i += 3;
                        continue;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    spans.emplace_back(offs[i], offs[i + 2]);
                    i += 2;
                    continue;
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (letter(cp)) {
                size_t j = i + 1;
                while (j < N && letter(cps[j])) ++j;
                spans.emplace_back(offs[i], offs[j]);
                i = j;
                continue;
            }
            if (cp != '\r' && cp != '\n' && !number(cp) &&
                i + 1 < N && letter(cps[i + 1])) {
                size_t j = i + 2;
                while (j < N && letter(cps[j])) ++j;
                spans.emplace_back(offs[i], offs[j]);
                i = j;
                continue;
            }

            // 3. \p{N}{1,max_digits}
            if (number(cp)) {
                size_t j = i + 1;
                while (j < N && static_cast<int>(j - i) < max_digits && number(cps[j])) ++j;
                spans.emplace_back(offs[i], offs[j]);
                i = j;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            auto is_sym = [&](uint32_t c) noexcept {
                return !is_unicode_ws(c) && !letter(c) && !number(c);
            };
            if (is_sym(cp) || (cp == ' ' && i + 1 < N && is_sym(cps[i + 1]))) {
                size_t j = (cp == ' ') ? (i + 1) : i;
                while (j < N && is_sym(cps[j])) ++j;
                while (j < N && (cps[j] == '\r' || cps[j] == '\n')) ++j;
                spans.emplace_back(offs[i], offs[j]);
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+  |  6. \s+(?!\S)  |  7. \s+
            if (is_unicode_ws(cp)) {
                size_t j = i;
                size_t last_nl = N;
                while (j < N && is_unicode_ws(cps[j])) {
                    if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl < N) {
                    spans.emplace_back(offs[i], offs[last_nl + 1]);
                    i = last_nl + 1;
                    continue;
                }
                if (j == N) {
                    spans.emplace_back(offs[i], offs[j]);
                    i = j;
                    continue;
                }
                if (j - i > 1) {
                    spans.emplace_back(offs[i], offs[j - 1]);
                    i = j - 1;
                    continue;
                }
                spans.emplace_back(offs[i], offs[i + 1]);
                ++i;
                continue;
            }

            spans.emplace_back(offs[i], offs[i + 1]);
            ++i;
        }
    }

    // O(L log L) exact integer-ID BPE merge with deterministic left-to-right tie-breaking.
    void bpe_merge_ids(std::vector<int32_t>& ids) const {
        const size_t n = ids.size();
        if (n <= 1 || merges_.empty()) return;

        // Two initial IDs have just one candidate; no nodes or heap needed (Steve Seguin, PR #403).
        if (n == 2) {
            const auto it = merges_.find(pair_key(ids[0], ids[1]));
            if (it != merges_.end()) {
                ids[0] = it->second.merged_id;
                ids.pop_back();
            }
            return;
        }

        struct Node {
            int32_t id;
            int32_t prev;
            int32_t next;
            uint32_t ver;
            bool alive;
        };
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = Node{
                ids[i],
                (i == 0) ? -1 : static_cast<int32_t>(i - 1),
                (i + 1 == n) ? -1 : static_cast<int32_t>(i + 1),
                0u,
                true
            };
        }

        struct Cand {
            uint32_t rank;
            int32_t left;
            int32_t right;
            uint32_t ver_l;
            uint32_t ver_r;
            int32_t merged_id;
            bool operator>(const Cand& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

        auto push_pair = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            auto it = merges_.find(pair_key(nodes[static_cast<size_t>(l)].id, nodes[static_cast<size_t>(r)].id));
            if (it != merges_.end()) {
                pq.push(Cand{
                    it->second.rank, l, r,
                    nodes[static_cast<size_t>(l)].ver,
                    nodes[static_cast<size_t>(r)].ver,
                    it->second.merged_id
                });
            }
        };

        for (size_t i = 0; i + 1 < n; ++i) {
            push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
        }

        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            Node& nl = nodes[static_cast<size_t>(c.left)];
            Node& nr = nodes[static_cast<size_t>(c.right)];
            if (!nl.alive || !nr.alive || nl.next != c.right || nl.ver != c.ver_l || nr.ver != c.ver_r) {
                continue;
            }
            nl.id = c.merged_id;
            nl.ver++;
            nl.next = nr.next;
            nr.alive = false;
            if (nl.next >= 0) {
                nodes[static_cast<size_t>(nl.next)].prev = c.left;
            }
            push_pair(nl.prev, c.left);
            push_pair(c.left, nl.next);
        }

        ids.clear();
        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            if (nodes[static_cast<size_t>(cur)].alive) {
                ids.push_back(nodes[static_cast<size_t>(cur)].id);
            }
        }
    }

    // Score-based SentencePiece BPE fallback (when merges absent, e.g. Llama-2 / Phi-3)
    void spm_merge_by_score(std::vector<int32_t>& ids) const {
        if (ids.size() <= 1 || scores.empty()) return;
        while (ids.size() > 1) {
            float best_score = -1e30f;
            int32_t best_merged = -1;
            size_t best_pos = ids.size();
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                std::string comb = tokens[static_cast<size_t>(ids[i])] + tokens[static_cast<size_t>(ids[i + 1])];
                auto it = token_to_id_.find(comb);
                if (it != token_to_id_.end()) {
                    float sc = (static_cast<size_t>(it->second) < scores.size())
                                   ? scores[static_cast<size_t>(it->second)]
                                   : 0.0f;
                    if (best_merged < 0 || sc > best_score) {
                        best_score = sc;
                        best_merged = it->second;
                        best_pos = i;
                    }
                }
            }
            if (best_merged < 0) break;
            ids[best_pos] = best_merged;
            ids.erase(ids.begin() + static_cast<ptrdiff_t>(best_pos + 1));
        }
    }

    // Exact O(L log L) tiktoken byte-pair merge directly over raw byte spans (zero inner allocations).
    void tiktoken_bpe_encode(std::string_view piece, std::vector<int32_t>& out) const {
        const size_t n = piece.size();
        if (n == 0) return;
        const auto emit_bytes = [&] {
            for (unsigned char byte : piece) {
                const int32_t bid = byte_to_id_[byte];
                if (bid >= 0) out.push_back(bid);
                else if (unk_id >= 0) out.push_back(unk_id);
            }
        };
        // The .model loader requires all 256 one-byte ranks (Steve Seguin, PR #404).
        if (n == 1) {
            emit_bytes();
            return;
        }
        if (auto it = tiktoken_bytes_to_id_.find(piece); it != tiktoken_bytes_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
        // The only pair of a two-byte piece was already checked above.
        if (n == 2) {
            emit_bytes();
            return;
        }

        struct TNode {
            size_t start;
            size_t end;
            int32_t id;
            int32_t prev;
            int32_t next;
            uint32_t ver;
            bool alive;
        };
        std::vector<TNode> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            int32_t bid = byte_to_id_[static_cast<uint8_t>(piece[i])];
            if (bid < 0) bid = unk_id;
            nodes[i] = TNode{
                i, i + 1, bid,
                (i == 0) ? -1 : static_cast<int32_t>(i - 1),
                (i + 1 == n) ? -1 : static_cast<int32_t>(i + 1),
                0u, true
            };
        }

        struct TCand {
            uint32_t rank;
            int32_t left;
            int32_t right;
            uint32_t ver_l;
            uint32_t ver_r;
            int32_t merged_id;
            bool operator>(const TCand& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<TCand, std::vector<TCand>, std::greater<TCand>> pq;

        auto push_pair = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            const TNode& nl = nodes[static_cast<size_t>(l)];
            const TNode& nr = nodes[static_cast<size_t>(r)];
            std::string_view merged = piece.substr(nl.start, nr.end - nl.start);
            auto it = tiktoken_bytes_to_id_.find(merged);
            if (it != tiktoken_bytes_to_id_.end()) {
                pq.push(TCand{
                    static_cast<uint32_t>(it->second), l, r,
                    nl.ver, nr.ver, it->second
                });
            }
        };

        for (size_t i = 0; i + 1 < n; ++i) {
            push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
        }

        while (!pq.empty()) {
            TCand c = pq.top();
            pq.pop();
            TNode& nl = nodes[static_cast<size_t>(c.left)];
            TNode& nr = nodes[static_cast<size_t>(c.right)];
            if (!nl.alive || !nr.alive || nl.next != c.right || nl.ver != c.ver_l || nr.ver != c.ver_r) {
                continue;
            }
            nl.end = nr.end;
            nl.id = c.merged_id;
            nl.ver++;
            nl.next = nr.next;
            nr.alive = false;
            if (nl.next >= 0) {
                nodes[static_cast<size_t>(nl.next)].prev = c.left;
            }
            push_pair(nl.prev, c.left);
            push_pair(c.left, nl.next);
        }

        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            if (nodes[static_cast<size_t>(cur)].alive && nodes[static_cast<size_t>(cur)].id >= 0) {
                out.push_back(nodes[static_cast<size_t>(cur)].id);
            }
        }
    }

    static std::string normalize_hf_segment(std::string_view seg) {
        std::vector<uint32_t> cp;
        cp.reserve(seg.size());
        bool stable = true;
        for (size_t pos = 0; pos < seg.size();) {
            const size_t start = pos;
            const auto c = decode_utf8_cp(seg.data(), seg.size(), pos);
            const size_t width = pos - start;
            const size_t expected = c < 0x80u ? 1u : c < 0x800u ? 2u : c < 0x10000u ? 3u : 4u;
            if (width != expected || c > 0x10FFFFu || (c >= 0xD800u && c <= 0xDFFFu)) {
                throw std::invalid_argument("Qwen3.5 Unicode profile expects valid UTF-8");
            }
            stable = stable && nfc::stable_starter(c);
            cp.push_back(c);
        }
        // A nonempty input cannot normalize to empty. Use it as the no-copy signal.
        if (stable) return {};
        std::string normalized;
        normalized.reserve(seg.size());
        for (auto c : nfc::normalize(cp)) normalized += encode_utf8_cp(c);
        return normalized;
    }

    void encode_qwen_piece(std::string_view piece, std::vector<int32_t>& ids) const {
        ids.clear();
        ids.reserve(piece.size());
        for (unsigned char byte : piece) {
            const int32_t bid = byte_to_id_[byte];
            if (bid >= 0) ids.push_back(bid);
            else if (unk_id >= 0) ids.push_back(unk_id);
        }
        bpe_merge_ids(ids);
    }

    // Steve Seguin, #405. Only completed words of this normalized, split segment
    // can be reused. A collision costs a miss and never changes word boundaries.
    void encode_memoized_spans(std::string_view seg, const std::vector<std::pair<size_t, size_t>>& spans,
                               std::vector<int32_t>& out, bool adaptive) const {
        struct Entry {
            char bytes[16];
            int32_t ids[16];
            uint8_t length, count;
        };
        std::array<Entry, 64> memo{};
        std::vector<int32_t> ids;
        size_t resume = 0;
        unsigned probes = 0, hits = 0;
        for (size_t i = 0; i < spans.size(); ++i) {
            const auto [st, en] = spans[i];
            const auto piece = seg.substr(st, en - st);
            const size_t n = piece.size();
            if (n < 3 || n > 16 || i < resume) {
                encode_qwen_piece(piece, ids);
                out.insert(out.end(), ids.begin(), ids.end());
                continue;
            }
            Entry& e = memo[SvHash{}(piece) % memo.size()];
            if (e.length == n && std::memcmp(e.bytes, piece.data(), n) == 0) {
                out.insert(out.end(), e.ids, e.ids + e.count);
                ++hits;
            } else {
                encode_qwen_piece(piece, ids);
                out.insert(out.end(), ids.begin(), ids.end());
                if (ids.size() <= std::size(e.ids)) {
                    std::memcpy(e.bytes, piece.data(), n);
                    std::copy(ids.begin(), ids.end(), e.ids);
                    e.length = static_cast<uint8_t>(n);
                    e.count = static_cast<uint8_t>(ids.size());
                }
            }
            // Retry periodically so a diverse header cannot disable a repetitive suffix.
            if (adaptive && ++probes == 128) {
                if (hits < 16) resume = i + 1 + 1024;
                probes = hits = 0;
            }
        }
    }

    void encode_segment(std::string_view seg, std::vector<int32_t>& out, bool is_start) const {
        if (seg.empty()) return;
        std::string normalized;
        if (qwen35_unicode_ && std::any_of(seg.begin(), seg.end(), [](unsigned char c) { return c >= 0x80u; })) {
            normalized = normalize_hf_segment(seg);
            if (!normalized.empty()) seg = normalized;
        }
        if (model_type == "gpt2" && uses_gpt4o_pre() && !tiktoken_mode_) {
            std::vector<int32_t> piece_ids;
            for (const auto& word : gpt4o::words(seg)) {
                piece_ids.clear();
                piece_ids.reserve(word.size());
                for (char ch : word) {
                    const int32_t bid = byte_to_id_[static_cast<uint8_t>(ch)];
                    if (bid >= 0) piece_ids.push_back(bid);
                    else if (unk_id >= 0) piece_ids.push_back(unk_id);
                }
                bpe_merge_ids(piece_ids);
                out.insert(out.end(), piece_ids.begin(), piece_ids.end());
            }
            return;
        }
        if (model_type == "gpt2") {
            std::vector<std::pair<size_t, size_t>> spans;
            spans.reserve(seg.size() / 3u + 4u);
            pretokenize_qwen(seg, spans);
            if (tiktoken_mode_) {
                for (const auto& [st, en] : spans) {
                    tiktoken_bpe_encode(seg.substr(st, en - st), out);
                }
                return;
            }
            const bool ignore_merges = (pre_type == "minicpm5" || pre_type == "lfm2");
            if (!ignore_merges && seg.size() >= 4096) {
                // #405 ship-gate winner: adaptive periodic-retry memo (2) on by default;
                // ARCANE_TOK_SEGMENT_MEMO=0 disables and 1 forces fixed 64-slot memo.
                const char* mode = std::getenv("ARCANE_TOK_SEGMENT_MEMO");
                const int memo_mode = (!mode || !mode[0] || std::strcmp(mode, "2") == 0) ? 2
                                    : (std::strcmp(mode, "1") == 0) ? 1 : 0;
                if (memo_mode > 0) {
                    encode_memoized_spans(seg, spans, out, memo_mode == 2);
                    return;
                }
            }
            std::vector<int32_t> piece_ids;
            std::string surf;
            for (const auto& [st, en] : spans) {
                if (ignore_merges) {
                    surf.clear();
                    surf.reserve((en - st) * 2u);
                    for (size_t k = st; k < en; ++k) {
                        surf += byte_to_utf8_[static_cast<uint8_t>(seg[k])];
                    }
                    auto it = token_to_id_.find(surf);
                    if (it != token_to_id_.end() && token_type(it->second) == TOK_TYPE_NORMAL) {
                        out.push_back(it->second);
                        continue;
                    }
                }
                encode_qwen_piece(seg.substr(st, en - st), piece_ids);
                out.insert(out.end(), piece_ids.begin(), piece_ids.end());
            }
            return;
        }

        // SentencePiece / Gemma4 mode (' ' -> U+2581)
        std::string norm;
        norm.reserve(seg.size() + 16u);
        bool prefix_sp = has_add_space_prefix ? add_space_prefix : (model_type == "llama");
        if (is_start && prefix_sp && !seg.empty() && seg[0] != ' ') {
            norm.append("\xE2\x96\x81", 3);
        }
        for (char c : seg) {
            if (c == ' ') norm.append("\xE2\x96\x81", 3);
            else norm.push_back(c);
        }

        std::vector<int32_t> piece_ids;
        piece_ids.reserve(norm.size());
        size_t pos = 0;
        while (pos < norm.size()) {
            size_t prev = pos;
            (void)decode_utf8_cp(norm.data(), norm.size(), pos);
            std::string sym(norm.data() + prev, pos - prev);
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                piece_ids.push_back(it->second);
            } else {
                // Byte fallback <0xXX>
                for (size_t k = prev; k < pos; ++k) {
                    int32_t bid = byte_to_id_[static_cast<uint8_t>(norm[k])];
                    if (bid >= 0) piece_ids.push_back(bid);
                    else if (unk_id >= 0) piece_ids.push_back(unk_id);
                }
            }
        }
        if (!merges_.empty()) {
            bpe_merge_ids(piece_ids);
        } else {
            spm_merge_by_score(piece_ids);
        }
        out.insert(out.end(), piece_ids.begin(), piece_ids.end());
    }

    // Minimal zero-copy GGUF header metadata reader (never touches tensor table or shard 2)
    void load_from_gguf(const std::string& path) {
        MappedFile mf(path, false);
        if (mf.size < 24 || std::memcmp(mf.data, "GGUF", 4) != 0) {
            throw std::runtime_error("GGUFTokenizer: not a valid GGUF file: " + path);
        }
        size_t pos = 4;
        auto read_pod = [&]<typename T>() -> T {
            if (sizeof(T) > mf.size - pos) throw std::runtime_error("GGUFTokenizer: truncated header");
            T v{};
            std::memcpy(&v, mf.data + pos, sizeof(T));
            pos += sizeof(T);
            return v;
        };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_pod.template operator()<uint64_t>();
            if (len > static_cast<uint64_t>(mf.size - pos)) throw std::runtime_error("GGUFTokenizer: truncated string");
            std::string s(reinterpret_cast<const char*>(mf.data + pos), static_cast<size_t>(len));
            pos += static_cast<size_t>(len);
            return s;
        };
        auto scalar_size = [](uint32_t t) -> size_t {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: throw std::runtime_error("GGUFTokenizer: unknown scalar type " + std::to_string(t));
            }
        };
        auto read_int = [&](uint32_t t) -> int64_t {
            switch (t) {
                case 0:  return read_pod.template operator()<uint8_t>();
                case 1:  return read_pod.template operator()<int8_t>();
                case 2:  return read_pod.template operator()<uint16_t>();
                case 3:  return read_pod.template operator()<int16_t>();
                case 4:  return read_pod.template operator()<uint32_t>();
                case 5:  return read_pod.template operator()<int32_t>();
                case 7:  return read_pod.template operator()<uint8_t>();
                case 10: return static_cast<int64_t>(read_pod.template operator()<uint64_t>());
                case 11: return read_pod.template operator()<int64_t>();
                default: throw std::runtime_error("GGUFTokenizer: non-integer scalar type");
            }
        };

        uint32_t ver = read_pod.template operator()<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("GGUFTokenizer: unsupported GGUF version " + std::to_string(ver));
        (void)read_pod.template operator()<uint64_t>(); // n_tensors
        uint64_t n_kv = read_pod.template operator()<uint64_t>();

        std::vector<std::string> raw_merges;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_pod.template operator()<uint32_t>();
            if (vt == 8) {
                std::string v = read_str();
                if (k == "general.architecture") arch = std::move(v);
                else if (k == "general.name") model_name = std::move(v);
                else if (k == "tokenizer.ggml.model") model_type = std::move(v);
                else if (k == "tokenizer.ggml.pre") pre_type = std::move(v);
                else if (k == "tokenizer.chat_template") chat_template = std::move(v);
            } else if (vt == 9) {
                uint32_t at = read_pod.template operator()<uint32_t>();
                uint64_t cnt = read_pod.template operator()<uint64_t>();
                if (k == "tokenizer.ggml.tokens" && at == 8) {
                    tokens.reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) tokens.push_back(read_str());
                } else if (k == "tokenizer.ggml.merges" && at == 8) {
                    raw_merges.reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) raw_merges.push_back(read_str());
                } else if (k == "tokenizer.ggml.token_type" && (at == 4 || at == 5)) {
                    size_t esz = scalar_size(at);
                    if (cnt > static_cast<uint64_t>((mf.size - pos) / esz))
                        throw std::runtime_error("GGUFTokenizer: token_type array truncated");
                    token_types.reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) {
                        token_types.push_back(static_cast<int32_t>(read_int(at)));
                    }
                } else if (k == "tokenizer.ggml.scores" && at == 6) {
                    if (cnt > static_cast<uint64_t>((mf.size - pos) / 4u))
                        throw std::runtime_error("GGUFTokenizer: scores array truncated");
                    scores.reserve(static_cast<size_t>(cnt));
                    for (uint64_t j = 0; j < cnt; ++j) {
                        scores.push_back(read_pod.template operator()<float>());
                    }
                } else if (at == 8) {
                    for (uint64_t j = 0; j < cnt; ++j) {
                        uint64_t sl = read_pod.template operator()<uint64_t>();
                        if (sl > static_cast<uint64_t>(mf.size - pos))
                            throw std::runtime_error("GGUFTokenizer: string array truncated");
                        pos += static_cast<size_t>(sl);
                    }
                } else {
                    size_t esz = scalar_size(at);
                    if (cnt > static_cast<uint64_t>((mf.size - pos) / esz))
                        throw std::runtime_error("GGUFTokenizer: scalar array truncated");
                    pos += esz * static_cast<size_t>(cnt);
                }
            } else if (vt == 6 || vt == 12) {
                pos += scalar_size(vt);
            } else {
                int64_t v = read_int(vt);
                if (k == "tokenizer.ggml.bos_token_id") bos_id = static_cast<int32_t>(v);
                else if (k == "tokenizer.ggml.eos_token_id") eos_id = static_cast<int32_t>(v);
                else if (k == "tokenizer.ggml.eot_token_id") eot_id = static_cast<int32_t>(v);
                else if (k == "tokenizer.ggml.padding_token_id") pad_id = static_cast<int32_t>(v);
                else if (k == "tokenizer.ggml.unknown_token_id") unk_id = static_cast<int32_t>(v);
                else if (k == "tokenizer.ggml.add_bos_token") add_bos = (v != 0);
                else if (k == "tokenizer.ggml.add_eos_token") add_eos = (v != 0);
                else if (k == "tokenizer.ggml.add_space_prefix") {
                    add_space_prefix = (v != 0);
                    has_add_space_prefix = true;
                }
            }
        }

        if (tokens.empty()) {
            throw std::runtime_error("GGUFTokenizer: missing tokenizer.ggml.tokens in " + path);
        }
        finalize_tables(raw_merges);
    }

    static bool hf_eq(const JsonVal& obj, const char* key, std::string_view value) {
        const auto* v = obj.find(key);
        return v && v->is_str() && v->as_str() == value;
    }

    static bool hf_false(const JsonVal& obj, const char* key) {
        const auto* v = obj.find(key);
        return v && v->is_bool() && !v->as_bool();
    }

    static bool hf_has_nfc(const JsonVal& normalizer) {
        if (hf_eq(normalizer, "type", "NFC")) return true;
        const auto* seq = normalizer.find("normalizers");
        return hf_eq(normalizer, "type", "Sequence") && seq && seq->is_arr() &&
               !seq->arr.empty() && hf_has_nfc(seq->arr.back());
    }

    static bool hf_has_number_split(const JsonVal& pre) {
        if (hf_eq(pre, "type", "Sequence")) {
            const auto* seq = pre.find("pretokenizers");
            return seq && seq->is_arr() && std::any_of(seq->arr.begin(), seq->arr.end(), hf_has_number_split);
        }
        const auto* pat = pre.find("pattern");
        const auto* regex = pat ? pat->find("Regex") : nullptr;
        if (!hf_eq(pre, "type", "Split") || !regex || !regex->is_str() ||
            (pre.find("invert") && !hf_false(pre, "invert")) ||
            (pre.find("behavior") && !hf_eq(pre, "behavior", "Isolated"))) return false;
        // One number per piece. References inside a negated class, literal
        // backslashes and quantified runs like \p{N}{1,3} do not declare this split.
        const std::string_view re = regex->as_str();
        size_t start = 0, depth = 0;
        bool in_class = false;
        for (size_t i = 0; i < re.size(); ++i) {
            if (re[i] == '\\') { ++i; continue; }
            if (in_class) { in_class = re[i] != ']'; continue; }
            if (re[i] == '[') in_class = true;
            else if (re[i] == '(') ++depth;
            else if (re[i] == ')' && depth) --depth;
            else if (re[i] == '|' && !depth) {
                if (re.substr(start, i - start) == R"(\p{N})") return true;
                start = i + 1;
            }
        }
        return re.substr(start) == R"(\p{N})";
    }

    static bool qwen35_pre_tokenizer(const JsonVal& pre) {
        const auto* seq = pre.find("pretokenizers");
        if (!hf_eq(pre, "type", "Sequence") || !seq || !seq->is_arr() || seq->arr.size() != 2) return false;
        const auto& split = seq->arr[0];
        const auto& byte = seq->arr[1];
        const auto* pat = split.find("pattern");
        constexpr std::string_view pattern =
            R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
        return hf_eq(split, "type", "Split") && hf_eq(split, "behavior", "Isolated") &&
               hf_false(split, "invert") && pat && hf_eq(*pat, "Regex", pattern) &&
               hf_eq(byte, "type", "ByteLevel") && hf_false(byte, "add_prefix_space") &&
               hf_false(byte, "trim_offsets") && hf_false(byte, "use_regex");
    }

    // Fast streaming JSON parser for HuggingFace tokenizer.json (ByteLevel BPE + added_tokens).
    // Avoids building a 250k-node generic DOM tree (~30 ms load time for 248K vocab).
    void load_from_hf_dir(const std::string& dir_path, HfProfile profile) {
        namespace fs = std::filesystem;
        const fs::path root(dir_path);
        const fs::path tj_path = root / "tokenizer.json";
        MappedFile mf(tj_path.string());

        arch = "qwen4exp";
        model_type = "gpt2";
        pre_type = "qwen4";
        add_bos = false;
        add_eos = false;

        // Read optional chat_template.jinja & config.json / generation_config.json
        std::error_code ec;
        ec.clear();
        if (fs::is_regular_file(root / "chat_template.jinja", ec)) {
            std::ifstream tf((root / "chat_template.jinja").string(), std::ios::binary);
            chat_template.assign((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        }
        ec.clear();
        if (fs::is_regular_file(root / "config.json", ec)) {
            const JsonVal cfg_j = parse_json_file((root / "config.json").string());
            const JsonVal& tc = cfg_j.find("text_config") ? *cfg_j.find("text_config") : cfg_j;
            if (const JsonVal* v = tc.find("bos_token_id"); v && v->is_int()) bos_id = static_cast<int32_t>(v->as_int());
            if (const JsonVal* v = tc.find("eos_token_id"); v && v->is_int()) eos_id = static_cast<int32_t>(v->as_int());
            if (const JsonVal* v = tc.find("pad_token_id"); v && v->is_int()) pad_id = static_cast<int32_t>(v->as_int());
        }
        ec.clear();
        if (fs::is_regular_file(root / "generation_config.json", ec)) {
            const JsonVal gc = parse_json_file((root / "generation_config.json").string());
            if (const JsonVal* ev = gc.find("eos_token_id")) {
                if (ev->is_arr() && !ev->arr.empty()) {
                    eos_id = static_cast<int32_t>(ev->arr[0].as_int(eos_id));
                    if (ev->arr.size() >= 2) eot_id = static_cast<int32_t>(ev->arr[1].as_int(eot_id));
                } else if (ev->is_int()) {
                    eos_id = static_cast<int32_t>(ev->as_int(eos_id));
                }
            }
        }

        // Stream-parse tokenizer.json top-level keys ("added_tokens" and "model")
        detail::JsonCursor cur{
            reinterpret_cast<const char*>(mf.data),
            reinterpret_cast<const char*>(mf.data + mf.size)
        };
        auto skip_any_value = [&](auto&& self) -> void {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json unexpected EOF");
            char c = *cur.p;
            if (c == '"') {
                (void)cur.parse_string();
            } else if (c == '{') {
                ++cur.p;
                cur.skip_ws();
                if (cur.p < cur.end && *cur.p == '}') { ++cur.p; return; }
                for (;;) {
                    (void)cur.parse_string();
                    cur.skip_ws();
                    if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json expected ':'");
                    ++cur.p;
                    self(self);
                    cur.skip_ws();
                    if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json unterminated object");
                    if (*cur.p == '}') { ++cur.p; return; }
                    if (*cur.p != ',') throw std::runtime_error("tokenizer.json expected ',' or '}'");
                    ++cur.p;
                }
            } else if (c == '[') {
                ++cur.p;
                cur.skip_ws();
                if (cur.p < cur.end && *cur.p == ']') { ++cur.p; return; }
                for (;;) {
                    self(self);
                    cur.skip_ws();
                    if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json unterminated array");
                    if (*cur.p == ']') { ++cur.p; return; }
                    if (*cur.p != ',') throw std::runtime_error("tokenizer.json expected ',' or ']'");
                    ++cur.p;
                }
            } else {
                const char* start = cur.p;
                while (cur.p < cur.end && *cur.p != ',' && *cur.p != '}' && *cur.p != ']' &&
                       *cur.p != ' ' && *cur.p != '\t' && *cur.p != '\r' && *cur.p != '\n') {
                    ++cur.p;
                }
                if (cur.p == start) throw std::runtime_error("tokenizer.json expected a value");
            }
        };

        auto parse_int64 = [&]() -> int64_t {
            cur.skip_ws();
            const char* s0 = cur.p;
            if (cur.p < cur.end && *cur.p == '-') ++cur.p;
            while (cur.p < cur.end && *cur.p >= '0' && *cur.p <= '9') ++cur.p;
            if (cur.p == s0) throw std::runtime_error("tokenizer.json expected integer");
            return std::strtoll(std::string(s0, static_cast<size_t>(cur.p - s0)).c_str(), nullptr, 10);
        };

        std::vector<std::pair<int32_t, std::string>> vocab_entries;
        std::vector<std::pair<int32_t, std::pair<std::string, bool>>> added_entries;
        std::vector<std::string> raw_merges;
        const bool strict = profile == HfProfile::qwen35_unicode_15_1;
        const bool inspect = profile != HfProfile::legacy;
        bool has_nfc = false, has_qwen35_split = false, has_bpe = false, hf_v1 = false;
        vocab_entries.reserve(250000);
        raw_merges.reserve(250000);

        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json expected root object");
        ++cur.p;
        cur.skip_ws();
        while (cur.p < cur.end && *cur.p != '}') {
            std::string key = cur.parse_string();
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json expected ':'");
            ++cur.p;
            cur.skip_ws();
            if (profile == HfProfile::automatic && key == "version") {
                hf_v1 = cur.parse_value().as_str() == "1.0";
            } else if (inspect && key == "normalizer") {
                const JsonVal val = cur.parse_value();
                has_nfc = strict ? val.obj.size() == 1 && hf_eq(val, "type", "NFC") : hf_has_nfc(val);
            } else if (inspect && key == "pre_tokenizer") {
                const JsonVal val = cur.parse_value();
                has_qwen35_split = strict ? qwen35_pre_tokenizer(val) : hf_has_number_split(val);
            } else if (key == "added_tokens") {
                JsonVal arr = cur.parse_value();
                if (strict && !arr.is_arr()) throw std::runtime_error("expected added_tokens array");

                if (arr.is_arr()) {
                    for (const auto& item : arr.arr) {
                        if (!item.is_obj()) {
                            if (strict) {
                                throw std::runtime_error("Qwen3.5 Unicode profile expects objects in added_tokens");
                            }
                            continue;
                        }
                        const JsonVal* idv = item.find("id");
                        const JsonVal* cv  = item.find("content");
                        const JsonVal* spv = item.find("special");
                        if (strict &&
                            (!cv || !cv->is_str() || cv->as_str().empty() ||
                             !idv || !idv->is_int() || idv->as_int() < 0 || idv->as_int() > INT32_MAX ||
                             !spv || !spv->is_bool() ||
                             !hf_false(item, "normalized") || !hf_false(item, "single_word") ||
                             !hf_false(item, "lstrip") || !hf_false(item, "rstrip") ||
                             std::any_of(cv->as_str().begin(), cv->as_str().end(), [](unsigned char c) { return c >= 0x80u; }))) {
                            throw std::runtime_error("unsupported added-token metadata for Qwen3.5 Unicode profile");
                        }
                        if (!idv || !cv) continue;
                        added_entries.emplace_back(
                            static_cast<int32_t>(idv->as_int()),
                            std::make_pair(cv->as_str(), spv ? spv->as_bool(true) : true)
                        );
                    }
                }
            } else if (key == "model") {
                if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json model not object");
                ++cur.p;
                cur.skip_ws();
                while (cur.p < cur.end && *cur.p != '}') {
                    std::string mkey = cur.parse_string();
                    cur.skip_ws();
                    if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json expected ':' in model");
                    ++cur.p;
                    cur.skip_ws();
                    if (inspect && mkey == "type") {
                        const auto model = cur.parse_value();
                        has_bpe = model.is_str() && model.as_str() == "BPE";
                    } else if (strict && (mkey == "dropout" || mkey == "unk_token" ||
                               mkey == "continuing_subword_prefix" || mkey == "end_of_word_suffix" ||
                               mkey == "fuse_unk" || mkey == "byte_fallback" || mkey == "ignore_merges")) {
                        const auto opt = cur.parse_value();
                        const bool supported = (mkey == "dropout" || mkey == "unk_token") ? opt.is_null() :
                            (mkey == "continuing_subword_prefix" || mkey == "end_of_word_suffix") ?
                            (opt.is_null() || (opt.is_str() && opt.as_str().empty())) :
                            (opt.is_bool() && !opt.as_bool());
                        if (!supported) throw std::runtime_error("unsupported BPE option for Qwen3.5 Unicode profile");
                    } else if (mkey == "vocab") {
                        if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json vocab not object");
                        ++cur.p;
                        cur.skip_ws();
                        while (cur.p < cur.end && *cur.p != '}') {
                            std::string piece = cur.parse_string();
                            cur.skip_ws();
                            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json expected ':' in vocab");
                            ++cur.p;
                            int32_t id = static_cast<int32_t>(parse_int64());
                            vocab_entries.emplace_back(id, std::move(piece));
                            cur.skip_ws();
                            if (cur.p < cur.end && *cur.p == ',') { ++cur.p; cur.skip_ws(); }
                        }
                        if (cur.p >= cur.end || *cur.p != '}') throw std::runtime_error("tokenizer.json unterminated vocab");
                        ++cur.p;
                    } else if (mkey == "merges") {
                        if (cur.p >= cur.end || *cur.p != '[') throw std::runtime_error("tokenizer.json merges not array");
                        ++cur.p;
                        cur.skip_ws();
                        while (cur.p < cur.end && *cur.p != ']') {
                            if (*cur.p == '"') {
                                raw_merges.push_back(cur.parse_string());
                            } else if (*cur.p == '[') {
                                ++cur.p;
                                std::string a = cur.parse_string();
                                cur.skip_ws();
                                if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                                std::string b = cur.parse_string();
                                cur.skip_ws();
                                if (cur.p < cur.end && *cur.p == ']') ++cur.p;
                                raw_merges.push_back(a + " " + b);
                            } else {
                                skip_any_value(skip_any_value);
                            }
                            cur.skip_ws();
                            if (cur.p < cur.end && *cur.p == ',') { ++cur.p; cur.skip_ws(); }
                        }
                        if (cur.p >= cur.end || *cur.p != ']') throw std::runtime_error("tokenizer.json unterminated merges");
                        ++cur.p;
                    } else {
                        skip_any_value(skip_any_value);
                    }
                    cur.skip_ws();
                    if (cur.p < cur.end && *cur.p == ',') { ++cur.p; cur.skip_ws(); }
                }
                if (cur.p >= cur.end || *cur.p != '}') throw std::runtime_error("tokenizer.json unterminated model");
                ++cur.p;
            } else {
                skip_any_value(skip_any_value);
            }
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') { ++cur.p; cur.skip_ws(); }
        }

        if (cur.p == cur.end) throw std::runtime_error("tokenizer.json unterminated root object");
        ++cur.p;
        cur.skip_ws();
        if (cur.p != cur.end) throw std::runtime_error("tokenizer.json trailing data");
        if (vocab_entries.empty()) throw std::runtime_error("tokenizer.json empty vocab in " + tj_path.string());

        int32_t max_id = -1;
        const bool unicode_recipe = has_nfc && has_qwen35_split && has_bpe;
        if (strict && !unicode_recipe) {
            throw std::runtime_error("unsupported tokenizer.json recipe for Qwen3.5 Unicode profile");
        }
        for (const auto& [id, _] : vocab_entries) if (id > max_id) max_id = id;
        for (const auto& [id, _] : added_entries) if (id > max_id) max_id = id;
        if (max_id < 0) throw std::runtime_error("tokenizer.json empty vocab in " + tj_path.string());

        const size_t nv = static_cast<size_t>(max_id) + 1u;
        tokens.assign(nv, "");
        token_types.assign(nv, TOK_TYPE_UNUSED);
        for (auto& [id, piece] : vocab_entries) {
            if (id >= 0) {
                tokens[static_cast<size_t>(id)] = std::move(piece);
                token_types[static_cast<size_t>(id)] = TOK_TYPE_NORMAL;
            }
        }
        bool has_im_end = false;
        for (auto& [id, info] : added_entries) {
            if (id >= 0) {
                if (info.first == "<|im_end|>") {
                    eos_id = id;
                    has_im_end = info.second;
                }
                if (info.first == "<|endoftext|>") {
                    if (eot_id < 0) eot_id = id;
                    if (bos_id < 0) bos_id = id;
                }
                tokens[static_cast<size_t>(id)] = std::move(info.first);
                token_types[static_cast<size_t>(id)] = info.second ? TOK_TYPE_CONTROL : TOK_TYPE_USER_DEFINED;
            }
        }
        // Keep unversioned legacy BPE fragments on their old path unless they
        // identify Qwen chat. Qwen4 also has the Split, but no NFC normalizer.
        if (unicode_recipe && (strict || hf_v1 || has_im_end)) {
            qwen35_unicode_ = true;
            pre_type = "qwen35_unicode_15_1";  // included in the prefix checkpoint tokenizer digest
        }
        if (eot_id < 0) eot_id = eos_id;
        finalize_tables(raw_merges);
    }

    void finalize_tables(const std::vector<std::string>& raw_merges) {

        // Build token_to_id_, decoded_pieces_, byte_to_id_, and special token buckets
        token_to_id_.reserve(tokens.size() * 2u);
        decoded_pieces_.resize(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int32_t id = static_cast<int32_t>(i);
            const std::string& t = tokens[i];
            const int32_t tt = (i < token_types.size()) ? token_types[i] : TOK_TYPE_NORMAL;
            if (tt != TOK_TYPE_UNUSED) {
                token_to_id_.emplace(t, id);
            }
            if (tt == TOK_TYPE_CONTROL || tt == TOK_TYPE_USER_DEFINED) {
                if (!t.empty()) {
                    special_by_first_[static_cast<uint8_t>(t[0])].push_back(SpecialTok{t, id});
                    ++special_count_;
                }
                decoded_pieces_[i] = t;
            } else if (tt == TOK_TYPE_UNUSED) {
                decoded_pieces_[i].clear();
            } else if (tt == TOK_TYPE_BYTE) {
                int b = parse_hex_byte_token(t);
                if (b >= 0) {
                    byte_to_id_[static_cast<size_t>(b)] = id;
                    decoded_pieces_[i] = std::string(1, static_cast<char>(b));
                }
            } else {
                decoded_pieces_[i] = (model_type == "gpt2") ? decode_gpt2_piece(t) : decode_spm_piece(t);
            }
        }

        if (model_type == "gpt2") {
            for (int b = 0; b < 256; ++b) {
                auto it = token_to_id_.find(byte_to_utf8_[static_cast<size_t>(b)]);
                if (it != token_to_id_.end()) {
                    byte_to_id_[static_cast<size_t>(b)] = it->second;
                }
            }
        } else {
            // Ensure <0xXX> byte fallback is mapped even if token_type array was omitted
            for (int b = 0; b < 256; ++b) {
                if (byte_to_id_[static_cast<size_t>(b)] >= 0) continue;
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                auto it = token_to_id_.find(buf);
                if (it != token_to_id_.end()) byte_to_id_[static_cast<size_t>(b)] = it->second;
            }
        }

        // Sort each special-token first-byte bucket by descending length (longest-match-first)
        for (auto& bucket : special_by_first_) {
            if (bucket.size() > 1) {
                std::sort(bucket.begin(), bucket.end(), [](const SpecialTok& a, const SpecialTok& b) {
                    if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                    return a.id < b.id;
                });
            }
        }

        // Build integer-pair BPE merge map
        if (!raw_merges.empty()) {
            merges_.reserve(raw_merges.size() * 2u);
            for (size_t r = 0; r < raw_merges.size(); ++r) {
                const std::string& m = raw_merges[r];
                size_t sp = m.find(' ');
                if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) continue;
                std::string left = m.substr(0, sp);
                std::string right = m.substr(sp + 1);
                auto it_l = token_to_id_.find(left);
                auto it_r = token_to_id_.find(right);
                if (it_l == token_to_id_.end() || it_r == token_to_id_.end()) continue;
                auto it_m = token_to_id_.find(left + right);
                if (it_m == token_to_id_.end()) continue;
                uint64_t key = pair_key(it_l->second, it_r->second);
                merges_.emplace(key, MergeEntry{static_cast<uint32_t>(r), it_m->second});
            }
        }
    }

    static std::string base64_decode_sv(std::string_view b64) {
        static constexpr int8_t kDec[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::string out;
        out.reserve((b64.size() * 3u) / 4u);
        uint32_t val = 0;
        int valb = -8;
        const size_t digits = b64.find_last_not_of('=') + 1;
        if (!digits || digits % 4 == 1 || b64.size() - digits > 2 ||
            (digits != b64.size() && b64.size() % 4 != 0)) {
            throw std::runtime_error("load_tiktoken_model: invalid base64 length");
        }
        for (unsigned char c : b64.substr(0, digits)) {
            const int8_t d = kDec[c];
            if (d < 0) throw std::runtime_error("load_tiktoken_model: invalid base64 digit");
            val = (val << 6) + static_cast<uint32_t>(d);
            valb += 6;
            if (valb >= 0) {
                out.push_back(static_cast<char>((val >> valb) & 0xFFu));
                valb -= 8;
            }
        }
        return out;
    }

    // Zero-dependency native tiktoken.model + tokenizer_config.json loader (Qwen4 / OpenAI tiktoken BPE).
    void load_tiktoken_model(const std::string& dir_path) {
        namespace fs = std::filesystem;
        const fs::path root(dir_path);
        const fs::path tk_path = root / "tiktoken.model";
        MappedFile mf(tk_path.string());

        arch = "qwen4exp";
        model_name = root.filename().string();
        model_type = "gpt2";
        pre_type = "qwen4";
        add_bos = false;
        add_eos = false;
        tiktoken_mode_ = true;

        std::error_code ec;
        ec.clear();
        if (fs::is_regular_file(root / "chat_template.jinja", ec)) {
            std::ifstream tf((root / "chat_template.jinja").string(), std::ios::binary);
            chat_template.assign((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        }

        // IDs address dense string tables. Bound allocation even when config.json is missing or corrupt.
        constexpr int32_t max_vocab_size = 1 << 20;
        int32_t target_vocab_size = 0;
        auto checked_id = [&](int64_t id) -> int32_t {
            const int32_t limit = target_vocab_size ? target_vocab_size : max_vocab_size;
            if (id < 0 || id >= limit) throw std::runtime_error("load_tiktoken_model: ID outside vocabulary");
            return static_cast<int32_t>(id);
        };
        auto parse_id = [&](std::string_view field) {
            int32_t id;
            const char* end = field.data() + field.size();
            const auto parsed = std::from_chars(field.data(), end, id);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                throw std::runtime_error("load_tiktoken_model: invalid token ID");
            }
            return checked_id(id);
        };
        ec.clear();
        if (fs::is_regular_file(root / "config.json", ec)) {
            const JsonVal cfg_j = parse_json_file((root / "config.json").string());
            const JsonVal& tc = cfg_j.find("text_config") ? *cfg_j.find("text_config") : cfg_j;
            if (const JsonVal* v = tc.find("vocab_size"); v) {
                if (!v->is_int() || v->as_int() <= 0 || v->as_int() > max_vocab_size) {
                    throw std::runtime_error("load_tiktoken_model: unsupported vocabulary size");
                }
                target_vocab_size = static_cast<int32_t>(v->as_int());
            }
            if (const JsonVal* v = tc.find("bos_token_id"); v && v->is_int()) bos_id = (v->as_int() == -1) ? -1 : checked_id(v->as_int());
            if (const JsonVal* v = tc.find("eos_token_id"); v && v->is_int()) eos_id = (v->as_int() == -1) ? -1 : checked_id(v->as_int());
            if (const JsonVal* v = tc.find("pad_token_id"); v && v->is_int()) pad_id = (v->as_int() == -1) ? -1 : checked_id(v->as_int());
        }
        ec.clear();
        if (fs::is_regular_file(root / "generation_config.json", ec)) {
            const JsonVal gc = parse_json_file((root / "generation_config.json").string());
            if (const JsonVal* ev = gc.find("eos_token_id")) {
                if (ev->is_arr() && !ev->arr.empty()) {
                    auto generation_id = [&](const JsonVal& v) {
                        if (!v.is_int()) throw std::runtime_error("load_tiktoken_model: invalid generation token ID");
                        return checked_id(v.i);
                    };
                    eos_id = generation_id(ev->arr[0]);
                    if (ev->arr.size() >= 2) eot_id = generation_id(ev->arr[1]);
                } else if (ev->is_int()) {
                    eos_id = checked_id(ev->as_int());
                }
            }
        }

        // Parse <base64_bytes> <rank> lines from tiktoken.model
        std::vector<std::pair<int32_t, std::string>> entries;
        entries.reserve(250000);
        int32_t max_rank = -1;
        const char* p = reinterpret_cast<const char*>(mf.data);
        const char* end = p + mf.size;
        while (p < end) {
            const char* line_end = p;
            while (line_end < end && *line_end != '\n') ++line_end;
            const char* trim_end = line_end;
            while (trim_end > p && (trim_end[-1] == '\r' || trim_end[-1] == ' ' || trim_end[-1] == '\t')) --trim_end;
            if (trim_end > p) {
                const char* sp = p;
                while (sp < trim_end && *sp != ' ' && *sp != '\t') ++sp;
                if (sp == p || sp == trim_end) throw std::runtime_error("load_tiktoken_model: malformed entry");
                const std::string_view b64(p, static_cast<size_t>(sp - p));
                while (sp < trim_end && (*sp == ' ' || *sp == '\t')) ++sp;
                const int32_t rank = parse_id({sp, static_cast<size_t>(trim_end - sp)});
                max_rank = std::max(max_rank, rank);
                entries.emplace_back(rank, base64_decode_sv(b64));
            }
            p = (line_end < end) ? (line_end + 1) : end;
        }
        if (entries.empty() || max_rank < 0) {
            throw std::runtime_error("load_tiktoken_model: empty tiktoken.model in " + dir_path);
        }

        const int32_t num_base = max_rank + 1;
        int32_t final_vocab = std::max(target_vocab_size, num_base);

        // Parse special tokens from tokenizer_config.json added_tokens_decoder
        std::unordered_map<int32_t, std::string> added_specials;
        ec.clear();
        if (fs::is_regular_file(root / "tokenizer_config.json", ec)) {
            const JsonVal tcj = parse_json_file((root / "tokenizer_config.json").string());
            if (const JsonVal* atd = tcj.find("added_tokens_decoder"); atd && atd->is_obj()) {
                for (const auto& [id_str, info] : atd->obj) {
                    const int32_t tid = parse_id(id_str);
                    if (tid + 1 > final_vocab) final_vocab = tid + 1;
                    if (info.is_obj()) {
                        if (const JsonVal* c = info.find("content"); c && c->is_str()) {
                            if (!added_specials.emplace(tid, c->as_str()).second) {
                                throw std::runtime_error("load_tiktoken_model: duplicate special ID");
                            }
                            if (c->as_str() == "<|im_end|>") eos_id = tid;
                            if (c->as_str() == "<|endoftext|>") {
                                eot_id = tid;
                                if (pad_id < 0) pad_id = tid;
                            }
                        }
                    }
                }
            }
        }

        tokens.assign(static_cast<size_t>(final_vocab), std::string{});
        token_types.assign(static_cast<size_t>(final_vocab), TOK_TYPE_UNUSED);
        decoded_pieces_.assign(static_cast<size_t>(final_vocab), std::string{});
        token_to_id_.reserve(static_cast<size_t>(final_vocab) * 2u);
        tiktoken_bytes_to_id_.reserve(entries.size() * 2u);

        // Populate base BPE tokens (0..num_base-1)
        for (auto& [rank, raw] : entries) {
            const size_t idx = static_cast<size_t>(rank);
            if (token_types[idx] != TOK_TYPE_UNUSED || added_specials.count(rank)) {
                throw std::runtime_error("load_tiktoken_model: conflicting token rank");
            }
            // GPT-2 surface form for tokens[rank] compatibility
            std::string surf;
            surf.reserve(raw.size() * 2u);
            for (unsigned char b : raw) surf += byte_to_utf8_[b];
            tokens[idx] = std::move(surf);
            token_types[idx] = TOK_TYPE_NORMAL;
            decoded_pieces_[idx] = raw;
            token_to_id_.emplace(tokens[idx], rank);
            if (raw.size() == 1u) {
                byte_to_id_[static_cast<uint8_t>(raw[0])] = rank;
            }
            if (!tiktoken_bytes_to_id_.emplace(std::move(raw), rank).second) {
                throw std::runtime_error("load_tiktoken_model: duplicate token bytes");
            }
        }

        if (std::find(byte_to_id_.begin(), byte_to_id_.end(), -1) != byte_to_id_.end()) {
            throw std::runtime_error("load_tiktoken_model: incomplete single-byte vocabulary");
        }
        if (bos_id >= final_vocab || eos_id >= final_vocab || eot_id >= final_vocab || pad_id >= final_vocab) {
            throw std::runtime_error("load_tiktoken_model: special token ID outside vocabulary");
        }

        // Fill special and reserved slots, including holes in the base ranks.
        for (int32_t tid = 0; tid < final_vocab; ++tid) {
            const size_t idx = static_cast<size_t>(tid);
            if (token_types[idx] == TOK_TYPE_NORMAL) continue;
            auto it = added_specials.find(tid);
            if (it != added_specials.end()) {
                tokens[idx] = it->second;
                token_types[idx] = TOK_TYPE_CONTROL;
                decoded_pieces_[idx] = it->second;
                token_to_id_.emplace(it->second, tid);
                if (!it->second.empty()) {
                    special_by_first_[static_cast<uint8_t>(it->second[0])].push_back(SpecialTok{it->second, tid});
                    ++special_count_;
                }
            } else {
                tokens[idx] = "<|reserved_token_" + std::to_string(tid) + "|>";
                token_types[idx] = TOK_TYPE_UNUSED;
                decoded_pieces_[idx].clear();
            }
        }

        for (auto& bucket : special_by_first_) {
            if (bucket.size() > 1) {
                std::sort(bucket.begin(), bucket.end(), [](const SpecialTok& a, const SpecialTok& b) {
                    if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                    return a.id < b.id;
                });
            }
        }
    }
};

} // namespace b70
