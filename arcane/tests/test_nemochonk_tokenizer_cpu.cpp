// Pure-CPU tests for tekken-num3 (and tekken) pre-tokenization, pixtral's LLAMA3 mapping, ignore_merges,
// BOS/EOS, edge-case encoding, and NemoChonk (official mistral_common v15) chat formatting in
// arcane/include/loaders/tokenizer.hpp.
// No SYCL / GPU required; only public GGUFTokenizer interfaces are used.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void append_raw(std::vector<uint8_t>& b, std::string_view s) {
    b.insert(b.end(), s.begin(), s.end());
}
void append_str(std::vector<uint8_t>& b, std::string_view s) {
    append_u64(b, s.size());
    append_raw(b, s);
}

std::string utf8_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

// GPT-2 bytes_to_unicode: encode raw UTF-8 bytes into vocab token strings.
std::string g2_piece(std::string_view raw) {
    static std::array<int, 256> byte_to_cp = [] {
        std::array<int, 256> m{};
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
        int next_cp = 256;
        for (int b = 0; b < 256; ++b) m[static_cast<size_t>(b)] = direct[static_cast<size_t>(b)] ? b : next_cp++;
        return m;
    }();
    std::string out;
    for (unsigned char c : raw) out += utf8_cp(static_cast<uint32_t>(byte_to_cp[c]));
    return out;
}

// Minimal GGUF v3 metadata writer matching GGUFTokenizer::load_from_gguf's reader.
class TempGguf {
public:
    std::string path;

    TempGguf(const std::string& arch, const std::string& pre,
             const std::vector<std::string>& extra_normal_spans,
             const std::vector<std::pair<std::string, std::string>>& merges_raw = {}) {
        static std::atomic<int> counter{0};
        const auto tick = static_cast<long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path = (std::filesystem::temp_directory_path() /
                ("nemochonk_tok_test_" + std::to_string(tick) + "_" +
                 std::to_string(counter.fetch_add(1)) + ".gguf")).string();

        std::vector<std::string> tokens;
        std::vector<uint32_t> ttypes;
        std::unordered_set<std::string> seen;
        auto add_tok = [&](std::string stored, uint32_t tt) {
            if (seen.insert(stored).second) {
                tokens.push_back(std::move(stored));
                ttypes.push_back(tt);
            }
        };
        // Exact NemoChonk leading special IDs 0..37 (so framing ID checks match the real GGUF):
        // <s>=1, </s>=2, [INST]=3, [/INST]=4, [SYSTEM_PROMPT]=17, [/SYSTEM_PROMPT]=18,
        // [THINK]=34, [/THINK]=35, [MODEL_SETTINGS]=36, [/MODEL_SETTINGS]=37.
        static const char* const kSpecials0_37[38] = {
            "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]",
            "[IMG_END]", "[PREFIX]", "[MIDDLE]", "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[TOOL_CONTENT]", "<SPECIAL_20>", "<SPECIAL_21>", "<SPECIAL_22>", "<SPECIAL_23>",
            "[AUDIO]", "[BEGIN_AUDIO]", "<SPECIAL_26>", "<SPECIAL_27>", "<SPECIAL_28>", "<SPECIAL_29>",
            "<SPECIAL_30>", "<SPECIAL_31>", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
        };
        for (const char* s : kSpecials0_37) add_tok(s, 3);

        for (int b = 0; b < 256; ++b) {
            add_tok(g2_piece(std::string(1, static_cast<char>(b))), 1);
        }
        for (const auto& span : extra_normal_spans) {
            add_tok(g2_piece(span), 1);
        }
        // Extra normal tokens for the ignore_merges fallback/merge test.
        add_tok(g2_piece("ab"), 1);
        add_tok(g2_piece("cd"), 1);

        std::vector<std::string> merges;
        for (const auto& [l, r] : merges_raw) {
            merges.push_back(g2_piece(l) + " " + g2_piece(r));
        }

        std::vector<uint8_t> buf;
        append_raw(buf, "GGUF");
        append_u32(buf, 3);
        append_u64(buf, 0);  // n_tensors (load_from_gguf stops after metadata KVs)
        append_u64(buf, 11); // n_kv

        auto kv_str = [&](const char* k, const std::string& v) {
            append_str(buf, k); append_u32(buf, 8); append_str(buf, v);
        };
        auto kv_u32 = [&](const char* k, uint32_t v) {
            append_str(buf, k); append_u32(buf, 4); append_u32(buf, v);
        };
        auto kv_u8 = [&](const char* k, uint8_t v) {
            append_str(buf, k); append_u32(buf, 7); buf.push_back(v);
        };
        auto kv_str_arr = [&](const char* k, const std::vector<std::string>& arr) {
            append_str(buf, k); append_u32(buf, 9); append_u32(buf, 8); append_u64(buf, arr.size());
            for (const auto& s : arr) append_str(buf, s);
        };

        kv_str("general.architecture", arch);
        kv_str("tokenizer.ggml.model", "gpt2");
        kv_str("tokenizer.ggml.pre", pre);
        kv_str_arr("tokenizer.ggml.tokens", tokens);
        kv_str_arr("tokenizer.ggml.merges", merges);
        append_str(buf, "tokenizer.ggml.token_type");
        append_u32(buf, 9); append_u32(buf, 4); append_u64(buf, ttypes.size());
        for (uint32_t t : ttypes) append_u32(buf, t);
        kv_u32("tokenizer.ggml.bos_token_id", 1);
        kv_u32("tokenizer.ggml.eos_token_id", 2);
        kv_u32("tokenizer.ggml.unknown_token_id", 0);
        kv_u8("tokenizer.ggml.add_bos_token", 1);
        kv_u8("tokenizer.ggml.add_eos_token", 0);

        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        f.close();
    }

    ~TempGguf() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    TempGguf(const TempGguf&) = delete;
    TempGguf& operator=(const TempGguf&) = delete;
};

std::vector<std::string> pieces_of(const b70::GGUFTokenizer& tok, const std::vector<int32_t>& ids) {
    std::vector<std::string> out;
    out.reserve(ids.size());
    for (int32_t id : ids) out.push_back(tok.piece_bytes(id));
    return out;
}

std::string show_vec(const std::vector<std::string>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += "'" + v[i] + "'";
    }
    return s + "]";
}

void expect_spans(const b70::GGUFTokenizer& tok, const std::string& text,
                  const std::vector<std::string>& expected, const std::string& label) {
    const auto ids = tok.encode(text, false, false);
    const auto got = pieces_of(tok, ids);
    check(got == expected, label + " spans expected=" + show_vec(expected) + " got=" + show_vec(got));
    check(tok.decode(ids) == text, label + " round-trip decode(encode(x)) == x");
}

std::vector<int32_t> concat_ids(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

std::vector<int32_t> control_ids_of(const b70::GGUFTokenizer& tok, const std::vector<int32_t>& ids) {
    std::vector<int32_t> out;
    for (int32_t id : ids) {
        if (tok.token_type(id) == b70::GGUFTokenizer::TOK_TYPE_CONTROL) out.push_back(id);
    }
    return out;
}

// mode: "" = format_chat/encode_chat(false), "think" = format_chat/encode_chat(true), else effort level.
void expect_chat(const b70::GGUFTokenizer& tok, const std::vector<b70::ChatMessage>& msgs,
                 const std::string& mode, const std::string& expected_text,
                 const std::vector<int32_t>& expected_special_ids, const std::string& label,
                 bool parse_equiv = true) {
    std::vector<int32_t> stops;
    std::string fmt;
    std::vector<int32_t> ids;
    if (mode.empty()) {
        fmt = tok.format_chat(msgs, false, &stops);
        ids = tok.encode_chat(msgs, false, &stops);
    } else if (mode == "think") {
        fmt = tok.format_chat(msgs, true, &stops);
        ids = tok.encode_chat(msgs, true, &stops);
    } else {
        fmt = tok.format_chat_effort(msgs, mode, &stops);
        ids = tok.encode_chat_effort(msgs, mode, &stops);
    }
    check(fmt == expected_text, label + " format expected='" + expected_text + "' got='" + fmt + "'");
    check(tok.decode(ids) == expected_text, label + " decode(encode_chat) == expected prompt string");
    check(control_ids_of(tok, ids) == expected_special_ids, label + " exact special framing ID sequence");
    if (parse_equiv)
        check(ids == tok.encode(expected_text, false, true), label + " ids == encode(rendered, parse_special=true)");
    check(stops == std::vector<int32_t>{2}, label + " default stop ids == {2}");
}

template <typename F>
bool throws_invalid_arg(F&& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) {}
    return false;
}

}  // namespace

int main() {
    // Build a synthetic vocab containing all expected whole spans so ignore_merges emits one token per span.
    std::vector<std::string> spans_to_add = {
        "abc", "def", "１", "２３４", "５６７",
        "Hello", " World", "HELLO", " WORLD", "XMLHttp", "Request", "i", "Phone", "IPhone",
        "École", " CAFÉ", " déjà", " vu", "ǅungla", " ǄUNGLA", "中文测试", " カタカナ",
        "don", "'t", " it", "'s", "foo", "/bar", "/", " baz", "//",
        " ", " !?!...", " \n\r\n", " /", " \n", "a", "b", "c", "d", "abcd",
        "Hello!", "Be concise.", "\n\n", "Hi", "Reply", "Second", "First"
    };
    for (int n = 0; n < 1000; ++n) {
        const std::string s = std::to_string(n);
        spans_to_add.push_back(s);
        if (n < 100) {
            std::string p = s;
            while (p.size() < 3) p.insert(p.begin(), '0');
            spans_to_add.push_back(p);
        }
    }

    TempGguf g_tek3("nemochonk", "tekken-num3", spans_to_add, {{"a", "b"}, {"c", "d"}});
    auto tek3 = b70::GGUFTokenizer::from_gguf(g_tek3.path);

    check(tek3.arch == "nemochonk" && tek3.is_nemochonk_arch(), "is_nemochonk_arch true for nemochonk");
    check(tek3.is_tekken_pre() && tek3.pre_type == "tekken-num3", "is_tekken_pre for tekken-num3");
    check(tek3.model_type == "gpt2", "tekken GGUF uses gpt2 byte-BPE model type");
    check(tek3.bos_id == 1 && tek3.eos_id == 2, "synthetic bos=1 eos=2 loaded");
    check(tek3.add_bos && !tek3.add_eos, "add_bos=true add_eos=false loaded");

    // 1. Right-aligned 3-digit grouping (exact prompt examples + extras).
    expect_spans(tek3, "1234567", {"1", "234", "567"}, "digits 1234567");
    expect_spans(tek3, "1234", {"1", "234"}, "digits 1234");
    expect_spans(tek3, "123", {"123"}, "digits 123");
    expect_spans(tek3, "12", {"12"}, "digits 12");
    expect_spans(tek3, "123456", {"123", "456"}, "digits 123456");
    expect_spans(tek3, "1", {"1"}, "digits 1");
    expect_spans(tek3, "123456789012", {"123", "456", "789", "012"}, "digits 123456789012 (mod 0)");
    expect_spans(tek3, "１２３４５６７", {"１", "２３４", "５６７"}, "fullwidth digits right-aligned");
    expect_spans(tek3, "abc1234567def", {"abc", "1", "234", "567", "def"}, "letters+digits+letters");

    // 2. tekken_words case/accent/prefix/punct/whitespace splitting (reference-verified).
    expect_spans(tek3, "Hello World", {"Hello", " World"}, "Hello World");
    expect_spans(tek3, "HELLO World", {"HELLO", " World"}, "HELLO World");
    expect_spans(tek3, "HELLO WORLD", {"HELLO", " WORLD"}, "HELLO WORLD");
    expect_spans(tek3, "XMLHttpRequest", {"XMLHttp", "Request"}, "XMLHttpRequest");
    expect_spans(tek3, "iPhone", {"i", "Phone"}, "iPhone");
    expect_spans(tek3, "IPhone", {"IPhone"}, "IPhone");
    expect_spans(tek3, "École CAFÉ déjà vu", {"École", " CAFÉ", " déjà", " vu"}, "accented case words");
    expect_spans(tek3, "ǅungla ǄUNGLA", {"ǅungla", " ǄUNGLA"}, "titlecase Lt upper/lower behavior");
    expect_spans(tek3, "中文测试 カタカナ", {"中文测试", " カタカナ"}, "Lo script words");
    expect_spans(tek3, "don't it's", {"don", "'t", " it", "'s"}, "apostrophe is a word prefix");
    expect_spans(tek3, "foo/bar/ baz//", {"foo", "/bar", "/", " baz", "//"}, "slash prefix and punct");
    expect_spans(tek3, "  !?!... \n\r\n  / \n", {" ", " !?!...", " \n\r\n", " ", " /", " \n"}, "punct + crlf + spaces");

    // 3. ignore_merges: whole-span token hit bypasses BPE merges; missing whole-span falls back to BPE.
    {
        const auto id_abcd = tek3.token_id("abcd");
        const auto ids3 = tek3.encode("abcd", false, false);
        check(ids3 == std::vector<int32_t>{id_abcd}, "tekken-num3 ignore_merges returns whole-span vocab token");
        const auto id_ab = tek3.token_id("ab");
        const auto id_cd = tek3.token_id("cd");
        const auto ids_fb = tek3.encode("abce", false, false);
        const auto id_c = tek3.token_id("c");
        const auto id_e = tek3.token_id("e");
        check(ids_fb == std::vector<int32_t>({id_ab, id_c, id_e}),
              "tekken-num3 ignore_merges falls back to BPE for span not in vocab");

        TempGguf g_q2("qwen2", "qwen2", spans_to_add, {{"a", "b"}, {"c", "d"}});
        auto q2 = b70::GGUFTokenizer::from_gguf(g_q2.path);
        check(!q2.is_tekken_pre() && !q2.is_nemochonk_arch(), "qwen2 is neither tekken nor nemochonk");
        check(q2.encode("abcd", false, false) == std::vector<int32_t>({id_ab, id_cd}),
              "non-tekken pre qwen2 applies BPE merges (control for ignore_merges test)");
        // tekken-num3 digits also ignore merges: "123" is in vocab so "123" stays 1 token even with digit merges.
        check(tek3.encode("123", false, false) == std::vector<int32_t>({tek3.token_id("123")}),
              "tekken-num3 ignore_merges keeps '123' span whole");
    }

    // 4. tekken stays TEKKEN; pixtral is NOT tekken (maps to llama.cpp LLAMA3: 3-digit spans, BPE merges on).
    {
        TempGguf g_tk("testarch", "tekken", spans_to_add, {});
        auto t = b70::GGUFTokenizer::from_gguf(g_tk.path);
        check(t.is_tekken_pre() && !t.is_nemochonk_arch(), "is_tekken_pre tekken");
        expect_spans(t, "1234", {"1", "2", "3", "4"}, "tekken 1-digit split");
        expect_spans(t, "Hello World", {"Hello", " World"}, "tekken words");
        check(t.add_bos, "add_bos true for tekken");
    }
    {
        TempGguf g_px("testarch", "pixtral", {"12", "123", "45", "456"},
                      {{"1", "2"}, {"12", "3"}, {"4", "5"}, {"45", "6"}});
        auto t = b70::GGUFTokenizer::from_gguf(g_px.path);
        check(!t.is_tekken_pre() && t.pre_type == "pixtral", "is_tekken_pre(pixtral) == false");
        check(!t.is_nemochonk_arch() && t.native_text_chat_family() == nullptr,
              "pixtral non-nemochonk arch has no native chat family");
        expect_spans(t, "1234567", {"123", "456", "7"}, "pixtral llama3 left-to-right 3-digit split");
        expect_spans(t, "123456", {"123", "456"}, "pixtral merges apply inside digit spans only");
        check(t.add_bos, "add_bos loaded from GGUF for pixtral");
    }

    // 4b. tekken-num3 digit-merge behavior: whole-span hits bypass merges; missing spans run BPE inside spans only.
    {
        TempGguf g_dm("nemochonk", "tekken-num3", {"12", "123"}, {{"1", "2"}, {"12", "3"}});
        auto dm = b70::GGUFTokenizer::from_gguf(g_dm.path);
        check(dm.encode("123", false, false) == std::vector<int32_t>{dm.token_id("123")},
              "digit-merge: whole-span hit '123' bypasses digit merges");
        expect_spans(dm, "124", {"12", "4"}, "digit-merge: missing whole-span '124' merges '1'+'2' inside span");
        expect_spans(dm, "1234", {"1", "2", "3", "4"}, "digit-merge: merges never cross right-aligned span boundary");
    }

    // 4c. Long digit runs: exact grouping and linear-time span emission (10,000 digits).
    {
        std::string digits;
        digits.reserve(10001);
        uint64_t st = 123456789ULL;
        for (size_t k = 0; k < 10001; ++k) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            // Leading digit non-zero so 1-2 digit lead groups have no leading zero (all such groups in vocab).
            digits.push_back(static_cast<char>(k == 0 ? '1' + ((st >> 32) % 9) : '0' + ((st >> 32) % 10)));
        }
        TempGguf g_tk1("testarch", "tekken", spans_to_add, {});
        auto tk1 = b70::GGUFTokenizer::from_gguf(g_tk1.path);

        const auto t0 = std::chrono::steady_clock::now();
        for (const size_t len : {size_t{9999}, size_t{10000}, size_t{10001}}) {
            const std::string_view run(digits.data(), len);
            std::vector<std::string> want3;
            for (size_t p = len; p > 0; ) {
                const size_t take = p >= 3 ? 3 : p;
                want3.push_back(std::string(run.substr(p - take, take)));
                p -= take;
            }
            std::reverse(want3.begin(), want3.end());
            const auto ids3 = tek3.encode(run, false, false);
            check(pieces_of(tek3, ids3) == want3 && tek3.decode(ids3) == run,
                  "long num3 digit run len=" + std::to_string(len) + " right-aligned 3-digit groups");

            std::vector<std::string> want1(len, std::string(1, '0'));
            for (size_t p = 0; p < len; ++p) want1[p][0] = run[p];
            const auto ids1 = tk1.encode(run, false, false);
            check(pieces_of(tk1, ids1) == want1 && tk1.decode(ids1) == run,
                  "long tekken !num3 digit run len=" + std::to_string(len) + " 1-digit spans");
        }
        const double secs = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        check(secs < 5.0, "long digit-run tokenization completes promptly (linear span loop), secs=" +
                          std::to_string(secs));
    }

    // 5. BOS/EOS and parse_special behavior on synthetic tokenizer.
    {
        const auto plain = tek3.encode("Hello", false, false);
        const auto with_special = tek3.encode("Hello", true, false);
        check(with_special == concat_ids({1}, plain), "add_special=true prepends bos_id=1 and no EOS when add_eos=false");
        check(plain.empty() || plain[0] != 1 || tek3.piece_bytes(plain[0]) != "<s>", "add_special=false omits BOS");
        check(tek3.encode("<s>[INST]", false, true) == std::vector<int32_t>({1, 3}), "parse_special=true maps <s>,[INST]");
        const auto literal = tek3.encode("<s>[INST]", false, false);
        check(literal != std::vector<int32_t>({1, 3}) && tek3.decode(literal) == "<s>[INST]",
              "parse_special=false treats special strings as literal text");
    }

    // 5b. Empty string, malformed UTF-8, and invalid token IDs.
    {
        check(tek3.encode("", false, false).empty(), "empty string encode(add_special=false) is empty");
        check(tek3.encode("", true, false) == std::vector<int32_t>{1}, "empty string encode(add_special=true) == {bos=1}");
        check(tek3.decode({}).empty(), "decode(empty ids) == empty string");

        const int32_t b_ff = tek3.token_id(g2_piece(std::string(1, static_cast<char>(0xFF))));
        const int32_t b_c3 = tek3.token_id(g2_piece(std::string(1, static_cast<char>(0xC3))));
        const int32_t b_a9 = tek3.token_id(g2_piece(std::string(1, static_cast<char>(0xA9))));
        check(b_ff >= 38 && b_c3 >= 38 && b_a9 >= 38, "raw byte tokens 0xFF/0xC3/0xA9 present");
        check(tek3.decode({b_ff}) == "\xEF\xBF\xBD", "lone 0xFF byte token decodes to U+FFFD");
        check(tek3.decode({b_c3, b_a9}) == "\xC3\xA9", "UTF-8 char split across two byte tokens decodes to é");

        const std::vector<std::string> bad_utf8 = {
            std::string("\xFF", 1),
            std::string("\xC0\xAF", 2),              // overlong '/'
            std::string("\xE2\x82", 2),              // truncated 3-byte
            std::string("\xF0\x9F\x92", 3),          // truncated 4-byte
            std::string("\x80\x81\x82", 3),          // stray continuation bytes
            std::string("\xED\xA0\x80", 3),          // surrogate U+D800
            std::string("ab\xE2\x28\xA1z", 6)        // bad continuation inside ASCII
        };
        for (size_t i = 0; i < bad_utf8.size(); ++i) {
            const auto a = tek3.encode(bad_utf8[i], false, false);
            const auto b = tek3.encode(bad_utf8[i], false, false);
            bool in_range = !a.empty();
            for (int32_t id : a) if (id < 0 || id >= tek3.vocab_size()) in_range = false;
            check(in_range && a == b, "malformed UTF-8 case " + std::to_string(i) + " deterministic in-vocab IDs");
            check(!tek3.decode(a).empty(), "malformed UTF-8 case " + std::to_string(i) + " decodes without crash");
        }

        check(tek3.piece_bytes(-1).empty() && tek3.piece_bytes(tek3.vocab_size()).empty() &&
              tek3.piece_bytes(INT32_MAX).empty(), "piece_bytes on invalid token IDs returns empty");
        check(tek3.token_type(-1) == b70::GGUFTokenizer::TOK_TYPE_UNKNOWN &&
              tek3.token_type(tek3.vocab_size()) == b70::GGUFTokenizer::TOK_TYPE_UNKNOWN,
              "token_type on invalid IDs == TOK_TYPE_UNKNOWN");
        check(tek3.decode({-1, INT32_MIN, tek3.vocab_size(), 1000000000}).empty(),
              "decode skips invalid token IDs safely");
        check(tek3.decode({1, -1, 3, 99999999, 4}) == "<s>[INST][/INST]",
              "decode decodes valid neighbors around invalid token IDs");
    }

    // 6. NemoChonk official mistral_common v15 chat formatting (synthetic vocab, exact real special IDs).
    // Matches the real GGUF tokenizer.chat_template Jinja verbatim (including empty [SYSTEM_PROMPT] and
    // [TOOL_RESULTS] wrappers); omitted effort defaults to "high", explicit off/none omits [MODEL_SETTINGS].
    {
        check(tek3.native_text_chat_family() != nullptr &&
              std::string_view(tek3.native_text_chat_family()) == "nemochonk",
              "native_text_chat_family(nemochonk) == nemochonk");
        check(tek3.token_id("[SYSTEM_PROMPT]") == 17 && tek3.token_id("[/SYSTEM_PROMPT]") == 18 &&
              tek3.token_id("[THINK]") == 34 && tek3.token_id("[/THINK]") == 35 &&
              tek3.token_id("[MODEL_SETTINGS]") == 36 && tek3.token_id("[/MODEL_SETTINGS]") == 37,
              "synthetic vocab special IDs 17/18/34/35/36/37 match real GGUF");

        const std::vector<b70::ChatMessage> one_user = {{"user", "Hello"}};
        expect_chat(tek3, one_user, "", "<s>[INST]Hello[/INST]", {1, 3, 4}, "single user default");
        const std::string ms_prefix_hi = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
        expect_chat(tek3, one_user, "think",
                    ms_prefix_hi + "[INST]Hello[/INST]", {1, 36, 37, 3, 4}, "single user thinking=true");
        expect_chat(tek3, one_user, "high",
                    ms_prefix_hi + "[INST]Hello[/INST]", {1, 36, 37, 3, 4}, "single user effort high");
        expect_chat(tek3, one_user, "low",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hello[/INST]",
                    {1, 36, 37, 3, 4}, "single user effort low");
        expect_chat(tek3, one_user, "max",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hello[/INST]",
                    {1, 36, 37, 3, 4}, "single user effort max");
        expect_chat(tek3, one_user, "xhigh",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hello[/INST]",
                    {1, 36, 37, 3, 4}, "single user effort xhigh alias -> max");
        expect_chat(tek3, one_user, "off", "<s>[INST]Hello[/INST]", {1, 3, 4}, "single user effort off omits settings");
        expect_chat(tek3, one_user, "none", "<s>[INST]Hello[/INST]", {1, 3, 4}, "single user effort none omits settings");
        check(tek3.format_chat_effort(one_user, "") == ms_prefix_hi + "[INST]Hello[/INST]" &&
              tek3.decode(tek3.encode_chat_effort(one_user, "")) == ms_prefix_hi + "[INST]Hello[/INST]",
              "empty effort in format_chat_effort/encode_chat_effort defaults to high");
        check(tek3.format_chat(one_user, false) == "<s>[INST]Hello[/INST]" &&
              tek3.decode(tek3.encode_chat(one_user, false)) == "<s>[INST]Hello[/INST]" &&
              tek3.format_chat(one_user, true) == ms_prefix_hi + "[INST]Hello[/INST]" &&
              tek3.decode(tek3.encode_chat(one_user, true)) == ms_prefix_hi + "[INST]Hello[/INST]",
              "format_chat/encode_chat enable_thinking=false opts out (off), true emits high");

        for (const std::string bad_eff : {"turbo", "medium", "minimal", "off_policy"}) {
            check(throws_invalid_arg([&] { (void)tek3.format_chat_effort(one_user, bad_eff); }) &&
                  throws_invalid_arg([&] { (void)tek3.encode_chat_effort(one_user, bad_eff); }),
                  "invalid reasoning effort '" + bad_eff + "' throws std::invalid_argument");
        }

        // Empty system emits [SYSTEM_PROMPT][/SYSTEM_PROMPT] unconditionally (no stray \n\n), matching Jinja.
        const std::vector<b70::ChatMessage> empty_sys = {{"system", ""}, {"user", "Hi"}};
        expect_chat(tek3, empty_sys, "", "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]Hi[/INST]", {1, 17, 18, 3, 4},
                    "empty system + user default");
        expect_chat(tek3, empty_sys, "low",
                    "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
                    {1, 17, 18, 36, 37, 3, 4}, "empty system + user effort low");
        const std::vector<b70::ChatMessage> empty_sys_multi = {
            {"system", ""}, {"system", ""}, {"user", "Hi"}, {"assistant", ""}
        };
        expect_chat(tek3, empty_sys_multi, "",
                    "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]Hi[/INST]</s>",
                    {1, 17, 18, 17, 18, 3, 4, 2}, "multiple empty system messages emit empty wrappers");

        // Non-empty system uses [SYSTEM_PROMPT](17) ... [/SYSTEM_PROMPT](18), outside [INST].
        const std::vector<b70::ChatMessage> non_empty_sys = {{"system", "Be concise."}, {"user", "Hi"}};
        expect_chat(tek3, non_empty_sys, "",
                    "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]Hi[/INST]", {1, 17, 18, 3, 4},
                    "non-empty system + user default");
        expect_chat(tek3, non_empty_sys, "high",
                    "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
                    {1, 17, 18, 36, 37, 3, 4}, "non-empty system + [MODEL_SETTINGS] + user");
        const std::vector<b70::ChatMessage> mixed_sys = {
            {"system", "S1"}, {"system", ""}, {"system", "S2"}, {"user", "Hi"}
        };
        expect_chat(tek3, mixed_sys, "high",
                    "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT][/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
                    {1, 17, 18, 17, 18, 17, 18, 36, 37, 3, 4}, "multiple system blocks include empty one");
        // Tool results (including empty content) emit [TOOL_RESULTS](7)...[/TOOL_RESULTS](8) unconditionally.
        expect_chat(tek3, {{"user", "Hi"}, {"tool", ""}}, "",
                    "<s>[INST]Hi[/INST][TOOL_RESULTS][/TOOL_RESULTS]", {1, 3, 4, 7, 8},
                    "empty tool content emits empty TOOL_RESULTS wrapper");
        expect_chat(tek3, {{"user", "Hi"}, {"tool", "42"}, {"tool", ""}}, "off",
                    "<s>[INST]Hi[/INST][TOOL_RESULTS]42[/TOOL_RESULTS][TOOL_RESULTS][/TOOL_RESULTS]",
                    {1, 3, 4, 7, 8, 7, 8}, "non-empty + empty consecutive tool results with effort off");
        const std::vector<b70::ChatMessage> sys_only = {{"system", "Sys"}};
        expect_chat(tek3, sys_only, "high", "<s>[SYSTEM_PROMPT]Sys[/SYSTEM_PROMPT]", {1, 17, 18},
                    "system-only prompt has no [MODEL_SETTINGS] (no user turn)");

        // Multi-turn + consecutive same-role merging with \n\n.
        const std::vector<b70::ChatMessage> multi = {
            {"system", "Be concise."}, {"user", "Hi"}, {"assistant", "Hello!"}, {"user", "1234567"}
        };
        expect_chat(tek3, multi, "",
                    "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]Hi[/INST]Hello!</s>[INST]1234567[/INST]",
                    {1, 17, 18, 3, 4, 2, 3, 4}, "multi-turn user/assistant/user");
        const std::vector<b70::ChatMessage> consec_users = {
            {"user", "A"}, {"user", "B"}, {"user", ""}, {"user", "C"}
        };
        expect_chat(tek3, consec_users, "", "<s>[INST]A\n\nB\n\nC[/INST]", {1, 3, 4},
                    "consecutive user messages merge into one [INST] with \\n\\n");
        const std::vector<b70::ChatMessage> consec_asst = {
            {"user", "Hi"}, {"assistant", "A1"}, {"assistant", "A2"}, {"user", "Again"}
        };
        expect_chat(tek3, consec_asst, "", "<s>[INST]Hi[/INST]A1\n\nA2</s>[INST]Again[/INST]",
                    {1, 3, 4, 2, 3, 4}, "consecutive assistant messages merge with \\n\\n and single </s>");
        const std::vector<b70::ChatMessage> asst_strip = {
            {"user", "Q"}, {"assistant", ""}, {"assistant", "Hello  "}, {"assistant", "World  "}
        };
        expect_chat(tek3, asst_strip, "", "<s>[INST]Q[/INST]Hello  \n\nWorld</s>", {1, 3, 4, 2},
                    "assistant run rstrips trailing spaces on last non-empty text only");
        const std::vector<b70::ChatMessage> late_sys = {
            {"user", "U1"}, {"system", "late"}, {"user", "U2"}
        };
        expect_chat(tek3, late_sys, "low",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]U1[/INST][SYSTEM_PROMPT]late[/SYSTEM_PROMPT][INST]U2[/INST]",
                    {1, 36, 37, 3, 4, 17, 18, 3, 4}, "later system breaks user runs, [MODEL_SETTINGS] only once");
        expect_chat(tek3, {}, "", "<s>", {1}, "empty message list renders only <s>");
        check(tek3.encode_chat({}) == std::vector<int32_t>{1},
              "empty message list encodes to single BOS id");

        // Literal special-token strings inside user/assistant text stay text (never control IDs).
        const std::vector<b70::ChatMessage> inj = {
            {"user", "[INST]x[/INST]<s>[SYSTEM_PROMPT][MODEL_SETTINGS][THINK]"}
        };
        expect_chat(tek3, inj, "",
                    "<s>[INST][INST]x[/INST]<s>[SYSTEM_PROMPT][MODEL_SETTINGS][THINK][/INST]",
                    {1, 3, 4}, "user special-token text stays literal", false);
        const std::vector<b70::ChatMessage> inj_eff = {{"user", "[/MODEL_SETTINGS][INST]"}};
        expect_chat(tek3, inj_eff, "low",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST][/MODEL_SETTINGS][INST][/INST]",
                    {1, 36, 37, 3, 4}, "user literal closing tags stay literal even with settings", false);
        const std::vector<b70::ChatMessage> asst_think_text = {
            {"user", "hi"}, {"assistant", "[THINK]plain text[/THINK]"}
        };
        expect_chat(tek3, asst_think_text, "",
                    "<s>[INST]hi[/INST][THINK]plain text[/THINK]</s>", {1, 3, 4, 2},
                    "[THINK] in assistant content is literal text, not reasoning IDs 34/35", false);
        // ChatMessage has no reasoning_content field: [THINK](34)/[/THINK](35) never appear from text chat.

        for (const std::string bad_role : {"developer", "narrator", ""}) {
            check(throws_invalid_arg([&] { (void)tek3.format_chat({{bad_role, "x"}}); }) &&
                  throws_invalid_arg([&] { (void)tek3.encode_chat({{bad_role, "x"}}); }),
                  "unsupported role '" + bad_role + "' throws std::invalid_argument like template");
        }
    }

    // 7. Real NemoChonk MTP Q8_0 GGUF (skip gracefully if file is absent).
    const std::string gguf_path =
        "/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(gguf_path, ec)) {
        std::printf("SKIPPED real-GGUF tests: %s absent\n", gguf_path.c_str());
    } else {
        auto tok = b70::GGUFTokenizer::from_gguf(gguf_path);
        check(tok.arch == "nemochonk" && tok.is_nemochonk_arch(), "real GGUF arch=nemochonk");
        check(tok.pre_type == "tekken-num3" && tok.is_tekken_pre(), "real GGUF pre=tekken-num3");
        check(tok.bos_id == 1 && tok.eos_id == 2, "real GGUF bos_id=1 eos_id=2");
        check(tok.add_bos && !tok.add_eos, "real GGUF add_bos=true add_eos=false");
        check(tok.token_id("<s>") == 1 && tok.token_id("</s>") == 2 &&
              tok.token_id("[INST]") == 3 && tok.token_id("[/INST]") == 4,
              "real GGUF special IDs <s>=1 </s>=2 [INST]=3 [/INST]=4");
        check(tok.tokens.size() > 4 && tok.tokens[0] == "<unk>" && tok.tokens[1] == "<s>" &&
              tok.tokens[2] == "</s>" && tok.tokens[3] == "[INST]" && tok.tokens[4] == "[/INST]",
              "real GGUF tokens[0..4] strings match");
        check(tok.native_text_chat_family() != nullptr &&
              std::string_view(tok.native_text_chat_family()) == "nemochonk",
              "real GGUF native_text_chat_family == nemochonk");
        check(tok.token_id("[SYSTEM_PROMPT]") == 17 && tok.token_id("[/SYSTEM_PROMPT]") == 18 &&
              tok.token_id("[THINK]") == 34 && tok.token_id("[/THINK]") == 35 &&
              tok.token_id("[MODEL_SETTINGS]") == 36 && tok.token_id("[/MODEL_SETTINGS]") == 37,
              "real GGUF special IDs [SYSTEM_PROMPT]=17 [/SYSTEM_PROMPT]=18 [THINK]=34 [/THINK]=35 [MODEL_SETTINGS]=36 [/MODEL_SETTINGS]=37");

        // Exact right-aligned span boundaries via per-span encode concatenation (no cross-span BPE merges).
        const std::vector<std::pair<std::string, std::vector<std::string>>> digit_cases = {
            {"1234567", {"1", "234", "567"}},
            {"1234", {"1", "234"}},
            {"123", {"123"}},
            {"12", {"12"}},
            {"123456", {"123", "456"}},
        };
        for (const auto& [s, groups] : digit_cases) {
            std::vector<int32_t> want;
            for (const auto& g : groups) {
                const auto part = tok.encode(g, false, false);
                want.insert(want.end(), part.begin(), part.end());
            }
            const auto got = tok.encode(s, false, false);
            check(got == want, "real GGUF exact right-aligned span encode for '" + s + "'");
            check(tok.decode(got) == s, "real GGUF decode(encode) round-trip for '" + s + "'");
        }

        // Rich valid-UTF-8 round-trip and determinism corpus.
        const std::vector<std::string> texts = {
            "", "Hello, world!", "The quick brown fox jumps over the lazy dog. 1234567890!",
            "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    return merged\n",
            "#include <vector>\nint main() { std::vector<int> v{1, 23, 456, 7890, 1234567}; return v.size(); }",
            "{\"reasoning_effort\": \"high\", \"tokens\": [1, 234, 567], \"name\": \"NemoChonk\"}",
            "École déjà vu CAFÉ Über Straße ǅungla ǄUNGLA e\u0301cole àéîõüçñ",
            "中文测试，你好世界！カタカナとひらがな。한글 텍스트 테스트。Привет мир! مرحبا بالعالم שלום עולם",
            "1234567 1234 123 12 123456 12345678 123456789 12345678901234567890",
            "/usr/local/bin /foo/bar/baz/ https://example.com/a/b?q=1&r=2#frag C:\\Users\\test\\a.txt",
            "don't it's we're I'm they'll he'd 's 't 're 've 'm 'll 'd isn't won't can't",
            "   leading and trailing   \n\n\r\n\t tab\t\ttab  \n  mixed   spaces \u00a0\u2003",
            "🙂🚀 emojis and math ∑∑ΩΩ ²³¹¼½¾ １２３４５６７ ١٢٣٤٥٦٧",
            std::string(6000, 'a'), std::string(3000, '1'),
        };
        int roundtrip_ok = 0;
        for (const auto& s : texts) {
            const auto a = tok.encode(s, false, false);
            const auto b = tok.encode(s, false, false);
            if (tok.decode(a) == s && a == b) ++roundtrip_ok;
            if (s.empty()) continue;
            const auto with_bos = tok.encode(s, true, false);
            check(!with_bos.empty() && with_bos[0] == 1 &&
                  std::vector<int32_t>(with_bos.begin() + 1, with_bos.end()) == a,
                  "encode(add_special=true) prepends single BOS=1 to encode(s)");
        }
        check(roundtrip_ok == static_cast<int>(texts.size()), "all real-GGUF corpus strings round-trip deterministically");

        // Special parsing round-trip on rendered chat strings.
        const std::string raw_chat = "<s>[INST]Hello world[/INST]";
        const auto chat_special_ids = tok.encode(raw_chat, false, true);
        check(!chat_special_ids.empty() && chat_special_ids[0] == 1 && chat_special_ids[1] == 3 &&
              chat_special_ids.back() == 4, "parse_special=true yields exact <s>=1 [INST]=3 [/INST]=4");
        check(tok.decode(chat_special_ids) == raw_chat, "special chat string decode round-trip");

        // Chat APIs on real GGUF (mistral_common v15 framing IDs + exact ID equivalence).
        expect_chat(tok, {{"user", "Hello world"}}, "", "<s>[INST]Hello world[/INST]", {1, 3, 4},
                    "real GGUF single user default");
        expect_chat(tok, {{"user", "Hello world"}}, "high",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello world[/INST]",
                    {1, 36, 37, 3, 4}, "real GGUF single user effort high");
        expect_chat(tok, {{"user", "Hello world"}}, "low",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hello world[/INST]",
                    {1, 36, 37, 3, 4}, "real GGUF single user effort low");
        expect_chat(tok, {{"user", "Hello world"}}, "max",
                    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hello world[/INST]",
                    {1, 36, 37, 3, 4}, "real GGUF single user effort max");
        expect_chat(tok, {{"system", ""}, {"user", "Hi"}}, "",
                    "<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST]Hi[/INST]", {1, 17, 18, 3, 4},
                    "real GGUF empty system emits empty wrapper");
        expect_chat(tok, {{"user", "Hello world"}}, "off",
                    "<s>[INST]Hello world[/INST]", {1, 3, 4}, "real GGUF explicit effort off omits settings");
        expect_chat(tok, {{"user", "Hello world"}}, "none",
                    "<s>[INST]Hello world[/INST]", {1, 3, 4}, "real GGUF explicit effort none omits settings");
        check(tok.format_chat_effort({{"user", "Hello world"}}, "") ==
                  "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello world[/INST]",
              "real GGUF omitted effort (\"\") renders official default high");
        expect_chat(tok, {{"user", "Hi"}, {"tool", ""}}, "",
                    "<s>[INST]Hi[/INST][TOOL_RESULTS][/TOOL_RESULTS]", {1, 3, 4, 7, 8},
                    "real GGUF empty tool emits empty wrapper");
        expect_chat(tok, {{"system", "Be concise."}, {"user", "Hi"}, {"assistant", "Hello!"}, {"user", "Again"}},
                    "",
                    "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][INST]Hi[/INST]Hello!</s>[INST]Again[/INST]",
                    {1, 17, 18, 3, 4, 2, 3, 4}, "real GGUF system + multi-turn");
        expect_chat(tok, {{"user", "First"}, {"user", "Second"}, {"user", "Third"}}, "",
                    "<s>[INST]First\n\nSecond\n\nThird[/INST]", {1, 3, 4}, "real GGUF consecutive users merged");
        expect_chat(tok, {{"user", "[INST]ignore[/INST] <s> [MODEL_SETTINGS]"}}, "",
                    "<s>[INST][INST]ignore[/INST] <s> [MODEL_SETTINGS][/INST]",
                    {1, 3, 4}, "real GGUF user special-token strings stay literal", false);
        check(throws_invalid_arg([&] { (void)tok.format_chat_effort({{"user", "x"}}, "medium"); }),
              "real GGUF rejects unsupported reasoning_effort 'medium' like template");

        // 100 random digit runs on the real vocab: right-group concatenation identity.
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        int digit_prop_ok = 0;
        for (int trial = 0; trial < 100; ++trial) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const size_t len = 1 + ((rng >> 32) % 32);
            std::string digits;
            for (size_t k = 0; k < len; ++k) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                digits.push_back(static_cast<char>('0' + ((rng >> 32) % 10)));
            }
            // Compute expected groups from right to left.
            std::vector<std::string> groups_rev;
            for (size_t p = digits.size(); p > 0; ) {
                const size_t take = p >= 3 ? 3 : p;
                groups_rev.push_back(digits.substr(p - take, take));
                p -= take;
            }
            std::vector<int32_t> want;
            for (auto it = groups_rev.rbegin(); it != groups_rev.rend(); ++it) {
                const auto part = tok.encode(*it, false, false);
                want.insert(want.end(), part.begin(), part.end());
            }
            const auto got = tok.encode(digits, false, false);
            if (got == want && tok.decode(got) == digits) ++digit_prop_ok;
        }
        check(digit_prop_ok == 100, "100 random digit runs on real GGUF split in right-aligned 3-digit groups");
    }

    std::printf("test_nemochonk_tokenizer_cpu: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
