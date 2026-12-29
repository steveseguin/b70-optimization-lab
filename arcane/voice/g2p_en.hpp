#pragma once
// arcane/voice/g2p_en.hpp
// Clean-room permissive English text normalizer + G2P (BSD-2 friendly).
// Zero GPLv3 espeak-ng, zero spaCy, zero ONNX/spaCy/tokenizer runtimes.
// - Normalizer: strips <think>...</think>, markdown, expands integers/currency/abbreviations/acronyms
// - Editable TSV custom dictionary (streamer usernames & emotes)
// - CMUdict text-format lexicon (ARPAbet + stress -> Kokoro-compatible IPA)
// - Rule-based homograph cues (read/live) + deterministic English LTS fallback

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace arcane::voice::g2p {

namespace detail {

inline bool is_vowel_base(std::string_view b) {
    static const std::unordered_set<std::string_view> v = {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
        "IH", "IY", "OW", "OY", "UH", "UW"
    };
    return v.count(b) != 0;
}

inline bool is_valid_arpabet_base(std::string_view b) {
    static const std::unordered_set<std::string_view> c = {
        "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG",
        "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH"
    };
    return is_vowel_base(b) || c.count(b) != 0;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline std::string trim_copy(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

inline std::vector<std::string> split_ws(std::string_view sv) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < sv.size()) {
        while (i < sv.size() && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
        size_t j = i;
        while (j < sv.size() && !std::isspace(static_cast<unsigned char>(sv[j]))) ++j;
        if (j > i) out.emplace_back(sv.substr(i, j - i));
        i = j;
    }
    return out;
}

inline const std::unordered_map<std::string_view, std::string_view>& arpabet_ipa_map() {
    static const std::unordered_map<std::string_view, std::string_view> m = {
        // Consonants (Kokoro / misaki American English inventory).
        // Affricates CH/JH and diphthong OY use Kokoro's single-token symbols (ʧ, ʤ, Y)
        // directly so adjacent ARPAbet phones (T SH, AO + IH) never fuse into an affricate
        // or OY diphthong when their IPA strings are concatenated without separators.
        {"B", "b"}, {"CH", "ʧ"}, {"D", "d"}, {"DH", "ð"}, {"F", "f"},
        {"G", "ɡ"}, {"HH", "h"}, {"JH", "ʤ"}, {"K", "k"}, {"L", "l"},
        {"M", "m"}, {"N", "n"}, {"NG", "ŋ"}, {"P", "p"}, {"R", "ɹ"},
        {"S", "s"}, {"SH", "ʃ"}, {"T", "t"}, {"TH", "θ"}, {"V", "v"},
        {"W", "w"}, {"Y", "j"}, {"Z", "z"}, {"ZH", "ʒ"},
        // Vowels (base unstressed form; stress/0 handled specially below)
        {"AA", "ɑ"}, {"AE", "æ"}, {"AO", "ɔ"}, {"AW", "aʊ"}, {"AY", "aɪ"},
        {"EH", "ɛ"}, {"EY", "eɪ"}, {"IH", "ɪ"}, {"IY", "i"}, {"OW", "oʊ"},
        {"OY", "Y"}, {"UH", "ʊ"}, {"UW", "u"},
    };
    return m;
}

inline std::string number_under_1000(uint64_t n) {
    static const char* ones[] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen"
    };
    static const char* tens[] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    if (n >= 1000) return {};
    std::string out;
    if (n >= 100) {
        out = std::string(ones[n / 100]) + " hundred";
        n %= 100;
        if (n) out += " ";
    }
    if (n >= 20) {
        out += tens[n / 10];
        if (n % 10) out += std::string(" ") + ones[n % 10];
    } else if (n > 0) {
        out += ones[n];
    } else if (out.empty()) {
        out = "zero";
    }
    return out;
}

// Parses unsigned decimal digits (non-empty, [0-9]+ only) into uint64 without throwing
// and without overflow UB; returns false on empty input, non-digits, or > UINT64_MAX.
inline bool try_parse_u64_digits(std::string_view digits, uint64_t& out) {
    if (digits.empty()) return false;
    uint64_t v = 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    for (char c : digits) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (kMax - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

inline std::string strip_leading_zeros(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '0') ++i;
    return std::string(s.substr(i));
}

inline void erase_substr_all(std::string& str, const std::string& needle) {
    size_t p = 0;
    while ((p = str.find(needle, p)) != std::string::npos) str.erase(p, needle.size());
}

inline void strip_zero_width_chars(std::string& s) {
    erase_substr_all(s, "\xE2\x80\x8B"); // U+200B zero-width space
    erase_substr_all(s, "\xE2\x80\x8C"); // U+200C ZWNJ
    erase_substr_all(s, "\xE2\x80\x8D"); // U+200D ZWJ
    erase_substr_all(s, "\xE2\x81\xA0"); // U+2060 word joiner
    erase_substr_all(s, "\xC2\xAD");     // U+00AD soft hyphen
    erase_substr_all(s, "\xEF\xBB\xBF"); // U+FEFF BOM / zero-width no-break space
}

inline std::string unescape_tsv_field(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char n = s[++i];
            if (n == 't') out.push_back('\t');
            else if (n == 'n') out.push_back(' ');
            else if (n == '\\') out.push_back('\\');
            else { out.push_back('\\'); out.push_back(n); }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

} // namespace detail

// Converts one ARPAbet phone (with optional stress digit) to Kokoro-compatible IPA.
inline std::string arpabet_phone_to_ipa(const std::string& phone, bool* ok = nullptr) {
    if (phone.empty()) { if (ok) *ok = false; return {}; }
    char stress = '0';
    std::string base = phone;
    const char last = phone.back();
    if (last == '0' || last == '1' || last == '2') {
        stress = last;
        base.pop_back();
    }
    std::string out;
    if (base == "AH") {
        out = (stress == '0') ? "ə" : "ʌ";
    } else if (base == "ER") {
        out = (stress == '0') ? "ɚ" : "ɝ";
    } else {
        auto it = detail::arpabet_ipa_map().find(base);
        if (it == detail::arpabet_ipa_map().end()) {
            if (ok) *ok = false;
            return {};
        }
        out = std::string(it->second);
    }
    if (detail::is_vowel_base(base)) {
        if (stress == '1') out = "ˈ" + out;
        else if (stress == '2') out = "ˌ" + out;
    }
    if (ok) *ok = true;
    return out;
}

// Converts whitespace-separated ARPAbet tokens for ONE word into an IPA string.
inline std::string arpabet_to_ipa(const std::vector<std::string>& tokens) {
    std::string out;
    for (const auto& t : tokens) {
        bool ok = false;
        const std::string p = arpabet_phone_to_ipa(t, &ok);
        if (ok) out += p;
    }
    return out;
}

inline std::string arpabet_to_ipa(const std::string& space_separated) {
    return arpabet_to_ipa(detail::split_ws(space_separated));
}

inline std::string integer_to_words(uint64_t n) {
    if (n < 1000) return detail::number_under_1000(n);
    struct Scale { uint64_t value; const char* name; };
    static const Scale scales[] = {
        {1000000000000000000ULL, "quintillion"}, {1000000000000000ULL, "quadrillion"},
        {1000000000000ULL, "trillion"}, {1000000000ULL, "billion"},
        {1000000ULL, "million"}, {1000ULL, "thousand"}
    };
    std::string out;
    uint64_t rem = n;
    for (const auto& s : scales) {
        if (rem >= s.value) {
            const uint64_t q = rem / s.value;
            rem %= s.value;
            out += integer_to_words(q) + " " + s.name;
            if (rem) out += " ";
        }
    }
    if (rem > 0) out += detail::number_under_1000(rem);
    return out;
}

class G2P {
public:
    G2P() = default;

    size_t custom_size() const noexcept { return custom_ipa_.size(); }
    size_t lexicon_word_count() const noexcept { return lex_.size(); }

    // Editable TSV dictionary: key<TAB>ARPAbet... (or literal IPA if not ARPAbet).
    // Blank lines, '#' comments and inline '#' comments after the value are ignored.
    // Basic backslash escapes (\t, \n, \\) are supported. Keys case-insensitive.
    size_t load_custom_tsv_stream(std::istream& in) {
        std::string line;
        size_t count = 0;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const std::string t = detail::trim_copy(line);
            if (t.empty() || t[0] == '#') continue;
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            const size_t hash = line.find('#', tab + 1);
            if (hash != std::string::npos) line.erase(hash);
            std::string key = detail::to_lower_ascii(detail::trim_copy(detail::unescape_tsv_field(line.substr(0, tab))));
            detail::strip_zero_width_chars(key);
            if (!key.empty() && key.front() == '@') key.erase(key.begin());
            std::string val = detail::trim_copy(detail::unescape_tsv_field(line.substr(tab + 1)));
            if (key.empty() || val.empty()) continue;
            const auto tokens = detail::split_ws(val);
            bool all_arpabet = !tokens.empty();
            for (const auto& tok : tokens) {
                std::string base = tok;
                if (!base.empty() && (base.back() == '0' || base.back() == '1' || base.back() == '2')) base.pop_back();
                std::string upper = base;
                for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                if (!detail::is_valid_arpabet_base(upper)) { all_arpabet = false; break; }
            }
            if (all_arpabet) {
                // Normalize case of ARPAbet tokens to uppercase bases + original stress digit.
                std::vector<std::string> norm_tokens;
                for (auto tok : tokens) {
                    std::string digit;
                    if (tok.back() == '0' || tok.back() == '1' || tok.back() == '2') {
                        digit.push_back(tok.back());
                        tok.pop_back();
                    }
                    for (char& c : tok) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                    norm_tokens.push_back(tok + digit);
                }
                custom_ipa_[key] = arpabet_to_ipa(norm_tokens);
            } else {
                custom_ipa_[key] = val;
            }
            ++count;
        }
        return count;
    }

    size_t load_custom_tsv(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("g2p: cannot open custom TSV dictionary: " + path);
        return load_custom_tsv_stream(f);
    }

    size_t load_custom_tsv_text(const std::string& tsv) {
        std::istringstream ss(tsv);
        return load_custom_tsv_stream(ss);
    }

    // CMUdict text format: "WORD  PH1 PH2 ..." (also handles WORD(1) variants and ;;; comments).
    size_t load_cmudict_stream(std::istream& in) {
        std::string line;
        size_t count = 0;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t comment = line.find(";;;");
            if (comment != std::string::npos) line.erase(comment);
            const std::string t = detail::trim_copy(line);
            if (t.empty() || t[0] == '#') continue;
            size_t sp = 0;
            while (sp < t.size() && !std::isspace(static_cast<unsigned char>(t[sp]))) ++sp;
            std::string word = detail::to_lower_ascii(t.substr(0, sp));
            // Strip CMUdict alternate-pronunciation suffix like (1)
            if (!word.empty() && word.back() == ')') {
                const size_t open = word.rfind('(');
                if (open != std::string::npos && open + 1 < word.size() - 1) {
                    bool digits = true;
                    for (size_t k = open + 1; k < word.size() - 1; ++k) {
                        if (!std::isdigit(static_cast<unsigned char>(word[k]))) { digits = false; break; }
                    }
                    if (digits) word.erase(open);
                }
            }
            std::vector<std::string> phones = detail::split_ws(t.substr(sp));
            if (word.empty() || phones.empty()) continue;
            // Reject malformed entries with unknown ARPAbet phones rather than emitting a partial word.
            bool phones_ok = true;
            for (const auto& tok : phones) {
                bool ok = false;
                (void)arpabet_phone_to_ipa(tok, &ok);
                if (!ok) { phones_ok = false; break; }
            }
            if (!phones_ok) continue;
            std::string ipa = arpabet_to_ipa(phones);
            if (ipa.empty()) continue;
            auto& vec = lex_[word];
            if (vec.size() < 16) {
                LexEntry e;
                e.arpabet = std::move(phones);
                e.ipa = std::move(ipa);
                vec.push_back(std::move(e));
                ++count;
            }
        }
        return count;
    }

    size_t load_cmudict(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("g2p: cannot open CMUdict: " + path);
        return load_cmudict_stream(f);
    }

    size_t load_cmudict_text(const std::string& text) {
        std::istringstream ss(text);
        return load_cmudict_stream(ss);
    }

    // Rule-based English text normalizer -> lowercase words, numbers/currency expanded,
    // abbreviations expanded, all-caps acronyms spelled letter-by-letter, spaces between tokens.
    std::string normalize_text(const std::string& raw) const {
        std::string s = preprocess_markdown_and_think(raw);
        std::vector<std::string> tokens;
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            const unsigned char uc = static_cast<unsigned char>(s[i]);
            if (std::isspace(uc)) { ++i; continue; }

            // Leading minus sign for negative numbers/currency (-42, -$5, -3.14)
            if (s[i] == '-' && i + 1 < n &&
                (i == 0 || !std::isalnum(static_cast<unsigned char>(s[i - 1])))) {
                const size_t k = i + 1;
                if (std::isdigit(static_cast<unsigned char>(s[k]))) {
                    tokens.emplace_back("negative");
                    ++i;
                    continue;
                }
                if (s[k] == '$' && k + 1 < n &&
                    (std::isdigit(static_cast<unsigned char>(s[k + 1])) ||
                     (s[k + 1] == '-' && k + 2 < n && std::isdigit(static_cast<unsigned char>(s[k + 2]))))) {
                    tokens.emplace_back("negative");
                    ++i; // step onto '$' for the currency branch below
                    continue;
                }
            }

            // Currency $42, $42.50, $42.5, $-5 (malformed commas like $1,2 are not merged)
            if (s[i] == '$' && i + 1 < n &&
                (std::isdigit(static_cast<unsigned char>(s[i + 1])) ||
                 (s[i + 1] == '-' && i + 2 < n && std::isdigit(static_cast<unsigned char>(s[i + 2]))))) {
                size_t j = i + 1;
                if (j < n && s[j] == '-') {
                    tokens.emplace_back("negative");
                    ++j;
                }
                std::string digits;
                append_digits_with_valid_commas(s, j, digits);
                std::string frac;
                if (j + 1 < n && s[j] == '.' && std::isdigit(static_cast<unsigned char>(s[j + 1]))) {
                    ++j;
                    while (j < n && std::isdigit(static_cast<unsigned char>(s[j]))) frac.push_back(s[j++]);
                }
                uint64_t dollars = 0;
                const bool dollars_ok = detail::try_parse_u64_digits(digits, dollars);
                const std::string clean_d = detail::strip_leading_zeros(digits);
                const bool dollars_zero = clean_d.empty();
                uint64_t cval = 0;
                bool speak_decimal = false;
                std::string dec_digits;
                if (!frac.empty()) {
                    if (frac.size() <= 2) {
                        std::string c2 = frac;
                        if (c2.size() == 1) c2.push_back('0'); // $42.5 -> fifty cents
                        cval = static_cast<uint64_t>((c2[0] - '0') * 10 + (c2[1] - '0'));
                    } else {
                        bool tail_all_zero = true;
                        for (size_t k = 2; k < frac.size(); ++k) {
                            if (frac[k] != '0') { tail_all_zero = false; break; }
                        }
                        if (tail_all_zero) {
                            cval = static_cast<uint64_t>((frac[0] - '0') * 10 + (frac[1] - '0'));
                        } else {
                            speak_decimal = true;
                            dec_digits = frac;
                            while (dec_digits.size() > 1 && dec_digits.back() == '0') dec_digits.pop_back();
                        }
                    }
                }
                auto emit_dollar_amount_only = [&]() {
                    if (dollars_ok) append_words(tokens, integer_to_words(dollars));
                    else append_digit_words(tokens, digits);
                };
                auto emit_dollars_with_unit = [&]() {
                    emit_dollar_amount_only();
                    tokens.emplace_back((dollars_ok && dollars == 1) ? "dollar" : "dollars");
                };
                if (speak_decimal) {
                    emit_dollar_amount_only();
                    tokens.emplace_back("point");
                    append_digit_words(tokens, dec_digits);
                    tokens.emplace_back("dollars");
                } else if (dollars_zero) {
                    if (cval == 0) {
                        tokens.emplace_back("zero");
                        tokens.emplace_back("dollars");
                    } else {
                        append_words(tokens, integer_to_words(cval));
                        tokens.emplace_back(cval == 1 ? "cent" : "cents");
                    }
                } else {
                    emit_dollars_with_unit();
                    if (cval > 0) {
                        tokens.emplace_back("and");
                        append_words(tokens, integer_to_words(cval));
                        tokens.emplace_back(cval == 1 ? "cent" : "cents");
                    }
                }
                i = j;
                continue;
            }

            // Integer or decimal (with validated optional thousands commas)
            if (std::isdigit(uc)) {
                std::string digits;
                append_digits_with_valid_commas(s, i, digits);
                std::string frac;
                if (i + 1 < n && s[i] == '.' && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
                    ++i;
                    while (i < n && std::isdigit(static_cast<unsigned char>(s[i]))) frac.push_back(s[i++]);
                }
                append_number_words(tokens, digits);
                if (!frac.empty()) {
                    tokens.emplace_back("point");
                    append_digit_words(tokens, frac);
                }
                continue;
            }

            // Alphabetic / apostrophe word (and possible abbreviation dot)
            if (std::isalpha(uc)) {
                size_t j = i;
                while (j < n && (std::isalpha(static_cast<unsigned char>(s[j])) ||
                                 (s[j] == '\'' && j + 1 < n && std::isalpha(static_cast<unsigned char>(s[j + 1]))))) {
                    ++j;
                }
                std::string raw_word = s.substr(i, j - i);
                bool followed_by_dot = (j < n && s[j] == '.');
                std::string low = detail::to_lower_ascii(raw_word);
                const auto& abbr = abbreviations();
                auto ait = abbr.find(low);
                if (ait != abbr.end() && (followed_by_dot || low == "etc" || low == "dr" || low == "mr" || low == "mrs" || low == "ms" || low == "vs")) {
                    append_words(tokens, ait->second);
                    i = followed_by_dot ? (j + 1) : j;
                    continue;
                }
                // Acronym heuristic: 2..5 chars, all caps -> spell letters separately
                bool all_caps = raw_word.size() >= 2 && raw_word.size() <= 5;
                for (char c : raw_word) {
                    if (!std::isupper(static_cast<unsigned char>(c))) { all_caps = false; break; }
                }
                if (all_caps && abbr.find(low) == abbr.end()) {
                    for (char c : low) tokens.emplace_back(1, c);
                } else {
                    tokens.push_back(low);
                }
                i = j;
                continue;
            }

            // Punctuation passthrough
            if (s[i] == ',' || s[i] == '.' || s[i] == '!' || s[i] == '?' || s[i] == ';' || s[i] == ':') {
                tokens.emplace_back(1, s[i]);
                ++i;
                continue;
            }
            // Skip other symbols cleanly
            ++i;
        }
        std::string out;
        for (size_t k = 0; k < tokens.size(); ++k) {
            if (k) out.push_back(' ');
            out += tokens[k];
        }
        return out;
    }

    // Converts a single lowercase word (with surrounding context words) to IPA.
    std::string word_to_ipa(const std::string& word,
                            const std::string& prev_word = "",
                            const std::string& next_word = "") const {
        std::string w = detail::to_lower_ascii(detail::trim_copy(word));
        std::string prev = detail::to_lower_ascii(prev_word);
        std::string next = detail::to_lower_ascii(next_word);
        if (w.empty()) return {};
        detail::strip_zero_width_chars(w);
        std::string lookup = w;
        if (!lookup.empty() && lookup.front() == '@') lookup.erase(lookup.begin());

        // 1. Custom TSV streamer/emote dictionary overrides everything
        auto cit = custom_ipa_.find(lookup);
        if (cit != custom_ipa_.end()) return cit->second;
        if (!w.empty() && w.front() == '@') {
            auto atit = custom_ipa_.find(w.substr(1));
            if (atit != custom_ipa_.end()) return atit->second;
        }

        // 2. Homograph cues (select matching lexicon variant if present, else rule ARPAbet)
        if (w == "read") {
            bool past = prev == "have" || prev == "had" || prev == "has" || prev == "was" ||
                        prev == "were" || prev == "been" || next == "yesterday";
            std::vector<std::string> pref = past ? std::vector<std::string>{"R", "EH1", "D"}
                                                 : std::vector<std::string>{"R", "IY1", "D"};
            if (past || prev == "will" || prev == "to" || prev == "please" || prev == "can" ||
                prev == "could" || prev == "would" || prev == "should") {
                return select_variant(w, pref);
            }
        } else if (w == "live") {
            const bool verb = prev == "to" || prev == "will" || prev == "can" || prev == "could" ||
                              prev == "would" || prev == "should" || prev == "i" || prev == "you" ||
                              prev == "we" || prev == "they" || prev == "do" || prev == "does" || next == "in";
            const bool adj = next == "music" || next == "show" || next == "broadcast" ||
                             next == "stream" || next == "audience" || next == "performance" ||
                             next == "concert" || prev == "is" || prev == "was";
            if (verb) return select_variant(w, {"L", "IH1", "V"});
            if (adj) return select_variant(w, {"L", "AY1", "V"});
        }

        // 3. CMUdict first variant
        auto lit = lex_.find(w);
        if (lit != lex_.end() && !lit->second.empty()) return lit->second.front().ipa;

        // 4. Single-letter letter name
        if (w.size() == 1 && std::isalpha(static_cast<unsigned char>(w[0]))) {
            return arpabet_to_ipa(letter_name_arpabet(w[0]));
        }

        // 5. Deterministic letter-to-sound fallback (never drops OOV words)
        return arpabet_to_ipa(lts_arpabet(w));
    }

    std::string text_to_ipa(const std::string& raw_text, bool normalize = true) const {
        const std::string norm = normalize ? normalize_text(raw_text) : detail::to_lower_ascii(detail::trim_copy(raw_text));
        const auto tokens = detail::split_ws(norm);
        std::vector<std::string> words; // index-aligned with tokens ("" for punctuation)
        for (const auto& t : tokens) {
            bool punct_only = !t.empty();
            for (char c : t) {
                if (c != ',' && c != '.' && c != '!' && c != '?' && c != ';' && c != ':') { punct_only = false; break; }
            }
            words.push_back(punct_only ? "" : t);
        }
        std::string out;
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::string piece;
            if (words[i].empty()) {
                piece = tokens[i];
            } else {
                const std::string prev = (i > 0 && !words[i - 1].empty()) ? words[i - 1] :
                                         ((i >= 2 && !words[i - 2].empty()) ? words[i - 2] : "");
                std::string next = (i + 1 < words.size()) ? words[i + 1] : "";
                piece = word_to_ipa(words[i], prev, next);
            }
            if (piece.empty()) continue;
            if (!out.empty()) out.push_back(' ');
            out += piece;
        }
        return out;
    }

    // Deterministic English letter-to-sound fallback -> ARPAbet with stress digits.
    static std::vector<std::string> lts_arpabet(const std::string& word_in) {
        std::string w;
        for (char c : word_in) {
            if (std::isalpha(static_cast<unsigned char>(c))) w.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        std::vector<std::string> bases;
        const size_t n = w.size();
        auto at = [&](size_t i) -> char { return i < n ? w[i] : '\0'; };
        auto is_v = [](char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'; };

        for (size_t i = 0; i < n; ++i) {
            const char c = w[i];
            const char nx = at(i + 1);
            const char nx2 = at(i + 2);
            // Skip silent final 'e' after consonant (except 2-letter CV words like me/be/he/we)
            if (c == 'e' && i == n - 1 && i > 1 && !is_v(w[i - 1])) continue;
            // Silent initial pairs kn-, wr-, ps-
            if (i == 0 && ((c == 'k' && nx == 'n') || (c == 'w' && nx == 'r') || (c == 'p' && nx == 's'))) continue;

            // Vowel digraphs
            if (c == 'e' && nx == 'e') { bases.push_back("IY"); ++i; continue; }
            if (c == 'e' && nx == 'a') { bases.push_back("IY"); ++i; continue; }
            if (c == 'o' && nx == 'o') { bases.push_back("UW"); ++i; continue; }
            if (c == 'o' && nx == 'a') { bases.push_back("OW"); ++i; continue; }
            if (c == 'a' && (nx == 'i' || nx == 'y')) { bases.push_back("EY"); ++i; continue; }
            if ((c == 'o' && nx == 'i') || (c == 'o' && nx == 'y')) { bases.push_back("OY"); ++i; continue; }
            if ((c == 'a' && nx == 'u') || (c == 'a' && nx == 'w')) { bases.push_back("AO"); ++i; continue; }
            if ((c == 'o' && nx == 'u') || (c == 'o' && nx == 'w')) { bases.push_back("AW"); ++i; continue; }
            if (c == 'i' && nx == 'e') { bases.push_back("IY"); ++i; continue; }

            // Consonant digraphs
            if (c == 'c' && nx == 'h') { bases.push_back("CH"); ++i; continue; }
            if (c == 's' && nx == 'h') { bases.push_back("SH"); ++i; continue; }
            if (c == 't' && nx == 'h') { bases.push_back("TH"); ++i; continue; }
            if (c == 'p' && nx == 'h') { bases.push_back("F"); ++i; continue; }
            if (c == 'w' && nx == 'h') { bases.push_back("W"); ++i; continue; }
            if (c == 'c' && nx == 'k') { bases.push_back("K"); ++i; continue; }
            if (c == 'n' && nx == 'g' && (i + 2 == n || !is_v(nx2))) { bases.push_back("NG"); ++i; continue; }
            if (c == 'q' && nx == 'u') { bases.push_back("K"); bases.push_back("W"); ++i; continue; }
            if (c == 'g' && nx == 'h' && i > 0 && is_v(w[i - 1])) { ++i; continue; } // silent gh after vowel

            // Magic-e long vowels: V C e# (or V C l e -> handled loosely)
            if ((c == 'a' || c == 'i' || c == 'o' || c == 'u') && nx != '\0' && !is_v(nx) &&
                nx != 'r' && nx2 == 'e' && at(i + 3) == '\0') {
                if (c == 'a') bases.push_back("EY");
                else if (c == 'i') bases.push_back("AY");
                else if (c == 'o') bases.push_back("OW");
                else bases.push_back("UW");
                continue; // 'e' skipped next iteration as silent final e
            }

            switch (c) {
                case 'a': bases.push_back("AE"); break;
                case 'e': bases.push_back("EH"); break;
                case 'i': bases.push_back("IH"); break;
                case 'o': bases.push_back("AA"); break;
                case 'u': bases.push_back("AH"); break;
                case 'y':
                    if (i == 0) bases.push_back("Y");
                    else if (i + 1 == n) bases.push_back("IY");
                    else bases.push_back("IH");
                    break;
                case 'b': bases.push_back("B"); break;
                case 'c': bases.push_back((nx == 'e' || nx == 'i' || nx == 'y') ? "S" : "K"); break;
                case 'd': bases.push_back("D"); break;
                case 'f': bases.push_back("F"); break;
                case 'g': bases.push_back((nx == 'e' || nx == 'i' || nx == 'y') ? "JH" : "G"); break;
                case 'h': bases.push_back("HH"); break;
                case 'j': bases.push_back("JH"); break;
                case 'k': bases.push_back("K"); break;
                case 'l': bases.push_back("L"); break;
                case 'm': bases.push_back("M"); break;
                case 'n': bases.push_back("N"); break;
                case 'p': bases.push_back("P"); break;
                case 'q': bases.push_back("K"); break;
                case 'r': bases.push_back("R"); break;
                case 's': bases.push_back("S"); break;
                case 't': bases.push_back("T"); break;
                case 'v': bases.push_back("V"); break;
                case 'w': bases.push_back("W"); break;
                case 'x': bases.push_back("K"); bases.push_back("S"); break;
                case 'z': bases.push_back("Z"); break;
                default: break;
            }
        }

        // Collapse exact duplicate adjacent consonants from doubled letters
        std::vector<std::string> compact;
        for (size_t i = 0; i < bases.size(); ++i) {
            if (i > 0 && bases[i] == bases[i - 1] && !detail::is_vowel_base(bases[i]) &&
                bases[i] != "CH" && bases[i] != "SH") {
                continue;
            }
            compact.push_back(bases[i]);
        }

        // Assign primary stress to first vowel, unstressed (0) to later vowels.
        std::vector<std::string> out;
        bool first_vowel = true;
        for (const auto& b : compact) {
            if (detail::is_vowel_base(b)) {
                out.push_back(b + (first_vowel ? "1" : "0"));
                first_vowel = false;
            } else {
                out.push_back(b);
            }
        }
        if (out.empty()) out.push_back("EH0");
        return out;
    }

private:
    struct LexEntry {
        std::vector<std::string> arpabet;
        std::string ipa;
    };

    static void append_words(std::vector<std::string>& out, const std::string& words) {
        auto parts = detail::split_ws(words);
        for (auto& p : parts) out.push_back(std::move(p));
    }

    static void append_digit_words(std::vector<std::string>& out, const std::string& digits) {
        static const char* dnames[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
        for (char c : digits) {
            if (c >= '0' && c <= '9') out.emplace_back(dnames[c - '0']);
        }
    }

    // Reads digits into `out` advancing `pos`, allowing thousands commas ONLY when
    // followed by exactly 3 digits (so malformed "$1,2" never merges into "12").
    static void append_digits_with_valid_commas(const std::string& s, size_t& pos, std::string& out) {
        const size_t n = s.size();
        while (pos < n && std::isdigit(static_cast<unsigned char>(s[pos]))) out.push_back(s[pos++]);
        while (pos < n && s[pos] == ',') {
            if (pos + 3 < n &&
                std::isdigit(static_cast<unsigned char>(s[pos + 1])) &&
                std::isdigit(static_cast<unsigned char>(s[pos + 2])) &&
                std::isdigit(static_cast<unsigned char>(s[pos + 3])) &&
                (pos + 4 >= n || !std::isdigit(static_cast<unsigned char>(s[pos + 4])))) {
                for (size_t k = pos + 1; k <= pos + 3; ++k) out.push_back(s[k]);
                pos += 4;
            } else {
                break;
            }
        }
    }

    // Integer words for values up to uint64_t max (incl. quadrillion/quintillion);
    // overflow-checked fallback to individual digits beyond UINT64_MAX (no stoull throws).
    static void append_number_words(std::vector<std::string>& out, const std::string& digits) {
        const std::string clean = detail::strip_leading_zeros(digits);
        if (clean.empty()) { out.emplace_back("zero"); return; }
        uint64_t v = 0;
        if (detail::try_parse_u64_digits(clean, v)) {
            append_words(out, integer_to_words(v));
        } else {
            append_digit_words(out, clean);
        }
    }

    static const std::unordered_map<std::string, std::string>& abbreviations() {
        static const std::unordered_map<std::string, std::string> m = {
            {"dr", "doctor"}, {"mr", "mister"}, {"mrs", "misses"}, {"ms", "miss"},
            {"st", "saint"}, {"vs", "versus"}, {"etc", "etcetera"}, {"prof", "professor"},
            {"jr", "junior"}, {"sr", "senior"}, {"inc", "incorporated"}, {"ltd", "limited"},
            {"approx", "approximately"}, {"dept", "department"}, {"est", "estimated"},
        };
        return m;
    }

    std::string select_variant(const std::string& w, const std::vector<std::string>& fallback_arpabet) const {
        auto it = lex_.find(w);
        if (it != lex_.end()) {
            // Match by distinguishing vowel token (e.g. EH1 vs IY1, IH1 vs AY1)
            std::string key_vowel;
            for (const auto& t : fallback_arpabet) {
                if (detail::is_vowel_base(t.substr(0, t.size() >= 2 ? 2 : 1))) { key_vowel = t; break; }
            }
            for (const auto& e : it->second) {
                if (std::find(e.arpabet.begin(), e.arpabet.end(), key_vowel) != e.arpabet.end()) {
                    return e.ipa;
                }
            }
        }
        return arpabet_to_ipa(fallback_arpabet);
    }

    static std::vector<std::string> letter_name_arpabet(char c) {
        switch (c) {
            case 'a': return {"EY1"};
            case 'b': return {"B", "IY1"};
            case 'c': return {"S", "IY1"};
            case 'd': return {"D", "IY1"};
            case 'e': return {"IY1"};
            case 'f': return {"EH1", "F"};
            case 'g': return {"JH", "IY1"};
            case 'h': return {"EY1", "CH"};
            case 'i': return {"AY1"};
            case 'j': return {"JH", "EY1"};
            case 'k': return {"K", "EY1"};
            case 'l': return {"EH1", "L"};
            case 'm': return {"EH1", "M"};
            case 'n': return {"EH1", "N"};
            case 'o': return {"OW1"};
            case 'p': return {"P", "IY1"};
            case 'q': return {"K", "Y", "UW1"};
            case 'r': return {"AA1", "R"};
            case 's': return {"EH1", "S"};
            case 't': return {"T", "IY1"};
            case 'u': return {"Y", "UW1"};
            case 'v': return {"V", "IY1"};
            case 'w': return {"D", "AH1", "B", "L", "Y", "UW0"};
            case 'x': return {"EH1", "K", "S"};
            case 'y': return {"W", "AY1"};
            case 'z': return {"Z", "IY1"};
            default: return {"EH0"};
        }
    }

    static std::string preprocess_markdown_and_think(const std::string& raw) {
        std::string s = raw;
        // Strip zero-width chars (U+200B/C/D, U+2060, U+FEFF) and soft hyphen (U+00AD)
        // first so tags with embedded zero-width chars normalize to plain <think>/</think>.
        detail::strip_zero_width_chars(s);

        // Depth-counted removal of nested case-insensitive <think>...</think> blocks:
        // - inner </think> only decrements depth (never leaks inner reasoning early)
        // - unclosed <think> strips through end of string
        // - orphan </think> at depth 0 is removed cleanly without eating surrounding text
        const std::string lower = detail::to_lower_ascii(s);
        std::string s_filtered;
        s_filtered.reserve(s.size());
        size_t pos = 0;
        int depth = 0;
        while (pos < s.size()) {
            const size_t open = lower.find("<think>", pos);
            const size_t close = lower.find("</think>", pos);
            if (open == std::string::npos && close == std::string::npos) {
                if (depth == 0) s_filtered.append(s, pos, std::string::npos);
                break;
            }
            const bool is_open = (open != std::string::npos && (close == std::string::npos || open < close));
            const size_t tag_pos = is_open ? open : close;
            if (depth == 0) s_filtered.append(s, pos, tag_pos - pos);
            if (is_open) {
                ++depth;
                pos = tag_pos + 7;
            } else {
                if (depth > 0) --depth;
                pos = tag_pos + 8;
            }
        }
        s = std::move(s_filtered);

        // Markdown links [label](url) -> label
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '[') {
                const size_t rb = s.find(']', i + 1);
                if (rb != std::string::npos && rb + 1 < s.size() && s[rb + 1] == '(') {
                    const size_t rp = s.find(')', rb + 2);
                    if (rp != std::string::npos) {
                        out += s.substr(i + 1, rb - i - 1);
                        i = rp;
                        continue;
                    }
                }
            }
            out.push_back(s[i]);
        }

        // Replace markdown emphasis / headings / quotes / dashes
        std::string clean;
        for (size_t i = 0; i < out.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(out[i]);
            if (c == '*' || c == '`' || c == '#' || c == '_') {
                clean.push_back(' ');
            } else if (c == 0xE2 && i + 2 < out.size()) {
                const unsigned char b1 = static_cast<unsigned char>(out[i + 1]);
                const unsigned char b2 = static_cast<unsigned char>(out[i + 2]);
                if (b1 == 0x80 && (b2 == 0x94 || b2 == 0x93)) { clean += " "; i += 2; } // em/en dash
                else if (b1 == 0x80 && (b2 == 0x99 || b2 == 0x98)) { clean.push_back('\''); i += 2; } // curly apostrophe
                else if (b1 == 0x80 && (b2 == 0x9C || b2 == 0x9D)) { clean.push_back(' '); i += 2; } // curly quotes
                else { clean.push_back(out[i]); }
            } else if (c == '&') {
                clean += " and ";
            } else {
                clean.push_back(static_cast<char>(c));
            }
        }
        return clean;
    }

    std::unordered_map<std::string, std::string> custom_ipa_;
    std::unordered_map<std::string, std::vector<LexEntry>> lex_;
};

} // namespace arcane::voice::g2p
