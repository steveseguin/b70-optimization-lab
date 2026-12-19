#pragma once
// Shared V/E/E0/TC/D protocol for both the GPU worker (b70_engine --serve) and the CPU-only arcane_tokenizer helper
// (PR #281, include after b70_cli_args.hpp). Host-only; no SYCL types. One implementation keeps the two pipes byte-identical.
#include "tokenizer.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

namespace b70::tokenizer_pipe {

inline std::string hex_encode(std::string_view raw) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(raw.size() * 2u);
    for (size_t i = 0; i < raw.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(raw[i]);
        out[i * 2u]      = kHex[b >> 4];
        out[i * 2u + 1u] = kHex[b & 0xFu];
    }
    return out;
}

inline bool hex_decode(std::string_view hx, std::string& out) {
    out.clear();
    if (hx.size() % 2u != 0u) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.reserve(hx.size() / 2u);
    for (size_t i = 0; i < hx.size(); i += 2u) {
        int hi = nib(hx[i]);
        int lo = nib(hx[i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return true;
}

inline std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}

template<class Reply>
bool handle(const std::vector<std::string_view>& fields, const GGUFTokenizer* tok, Reply reply) {
    if (fields.empty()) return false;
    const std::string_view cmd = fields[0];
    if (cmd == "V") {
        try {
            if (!tok) {
                reply("@@ERR no_tokenizer");
            } else {
                const int32_t nv = tok->vocab_size();
                std::printf("@@VOCAB %d\n", nv);
                for (int32_t i = 0; i < nv; ++i) {
                    std::string hx = hex_encode(tok->piece_bytes(i, false));
                    std::printf("%s\n", hx.c_str());
                }
                std::fflush(stdout);
            }
        } catch (const std::exception& e) {
            reply("@@ERR failed V: " + one_line(e.what()));
        }
    } else if (cmd == "E" || cmd == "E0") {
        try {
            if (!tok) {
                reply("@@ERR no_tokenizer");
            } else {
                const std::string hx = fields.size() > 1 ? std::string(fields[1]) : std::string();
                std::string raw;
                if (fields.size() > 2 || (!hx.empty() && !hex_decode(hx, raw))) {
                    reply("@@ERR bad_hex");
                } else {
                    const bool parse_special = (cmd == "E");
                    auto ids = tok->encode(raw, false, parse_special);
                    std::string out = "@@IDS";
                    for (int32_t id : ids) out += " " + std::to_string(id);
                    reply(out);
                }
            }
        } catch (const std::exception& e) {
            reply("@@ERR failed " + std::string(cmd) + ": " + one_line(e.what()));
        }
    } else if (cmd == "TC") {
        const char* native_chat = tok ? tok->native_text_chat_family() : nullptr;
        const bool muse_effort = tok && tok->is_muse_arch() && fields.size() >= 2 &&
            (fields[1] == "low" || fields[1] == "medium" || fields[1] == "high" || fields[1] == "xhigh");
        if (!native_chat) {
            reply("@@ERR no_native_text_chat");
        } else if (fields.size() < 2 || (!muse_effort && fields[1] != "0" && fields[1] != "1")) {
            reply("@@ERR bad_native_text_chat");
        } else {
            try {
                std::vector<ChatMessage> messages;
                messages.reserve(fields.size() - 2);
                bool valid = true;
                for (size_t i = 2; i < fields.size(); ++i) {
                    const auto field = fields[i];
                    const auto colon = field.find(':');
                    const auto role = field.substr(0, colon);
                    std::string body;
                    if (colon == field.npos || (role != "system" && role != "user" && role != "assistant"
                            && !(role == "developer" && (tok->is_muse_arch() || std::string_view(native_chat) == "minicpm5")))
                            || !hex_decode(field.substr(colon + 1), body)) {
                        valid = false;
                        break;
                    }
                    messages.push_back({std::string(role), std::move(body)});
                }
                if (!valid) {
                    reply("@@ERR bad_native_text_chat");
                } else {
                    std::vector<int32_t> stops;
                    const auto ids = muse_effort ? tok->encode_chat_effort(messages, fields[1], &stops)
                                                 : tok->encode_chat(messages, fields[1] == "1", &stops);
                    std::string out = "@@CHAT ";
                    if (stops.empty()) out += "-";
                    for (size_t i = 0; i < stops.size(); ++i) {
                        if (i) out += ",";
                        out += std::to_string(stops[i]);
                    }
                    for (int32_t id : ids) out += " " + std::to_string(id);
                    reply(out);
                }
            } catch (const std::exception& e) {
                reply("@@ERR failed TC: " + one_line(e.what()));
            }
        }
    } else if (cmd == "D") {
        try {
            if (!tok) {
                reply("@@ERR no_tokenizer");
            } else {
                std::vector<int32_t> ids;
                const std::string err = cli::parse_token_fields(fields, 1, tok->vocab_size(), ids);
                if (!err.empty()) reply("@@ERR bad_request " + err);
                else reply("@@HEX " + hex_encode(tok->decode(ids, false)));
            }
        } catch (const std::exception& e) {
            reply("@@ERR failed D: " + one_line(e.what()));
        }
    } else {
        return false;
    }
    return true;
}

} // namespace b70::tokenizer_pipe
