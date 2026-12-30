#pragma once
// arcane/voice/voice_server.hpp
// Zero-third-party-dependency C++20 HTTP/1.1 + RFC 6455 WebSocket server
// exposing the Arcane Voice interface hooks:
//   GET  /health
//   GET  /v1/models
//   GET  /v1/audio/voices            (alias /audio/voices)
//   POST /v1/audio/speech            (alias /audio/speech)
//   POST /v1/audio/transcriptions    (alias /audio/transcriptions)
//   WS   /v1/audio/transcriptions/stream
// plus Pairing-token auth, exact-origin CORS / PNA, DNS-rebinding Host guard and DoS caps.
// Uses only C++20 stdlib, native sockets and local arcane/voice headers.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "voice_socket.hpp"
#ifdef _WIN32
#include "win_token.hpp"
#endif

#include "audio_io.hpp"
#include "g2p_en.hpp"
#include "stt_whisper.hpp"
#include "tts_kokoro.hpp"
#include "vad_silero.hpp"
#include "weights.hpp"

namespace arcane::voice::server {

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Configuration & validation
// ---------------------------------------------------------------------------
struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 0; // 0 = ephemeral
    std::string weights_dir = "/mnt/raid-models/models/voice";
    std::string cors_origins; // comma-separated exact origins, or "*"
    bool allow_private_network = false;
    std::string auth_token_file;
    size_t max_ws_sessions = 4;
    size_t max_tts_queue = 8;
    size_t max_http_conns = 16;
    size_t stt_threads = std::clamp<size_t>(tts::detail::physical_core_count(), 4, 16);
    size_t tts_threads = std::clamp<size_t>(tts::detail::physical_core_count(), 4, 16);
    std::string stt_language;  // for requests that name none; "" = detect, or English on an English-only model
    float stt_min_rms = 0.0f;  // quieter manual (vad:"off") WebSocket commits return no text; 0 = off
};

inline constexpr size_t kMaxHttpHeaderBytes = 16 * 1024;
inline constexpr size_t kMaxHttpHeaders = 64;
inline constexpr size_t kMaxSpeechJsonBytes = 512 * 1024;
inline constexpr size_t kMaxTranscribeBodyBytes = 32 * 1024 * 1024 + 64 * 1024;
inline constexpr size_t kMaxWsFrameBytes = 256 * 1024;
inline constexpr size_t kMaxWsMessageBytes = 1024 * 1024;
inline constexpr size_t kMaxWsAudioFrameBytes = 128 * 1024;
inline constexpr int kReadTimeoutMs = 15000;
inline constexpr int kWriteTimeoutMs = 15000;

#ifdef POLLRDHUP
inline constexpr short kPollRdHup = POLLRDHUP;
#elif defined(__linux__)
inline constexpr short kPollRdHup = 0x2000;
#else
inline constexpr short kPollRdHup = 0;
#endif

// ---------------------------------------------------------------------------
// Clean-room SHA-1 (FIPS 180-4), Base64, constant-time compare, UTF-8
// ---------------------------------------------------------------------------
namespace detail {

inline uint32_t rotl32(uint32_t x, unsigned n) { return (x << n) | (x >> (32 - n)); }

} // namespace detail

inline std::array<uint8_t, 20> sha1_digest(const uint8_t* data, size_t n) {
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    auto compress = [&](const uint8_t* p) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) | (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) | static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) w[i] = detail::rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
            const uint32_t tmp = detail::rotl32(a, 5) + f + e + k + w[i];
            e = d; d = c; c = detail::rotl32(b, 30); b = a; a = tmp;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
    };
    const size_t full = n / 64;
    for (size_t i = 0; i < full; ++i) compress(data + i * 64);
    uint8_t tail[128] = {};
    const size_t rem = n % 64;
    if (rem > 0) std::memcpy(tail, data + full * 64, rem);
    tail[rem] = 0x80u;
    const size_t blocks = rem < 56 ? 1 : 2;
    const uint64_t bits = static_cast<uint64_t>(n) * 8u;
    for (int i = 0; i < 8; ++i) tail[blocks * 64 - 1 - i] = static_cast<uint8_t>(bits >> (i * 8));
    compress(tail);
    if (blocks == 2) compress(tail + 64);
    std::array<uint8_t, 20> out{};
    for (int i = 0; i < 5; ++i) {
        out[i * 4] = static_cast<uint8_t>(h[i] >> 24);
        out[i * 4 + 1] = static_cast<uint8_t>(h[i] >> 16);
        out[i * 4 + 2] = static_cast<uint8_t>(h[i] >> 8);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i]);
    }
    return out;
}

inline std::array<uint8_t, 20> sha1_digest(std::string_view s) {
    return sha1_digest(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline std::string hex_lower(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(kHex[p[i] >> 4]);
        out.push_back(kHex[p[i] & 0xF]);
    }
    return out;
}

inline std::string sha1_hex(std::string_view s) {
    auto d = sha1_digest(s);
    return hex_lower(d.data(), d.size());
}

inline std::string base64_encode(const uint8_t* data, size_t n) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((n + 2) / 3) * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = i + 1 < n ? data[i + 1] : 0;
        const uint32_t b2 = i + 2 < n ? data[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(v >> 18) & 0x3F]);
        out.push_back(kTab[(v >> 12) & 0x3F]);
        out.push_back(i + 1 < n ? kTab[(v >> 6) & 0x3F] : '=');
        out.push_back(i + 2 < n ? kTab[v & 0x3F] : '=');
    }
    return out;
}

inline std::string base64_encode(std::string_view s) {
    return base64_encode(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

inline std::optional<std::vector<uint8_t>> base64_decode_strict(std::string_view s) {
    if (s.empty() || s.size() % 4 != 0) return std::nullopt;
    std::vector<uint8_t> out;
    out.reserve((s.size() / 4) * 3);
    for (size_t i = 0; i < s.size(); i += 4) {
        const bool last = (i + 4 == s.size());
        const int v0 = b64_val(static_cast<unsigned char>(s[i]));
        const int v1 = b64_val(static_cast<unsigned char>(s[i + 1]));
        if (v0 < 0 || v1 < 0) return std::nullopt;
        const bool pad2 = s[i + 2] == '=';
        const bool pad3 = s[i + 3] == '=';
        if (pad2 && (!pad3 || !last)) return std::nullopt;
        const int v2 = pad2 ? 0 : b64_val(static_cast<unsigned char>(s[i + 2]));
        const int v3 = pad3 ? 0 : b64_val(static_cast<unsigned char>(s[i + 3]));
        if (v2 < 0 || v3 < 0) return std::nullopt;
        if (!last && (pad2 || pad3)) return std::nullopt;
        // RFC 4648 §3.5: unused trailing padding bits must be zero (canonical base64).
        if (pad2 && (v1 & 0x0F) != 0) return std::nullopt;
        if (!pad2 && pad3 && (v2 & 0x03) != 0) return std::nullopt;
        const uint32_t v = (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12) |
                           (static_cast<uint32_t>(v2) << 6) | static_cast<uint32_t>(v3);
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        if (!pad2) out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        if (!pad3) out.push_back(static_cast<uint8_t>(v & 0xFF));
    }
    return out;
}

inline std::string format_url_authority(std::string_view host, uint16_t port) {
    std::string_view h = host;
    if (h.size() >= 2 && h.front() == '[' && h.back() == ']') h = h.substr(1, h.size() - 2);
    std::string out;
    if (h.find(':') != std::string_view::npos) {
        out.reserve(h.size() + 16);
        out.push_back('[');
        out.append(h);
        out.push_back(']');
    } else {
        out.reserve(h.size() + 16);
        out.append(h);
    }
    out.push_back(':');
    out += std::to_string(port);
    return out;
}

inline std::string websocket_accept(std::string_view key) {
    std::string s(key);
    s += "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const auto digest = sha1_digest(s);
    return base64_encode(digest.data(), digest.size());
}

inline bool constant_time_equal(std::string_view a, std::string_view b) {
    // Compare fixed-size hashes so neither content nor length short-circuits the loop.
    const auto ha = sha1_digest(a);
    const auto hb = sha1_digest(b);
    volatile uint8_t diff = 0;
    for (size_t i = 0; i < 20; ++i) diff |= static_cast<uint8_t>(ha[i] ^ hb[i]);
    return diff == 0;
}

inline bool is_valid_utf8(std::string_view s) {
    const auto* p = reinterpret_cast<const uint8_t*>(s.data());
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const uint8_t c = p[i];
        if (c < 0x80u) { ++i; continue; }
        size_t len = 0;
        uint32_t cp = 0;
        if ((c & 0xE0u) == 0xC0u) {
            if (c < 0xC2u) return false; // overlong 2-byte
            len = 2; cp = c & 0x1Fu;
        } else if ((c & 0xF0u) == 0xE0u) {
            len = 3; cp = c & 0x0Fu;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (c > 0xF4u) return false;
            len = 4; cp = c & 0x07u;
        } else {
            return false;
        }
        if (i + len > n) return false;
        for (size_t k = 1; k < len; ++k) {
            const uint8_t cc = p[i + k];
            if ((cc & 0xC0u) != 0x80u) return false;
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        if ((len == 3 && cp < 0x800u) || (len == 4 && cp < 0x10000u)) return false;
        if (cp >= 0xD800u && cp <= 0xDFFFu) return false;
        if (cp > 0x10FFFFu) return false;
        i += len;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Small string / JSON utilities
// ---------------------------------------------------------------------------
namespace detail {

inline std::string_view trim_view(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

inline std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

inline bool ieq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
        if (x != y) return false;
    }
    return true;
}

inline bool header_token_contains(std::string_view value, std::string_view token) {
    size_t pos = 0;
    while (pos <= value.size()) {
        const size_t comma = value.find(',', pos);
        const std::string_view part = trim_view(value.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos));
        if (ieq(part, token)) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

inline std::string json_escape(std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xF]);
                    out.push_back(kHex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

inline std::string json_num(double v) {
    if (!std::isfinite(v)) return "0";
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), v);
    if (r.ec != std::errc()) return "0";
    return std::string(buf, r.ptr);
}

inline bool parse_u64_str(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

inline bool parse_double_str(std::string_view s, double& out) {
    if (s.empty()) return false;
    auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc() && r.ptr == s.data() + s.size() && std::isfinite(out);
}

inline int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool url_decode(std::string_view s, std::string& out, bool plus_as_space) {
    out.clear();
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%') {
            if (i + 2 >= s.size()) return false;
            const int hi = hex_val(s[i + 1]), lo = hex_val(s[i + 2]);
            if (hi < 0 || lo < 0) return false;
            out.push_back(static_cast<char>((hi << 4) | lo));
            i += 2;
        } else if (plus_as_space && s[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(s[i]);
        }
    }
    return true;
}

inline bool valid_voice_id(std::string_view s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline std::string resolve_voice_alias(std::string_view voice) {
    if (voice == "default" || voice == "alloy") return "af_heart";
    if (voice == "nova") return "af_bella";
    if (voice == "onyx" || voice == "echo") return "am_adam";
    return std::string(voice);
}

inline std::map<std::string, std::string> voice_aliases_map() {
    return {{"default", "af_heart"}, {"alloy", "af_heart"}, {"nova", "af_bella"},
            {"onyx", "am_adam"}, {"echo", "am_adam"}};
}

inline std::string sanitize_header_value(std::string_view s, size_t max_len = 128) {
    std::string out;
    out.reserve(std::min(s.size(), max_len));
    for (unsigned char c : s) {
        if (out.size() >= max_len) break;
        if (c < 0x20u || c == 0x7Fu) continue; // strip CR, LF and all controls
        out.push_back(static_cast<char>(c));
    }
    while (!out.empty() && (out.front() == ' ' || out.front() == '\t')) out.erase(out.begin());
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return out;
}

} // namespace detail

inline void validate_config(const ServerConfig& cfg) {
    std::vector<std::string> origins;
    size_t pos = 0;
    while (pos <= cfg.cors_origins.size()) {
        const size_t comma = cfg.cors_origins.find(',', pos);
        const std::string_view part = detail::trim_view(
            std::string_view(cfg.cors_origins).substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
        if (!part.empty()) origins.emplace_back(part);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    const bool star = std::find(origins.begin(), origins.end(), "*") != origins.end();
    if (star && origins.size() > 1) {
        throw std::invalid_argument("--cors-origins must not mix '*' with explicit origins");
    }
    if (cfg.allow_private_network && (origins.empty() || star)) {
        throw std::invalid_argument("--allow-private-network requires a non-empty, explicit non-wildcard --cors-origins");
    }
    if (cfg.max_ws_sessions == 0) throw std::invalid_argument("--max-ws-sessions must be at least 1");
    if (cfg.max_http_conns == 0) throw std::invalid_argument("max_http_conns must be at least 1");
    if (cfg.stt_threads == 0 || cfg.tts_threads == 0) throw std::invalid_argument("stt/tts threads must be positive");
    if (!(cfg.stt_min_rms >= 0.0f && cfg.stt_min_rms < 1.0f)) throw std::invalid_argument("--stt-min-rms must be in [0, 1)");
}

// ---------------------------------------------------------------------------
// RFC 6455 server frame encoder (MASK=0, with encode header helpers for clients/tools)
// ---------------------------------------------------------------------------
inline std::vector<uint8_t> encode_ws_frame(uint8_t opcode, const uint8_t* payload, size_t n, bool fin = true) {
    std::vector<uint8_t> out;
    out.reserve(n + 10);
    out.push_back(static_cast<uint8_t>((fin ? 0x80u : 0u) | (opcode & 0x0Fu)));
    if (n <= 125) {
        out.push_back(static_cast<uint8_t>(n));
    } else if (n <= 0xFFFFu) {
        out.push_back(126);
        out.push_back(static_cast<uint8_t>((n >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>(n & 0xFF));
    } else {
        out.push_back(127);
        for (int i = 7; i >= 0; --i) out.push_back(static_cast<uint8_t>((static_cast<uint64_t>(n) >> (i * 8)) & 0xFF));
    }
    if (n > 0 && payload != nullptr) out.insert(out.end(), payload, payload + n);
    return out;
}

inline std::vector<uint8_t> encode_ws_frame(uint8_t opcode, std::string_view payload, bool fin = true) {
    return encode_ws_frame(opcode, reinterpret_cast<const uint8_t*>(payload.data()), payload.size(), fin);
}

// ---------------------------------------------------------------------------
// HTTP types & socket I/O helpers
// ---------------------------------------------------------------------------
namespace detail {

struct HttpRequest {
    std::string method, target, version, path, query;
    std::vector<std::pair<std::string, std::string>> headers; // lowercased name -> trimmed value
    std::map<std::string, std::string> query_params;
    std::string body; // binary-safe

    std::string header(std::string_view name) const {
        const std::string n = lower_ascii(name);
        for (const auto& [k, v] : headers) if (k == n) return v;
        return "";
    }
    std::string header_joined(std::string_view name) const {
        const std::string n = lower_ascii(name);
        std::string out;
        for (const auto& [k, v] : headers) {
            if (k != n) continue;
            if (!out.empty()) out += ", ";
            out += v;
        }
        return out;
    }
    bool has_header(std::string_view name) const {
        const std::string n = lower_ascii(name);
        for (const auto& [k, v] : headers) if (k == n) return true;
        return false;
    }
    size_t count_header(std::string_view name) const {
        const std::string n = lower_ascii(name);
        size_t c = 0;
        for (const auto& [k, v] : headers) if (k == n) ++c;
        return c;
    }
};

struct HttpResponse {
    int status = 200;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    bool close = false;

    void set(std::string key, std::string value) {
        headers.emplace_back(std::move(key), detail::sanitize_header_value(value, 4096));
    }
    void set_json(int code, const std::string& json) {
        status = code;
        body = json;
        set("Content-Type", "application/json");
    }
    void set_error(int code, std::string_view msg) {
        set_json(code, "{\"error\":\"" + json_escape(msg) + "\"}");
    }
};

inline const char* reason_phrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 426: return "Upgrade Required";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

inline bool send_all(net::Socket fd, const void* data, size_t n, int timeout_ms = kWriteTimeoutMs) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (off < n) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (rem <= 0) return false;
        pollfd pfd{fd, POLLOUT, 0};
        const int pr = net::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem, net::io_wait_ms)));
        if (pr < 0) { if (net::interrupted()) continue; return false; }
        if (pr == 0 && !net::probe_after_timeout) continue;
        if (pfd.revents & net::write_errors) return false;
#ifdef MSG_DONTWAIT
        const int sflags = net::send_flags | MSG_DONTWAIT;
#else
        const int sflags = net::send_flags;
#endif
        const auto s = net::send(fd, p + off, n - off, sflags);
        if (s < 0) { if (net::retry_io()) continue; return false; }
        if (s == 0) return false;
        off += static_cast<size_t>(s);
    }
    return true;
}

// Reads up to n bytes into buf (at least 1 byte). Returns number of bytes read (0 on timeout/EOF/err).
inline size_t recv_chunk(net::Socket fd, uint8_t* buf, size_t n, Clock::time_point deadline) {
    for (;;) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (rem <= 0) return 0;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = net::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(rem, net::io_wait_ms)));
        if (pr < 0) { if (net::interrupted()) continue; return 0; }
        if (pr == 0 && !net::probe_after_timeout) continue;
        const auto r = net::recv(fd, buf, n, 0);
        if (r < 0) { if (net::retry_io()) continue; return 0; }
        if (r == 0) return 0;
        return static_cast<size_t>(r);
    }
}

inline bool recv_exact(net::Socket fd, uint8_t* buf, size_t n) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(kReadTimeoutMs);
    size_t off = 0;
    while (off < n) {
        const size_t r = recv_chunk(fd, buf + off, n - off, deadline);
        if (r == 0) return false;
        off += r;
    }
    return true;
}

inline std::vector<uint8_t> build_ws_mask_frame(uint8_t opcode, std::string_view payload, uint32_t mask, bool fin = true) {
    std::vector<uint8_t> f = encode_ws_frame(opcode, payload, fin);
    // Set MASK=1 and append mask key (client-side framing helper used by tests and tools).
    const size_t hdr = f.size() - payload.size();
    const uint8_t key[4] = {static_cast<uint8_t>(mask >> 24), static_cast<uint8_t>(mask >> 16),
                            static_cast<uint8_t>(mask >> 8), static_cast<uint8_t>(mask)};
    std::vector<uint8_t> out;
    out.reserve(f.size() + 4);
    out.push_back(static_cast<uint8_t>(f[0]));
    if (hdr == 2) out.push_back(static_cast<uint8_t>(f[1] | 0x80u));
    else if (hdr == 4) { out.push_back(126 | 0x80u); out.push_back(f[2]); out.push_back(f[3]); }
    else { out.push_back(127 | 0x80u); for (size_t i = hdr - 8; i < hdr; ++i) out.push_back(f[i]); }
    out.insert(out.end(), key, key + 4);
    for (size_t i = 0; i < payload.size(); ++i) out.push_back(static_cast<uint8_t>(payload[i]) ^ key[i % 4]);
    return out;
}

} // namespace detail

// ---------------------------------------------------------------------------
// VoiceServer
// ---------------------------------------------------------------------------
class VoiceServer {
public:
    VoiceServer(ServerConfig cfg, g2p::G2P* g2p = nullptr, tts::KokoroTTS* tts = nullptr,
                stt::WhisperSTT* stt = nullptr, const vad::SileroV5Runner* vad = nullptr)
        : cfg_(std::move(cfg)), g2p_(g2p), tts_(tts), stt_(stt), vad_(vad) {
        validate_config(cfg_);
        if (stt_ != nullptr) (void)stt_->config().resolve_language(cfg_.stt_language); // fail at startup, not per request
        for (size_t pos = 0; pos <= cfg_.cors_origins.size();) {
            const size_t comma = cfg_.cors_origins.find(',', pos);
            const auto part = detail::trim_view(std::string_view(cfg_.cors_origins).substr(
                pos, comma == std::string::npos ? std::string::npos : comma - pos));
            if (!part.empty()) cors_list_.emplace_back(part);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        cors_wildcard_ = std::find(cors_list_.begin(), cors_list_.end(), "*") != cors_list_.end();
    }

    ~VoiceServer() { stop(); }

    VoiceServer(const VoiceServer&) = delete;
    VoiceServer& operator=(const VoiceServer&) = delete;

    static void validate_config(const ServerConfig& cfg) { server::validate_config(cfg); }
    static void validate_token_file(const std::string& path) { (void)read_token_file(path); }

    void start() {
        std::unique_lock<std::mutex> lk(lifecycle_mu_);
        (void)start_locked(lk);
    }

    uint64_t start_locked(std::unique_lock<std::mutex>& lk) {
        // If another thread is mid-teardown, wait for teardown to finish before starting.
        stop_done_cv_.wait(lk, [this] { return !stopping_in_progress_; });
        if (started_) return server_gen_;
        bound_port_.store(0, std::memory_order_release);
        server::validate_config(cfg_);
        {
            std::lock_guard<std::mutex> tlk(tts_mu_);
            tts_stopping_ = false;
            tts_running_ = false;
        }
        load_token_once();

        char port_str[16];
        std::snprintf(port_str, sizeof(port_str), "%u", static_cast<unsigned>(cfg_.port));
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_PASSIVE;
        addrinfo* res = nullptr;
        if (::getaddrinfo(cfg_.host.c_str(), port_str, &hints, &res) != 0 || res == nullptr) {
            throw std::runtime_error("cannot resolve bind host: " + cfg_.host);
        }
        net::Socket fd = net::invalid;
        for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
#ifdef SOCK_CLOEXEC
            fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
#else
            fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
#endif
            if (fd == net::invalid) continue;
#ifdef _WIN32
            // Windows SO_REUSEADDR can steal a live listener's address.
            bool opt_ok = ::SetHandleInformation(reinterpret_cast<HANDLE>(fd), HANDLE_FLAG_INHERIT, 0) &&
                          net::option(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
            ::fcntl(fd, F_SETFD, FD_CLOEXEC);
            bool opt_ok = net::option(fd, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
            if (opt_ok && ai->ai_family == AF_INET6) {
                opt_ok = net::option(fd, IPPROTO_IPV6, IPV6_V6ONLY, 0);
            }
            if (opt_ok && ::bind(fd, ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen)) == 0 && ::listen(fd, 128) == 0) break;
            net::close(fd);
            fd = net::invalid;
        }
        ::freeaddrinfo(res);
        if (fd == net::invalid) throw std::runtime_error("failed to bind/listen on " + cfg_.host);
#ifndef _WIN32
        const int lfl = ::fcntl(fd, F_GETFL, 0);
        if (lfl < 0 || ::fcntl(fd, F_SETFL, lfl | O_NONBLOCK) != 0) {
            net::close(fd);
            throw std::runtime_error("fcntl(O_NONBLOCK) failed on listen socket");
        }

#endif
        sockaddr_storage ss{};
        socklen_t slen = sizeof(ss);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) != 0) {
            net::close(fd);
            throw std::runtime_error("getsockname failed");
        }
        uint16_t bound_port_local = 0;
        std::string bound_ip_local;
        char ip_buf[INET6_ADDRSTRLEN] = {};
        if (ss.ss_family == AF_INET) {
            const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
            bound_port_local = ntohs(sin->sin_port);
            const uint32_t ip = ntohl(sin->sin_addr.s_addr);
            loopback_ = (ip >> 24) == 127;
            if (::inet_ntop(AF_INET, &sin->sin_addr, ip_buf, sizeof(ip_buf)) != nullptr) bound_ip_local = ip_buf;
        } else if (ss.ss_family == AF_INET6) {
            const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
            bound_port_local = ntohs(sin6->sin6_port);
            const auto& a = sin6->sin6_addr;
            loopback_ = IN6_IS_ADDR_LOOPBACK(&a) != 0;
            if (!loopback_ && IN6_IS_ADDR_V4MAPPED(&a)) {
                uint32_t ip = 0;
                std::memcpy(&ip, &a.s6_addr[12], 4);
                ip = ntohl(ip);
                loopback_ = (ip >> 24) == 127;
            }
            if (::inet_ntop(AF_INET6, &a, ip_buf, sizeof(ip_buf)) != nullptr) bound_ip_local = ip_buf;
        } else {
            net::close(fd);
            throw std::runtime_error("unexpected bound socket family");
        }
        bound_ip_ = std::move(bound_ip_local);

#ifdef _WIN32
        if (!accept_wait_.start(fd)) {
            net::close(fd);
            accept_wait_.reset();
            throw std::runtime_error("cannot create Windows listener events");
        }
#else
        int pfd[2];
#if defined(__linux__) && defined(O_CLOEXEC)
        if (::pipe2(pfd, O_CLOEXEC | O_NONBLOCK) != 0) {
#else
        if (::pipe(pfd) != 0) {
#endif
            net::close(fd);
            throw std::runtime_error("pipe failed");
        }
        for (int p : pfd) {
            ::fcntl(p, F_SETFD, FD_CLOEXEC);
            ::fcntl(p, F_SETFL, O_NONBLOCK);
        }
        wake_r_ = pfd[0];
        wake_w_ = pfd[1];
#endif
        listen_fd_ = fd;
        stopping_.store(false, std::memory_order_release);
        try {
            accept_thread_ = std::thread([this] { accept_loop(); });
        } catch (...) {
            started_ = false;
            bound_port_.store(0, std::memory_order_release);
            close_listener();
            stopping_.store(true, std::memory_order_release);
            throw;
        }
        // Publish started state, generation and port only once pipe + accept thread exist.
        started_ = true;
        ++server_gen_;
        bound_port_.store(bound_port_local, std::memory_order_release);
        return server_gen_;
    }

    void stop() { stop_gen(0); }

    // gen == 0 stops the current generation (or joins an in-progress teardown).
    // gen != 0 stops that exact generation only; a stale generation is a strict no-op.
    void stop_gen(uint64_t gen) {
        std::unique_lock<std::mutex> lk(lifecycle_mu_);
        if (gen != 0 && (stopped_gen_ >= gen || server_gen_ != gen)) return;
        if (stopping_in_progress_) {
            const uint64_t target_gen = (gen != 0) ? gen : server_gen_;
            stop_done_cv_.wait(lk, [this, target_gen] { return stopped_gen_ >= target_gen; });
            return;
        }
        if (!started_) return;
        stopping_in_progress_ = true;
        bound_port_.store(0, std::memory_order_release);
        stopping_.store(true, std::memory_order_release);
        wake_cv_.notify_all();
        {
            std::lock_guard<std::mutex> tlk(tts_mu_);
            tts_stopping_ = true;
        }
        tts_cv_.notify_all();
#ifdef _WIN32
        accept_wait_.stop();
#else
        if (wake_w_ >= 0) { const char b = 'x'; (void)!::write(wake_w_, &b, 1); }
#endif

        std::thread accept_th = std::move(accept_thread_);
        lk.unlock();

        struct DoneGuard {
            VoiceServer& self;
            ~DoneGuard() {
                {
                    std::lock_guard<std::mutex> lk(self.lifecycle_mu_);
                    self.started_ = false;
                    self.stopped_gen_ = self.server_gen_;
                    self.bound_port_.store(0, std::memory_order_release);
                    self.stopping_in_progress_ = false;
                }
                self.stop_done_cv_.notify_all();
                self.wake_cv_.notify_all();
            }
        } done_guard{*this};

        if (accept_th.joinable()) accept_th.join();
        {
            std::lock_guard<std::mutex> lk(workers_mu_);
            for (net::Socket fd : active_fds_) ::shutdown(fd, net::both);
        }
        std::vector<std::unique_ptr<WorkerEntry>> workers;
        {
            std::lock_guard<std::mutex> lk(workers_mu_);
            workers.swap(workers_);
        }
        for (auto& w : workers) if (w->t.joinable()) w->t.join();

        {
            std::lock_guard<std::mutex> wlk(workers_mu_);
            active_fds_.clear();
            http_conns_ = 0;
            ws_conns_ = 0;
        }
        {
            std::lock_guard<std::mutex> llk(lifecycle_mu_);
            close_listener();
        }
    }

    // Blocks until another thread calls stop() for the attached generation.
    void run_forever() {
        std::unique_lock<std::mutex> lk(lifecycle_mu_);
        const uint64_t my_gen = start_locked(lk);
        wake_cv_.wait(lk, [this, my_gen] {
            return stopping_.load(std::memory_order_acquire) || stopped_gen_ >= my_gen || server_gen_ != my_gen;
        });
        lk.unlock();
        stop_gen(my_gen);
    }

    uint16_t port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    std::string url() const { return "http://" + format_url_authority(cfg_.host, port()); }

private:
    // ---------------- Token loading & constant-time auth ----------------
    static std::string read_token_file(const std::string& path) {
#ifdef _WIN32
        const std::string data = win::read_private_file(path);
#else
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } guard{::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)};
        const int fd = guard.fd;
        if (fd < 0) throw std::runtime_error("cannot open --auth-token-file");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            throw std::runtime_error("--auth-token-file must be a regular file");
        }
        if ((st.st_mode & (S_IRGRP | S_IWGRP | S_IXGRP | S_IROTH | S_IWOTH | S_IXOTH)) != 0) {
            throw std::runtime_error("--auth-token-file must not be group/world accessible (use mode 0600)");
        }
        std::string data;
        char buf[1024];
        for (;;) {
            const ssize_t r = ::read(fd, buf, sizeof(buf));
            if (r < 0) { if (errno == EINTR) continue; throw std::runtime_error("cannot read --auth-token-file"); }
            if (r == 0) break;
            data.append(buf, static_cast<size_t>(r));
            if (data.size() > 64 * 1024) throw std::runtime_error("--auth-token-file too large");
        }
#endif
        const std::string_view trimmed = detail::trim_view(data);
        if (trimmed.empty()) throw std::runtime_error("--auth-token-file is empty");
        return std::string(trimmed);
    }

    void load_token_once() {
        token_.clear();
        const char* env = std::getenv("ARCANE_STUDIO_TOKEN"); // read once at server startup only
        if (env != nullptr && detail::trim_view(env).size() > 0) {
            token_ = std::string(detail::trim_view(env));
            return;
        }
        if (!cfg_.auth_token_file.empty()) token_ = read_token_file(cfg_.auth_token_file);
    }

    bool check_auth(const detail::HttpRequest& req, bool ws_upgrade) const {
        if (token_.empty()) return true;
        const std::string path = req.path;
        if (req.method == "OPTIONS" || ((req.method == "GET" || req.method == "HEAD") && path == "/health")) return true;

        const std::string auth = req.header("authorization");
        if (!auth.empty()) {
            const size_t sp = auth.find(' ');
            if (sp != std::string::npos && detail::ieq(std::string_view(auth).substr(0, sp), "Bearer")) {
                const std::string_view tok = detail::trim_view(std::string_view(auth).substr(sp + 1));
                if (!tok.empty() && constant_time_equal(tok, token_)) return true;
            }
        }
        const std::string pair(detail::trim_view(req.header("x-arcane-pair-token")));
        if (!pair.empty() && constant_time_equal(pair, token_)) return true;

        if (ws_upgrade) {
            const auto it = req.query_params.find("token");
            if (it != req.query_params.end() && !it->second.empty() && constant_time_equal(it->second, token_)) return true;
            const std::string proto = req.header("sec-websocket-protocol");
            size_t pos = 0;
            while (pos <= proto.size()) {
                const size_t comma = proto.find(',', pos);
                const std::string_view item = detail::trim_view(
                    std::string_view(proto).substr(pos, comma == std::string::npos ? std::string_view::npos : comma - pos));
                constexpr std::string_view p1 = "arcane-token.";
                constexpr std::string_view p2 = "openai-insecure-api-key.";
                std::string_view cand;
                if (item.starts_with(p1)) cand = item.substr(p1.size());
                else if (item.starts_with(p2)) cand = item.substr(p2.size());
                if (!cand.empty() && constant_time_equal(cand, token_)) return true;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        return false;
    }

    // Returns 0 (allowed), 400 (missing/duplicate/malformed Host) or 403 (valid non-loopback host).
    int check_host_header(const detail::HttpRequest& req) const {
        if (req.count_header("host") != 1) return 400;
        std::string h = detail::lower_ascii(std::string(detail::trim_view(req.header("host"))));
        if (h.empty()) return 400;
        for (unsigned char c : h) if (c <= 0x20u || c >= 0x7Fu) return 400;
        std::string name, port_part;
        bool port_present = false;
        if (h.front() == '[') {
            const size_t rb = h.find(']');
            if (rb == std::string::npos || rb <= 2) return 400;
            name = h.substr(0, rb + 1);
            for (size_t i = 1; i < rb; ++i) {
                const char c = name[i];
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || c == ':' || c == '.')) return 400;
            }
            const std::string inner = h.substr(1, rb - 1);
            uint8_t ip6[16];
            if (::inet_pton(AF_INET6, inner.c_str(), ip6) != 1) return 400; // strict IPv6 literal syntax
            const std::string rest = h.substr(rb + 1);
            if (!rest.empty()) {
                if (rest.front() != ':') return 400;
                port_part = rest.substr(1);
                port_present = true;
            }
        } else {
            const size_t colon = h.find(':');
            if (colon == std::string::npos) name = h;
            else {
                name = h.substr(0, colon);
                port_part = h.substr(colon + 1);
                port_present = true;
                if (port_part.find(':') != std::string::npos) return 400;
            }
            if (name.empty()) return 400;
            for (char c : name) {
                if (c == '[' || c == ']' || c == '/' || c == '@' || c == '?' || c == '#' || c == ',') return 400;
            }
        }
        if (port_present) {
            uint64_t p = 0;
            if (port_part.empty() || !detail::parse_u64_str(port_part, p) || p > 65535) return 400;
        }
        if (!loopback_) return 0;
        if (name == "localhost" || name == "127.0.0.1" || name == "[::1]" || name == "::1") return 0;
        if (!bound_ip_.empty()) {
            if (name == bound_ip_) return 0; // exact bound loopback IPv4 (e.g. 127.0.0.2)
            if (name.size() == bound_ip_.size() + 2 && name.front() == '[' &&
                name.compare(1, bound_ip_.size(), bound_ip_) == 0) return 0;
        }
        return 403;
    }

    // ---------------- CORS / PNA ----------------
    bool origin_allowed(std::string_view origin) const {
        if (origin.empty()) return false;
        if (cors_wildcard_) return true;
        return std::find(cors_list_.begin(), cors_list_.end(), origin) != cors_list_.end();
    }

    void apply_cors(const detail::HttpRequest& req, detail::HttpResponse& resp) const {
        if (cors_list_.empty()) return;
        resp.set("Vary", "Origin");
        resp.set("Access-Control-Expose-Headers",
                 "X-Arcane-Audio-Sample-Rate, X-Arcane-Audio-Channels, X-Arcane-Audio-Sample-Format, X-Arcane-Audio-Synth-Ms");
        const std::string origin = req.header("origin");
        if (origin.empty()) return;
        if (cors_wildcard_) {
            resp.set("Access-Control-Allow-Origin", "*");
            return;
        }
        if (!origin_allowed(origin)) return;
        resp.set("Access-Control-Allow-Origin", origin);
        const bool wants_pna = detail::ieq(detail::trim_view(req.header("access-control-request-private-network")), "true");
        if (cfg_.allow_private_network && wants_pna && origin != "*") {
            resp.set("Access-Control-Allow-Private-Network", "true");
        }
    }

    bool write_http_response(net::Socket fd, const detail::HttpRequest& req, detail::HttpResponse resp) const {
        apply_cors(req, resp);
        const bool is_head = req.method == "HEAD";
        const bool no_body = resp.status == 204;
        const std::string conn_hdr = req.header_joined("connection");
        const bool want_close = resp.close || stopping_.load(std::memory_order_acquire) ||
                                detail::header_token_contains(conn_hdr, "close") ||
                                (req.version == "HTTP/1.0" && !detail::header_token_contains(conn_hdr, "keep-alive"));
        std::string hdr = (req.version == "HTTP/1.0" ? "HTTP/1.0 " : "HTTP/1.1 ") + std::to_string(resp.status) + " " + detail::reason_phrase(resp.status) + "\r\n";
        bool has_ct = false, has_conn = false;
        for (const auto& [k, v] : resp.headers) {
            if (detail::ieq(k, "content-type")) has_ct = true;
            if (detail::ieq(k, "connection")) has_conn = true;
            hdr += k + ": " + detail::sanitize_header_value(v, 8192) + "\r\n";
        }
        if (!has_ct && resp.status != 204) hdr += "Content-Type: application/octet-stream\r\n";
        if (resp.status == 401) {
            bool has_www = false;
            for (const auto& [k, v] : resp.headers) if (detail::ieq(k, "www-authenticate")) has_www = true;
            if (!has_www) hdr += "WWW-Authenticate: Bearer\r\n";
        }
        if (!no_body) hdr += "Content-Length: " + std::to_string(resp.body.size()) + "\r\n";
        if (!has_conn) hdr += want_close ? "Connection: close\r\n" : "Connection: keep-alive\r\n";
        hdr += "\r\n";
        if (!detail::send_all(fd, hdr.data(), hdr.size())) return false;
        if (!no_body && !is_head && !resp.body.empty()) {
            if (!detail::send_all(fd, resp.body.data(), resp.body.size())) return false;
        }
        return !want_close;
    }

    // ---------------- Socket read / header parsing ----------------
    // Returns 0 on parsed request, -1 on clean EOF or idle timeout with zero bytes (no response),
    // and 1 when error_status holds an HTTP error status to send before closing.
    int read_http_headers(net::Socket fd, std::string& leftover, detail::HttpRequest& req, int& error_status) {
        size_t scan_from = 0;
        size_t hend = std::string::npos;
        const auto deadline = Clock::now() + std::chrono::milliseconds(kReadTimeoutMs);
        for (;;) {
            hend = leftover.find("\r\n\r\n", scan_from);
            if (hend != std::string::npos) {
                if (hend + 4 > kMaxHttpHeaderBytes) { error_status = 431; return 1; }
                break;
            }
            if (leftover.size() >= kMaxHttpHeaderBytes) { error_status = 431; return 1; }
            if (scan_from > leftover.size()) scan_from = 0;
            uint8_t buf[4096];
            const size_t n = detail::recv_chunk(fd, buf, sizeof(buf), deadline);
            if (n == 0) {
                if (leftover.empty()) return -1; // clean close or idle timeout before any bytes
                error_status = 408;
                return 1;
            }
            const size_t old_len = leftover.size();
            leftover.append(reinterpret_cast<const char*>(buf), n);
            scan_from = old_len >= 3 ? old_len - 3 : 0;
        }
        const std::string head = leftover.substr(0, hend);
        leftover.erase(0, hend + 4);

        const size_t line_end = head.find("\r\n");
        const std::string_view req_line = line_end == std::string::npos
            ? std::string_view(head) : std::string_view(head).substr(0, line_end);
        size_t p1 = req_line.find(' ');
        size_t p2 = p1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', p1 + 1);
        if (p1 == std::string_view::npos || p2 == std::string_view::npos || req_line.find(' ', p2 + 1) != std::string_view::npos ||
            p1 == 0 || p2 == p1 + 1) {
            error_status = 400;
            return 1;
        }
        req.method = std::string(req_line.substr(0, p1));
        req.target = std::string(req_line.substr(p1 + 1, p2 - p1 - 1));
        req.version = std::string(req_line.substr(p2 + 1));
        if (req.version != "HTTP/1.1" && req.version != "HTTP/1.0") { error_status = 400; return 1; }
        for (char c : req.method) if (c < 'A' || c > 'Z') { error_status = 400; return 1; }
        for (unsigned char c : req.target) if (c < 0x21u || c > 0x7Eu) { error_status = 400; return 1; }

        auto is_tchar = [](unsigned char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                   c == '!' || c == '#' || c == '$' || c == '%' || c == '&' || c == '\'' || c == '*' ||
                   c == '+' || c == '-' || c == '.' || c == '^' || c == '_' || c == '`' || c == '|' || c == '~';
        };
        size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
        size_t count = 0;
        while (pos < head.size()) {
            const size_t eol = head.find("\r\n", pos);
            const std::string_view line = eol == std::string::npos
                ? std::string_view(head).substr(pos) : std::string_view(head).substr(pos, eol - pos);
            if (line.empty() || line.front() == ' ' || line.front() == '\t') { error_status = 400; return 1; }
            const size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0) { error_status = 400; return 1; }
            for (size_t i = 0; i < colon; ++i) {
                if (!is_tchar(static_cast<unsigned char>(line[i]))) { error_status = 400; return 1; }
            }
            for (size_t i = colon + 1; i < line.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(line[i]);
                if ((c < 0x20u && c != '\t') || c == 0x7Fu) { error_status = 400; return 1; }
            }
            if (++count > kMaxHttpHeaders) { error_status = 431; return 1; }
            req.headers.emplace_back(detail::lower_ascii(line.substr(0, colon)),
                                     std::string(detail::trim_view(line.substr(colon + 1))));
            if (eol == std::string::npos) break;
            pos = eol + 2;
        }
        for (const char* singleton : {"content-length", "transfer-encoding", "content-type", "origin",
                                      "sec-websocket-key", "sec-websocket-version", "x-sample-rate",
                                      "x-response-format"}) {
            if (req.count_header(singleton) > 1) {
                error_status = 400;
                return 1;
            }
        }
        // Split target into decoded path + query params.
        const size_t qpos = req.target.find('?');
        const std::string_view raw_path = qpos == std::string::npos
            ? std::string_view(req.target) : std::string_view(req.target).substr(0, qpos);
        if (!detail::url_decode(raw_path, req.path, false)) { error_status = 400; return 1; }
        if (qpos != std::string::npos) {
            req.query = req.target.substr(qpos + 1);
            size_t qp = 0;
            while (qp <= req.query.size()) {
                const size_t amp = req.query.find('&', qp);
                const std::string_view kv = std::string_view(req.query).substr(
                    qp, amp == std::string::npos ? std::string::npos : amp - qp);
                if (!kv.empty()) {
                    const size_t eq = kv.find('=');
                    std::string key, val;
                    if (!detail::url_decode(kv.substr(0, eq), key, true)) { error_status = 400; return 1; }
                    if (eq != std::string_view::npos && !detail::url_decode(kv.substr(eq + 1), val, true)) {
                        error_status = 400;
                        return 1;
                    }
                    req.query_params.emplace(std::move(key), std::move(val));
                }
                if (amp == std::string::npos) break;
                qp = amp + 1;
            }
        }
        return 0;
    }

    bool read_body(net::Socket fd, std::string& leftover, size_t content_length, std::string& out) const {
        out.clear();
        out.reserve(std::min(content_length, size_t(65536)));
        if (!leftover.empty()) {
            const size_t take = std::min(leftover.size(), content_length);
            out.assign(leftover.data(), take);
            leftover.erase(0, take);
        }
        uint8_t buf[16384];
        const auto deadline = Clock::now() + std::chrono::milliseconds(kReadTimeoutMs);
        while (out.size() < content_length) {
            const size_t want = std::min(sizeof(buf), content_length - out.size());
            const size_t n = detail::recv_chunk(fd, buf, want, deadline);
            if (n == 0) return false;
            out.append(reinterpret_cast<const char*>(buf), n);
        }
        return true;
    }

    // ---------------- TTS admission gate (serialize Kokoro, bounded queue) ----------------
    bool tts_acquire() {
        std::unique_lock<std::mutex> lk(tts_mu_);
        if (tts_running_) {
            if (tts_waiting_ >= cfg_.max_tts_queue) return false;
            ++tts_waiting_;
            tts_cv_.wait(lk, [this] { return !tts_running_ || tts_stopping_; });
            --tts_waiting_;
            if (tts_stopping_) return false;
        }
        if (tts_stopping_) return false;
        tts_running_ = true;
        return true;
    }

    void tts_release() {
        {
            std::lock_guard<std::mutex> lk(tts_mu_);
            tts_running_ = false;
        }
        tts_cv_.notify_one();
    }

    struct TtsLease {
        VoiceServer& s;
        bool held;
        explicit TtsLease(VoiceServer& srv) : s(srv), held(srv.tts_acquire()) {}
        ~TtsLease() { if (held) s.tts_release(); }
    };

    // ---------------- Voice discovery ----------------
    std::vector<std::string> discover_voices() const {
        std::vector<std::string> out;
        const std::filesystem::path dir = std::filesystem::path(cfg_.weights_dir) / "kokoro-82m" / "voices";
        std::error_code ec;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code ec2;
            if (!it->is_regular_file(ec2)) continue;
            const std::filesystem::path p = it->path();
            if (p.extension() != ".safetensors") continue;
            const std::string stem = p.stem().string();
            if (detail::valid_voice_id(stem)) out.push_back(stem);
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        if (out.empty()) out.push_back("af_heart");
        return out;
    }

    std::string voice_list_json_array() const {
        std::string s = "[";
        const auto voices = discover_voices();
        for (size_t i = 0; i < voices.size(); ++i) {
            if (i) s += ",";
            s += "\"" + detail::json_escape(voices[i]) + "\"";
        }
        return s + "]";
    }

    // ---------------- Request handlers ----------------
    detail::HttpResponse handle_health() const {
        detail::HttpResponse resp;
        const bool ready = (tts_ != nullptr);
        resp.set_json(ready ? 200 : 503,
            "{\"status\":\"" + std::string(ready ? "ready" : "unready") + "\",\"backend\":\"arcane-voice\","
            "\"model\":\"kokoro-82m\",\"sample_rate\":24000,\"channels\":1,\"sample_format\":\"s16le\",\"voices\":" +
            voice_list_json_array() + ",\"formats\":[\"wav\",\"pcm\"],\"streaming\":true,\"loaded\":" +
            (ready ? "true" : "false") + ",\"stt_enabled\":" + (stt_ != nullptr ? "true" : "false") + "," +
            stt_model_json() + ",\"stt_stream_ws\":\"/v1/audio/transcriptions/stream\"}");
        return resp;
    }

    // "stt_model":...,"multilingual":... as advertised by /health and /v1/models.
    std::string stt_model_json() const {
        if (stt_ == nullptr) return "\"stt_model\":null,\"multilingual\":false";
        return "\"stt_model\":\"" + detail::json_escape(stt_->name()) + "\",\"multilingual\":" +
               (stt_->config().multilingual ? "true" : "false");
    }

    // OpenAI-style list of the loaded models.
    detail::HttpResponse handle_models() const {
        std::string data;
        if (tts_ != nullptr) data += "{\"id\":\"kokoro-82m\",\"object\":\"model\",\"owned_by\":\"arcane-voice\",\"type\":\"tts\"}";
        if (stt_ != nullptr) {
            std::string languages;
            if (stt_->config().multilingual) {
                for (const auto& [code, id] : stt_->config().languages) {
                    languages += (languages.empty() ? "\"" : ",\"") + detail::json_escape(code) + "\"";
                }
            } else {
                languages = "\"en\"";
            }
            data += std::string(data.empty() ? "" : ",") + "{\"id\":\"" + detail::json_escape(stt_->name()) +
                    "\",\"object\":\"model\",\"owned_by\":\"arcane-voice\",\"type\":\"stt\",\"multilingual\":" +
                    (stt_->config().multilingual ? "true" : "false") + ",\"languages\":[" + languages + "]}";
        }
        detail::HttpResponse resp;
        resp.set_json(200, "{\"object\":\"list\",\"data\":[" + data + "]," + stt_model_json() + "}");
        return resp;
    }

    static std::string voice_name_from_id(const std::string& id) {
        std::string rest = id;
        const size_t u = rest.find('_');
        if (u != std::string::npos && u + 1 < rest.size()) rest = rest.substr(u + 1);
        for (char& c : rest) if (c == '_' || c == '-') c = ' ';
        std::string out = rest;
        bool cap = true;
        for (char& c : out) {
            if (c == ' ') { cap = true; continue; }
            if (cap && c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            cap = false;
        }
        return out.empty() ? id : out;
    }

    detail::HttpResponse handle_voices() const {
        const auto ids = discover_voices();
        std::string arr = "[";
        for (size_t i = 0; i < ids.size(); ++i) {
            std::string gender = "unknown";
            if (ids[i].size() >= 2 && ids[i][1] == 'f') gender = "female";
            else if (ids[i].size() >= 2 && ids[i][1] == 'm') gender = "male";
            if (i) arr += ",";
            arr += "{\"id\":\"" + detail::json_escape(ids[i]) + "\",\"name\":\"" +
                   detail::json_escape(voice_name_from_id(ids[i])) + "\",\"gender\":\"" + gender + "\",\"language\":\"en-US\"}";
        }
        arr += "]";
        detail::HttpResponse resp;
        resp.set_json(200, "{\"backend\":\"arcane-voice\",\"model\":\"kokoro-82m\",\"default_voice\":\"af_heart\",\"voices\":" +
                          arr + ",\"aliases\":{\"default\":\"af_heart\",\"alloy\":\"af_heart\",\"nova\":\"af_bella\","
                                "\"onyx\":\"am_adam\",\"echo\":\"am_adam\"}}");
        return resp;
    }

    static void add_audio_headers(detail::HttpResponse& resp, const std::string& voice,
                                  size_t samples, double synth_ms, const std::string& req_id) {
        resp.set("X-Arcane-Audio-Sample-Rate", "24000");
        resp.set("X-Arcane-Audio-Channels", "1");
        resp.set("X-Arcane-Audio-Sample-Format", "s16le");
        resp.set("X-Arcane-Audio-Voice", voice);
        resp.set("X-Arcane-Audio-Backend", "arcane-voice");
        resp.set("X-Arcane-Audio-Duration-Ms", std::to_string(samples * 1000 / 24000));
        resp.set("X-Arcane-Audio-Synth-Ms", std::to_string(static_cast<long long>(std::llround(synth_ms))));
        if (!req_id.empty()) resp.set("X-Arcane-Request-Id", req_id);
    }

    bool client_disconnected(net::Socket fd) const {
        if (stopping_.load(std::memory_order_acquire)) return true;
        // Half-close (SHUT_WR) by the client is NOT a barge-in: only hard close/error disconnects.
        pollfd pfd{fd, 0, 0};
        const int r = net::poll(&pfd, 1, 0);
        if (r < 0) return !net::interrupted();
        return r > 0 && (pfd.revents & net::write_errors) != 0;
    }

    // Splits input into sentence-sized strings for incremental PCM streaming.
    // When keep_first is true, never merge the opening sentence into the next so first audio streams immediately.
    static std::vector<std::string> split_sentences(const std::string& text, bool keep_first = false) {
        std::vector<std::string> out;
        std::string cur;
        for (char c : text) {
            cur.push_back(c);
            if (c == '.' || c == '!' || c == '?' || c == '\n') {
                const auto t = detail::trim_view(cur);
                if (!t.empty()) out.emplace_back(t);
                cur.clear();
            }
        }
        const auto tail = detail::trim_view(cur);
        if (!tail.empty()) out.emplace_back(tail);
        // Merge tiny fragments so each chunk synthesizes at a reasonable size, cap ~240 chars.
        std::vector<std::string> merged;
        for (auto& s : out) {
            if (!merged.empty() && !(keep_first && merged.size() == 1) &&
                merged.back().size() + 1 + s.size() <= 240 && merged.back().size() < 60) {
                merged.back() += " " + s;
            } else {
                merged.push_back(std::move(s));
            }
        }
        return merged;
    }

    // Non-streaming or chunked PCM streaming synthesis. For streaming, returns true when the
    // streaming response (or abort) was fully handled on fd directly (caller must close fd).
    bool handle_speech(net::Socket fd, const detail::HttpRequest& req, detail::HttpResponse& resp, bool& raw_streamed) {
        raw_streamed = false;
        if (tts_ == nullptr || g2p_ == nullptr) {
            resp.set_error(503, "tts not loaded");
            resp.set("Retry-After", "1");
            return true;
        }
        using weights::json_detail::JsonValue;
        JsonValue root;
        try {
            if (!is_valid_utf8(req.body)) { resp.set_error(400, "JSON body must be valid UTF-8"); return true; }
            root = weights::json_detail::Parser(req.body.data(), req.body.data() + req.body.size()).parse_root();
        } catch (const std::exception&) {
            resp.set_error(400, "invalid JSON body");
            return true;
        }
        if (root.kind != JsonValue::Kind::Object) {
            resp.set_error(400, "JSON body must be an object");
            return true;
        }
        const auto find_field = [&](const char* k) -> const JsonValue* {
            auto it = root.obj.find(k);
            return it == root.obj.end() ? nullptr : &it->second;
        };

        const JsonValue* jin = find_field("input");
        if (jin == nullptr || jin->kind != JsonValue::Kind::String) {
            resp.set_error(400, "input is required and must be a string");
            return true;
        }
        const std::string& input = jin->text;
        if (input.empty() || input.size() > 32768 || input.find('\0') != std::string::npos || !is_valid_utf8(input)) {
            resp.set_error(400, "input must be non-empty, <= 32768 chars, valid UTF-8 and contain no NUL");
            return true;
        }
        std::string voice = "af_heart";
        if (const JsonValue* jv = find_field("voice")) {
            if (jv->kind != JsonValue::Kind::String) { resp.set_error(400, "voice must be a string"); return true; }
            voice = detail::resolve_voice_alias(jv->text);
        } else {
            voice = detail::resolve_voice_alias(voice);
        }
        if (!detail::valid_voice_id(voice)) { resp.set_error(400, "invalid voice name"); return true; }
        {
            std::error_code ec;
            const auto vp = std::filesystem::path(cfg_.weights_dir) / "kokoro-82m" / "voices" / (voice + ".safetensors");
            if (!std::filesystem::exists(vp, ec)) { resp.set_error(400, "unknown voice: " + voice); return true; }
        }
        double speed = 1.0;
        if (const JsonValue* js = find_field("speed")) {
            if (js->kind != JsonValue::Kind::Number || js->kind == JsonValue::Kind::Bool ||
                !detail::parse_double_str(js->text, speed) || speed < 0.25 || speed > 4.0) {
                resp.set_error(400, "speed must be a number in [0.25, 4.0]");
                return true;
            }
        }
        std::string format = "wav";
        if (const JsonValue* jf = find_field("response_format")) {
            if (jf->kind != JsonValue::Kind::String || (jf->text != "wav" && jf->text != "pcm")) {
                resp.set_error(400, "response_format must be 'wav' or 'pcm'");
                return true;
            }
            format = jf->text;
        }
        bool stream = false;
        if (const JsonValue* jst = find_field("stream")) {
            if (jst->kind != JsonValue::Kind::Bool) { resp.set_error(400, "stream must be a boolean"); return true; }
            stream = jst->b;
        }
        uint64_t seed = 0;
        if (const JsonValue* jsd = find_field("seed")) {
            try { seed = jsd->as_u64(); } catch (const std::exception&) {
                resp.set_error(400, "seed must be a non-negative uint64 integer");
                return true;
            }
        }
        const std::string req_id = detail::sanitize_header_value(req.header("x-arcane-request-id"));

        tts::SynthOptions sopt;
        sopt.speed = static_cast<float>(speed);
        sopt.seed = seed;

        if (stream && format == "pcm") {
            // Encode G2P/tokenizer outside synthesis so the synthesis lock is held per synthesize_ids call.
            // Surface G2P failures to the client rather than silently dropping sentences.
            std::vector<std::vector<int>> all_ids;
            try {
                for (const auto& sent : split_sentences(input, true)) {
                    const std::string ipa = g2p_->text_to_ipa(sent);
                    auto enc = tts_->tokenizer().encode(ipa);
                    if (enc.ids.empty()) continue;
                    auto parts = tts_->tokenizer().split(enc.ids, tts::KokoroTTS::kMaxTokens);
                    for (auto& p : parts) if (!p.empty()) all_ids.push_back(std::move(p));
                }
            } catch (const std::invalid_argument& e) {
                resp.set_error(400, std::string("G2P error: ") + e.what());
                return true;
            } catch (const std::exception& e) {
                resp.set_error(500, std::string("G2P error: ") + e.what());
                return true;
            }
            if (all_ids.empty()) {
                resp.set_error(400, "nothing to speak (no known phonemes)");
                return true;
            }

            // Acquire synthesis slot once before sending 200 headers so queue-full returns JSON 503,
            // and hold admission for the whole stream (mutual exclusion + barge-in check per chunk).
            TtsLease lease(*this);
            if (!lease.held) {
                resp.set_error(503, "tts queue full");
                resp.set("Retry-After", "1");
                return true;
            }
            const bool http10 = req.version == "HTTP/1.0";
            tts::SynthResult first_res;
            const auto first_t0 = Clock::now();
            try {
                if (!client_disconnected(fd)) first_res = tts_->synthesize_ids(all_ids[0], voice, sopt);
            } catch (const std::exception& e) {
                resp.set_error(500, e.what());
                return true;
            }
            const double first_synth_ms = std::chrono::duration<double, std::milli>(Clock::now() - first_t0).count();
            if (first_res.samples.empty()) { ::shutdown(fd, net::both); raw_streamed = true; return true; }

            // HTTP/1.0 clients must not receive chunked encoding: stream close-delimited PCM.
            std::string hdr = http10
                ? "HTTP/1.0 200 OK\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n"
                : "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n";
            detail::HttpResponse hmeta;
            hmeta.status = 200;
            add_audio_headers(hmeta, voice, 0, first_synth_ms, req_id);
            for (const auto& [k, v] : hmeta.headers) {
                if (k != "X-Arcane-Audio-Duration-Ms") hdr += k + ": " + v + "\r\n"; // unknown until end
            }
            detail::HttpResponse chdr;
            chdr.status = 200;
            apply_cors(req, chdr);
            for (const auto& [k, v] : chdr.headers) hdr += k + ": " + v + "\r\n";
            hdr += "\r\n";

            auto send_chunk_bytes = [&](const uint8_t* p, size_t n) -> bool {
                if (http10) return detail::send_all(fd, p, n);
                const size_t piece_cap = 16384; // even, <= 16 KiB
                while (n > 0) {
                    size_t take = std::min(n, piece_cap) & ~size_t(1); // keep s16le aligned
                    if (take == 0) break;
                    char hbuf[32];
                    const int hl = std::snprintf(hbuf, sizeof(hbuf), "%zx\r\n", take);
                    std::string frame(hbuf, static_cast<size_t>(hl));
                    frame.append(reinterpret_cast<const char*>(p), take);
                    frame += "\r\n";
                    if (!detail::send_all(fd, frame.data(), frame.size())) return false;
                    p += take;
                    n -= take;
                }
                return true;
            };

            if (!detail::send_all(fd, hdr.data(), hdr.size())) { raw_streamed = true; return true; }
            raw_streamed = true;
            {
                const auto pcm = encode_pcm16_le(first_res.samples);
                if (!send_chunk_bytes(pcm.data(), pcm.size())) { ::shutdown(fd, net::both); return true; }
            }
            for (size_t idx = 1; idx < all_ids.size(); ++idx) {
                // Barge-in guard before EVERY synthesize_ids chunk (POLLHUP/POLLERR/stop; SHUT_WR is fine).
                if (client_disconnected(fd)) { ::shutdown(fd, net::both); return true; }
                tts::SynthResult r;
                try {
                    r = tts_->synthesize_ids(all_ids[idx], voice, sopt);
                } catch (const std::exception&) {
                    ::shutdown(fd, net::both);
                    return true;
                }
                const auto pcm = encode_pcm16_le(r.samples);
                if (!send_chunk_bytes(pcm.data(), pcm.size())) { ::shutdown(fd, net::both); return true; }
            }
            if (!http10) (void)detail::send_all(fd, "0\r\n\r\n", 5);
            return true;
        }

        TtsLease lease(*this);
        if (!lease.held) {
            resp.set_error(503, "tts queue full");
            resp.set("Retry-After", "1");
            return true;
        }
        const auto t0 = Clock::now();
        try {
            tts::SynthResult r = tts_->synthesize_text(*g2p_, input, voice, sopt);
            const double synth_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            add_audio_headers(resp, voice, r.samples.size(), synth_ms, req_id);
            if (format == "wav") {
                const auto wav = encode_wav_pcm16(r.samples, tts::KokoroTTS::kSampleRate, 1);
                resp.set("Content-Type", "audio/wav");
                resp.body.assign(reinterpret_cast<const char*>(wav.data()), wav.size());
            } else {
                const auto pcm = encode_pcm16_le(r.samples);
                resp.set("Content-Type", "application/octet-stream");
                resp.body.assign(reinterpret_cast<const char*>(pcm.data()), pcm.size());
            }
            resp.status = 200;
        } catch (const std::invalid_argument& e) {
            resp.set_error(400, e.what());
        } catch (const std::exception& e) {
            resp.set_error(500, e.what());
        }
        return true;
    }

    // ---------------- Transcriptions (multipart / wav / raw pcm) ----------------
    struct MultipartPart {
        std::string name;
        std::string filename;
        std::string content_type;
        bool has_filename = false;
        std::string data;
    };

    static bool parse_disposition_params(std::string_view cd, std::string& name, std::string& filename, bool& has_filename) {
        // cd: form-data; name="file"; filename="a.wav"
        name.clear(); filename.clear(); has_filename = false;
        const size_t semi0 = cd.find(';');
        if (semi0 == std::string_view::npos) return false;
        if (!detail::ieq(detail::trim_view(cd.substr(0, semi0)), "form-data")) return false;
        size_t pos = semi0 + 1;
        std::vector<std::string> seen_keys;
        while (pos < cd.size()) {
            while (pos < cd.size() && (cd[pos] == ' ' || cd[pos] == '\t' || cd[pos] == ';')) ++pos;
            if (pos >= cd.size()) break;
            const size_t eq = cd.find('=', pos);
            if (eq == std::string_view::npos) return false;
            const std::string key = detail::lower_ascii(detail::trim_view(cd.substr(pos, eq - pos)));
            if (key.empty()) return false;
            for (const auto& k : seen_keys) if (k == key) return false; // duplicate parameter
            seen_keys.push_back(key);
            pos = eq + 1;
            std::string val;
            if (pos < cd.size() && cd[pos] == '"') {
                ++pos;
                bool closed = false;
                while (pos < cd.size()) {
                    if (cd[pos] == '\\' && pos + 1 < cd.size()) { val.push_back(cd[pos + 1]); pos += 2; continue; }
                    if (cd[pos] == '"') { ++pos; closed = true; break; }
                    val.push_back(cd[pos++]);
                }
                if (!closed) return false;
                while (pos < cd.size() && (cd[pos] == ' ' || cd[pos] == '\t')) ++pos;
                if (pos < cd.size() && cd[pos] != ';') return false;
            } else {
                const size_t semi = cd.find(';', pos);
                const std::string_view raw = cd.substr(pos, semi == std::string_view::npos ? std::string_view::npos : semi - pos);
                val = std::string(detail::trim_view(raw));
                if (val.empty()) return false;
                pos = semi == std::string_view::npos ? cd.size() : semi;
            }
            if (key == "name") name = val;
            else if (key == "filename") { filename = val; has_filename = true; }
        }
        return !name.empty();
    }

    static bool parse_multipart(const std::string& body, const std::string& boundary,
                                std::vector<MultipartPart>& parts, std::string& err) {
        if (boundary.empty() || boundary.size() > 70) { err = "invalid multipart boundary"; return false; }
        for (unsigned char c : boundary) {
            if (c < 0x20u || c >= 0x7Fu || c == '"') { err = "invalid multipart boundary character"; return false; }
        }
        const std::string delimiter = "--" + boundary;
        std::string_view sv(body.data(), body.size());
        if (!sv.starts_with(delimiter)) { err = "multipart body does not start with boundary"; return false; }
        size_t pos = delimiter.size();
        while (true) {
            if (pos + 2 <= sv.size() && sv.compare(pos, 2, "--") == 0) {
                // Strict closing delimiter: optional linear whitespace then CRLF or end of body.
                size_t tail = pos + 2;
                while (tail < sv.size() && (sv[tail] == ' ' || sv[tail] == '\t')) ++tail;
                if (tail == sv.size() || (tail + 2 <= sv.size() && sv.compare(tail, 2, "\r\n") == 0)) return true;
                err = "malformed multipart closing boundary";
                return false;
            }
            if (pos + 2 > sv.size() || sv.compare(pos, 2, "\r\n") != 0) { err = "malformed multipart delimiter line"; return false; }
            pos += 2;
            const size_t hdr_end = sv.find("\r\n\r\n", pos);
            if (hdr_end == std::string_view::npos || hdr_end - pos > 8192) { err = "multipart part headers invalid or too large"; return false; }
            std::string disp_name, filename, part_ct;
            bool has_filename = false;
            bool found_cd = false, found_ct = false;
            size_t lp = pos;
            while (lp < hdr_end) {
                const size_t eol = sv.find("\r\n", lp);
                const std::string_view line = sv.substr(lp, (eol == std::string_view::npos || eol > hdr_end) ? hdr_end - lp : eol - lp);
                const size_t colon = line.find(':');
                if (colon == std::string_view::npos || colon == 0) { err = "malformed multipart part header"; return false; }
                for (size_t i = 0; i < colon; ++i) {
                    const unsigned char c = static_cast<unsigned char>(line[i]);
                    if (c <= 0x20u || c >= 0x7Fu) { err = "malformed multipart part header name"; return false; }
                }
                const std::string_view hname = detail::trim_view(line.substr(0, colon));
                const std::string_view hval = detail::trim_view(line.substr(colon + 1));
                if (detail::ieq(hname, "content-disposition")) {
                    if (found_cd) { err = "duplicate Content-Disposition in multipart part"; return false; }
                    found_cd = true;
                    if (!parse_disposition_params(hval, disp_name, filename, has_filename)) {
                        err = "malformed Content-Disposition in multipart part";
                        return false;
                    }
                } else if (detail::ieq(hname, "content-type")) {
                    if (found_ct) { err = "duplicate Content-Type in multipart part"; return false; }
                    found_ct = true;
                    part_ct = std::string(hval);
                }
                if (eol == std::string_view::npos || eol >= hdr_end) break;
                lp = eol + 2;
            }
            if (!found_cd || disp_name.empty()) { err = "multipart part missing form-data name"; return false; }
            const size_t cstart = hdr_end + 4;
            const std::string marker = "\r\n" + delimiter;
            size_t bpos = sv.find(marker, cstart);
            while (bpos != std::string_view::npos) {
                const size_t after = bpos + marker.size();
                if (after + 2 <= sv.size() &&
                    (sv.compare(after, 2, "\r\n") == 0 || sv.compare(after, 2, "--") == 0)) {
                    break; // true delimiter line end (not a boundary prefix collision)
                }
                // Advance strictly forward; std::string_view::find is non-backtracking linear search.
                bpos = sv.find(marker, bpos + 2);
            }
            if (bpos == std::string_view::npos) { err = "unterminated multipart part"; return false; }
            if (parts.size() >= 16) { err = "multipart part count exceeds 16"; return false; }
            parts.push_back({std::move(disp_name), std::move(filename), std::move(part_ct), has_filename,
                             std::string(sv.substr(cstart, bpos - cstart))});
            pos = bpos + 2 + delimiter.size();
        }
    }

    static bool extract_boundary(std::string_view ct, std::string& boundary) {
        boundary.clear();
        const size_t semi = ct.find(';');
        if (semi == std::string_view::npos) return false;
        if (!detail::ieq(detail::trim_view(ct.substr(0, semi)), "multipart/form-data")) return false;
        size_t pos = semi;
        bool found = false;
        while (pos != std::string_view::npos) {
            ++pos;
            const size_t next_semi = ct.find(';', pos);
            std::string_view item = detail::trim_view(ct.substr(pos, next_semi == std::string_view::npos ? std::string_view::npos : next_semi - pos));
            const size_t eq = item.find('=');
            if (eq != std::string_view::npos && detail::ieq(detail::trim_view(item.substr(0, eq)), "boundary")) {
                if (found) { boundary.clear(); return false; } // duplicate boundary parameter
                found = true;
                std::string_view val = detail::trim_view(item.substr(eq + 1));
                if (val.size() >= 2 && val.front() == '"' && val.back() == '"') val = val.substr(1, val.size() - 2);
                boundary.assign(val);
            }
            pos = next_semi;
        }
        return found && !boundary.empty();
    }

    static std::vector<float> s16le_to_f32(std::string_view bytes) {
        const size_t n = bytes.size() / 2;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = static_cast<uint8_t>(bytes[i * 2]) |
                               (static_cast<uint16_t>(static_cast<uint8_t>(bytes[i * 2 + 1])) << 8);
            out[i] = static_cast<float>(static_cast<int16_t>(u)) / 32768.0f;
        }
        return out;
    }

    // RFC 2586 audio/L16: signed 16-bit linear PCM in network byte order (big-endian).
    static std::vector<float> s16be_to_f32(std::string_view bytes) {
        const size_t n = bytes.size() / 2;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = (static_cast<uint16_t>(static_cast<uint8_t>(bytes[i * 2])) << 8) |
                               static_cast<uint16_t>(static_cast<uint8_t>(bytes[i * 2 + 1]));
            out[i] = static_cast<float>(static_cast<int16_t>(u)) / 32768.0f;
        }
        return out;
    }

    static bool parse_mime_rate(std::string_view ct, bool& has_rate, uint64_t& rate) {
        has_rate = false;
        rate = 0;
        size_t pos = ct.find(';');
        while (pos != std::string_view::npos) {
            const size_t next_semi = ct.find(';', pos + 1);
            std::string_view item = detail::trim_view(ct.substr(
                pos + 1, next_semi == std::string_view::npos ? std::string_view::npos : next_semi - pos - 1));
            pos = next_semi;
            if (item.empty()) continue;
            const size_t eq = item.find('=');
            if (eq == std::string_view::npos) continue;
            if (!detail::ieq(detail::trim_view(item.substr(0, eq)), "rate")) continue;
            if (has_rate) return false;
            std::string_view val = detail::trim_view(item.substr(eq + 1));
            if (val.size() >= 2 && val.front() == '"' && val.back() == '"') val = val.substr(1, val.size() - 2);
            if (!detail::parse_u64_str(val, rate)) return false;
            has_rate = true;
        }
        return true;
    }

    static bool parse_mime_channels(std::string_view ct, bool& has_channels, uint64_t& channels) {
        has_channels = false;
        channels = 0;
        size_t pos = ct.find(';');
        while (pos != std::string_view::npos) {
            const size_t next_semi = ct.find(';', pos + 1);
            std::string_view item = detail::trim_view(ct.substr(
                pos + 1, next_semi == std::string_view::npos ? std::string_view::npos : next_semi - pos - 1));
            pos = next_semi;
            if (item.empty()) continue;
            const size_t eq = item.find('=');
            if (eq == std::string_view::npos) continue;
            if (!detail::ieq(detail::trim_view(item.substr(0, eq)), "channels")) continue;
            if (has_channels) return false;
            std::string_view val = detail::trim_view(item.substr(eq + 1));
            if (val.size() >= 2 && val.front() == '"' && val.back() == '"') val = val.substr(1, val.size() - 2);
            if (!detail::parse_u64_str(val, channels)) return false;
            has_channels = true;
        }
        return true;
    }

    detail::HttpResponse handle_transcriptions(const detail::HttpRequest& req) {
        detail::HttpResponse resp;
        if (stt_ == nullptr) {
            resp.set_error(503, "stt not loaded");
            resp.set("Retry-After", "1");
            return resp;
        }
        std::string language = "";
        std::string format = "json";
        stt::TranscribeOptions topt;
        if (const auto it = req.query_params.find("language"); it != req.query_params.end()) language = it->second;
        if (const auto it = req.query_params.find("task"); it != req.query_params.end()) topt.task = it->second;
        if (const auto it = req.query_params.find("response_format"); it != req.query_params.end()) format = it->second;
        else if (!req.header("x-response-format").empty()) format = req.header("x-response-format");

        const std::string ct_full = req.header("content-type");
        const std::string ct_base = detail::lower_ascii(detail::trim_view(std::string_view(ct_full).substr(0, ct_full.find(';'))));
        constexpr uint64_t kMaxAudioSr = 192000, kMinAudioSr = 8000;
        constexpr size_t kMax16kSamples = 16000 * 600; // 10 minutes max at 16 kHz

        std::string eff_ct;
        const std::string* raw_src = &req.body;
        std::vector<MultipartPart> parts;
        std::vector<float> pcm;
        uint32_t in_sr = 16000;

        try {
            if (ct_base == "multipart/form-data") {
                std::string boundary;
                if (!extract_boundary(ct_full, boundary)) { resp.set_error(400, "missing or invalid multipart boundary"); return resp; }
                std::string err;
                if (!parse_multipart(req.body, boundary, parts, err)) { resp.set_error(400, err); return resp; }
                const MultipartPart* file_part = nullptr;
                for (const auto& p : parts) {
                    if (p.name == "file" && file_part == nullptr) file_part = &p;
                    else if (p.name == "language") language = std::string(detail::trim_view(p.data));
                    else if (p.name == "task") topt.task = std::string(detail::trim_view(p.data));
                    else if (p.name == "response_format") format = std::string(detail::trim_view(p.data));
                }
                if (file_part == nullptr) { resp.set_error(400, "multipart field 'file' is required"); return resp; }
                eff_ct = file_part->content_type.empty() ? "audio/wav" : file_part->content_type;
                raw_src = &file_part->data;
            } else {
                eff_ct = ct_full;
            }

            // Both throw std::invalid_argument, reported as 400 below. An empty language means the
            // server default; "auto" asks for detection even if the default is a fixed language.
            topt.language = language.empty() ? cfg_.stt_language : language;
            (void)stt_->config().resolve_language(topt.language);
            (void)stt_->config().resolve_task(topt.task);
            if (!(format == "json" || format == "text" || format == "verbose_json")) {
                resp.set_error(400, "response_format must be json, text or verbose_json");
                return resp;
            }

            const std::string eff_base = detail::lower_ascii(detail::trim_view(
                std::string_view(eff_ct).substr(0, eff_ct.find(';'))));
            if (eff_base == "audio/pcm" || eff_base == "audio/s16le" || eff_base == "audio/l16") {
                const std::string_view bytes(raw_src->data(), raw_src->size());
                if (bytes.empty() || bytes.size() % 2 != 0) {
                    resp.set_error(400, "raw pcm must be non-empty even-length 16-bit samples");
                    return resp;
                }
                bool has_mime_rate = false;
                uint64_t mime_rate = 0;
                if (!parse_mime_rate(eff_ct, has_mime_rate, mime_rate)) {
                    resp.set_error(400, "invalid or duplicate MIME rate parameter");
                    return resp;
                }
                bool has_mime_channels = false;
                uint64_t mime_channels = 0;
                if (!parse_mime_channels(eff_ct, has_mime_channels, mime_channels) ||
                    (has_mime_channels && mime_channels != 1)) {
                    resp.set_error(400, "only mono raw PCM (channels=1) is supported");
                    return resp;
                }
                uint64_t sr = 16000;
                if (has_mime_rate) sr = mime_rate;
                if (const auto it = req.query_params.find("sample_rate"); it != req.query_params.end()) {
                    uint64_t qsr = 0;
                    if (!detail::parse_u64_str(it->second, qsr)) { resp.set_error(400, "invalid sample_rate"); return resp; }
                    if (has_mime_rate && qsr != mime_rate) { resp.set_error(400, "MIME rate and query sample_rate disagree"); return resp; }
                    sr = qsr;
                }
                const std::string hdr_sr = req.header("x-sample-rate");
                if (!hdr_sr.empty()) {
                    uint64_t hsr = 0;
                    if (!detail::parse_u64_str(hdr_sr, hsr)) { resp.set_error(400, "invalid X-Sample-Rate"); return resp; }
                    if (has_mime_rate && hsr != mime_rate) { resp.set_error(400, "MIME rate and X-Sample-Rate disagree"); return resp; }
                    if (req.query_params.find("sample_rate") == req.query_params.end()) sr = hsr;
                }
                if (sr < kMinAudioSr || sr > kMaxAudioSr) {
                    resp.set_error(400, "sample_rate must be in [8000, 192000]");
                    return resp;
                }
                in_sr = static_cast<uint32_t>(sr);
                // Estimated 16 kHz output size checked BEFORE decoding/resampling allocations grow unbounded.
                const long double est_out = std::ceil(static_cast<long double>(bytes.size() / 2) * 16000.0L / static_cast<long double>(in_sr));
                if (est_out > static_cast<long double>(kMax16kSamples)) {
                    resp.set_error(413, "audio duration exceeds 600s limit");
                    return resp;
                }
                pcm = eff_base == "audio/l16" ? s16be_to_f32(bytes) : s16le_to_f32(bytes);
            } else if (eff_base == "audio/wav" || eff_base == "audio/x-wav" || eff_base == "audio/wave") {
                WavData w = read_wav_bytes(
                    reinterpret_cast<const uint8_t*>(raw_src->data()), raw_src->size(), 600.0);
                if (w.sample_rate < kMinAudioSr || w.sample_rate > kMaxAudioSr) {
                    resp.set_error(400, "WAV sample_rate must be in [8000, 192000]");
                    return resp;
                }
                pcm = std::move(w.samples);
                in_sr = w.sample_rate;
            } else {
                resp.set_error(415, ct_base == "multipart/form-data"
                    ? "multipart file must be WAV or audio/pcm" : "unsupported Content-Type for transcriptions");
                return resp;
            }
            if (pcm.empty()) { resp.set_error(400, "empty audio"); return resp; }
            const long double expected_out_samples = std::ceil(
                static_cast<long double>(pcm.size()) * 16000.0L / static_cast<long double>(in_sr));
            if (!(expected_out_samples > 0.0L) || expected_out_samples > static_cast<long double>(kMax16kSamples)) {
                resp.set_error(413, "audio duration exceeds 600s limit");
                return resp;
            }
        } catch (const std::bad_alloc&) {
            resp.set_error(500, "out of memory while preparing audio");
            return resp;
        } catch (const std::exception& e) {
            // WAV/mime parsing errors (std::runtime_error from read_wav_bytes, etc.) are bad input.
            resp.set_error(400, e.what());
            return resp;
        }

        std::vector<float> pcm16k;
        try {
            pcm16k = in_sr == 16000 ? std::move(pcm) : resample_kaiser(pcm, in_sr, 16000);
        } catch (const std::invalid_argument& e) {
            resp.set_error(400, e.what());
            return resp;
        } catch (const std::exception& e) {
            resp.set_error(500, e.what());
            return resp;
        }

        stt::Transcript t;
        try {
            topt.return_timestamps = (format == "verbose_json");
            t = stt_->transcribe(pcm16k, topt);
        } catch (const std::invalid_argument& e) {
            resp.set_error(400, e.what());
            return resp;
        } catch (const std::exception& e) {
            resp.set_error(500, e.what());
            return resp;
        }

        if (format == "text") {
            resp.status = 200;
            resp.set("Content-Type", "text/plain; charset=utf-8");
            resp.body = t.text;
        } else if (format == "json") {
            // English-only models keep the original {"text":...} unless the request named a language.
            std::string body = "{\"text\":\"" + detail::json_escape(t.text) + "\"";
            if (stt_->multilingual() || !language.empty()) body += ",\"language\":\"" + detail::json_escape(t.language) + "\"";
            resp.set_json(200, body + "}");
        } else {
            const size_t windows = stt::WhisperSTT::split_windows(pcm16k).size();
            std::string segs = "[";
            for (size_t i = 0; i < t.segments.size(); ++i) {
                const auto& s = t.segments[i];
                if (i) segs += ",";
                segs += "{\"id\":" + std::to_string(s.id) + ",\"start\":" + detail::json_num(s.start_s) +
                        ",\"end\":" + detail::json_num(s.end_s) + ",\"text\":\"" + detail::json_escape(s.text) + "\"}";
            }
            segs += "]";
            resp.set_json(200,
                "{\"task\":\"" + detail::json_escape(topt.task) + "\",\"language\":\"" + detail::json_escape(t.language) +
                "\",\"text\":\"" + detail::json_escape(t.text) +
                "\",\"duration\":" + detail::json_num(t.audio_s) + ",\"segments\":" + segs +
                ",\"language_probability\":" + detail::json_num(static_cast<double>(t.language_prob)) +
                ",\"no_speech_prob\":" + detail::json_num(static_cast<double>(t.no_speech_prob)) +
                ",\"avg_logprob\":" + detail::json_num(static_cast<double>(t.avg_logprob)) +
                ",\"x_arcane\":{\"model\":\"" +
                // The published name of the default model predates configurable directories.
                (stt_->name() == "whisper-tiny-en" ? "whisper-tiny.en" : detail::json_escape(stt_->name())) + "\",\"device\":\"cpu\",\"windows\":" + std::to_string(windows) +
                ",\"transcribe_s\":" + detail::json_num(t.timings.total_ms / 1000.0) + "}}");
        }
        return resp;
    }

    // ---------------- WebSocket session ----------------
    class WsSession {
    public:
        WsSession(net::Socket fd, stt::WhisperSTT* stt, const vad::SileroV5Runner* vad_tmpl, const ServerConfig& cfg)
            : fd_(fd), stt_(stt), vad_tmpl_(vad_tmpl), default_language_(cfg.stt_language) {
            topt_.language = default_language_;
            topt_.min_rms = cfg.stt_min_rms; // only manual commits use it
            rebuild_vad_or_throw();
        }

        void run() {
            // Emit the required ready event on connect. "multilingual" tells the client up front
            // whether a config with a non-English language can succeed.
            send_text("{\"type\":\"ready\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"" +
                      detail::json_escape(vad_mode_) + "\",\"multilingual\":" +
                      (stt_->multilingual() ? "true" : "false") + "}");
            for (;;) {
                if (write_failed_.load(std::memory_order_acquire)) return;
                uint8_t hdr[2];
                if (!detail::recv_exact(fd_, hdr, 2)) return;
                const bool fin = (hdr[0] & 0x80u) != 0;
                const uint8_t rsv = hdr[0] & 0x70u;
                const uint8_t opcode = hdr[0] & 0x0Fu;
                const bool masked = (hdr[1] & 0x80u) != 0;
                if (rsv != 0 || !masked) { close_with(1002); return; }
                uint64_t len = hdr[1] & 0x7Fu;
                if (len == 126) {
                    uint8_t e[2];
                    if (!detail::recv_exact(fd_, e, 2)) return;
                    len = (static_cast<uint64_t>(e[0]) << 8) | e[1];
                    // RFC 6455 §5.2: minimal length encoding required.
                    if (len < 126) { close_with(1002); return; }
                } else if (len == 127) {
                    uint8_t e[8];
                    if (!detail::recv_exact(fd_, e, 8)) return;
                    if (e[0] & 0x80u) { close_with(1002); return; } // MSB of 64-bit length must be 0
                    len = 0;
                    for (int i = 0; i < 8; ++i) len = (len << 8) | e[i];
                    if (len <= 0xFFFFu) { close_with(1002); return; } // must not fit in 16-bit length
                }
                const bool is_control = (opcode & 0x08u) != 0;
                if (is_control) {
                    if ((opcode != 0x8 && opcode != 0x9 && opcode != 0xA) || !fin || len > 125) {
                        close_with(1002);
                        return;
                    }
                } else if (opcode != 0x0 && opcode != 0x1 && opcode != 0x2) {
                    close_with(1002);
                    return;
                }
                if (len > kMaxWsFrameBytes) { close_with(1009); return; }

                // Message size guard for data frames (before allocating/reading the payload).
                uint64_t prospective = len;
                if (!is_control) {
                    if (opcode == 0x1 || opcode == 0x2) {
                        if (frag_active_) { close_with(1002); return; }
                        prospective = len;
                    } else { // continuation 0x0
                        if (!frag_active_) { close_with(1002); return; }
                        prospective = static_cast<uint64_t>(frag_buf_.size()) + len;
                    }
                    if (prospective > kMaxWsMessageBytes) { close_with(1009); return; }
                }

                uint8_t mask[4];
                if (!detail::recv_exact(fd_, mask, 4)) return;
                std::vector<uint8_t> payload;
                if (len > 0) {
                    payload.resize(static_cast<size_t>(len));
                    if (!detail::recv_exact(fd_, payload.data(), payload.size())) return;
                }
                for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask[i % 4];

                if (is_control) {
                    if (opcode == 0x9) {
                        send_frame(0xA, reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
                    } else if (opcode == 0xA) {
                        // unsolicited pong: ignored
                    } else { // Close 0x8
                        if (payload.size() == 1) { close_with(1002); return; }
                        if (payload.empty()) {
                            // Empty Close frame: reply with an empty Close (not a fake 1005 code).
                            echo_close_and_finish(nullptr, 0);
                            return;
                        }
                        const uint16_t code = static_cast<uint16_t>(
                            (static_cast<uint16_t>(payload[0]) << 8) | payload[1]);
                        if (!is_valid_close_code(code)) { close_with(1002); return; }
                        if (!is_valid_utf8(std::string_view(
                                reinterpret_cast<const char*>(payload.data() + 2), payload.size() - 2))) {
                            close_with(1007);
                            return;
                        }
                        echo_close_and_finish(payload.data(), payload.size());
                        return;
                    }
                    if (write_failed_.load(std::memory_order_acquire)) return;
                    continue;
                }

                // Data frame state machine
                if (opcode == 0x1 || opcode == 0x2) {
                    if (fin) {
                        if (opcode == 0x1) {
                            const std::string_view text(reinterpret_cast<const char*>(payload.data()), payload.size());
                            if (!is_valid_utf8(text)) { close_with(1007); return; }
                            handle_text(text);
                        } else {
                            handle_binary(payload.data(), payload.size());
                        }
                    } else {
                        frag_active_ = true;
                        frag_opcode_ = opcode;
                        frag_buf_.clear();
                        frag_buf_.insert(frag_buf_.end(), payload.begin(), payload.end());
                    }
                } else { // 0x0 continuation
                    frag_buf_.insert(frag_buf_.end(), payload.begin(), payload.end());
                    if (fin) {
                        frag_active_ = false;
                        if (frag_opcode_ == 0x1) {
                            const std::string_view text(reinterpret_cast<const char*>(frag_buf_.data()), frag_buf_.size());
                            if (!is_valid_utf8(text)) { close_with(1007); return; }
                            handle_text(text);
                        } else {
                            handle_binary(frag_buf_.data(), frag_buf_.size());
                        }
                        frag_buf_.clear();
                    }
                }
                if (write_failed_.load(std::memory_order_acquire)) return;
            }
        }

    private:
        static bool is_valid_close_code(uint16_t code) {
            // RFC 6455 §7.4.1: 1000..1003, 1007..1011 and registered/private 3000..4999 only.
            return (code >= 1000 && code <= 1003) || (code >= 1007 && code <= 1011) ||
                   (code >= 3000 && code <= 4999);
        }

        void send_frame(uint8_t opcode, const uint8_t* data, size_t n) {
            std::vector<uint8_t> frame = encode_ws_frame(opcode, data, n);
            std::lock_guard<std::mutex> lk(send_mu_);
            if (!detail::send_all(fd_, frame.data(), frame.size())) {
                // A partial frame on the wire desyncs the stream: abort the session immediately.
                write_failed_.store(true, std::memory_order_release);
                ::shutdown(fd_, net::both);
            }
        }

        void send_text(std::string_view text) {
            send_frame(0x1, reinterpret_cast<const uint8_t*>(text.data()), text.size());
        }

        void send_error(const std::string& msg) {
            send_text("{\"type\":\"error\",\"error\":\"" + detail::json_escape(msg) +
                      "\",\"message\":\"" + detail::json_escape(msg) + "\"}");
        }

        void send_error_code(const std::string& code, const std::string& msg) {
            send_text("{\"type\":\"error\",\"code\":\"" + detail::json_escape(code) +
                      "\",\"error\":\"" + detail::json_escape(msg) +
                      "\",\"message\":\"" + detail::json_escape(msg) + "\"}");
        }

        void close_with(uint16_t code) {
            {
                std::lock_guard<std::mutex> lk(send_mu_);
                if (close_sent_) return;
                close_sent_ = true;
            }
            uint8_t body[2] = {static_cast<uint8_t>(code >> 8), static_cast<uint8_t>(code & 0xFF)};
            std::vector<uint8_t> f = encode_ws_frame(0x8, body, 2);
            detail::send_all(fd_, f.data(), f.size(), 2000);
            ::shutdown(fd_, net::write_side);
        }

        // The stream refused input the resampler has already consumed, so the audio has a gap that
        // cannot be repaired. Report it and end the session.
        void fail_backpressure(const char* op, const stt::StreamBackpressure& e) {
            std::string msg = std::string(op) + ": " + e.what();
            try {
                std::rethrow_if_nested(e);
            } catch (const std::exception& ne) {
                msg += std::string("; cause: ") + ne.what();
            } catch (...) {
                msg += "; cause: unknown error";
            }
            send_error_code("stream_backpressure", msg);
            close_with(1011);
            write_failed_.store(true, std::memory_order_release); // run() returns; nothing else is sent
        }

        void echo_close_and_finish(const uint8_t* data, size_t n) {
            {
                std::lock_guard<std::mutex> lk(send_mu_);
                if (close_sent_) return;
                close_sent_ = true;
            }
            std::vector<uint8_t> f = encode_ws_frame(0x8, data, n);
            detail::send_all(fd_, f.data(), f.size(), 2000);
            ::shutdown(fd_, net::write_side);
        }

        std::unique_ptr<stt::StreamingVadStt> make_vad(const stt::StreamingConfig& cfg, const stt::TranscribeOptions& topt) {
            auto nv = std::make_unique<stt::StreamingVadStt>(*stt_, *vad_tmpl_, cfg, topt);
            nv->set_on_vad_transition([this](bool in_speech, uint64_t t_ms, float prob) {
                if (write_failed_.load(std::memory_order_acquire)) return;
                send_text("{\"type\":\"vad\",\"state\":\"" + std::string(in_speech ? "speech_start" : "speech_end") +
                          "\",\"t_ms\":" + std::to_string(t_ms + t_offset_ms_) + ",\"prob\":" +
                          detail::json_num(prob) + "}");
            });
            return nv;
        }

        void rebuild_vad_or_throw() {
            vad_ = make_vad(scfg_, topt_);
        }

        // Extra member of "final" events. English-only sessions that never named a language keep
        // the events they always had; nothing is claimed when no language was determined.
        std::string language_member(const std::string& language) const {
            if (language.empty() || (!stt_->config().multilingual && !language_requested_)) return {};
            return ",\"language\":\"" + detail::json_escape(language) + "\"";
        }

        void send_stt_events(const std::vector<stt::SttEvent>& events, const char* final_reason) {
            for (const auto& e : events) {
                if (write_failed_.load(std::memory_order_acquire)) return;
                uint64_t rev = rev_offset_ + e.rev;
                if (rev <= last_rev_) rev = last_rev_ + 1;
                last_rev_ = rev;
                manual_rev_ = std::max(manual_rev_, rev);
                last_t1_ms_ = std::max(last_t1_ms_, e.t1_ms + t_offset_ms_);
                const uint64_t t0 = e.t0_ms + t_offset_ms_, t1 = e.t1_ms + t_offset_ms_;
                std::string s = "{\"type\":\"" + detail::json_escape(e.type) + "\",\"text\":\"" +
                                detail::json_escape(e.text) + "\",\"rev\":" + std::to_string(rev) +
                                ",\"t0_ms\":" + std::to_string(t0) + ",\"t1_ms\":" + std::to_string(std::max(t0, t1));
                if (e.type == "final") s += ",\"reason\":\"" + std::string(final_reason) + "\"" + language_member(e.language);
                s += "}";
                send_text(s);
            }
        }

        static uint32_t get_u32_field(const weights::json_detail::JsonValue& obj, const char* key,
                                      uint32_t cur, bool& ok) {
            auto it = obj.obj.find(key);
            if (it == obj.obj.end()) return cur;
            try {
                const uint64_t v = it->second.as_u64();
                if (v > 0xFFFFFFFFull) { ok = false; return cur; }
                return static_cast<uint32_t>(v);
            } catch (...) { ok = false; return cur; }
        }

        static float get_prob_field(const weights::json_detail::JsonValue& obj, const char* key, float cur, bool& ok) {
            auto it = obj.obj.find(key);
            if (it == obj.obj.end()) return cur;
            double d = 0;
            if (it->second.kind != weights::json_detail::JsonValue::Kind::Number ||
                !detail::parse_double_str(it->second.text, d) || d < 0.0 || d > 1.0) { ok = false; return cur; }
            return static_cast<float>(d);
        }

        void handle_config(const weights::json_detail::JsonValue& root) {
            using J = weights::json_detail::JsonValue;
            uint32_t sr = sample_rate_;
            std::string vad_mode = vad_mode_;
            stt::StreamingConfig scfg = scfg_;
            stt::TranscribeOptions topt = topt_;
            bool language_requested = language_requested_;
            bool ok = true;

            sr = get_u32_field(root, "sample_rate", sample_rate_, ok);
            if (!ok || (sr != 16000 && sr != 24000)) { send_error("sample_rate must be 16000 or 24000"); return; }
            if (auto it = root.obj.find("encoding"); it != root.obj.end()) {
                if (it->second.kind != J::Kind::String || it->second.text != "pcm_s16le") {
                    send_error("encoding must be pcm_s16le");
                    return;
                }
            }
            if (auto it = root.obj.find("vad"); it != root.obj.end()) {
                if (it->second.kind != J::Kind::String || (it->second.text != "silero" && it->second.text != "off")) {
                    send_error("vad must be 'silero' or 'off'");
                    return;
                }
                vad_mode = it->second.text;
            }
            if (auto it = root.obj.find("language"); it != root.obj.end()) {
                if (it->second.kind != J::Kind::String) { send_error("language must be a string"); return; }
                topt.language = it->second.text.empty() ? default_language_ : it->second.text;
                language_requested = !it->second.text.empty();
            }
            if (auto it = root.obj.find("task"); it != root.obj.end()) {
                if (it->second.kind != J::Kind::String) { send_error("task must be a string"); return; }
                topt.task = it->second.text;
            }
            try {
                (void)stt_->config().resolve_language(topt.language);
                (void)stt_->config().resolve_task(topt.task);
            } catch (const std::invalid_argument& e) {
                send_error(e.what());
                return;
            }
            if (auto it = root.obj.find("emit_empty_final"); it != root.obj.end()) {
                if (it->second.kind != J::Kind::Bool) { send_error("emit_empty_final must be a boolean"); return; }
                scfg.emit_empty_final = it->second.b;
            }
            // Clamp reconstructed defaults to accepted maxima: 30000 ms rounds to 938 frames (30016 ms)
            // and 15000 ms rounds to 469 frames (15008 ms), which must stay valid on partial updates.
            const uint32_t cur_overhang_ms = static_cast<uint32_t>(std::min<size_t>(30000, scfg.overhang_frames * 32));
            const uint32_t cur_preroll_ms = static_cast<uint32_t>(std::min<size_t>(15000, scfg.pre_roll_frames * 32));
            const uint32_t cur_partial_ms = static_cast<uint32_t>(std::min<size_t>(30000, scfg.partial_interval_frames * 32));
            const uint32_t cur_spec_ms = static_cast<uint32_t>(std::min<size_t>(30000, scfg.speculative_silence_frames * 32));
            const uint32_t overhang_ms = get_u32_field(root, "overhang_ms", cur_overhang_ms, ok);
            const uint32_t preroll_ms = get_u32_field(root, "pre_roll_ms", cur_preroll_ms, ok);
            const uint32_t onset_frames = get_u32_field(root, "onset_frames", static_cast<uint32_t>(scfg.onset_frames), ok);
            const float onset_prob = get_prob_field(root, "onset_prob", scfg.onset_prob, ok);
            const float offset_prob = get_prob_field(root, "offset_prob", scfg.offset_prob, ok);
            const uint32_t partial_ms = get_u32_field(root, "partial_interval_ms", cur_partial_ms, ok);
            const uint32_t spec_ms = get_u32_field(root, "speculative_silence_ms", cur_spec_ms, ok);
            if (!ok || overhang_ms < 32 || overhang_ms > 30000 || preroll_ms > 15000 ||
                onset_frames == 0 || onset_frames > 100 || partial_ms > 30000 || spec_ms > 30000 || offset_prob > onset_prob) {
                send_error("invalid vad/streaming config values");
                return;
            }
            scfg.overhang_frames = std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(overhang_ms / 32.0)));
            scfg.pre_roll_frames = static_cast<uint32_t>(std::lround(preroll_ms / 32.0));
            scfg.onset_frames = onset_frames;
            scfg.onset_prob = onset_prob;
            scfg.offset_prob = offset_prob;
            scfg.partial_interval_frames = partial_ms == 0 ? 0 : std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(partial_ms / 32.0)));
            scfg.speculative_silence_frames = spec_ms == 0 ? 0 : std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(spec_ms / 32.0)));

            try {
                // Build all replacement state in locals first; commit atomically only on full success.
                auto new_vad = make_vad(scfg, topt);
                std::unique_ptr<KaiserResampler> new_resampler;
                if (sr != 16000) new_resampler = std::make_unique<KaiserResampler>(sr, 16000);

                sample_rate_ = sr;
                vad_mode_ = std::move(vad_mode);
                scfg_ = scfg;
                topt_ = std::move(topt);
                language_requested_ = language_requested;
                vad_ = std::move(new_vad);
                resampler_ = std::move(new_resampler);
                off_buf_.clear();
                off_fed_samples_ = 0;
                off_src_samples_ = 0;
                last_commit_t1_ms_ = 0;
                rev_offset_ = last_rev_;
                t_offset_ms_ = last_t1_ms_;
            } catch (const std::exception& e) {
                send_error(std::string("config rejected: ") + e.what());
            }
        }

        void handle_text(std::string_view text) {
            weights::json_detail::JsonValue root;
            try {
                root = weights::json_detail::Parser(text.data(), text.data() + text.size()).parse_root();
            } catch (const std::exception&) {
                send_error("invalid control JSON");
                return;
            }
            using J = weights::json_detail::JsonValue;
            if (root.kind != J::Kind::Object) { send_error("control message must be an object"); return; }
            auto it = root.obj.find("type");
            if (it == root.obj.end() || it->second.kind != J::Kind::String) {
                send_error("control message missing string type");
                return;
            }
            const std::string& type = it->second.text;
            if (type == "ping") {
                send_text("{\"type\":\"pong\"}");
            } else if (type == "config") {
                handle_config(root);
            } else if (type == "commit") {
                if (write_failed_.load(std::memory_order_acquire)) return;
                if (vad_mode_ == "off") {
                    std::vector<float> audio;
                    try {
                        audio = std::move(off_buf_);
                        off_buf_.clear();
                        off_src_samples_ = 0;
                        if (sample_rate_ != 16000 && resampler_) {
                            // Drain resampler filter lookahead at commit, then reset filter state so
                            // lookahead/timestamps never bleed into the next utterance (and push after flush works).
                            auto tail = resampler_->flush();
                            constexpr size_t cap = stt::WhisperSTT::kWindowSamples;
                            if (audio.size() <= cap && tail.size() <= cap - audio.size()) {
                                audio.insert(audio.end(), tail.begin(), tail.end());
                                off_fed_samples_ += tail.size();
                            }
                            resampler_->reset();
                        }
                    } catch (const std::exception& e) {
                        if (resampler_) resampler_->reset();
                        send_error(std::string("commit failed: ") + e.what());
                        return;
                    }
                    uint64_t rev = std::max(manual_rev_, last_rev_) + 1;
                    manual_rev_ = last_rev_ = rev;
                    const uint64_t rel_t1_ms = off_fed_samples_ * 1000 / stt::WhisperSTT::kSampleRate;
                    const uint64_t t1 = rel_t1_ms + t_offset_ms_;
                    uint64_t t0 = last_commit_t1_ms_ + t_offset_ms_;
                    if (t0 > t1) t0 = t1;
                    last_commit_t1_ms_ = rel_t1_ms;
                    last_t1_ms_ = std::max(last_t1_ms_, t1);
                    std::string out_text, out_language;
                    if (!audio.empty() && !write_failed_.load(std::memory_order_acquire)) {
                        try {
                            stt::Transcript tr = stt_->transcribe(audio, topt_);
                            out_text = std::move(tr.text);
                            out_language = std::move(tr.language);
                        } catch (const std::invalid_argument& e) {
                            send_error(std::string("transcribe failed: ") + e.what());
                            return;
                        } catch (const std::exception& e) {
                            send_error(std::string("transcribe failed: ") + e.what());
                            return;
                        }
                    }
                    send_text("{\"type\":\"final\",\"text\":\"" + detail::json_escape(out_text) + "\",\"rev\":" +
                              std::to_string(rev) + ",\"t0_ms\":" + std::to_string(t0) + ",\"t1_ms\":" +
                              std::to_string(t1) + ",\"reason\":\"commit\"" + language_member(out_language) + "}");
                } else {
                    struct ResamplerResetGuard {
                        KaiserResampler* rs;
                        ~ResamplerResetGuard() { if (rs) rs->reset(); }
                    } reset_guard{nullptr};
                    try {
                        if (resampler_) {
                            reset_guard.rs = resampler_.get();
                            auto tail = resampler_->flush();
                            auto tail_ev = vad_->push(tail);
                            resampler_->reset();
                            reset_guard.rs = nullptr;
                            if (!write_failed_.load(std::memory_order_acquire) && !tail_ev.empty()) {
                                send_stt_events(tail_ev, "commit");
                            }
                        }
                        if (!write_failed_.load(std::memory_order_acquire)) {
                            auto end_ev = vad_->flush();
                            if (!write_failed_.load(std::memory_order_acquire) && !end_ev.empty()) {
                                send_stt_events(end_ev, "commit");
                            }
                        }
                    } catch (const stt::StreamBackpressure& e) {
                        fail_backpressure("commit failed", e);
                    } catch (const std::exception& e) {
                        send_error(std::string("commit failed: ") + e.what());
                    }
                }
            } else if (type == "reset") {
                uint64_t seq = 0;
                if (auto sit = root.obj.find("seq"); sit != root.obj.end()) {
                    if (sit->second.kind != J::Kind::Number) {
                        send_error("reset seq must be a non-negative integer");
                        return;
                    }
                    try {
                        seq = sit->second.as_u64();
                    } catch (const std::exception&) {
                        send_error("reset seq must be a non-negative integer");
                        return;
                    }
                }
                off_buf_.clear();
                off_fed_samples_ = 0;
                off_src_samples_ = 0;
                last_commit_t1_ms_ = 0;
                last_rev_ = 0;
                manual_rev_ = 0;
                rev_offset_ = 0;
                t_offset_ms_ = 0;
                last_t1_ms_ = 0;
                if (resampler_) resampler_->reset();
                try {
                    vad_->reset();
                } catch (const std::exception& e) {
                    send_error(std::string("reset failed: ") + e.what());
                    return;
                } catch (...) {
                    send_error("reset failed");
                    return;
                }
                send_text("{\"type\":\"reset_ack\",\"seq\":" + std::to_string(seq) + "}");
            } else if (type == "cancel") {
                off_buf_.clear();
                off_fed_samples_ = 0;
                off_src_samples_ = 0;
                last_commit_t1_ms_ = 0;
                if (resampler_) resampler_->reset();
                try {
                    vad_->reset();
                } catch (...) {}
                rev_offset_ = last_rev_;
                t_offset_ms_ = last_t1_ms_;
            } else {
                send_error("unknown control type: " + type);
            }
        }

        void handle_binary(const uint8_t* data, size_t n) {
            if (n == 0 || write_failed_.load(std::memory_order_acquire)) return;
            if (n % 2 != 0) { send_error("binary pcm_s16le frame must have even byte length"); return; }
            if (n > kMaxWsAudioFrameBytes) { send_error("binary frame exceeds 128 KiB limit"); return; }
            try {
                std::string_view bytes(reinterpret_cast<const char*>(data), n);
                std::vector<float> src_pcm = VoiceServer::s16le_to_f32(bytes);
                if (vad_mode_ == "off") {
                    // Check 30s capacity in SOURCE samples BEFORE advancing the resampler state.
                    const uint64_t max_src_samples =
                        static_cast<uint64_t>(stt::WhisperSTT::kWindowSamples) * static_cast<uint64_t>(sample_rate_) / 16000u;
                    const uint64_t in_samples = static_cast<uint64_t>(src_pcm.size());
                    if (in_samples > max_src_samples || off_src_samples_ > max_src_samples - in_samples) {
                        send_error_code("audio_limit_exceeded", "manual vad=off buffer exceeds 30s limit");
                        return;
                    }
                    std::vector<float> pcm = sample_rate_ == 16000 ? std::move(src_pcm) : resampler_->push(src_pcm);
                    const size_t cap = stt::WhisperSTT::kWindowSamples;
                    if (pcm.size() > cap || off_buf_.size() > cap - pcm.size()) {
                        send_error_code("audio_limit_exceeded", "manual vad=off buffer exceeds 30s limit");
                        return;
                    }
                    off_buf_.insert(off_buf_.end(), pcm.begin(), pcm.end());
                    off_src_samples_ += in_samples;
                    off_fed_samples_ += pcm.size();
                    return;
                }
                std::vector<float> pcm = sample_rate_ == 16000 ? std::move(src_pcm) : resampler_->push(src_pcm);
                auto ev = vad_->push(pcm);
                send_stt_events(ev, "vad");
            } catch (const stt::StreamBackpressure& e) {
                fail_backpressure("streaming audio error", e);
            } catch (const std::exception& e) {
                send_error(std::string("streaming audio error: ") + e.what());
            }
        }

        net::Socket fd_;
        stt::WhisperSTT* stt_;
        const vad::SileroV5Runner* vad_tmpl_;
        std::string default_language_;
        stt::TranscribeOptions topt_;
        bool language_requested_ = false; // the client's config named a language
        std::mutex send_mu_;
        std::atomic<bool> write_failed_{false};
        bool close_sent_ = false;
        bool frag_active_ = false;
        uint8_t frag_opcode_ = 0;
        std::vector<uint8_t> frag_buf_;

        uint32_t sample_rate_ = 16000;
        std::string vad_mode_ = "silero";
        stt::StreamingConfig scfg_;
        std::unique_ptr<stt::StreamingVadStt> vad_;
        std::unique_ptr<KaiserResampler> resampler_;
        std::vector<float> off_buf_;
        uint64_t off_fed_samples_ = 0, off_src_samples_ = 0, last_commit_t1_ms_ = 0;
        uint64_t rev_offset_ = 0, last_rev_ = 0, manual_rev_ = 0;
        uint64_t t_offset_ms_ = 0, last_t1_ms_ = 0;
    };

    static bool is_ws_upgrade_request(const detail::HttpRequest& req) {
        return detail::header_token_contains(req.header_joined("upgrade"), "websocket") ||
               detail::header_token_contains(req.header_joined("connection"), "upgrade");
    }

    bool check_ws_upgrade_headers(const detail::HttpRequest& req, std::string& accept, bool& bad_version) const {
        accept.clear();
        bad_version = false;
        if (req.method != "GET" || req.version != "HTTP/1.1") return false;
        if (!detail::header_token_contains(req.header_joined("upgrade"), "websocket")) return false;
        if (!detail::header_token_contains(req.header_joined("connection"), "upgrade")) return false;
        if (detail::trim_view(req.header("sec-websocket-version")) != "13") { bad_version = true; return false; }
        const std::string key = std::string(detail::trim_view(req.header("sec-websocket-key")));
        if (key.size() != 24 || !key.ends_with("==")) return false;
        auto dec = base64_decode_strict(key);
        if (!dec || dec->size() != 16) return false;
        accept = websocket_accept(key);
        return true;
    }

    // ---------------- Accept & connection loops ----------------
    void reap_finished_workers() {
        std::vector<std::unique_ptr<WorkerEntry>> finished;
        {
            std::lock_guard<std::mutex> lk(workers_mu_);
            finished.reserve(workers_.size()); // never reallocate (and destroy joinable threads) after moving
            auto it = workers_.begin();
            while (it != workers_.end()) {
                if ((*it)->done->load(std::memory_order_acquire)) {
                    finished.push_back(std::move(*it));
                    it = workers_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& w : finished) if (w->t.joinable()) w->t.join();
    }

    void close_listener() {
        net::close(listen_fd_);
        listen_fd_ = net::invalid;
#ifdef _WIN32
        accept_wait_.reset();
#else
        ::close(wake_r_);
        ::close(wake_w_);
        wake_r_ = wake_w_ = -1;
#endif
    }

    void accept_loop() {
        for (;;) {
            if (stopping_.load(std::memory_order_acquire)) break;
#ifdef _WIN32
            if (!accept_wait_.ready(listen_fd_) || stopping_.load(std::memory_order_acquire)) break;
#else
            pollfd fds[2] = {{listen_fd_, POLLIN, 0}, {wake_r_, POLLIN, 0}};
            const int pr = ::poll(fds, 2, -1);
            if (pr < 0) { if (errno == EINTR) continue; if (stopping_.load()) break; continue; }
            if (fds[1].revents & (POLLIN | POLLHUP | POLLERR)) break;
            if (stopping_.load(std::memory_order_acquire)) break;
            if (!(fds[0].revents & POLLIN)) continue;
#endif
            for (;;) {
                sockaddr_storage peer{};
                socklen_t plen = sizeof(peer);
#if defined(__linux__) && defined(SOCK_CLOEXEC)
                net::Socket cfd = ::accept4(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen, SOCK_CLOEXEC);
#else
                net::Socket cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
#endif
                if (cfd == net::invalid) {
#ifdef _WIN32
                    const int err = ::WSAGetLastError();
                    if (err == WSAEINTR || err == WSAECONNRESET || err == WSAECONNABORTED) continue;
                    if (err == WSAEMFILE || err == WSAENOBUFS) std::this_thread::sleep_for(std::chrono::milliseconds(5));
#else
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
                        // Avoid tight poll/accept busy-spin under fd/memory exhaustion.
                        ::poll(nullptr, 0, 5);
                        break;
                    }
                    if (errno == ECONNABORTED) continue;
#endif
                    break; // listener closed on stop or fatal error
                }
                struct CfdGuard {
                    net::Socket fd;
                    ~CfdGuard() { if (fd != net::invalid) net::close(fd); }
                } cg{cfd};
                try {
#ifdef _WIN32
                    // Accepted sockets inherit the listener's WSAEventSelect.
                    // Detach it and keep nonblocking I/O for absolute deadlines.
                    u_long nonblocking = 1;
                    if (::WSAEventSelect(cfd, nullptr, 0) != 0 ||
                        !::SetHandleInformation(reinterpret_cast<HANDLE>(cfd), HANDLE_FLAG_INHERIT, 0) ||
                        ::ioctlsocket(cfd, FIONBIO, &nonblocking) != 0 ||
                        !net::option(cfd, IPPROTO_TCP, TCP_NODELAY, 1)) continue;
#else
                    ::fcntl(cfd, F_SETFD, FD_CLOEXEC);
                    const int cfl = ::fcntl(cfd, F_GETFL, 0);
                    if (cfl < 0 || ((cfl & O_NONBLOCK) != 0 && ::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK) != 0)) {
                        continue;
                    }
                    int one = 1;
                    struct timeval tv{15, 0};
                    if (::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0 ||
                        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
                        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) {
                        continue;
                    }

#endif
                    reap_finished_workers();
                    {
                        std::unique_lock<std::mutex> lk(workers_mu_);
                        if (stopping_.load(std::memory_order_acquire)) break;
                        if (http_conns_ >= cfg_.max_http_conns) {
                            static constexpr char k503[] =
                                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\nRetry-After: 1\r\n\r\n";
#ifdef _WIN32
                            // closesocket with unread request bytes can reset the connection
                            // before the peer receives the 503. Finish the response and drain
                            // one bounded header read without holding the workers lock.
                            lk.unlock();
                            if (detail::send_all(cfd, k503, sizeof(k503) - 1, 100)) {
                                ::shutdown(cfd, SD_SEND);
                                uint8_t discard[kMaxHttpHeaderBytes];
                                (void)detail::recv_chunk(cfd, discard, sizeof(discard),
                                                         Clock::now() + std::chrono::milliseconds(15));
                            }
#else
                            (void)::send(cfd, k503, sizeof(k503) - 1, net::send_flags);
#endif
                            continue; // cg closes cfd
                        }
                        auto entry = std::make_unique<WorkerEntry>();
                        auto done_flag = entry->done;
                        workers_.push_back(std::move(entry));
                        bool counted = false;
                        try {
                            active_fds_.insert(cfd);
                            ++http_conns_;
                            counted = true;
                            workers_.back()->t = std::thread([this, cfd, done_flag] {
                                try { connection_entry(cfd); } catch (...) {}
                                done_flag->store(true, std::memory_order_release);
                            });
                        } catch (...) {
                            if (counted) { active_fds_.erase(cfd); --http_conns_; }
                            if (!workers_.empty() && !workers_.back()->t.joinable()) workers_.pop_back();
                            throw;
                        }
                        cg.fd = net::invalid; // ownership transferred to worker thread
                    }
                    if (stopping_.load(std::memory_order_acquire)) break;
                } catch (...) {
                    // Keep accept loop alive across per-connection allocation/thread errors.
                    continue;
                }
            }
        }
    }

    void connection_entry(net::Socket fd) {
        bool counted_http = true, counted_ws = false;
        try {
            std::string leftover;
            for (size_t req_idx = 0; req_idx < 128 && !stopping_.load(std::memory_order_acquire); ++req_idx) {
                detail::HttpRequest req;
                int err_status = 0;
                const int rh = read_http_headers(fd, leftover, req, err_status);
                if (rh != 0) {
                    if (rh > 0 && err_status != 0) {
                        detail::HttpResponse er;
                        er.close = true;
                        const char* msg = err_status == 431 ? "too many or too large HTTP headers"
                                        : err_status == 408 ? "HTTP header read timeout" : "malformed HTTP request";
                        er.set_error(err_status, msg);
                        (void)write_http_response(fd, req, std::move(er));
                    }
                    break;
                }

                const int host_rc = check_host_header(req);
                if (host_rc != 0) {
                    detail::HttpResponse r;
                    r.close = true;
                    r.set_error(host_rc, host_rc == 400 ? "missing, duplicate or malformed Host header"
                                                       : "forbidden host header");
                    write_http_response(fd, req, std::move(r));
                    break;
                }
                if (req.has_header("transfer-encoding")) {
                    detail::HttpResponse r;
                    r.close = true;
                    r.set_error(501, "Transfer-Encoding is not supported on requests");
                    write_http_response(fd, req, std::move(r));
                    break;
                }
                uint64_t content_length = 0;
                if (req.has_header("content-length")) {
                    if (!detail::parse_u64_str(req.header("content-length"), content_length)) {
                        detail::HttpResponse r;
                        r.close = true;
                        r.set_error(400, "invalid Content-Length");
                        write_http_response(fd, req, std::move(r));
                        break;
                    }
                } else if (req.method == "POST") {
                    detail::HttpResponse r;
                    r.close = true;
                    r.set_error(411, "Content-Length required");
                    write_http_response(fd, req, std::move(r));
                    break;
                }

                const bool stream_path = req.path == "/v1/audio/transcriptions/stream" ||
                                         req.path == "/audio/transcriptions/stream";
                const bool ws_upgrade = is_ws_upgrade_request(req);

                if (!check_auth(req, ws_upgrade && stream_path)) {
                    detail::HttpResponse r;
                    r.close = true;
                    r.set_error(401, "unauthorized");
                    write_http_response(fd, req, std::move(r));
                    break;
                }

                if (stream_path && req.method == "GET") {
                    if (!ws_upgrade) {
                        detail::HttpResponse r;
                        // Close when a body is present and left unconsumed so pipelined bytes never desync.
                        r.close = (content_length > 0);
                        r.set_error(426, "websocket upgrade required");
                        r.set("Upgrade", "websocket");
                        r.set("Connection", "Upgrade");
                        if (!write_http_response(fd, req, std::move(r)) || req.version != "HTTP/1.1") break;
                        continue;
                    }
                    std::string accept;
                    bool bad_version = false;
                    if (!check_ws_upgrade_headers(req, accept, bad_version)) {
                        detail::HttpResponse r;
                        r.close = true;
                        if (bad_version) {
                            r.set("Sec-WebSocket-Version", "13");
                            r.set("Upgrade", "websocket");
                            r.set("Connection", "Upgrade");
                            r.set_error(426, "websocket version 13 required");
                        } else {
                            r.set_error(400, "invalid websocket upgrade request");
                        }
                        (void)write_http_response(fd, req, std::move(r));
                        break;
                    }
                    if (content_length > 0) {
                        detail::HttpResponse r;
                        r.close = true;
                        r.set_error(400, "websocket upgrade request must not carry a body");
                        (void)write_http_response(fd, req, std::move(r));
                        break;
                    }
                    if (stt_ == nullptr || vad_ == nullptr) {
                        detail::HttpResponse r;
                        r.close = true;
                        r.set_error(503, "streaming stt not available");
                        (void)write_http_response(fd, req, std::move(r));
                        break;
                    }
                    bool ws_full = false;
                    {
                        std::lock_guard<std::mutex> lk(workers_mu_);
                        if (ws_conns_ >= cfg_.max_ws_sessions || stopping_.load(std::memory_order_acquire)) {
                            ws_full = true;
                        } else {
                            --http_conns_;
                            counted_http = false;
                            ++ws_conns_;
                            counted_ws = true;
                        }
                    }
                    if (ws_full) {
                        detail::HttpResponse r;
                        r.close = true;
                        r.set("Retry-After", "1");
                        r.set_error(503, "max websocket sessions reached");
                        (void)write_http_response(fd, req, std::move(r));
                        break;
                    }
                    const std::string hs = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
                                           accept + "\r\n\r\n";
                    if (detail::send_all(fd, hs.data(), hs.size())) WsSession(fd, stt_, vad_, cfg_).run();
                    break;
                }

                if (req.method == "OPTIONS") {
                    detail::HttpResponse r;
                    r.status = 204;
                    // OPTIONS never consumes a request body: close if Content-Length announced one.
                    r.close = (content_length > 0);
                    r.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
                    std::string allow_h = "Content-Type, Authorization, X-Arcane-Pair-Token, X-Sample-Rate, X-Arcane-Request-Id";
                    const std::string req_h = req.header("access-control-request-headers");
                    if (!req_h.empty()) allow_h += ", " + detail::sanitize_header_value(req_h, 512);
                    r.set("Access-Control-Allow-Headers", allow_h);
                    r.set("Access-Control-Max-Age", "600");
                    if (!write_http_response(fd, req, std::move(r))) break;
                    continue;
                }

                const bool is_speech = req.path == "/v1/audio/speech" || req.path == "/audio/speech";
                const bool is_transcribe = req.path == "/v1/audio/transcriptions" || req.path == "/audio/transcriptions";
                const bool is_voices = req.path == "/v1/audio/voices" || req.path == "/audio/voices";
                const bool is_health = req.path == "/health";
                const bool is_models = req.path == "/v1/models";

                size_t body_cap = 1024 * 1024;
                if (is_speech) body_cap = kMaxSpeechJsonBytes;
                else if (is_transcribe) body_cap = kMaxTranscribeBodyBytes;

                if (content_length > body_cap) {
                    detail::HttpResponse r;
                    r.close = true;
                    r.set_error(413, "request body exceeds size limit");
                    write_http_response(fd, req, std::move(r));
                    break;
                }

                const bool expect_continue = req.version == "HTTP/1.1" &&
                                             detail::ieq(detail::trim_view(req.header("expect")), "100-continue");
                if (expect_continue && content_length > 0) {
                    if (!detail::send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) break;
                }
                if (content_length > 0) {
                    if (!read_body(fd, leftover, static_cast<size_t>(content_length), req.body)) break;
                } else if (!leftover.empty() && req.method != "POST") {
                    // Leave pipelined bytes in leftover for the next request.
                }

                detail::HttpResponse resp;
                bool raw_streamed = false;
                if (is_health) {
                    if (req.method == "GET" || req.method == "HEAD") resp = handle_health();
                    else { resp.set_error(405, "method not allowed"); resp.set("Allow", "GET, HEAD"); }
                } else if (is_models) {
                    if (req.method == "GET" || req.method == "HEAD") resp = handle_models();
                    else { resp.set_error(405, "method not allowed"); resp.set("Allow", "GET, HEAD"); }
                } else if (is_voices) {
                    if (req.method == "GET" || req.method == "HEAD") resp = handle_voices();
                    else { resp.set_error(405, "method not allowed"); resp.set("Allow", "GET, HEAD"); }
                } else if (is_speech) {
                    if (req.method != "POST") { resp.set_error(405, "method not allowed"); resp.set("Allow", "POST"); }
                    else if (!handle_speech(fd, req, resp, raw_streamed)) break;
                } else if (is_transcribe) {
                    if (req.method != "POST") { resp.set_error(405, "method not allowed"); resp.set("Allow", "POST"); }
                    else resp = handle_transcriptions(req);
                } else {
                    resp.set_error(404, "not found");
                    resp.close = true;
                }

                if (raw_streamed) break; // chunked PCM stream used Connection: close and wrote raw frames
                if (!write_http_response(fd, req, std::move(resp))) break;
            }
        } catch (...) {
            // Never let an exception escape a worker thread.
        }
        {
            std::lock_guard<std::mutex> lk(workers_mu_);
            active_fds_.erase(fd);
            if (counted_http) --http_conns_;
            if (counted_ws) --ws_conns_;
        }
        net::close(fd);
    }

    ServerConfig cfg_;
    g2p::G2P* g2p_ = nullptr;
    tts::KokoroTTS* tts_ = nullptr;
    stt::WhisperSTT* stt_ = nullptr;
    const vad::SileroV5Runner* vad_ = nullptr;
    std::vector<std::string> cors_list_;
    bool cors_wildcard_ = false;
    std::string token_;

    mutable std::mutex lifecycle_mu_;
    std::condition_variable wake_cv_;
    std::condition_variable stop_done_cv_;
    bool started_ = false;
    bool stopping_in_progress_ = false;
    uint64_t server_gen_ = 0;
    uint64_t stopped_gen_ = 0;
    std::atomic<bool> stopping_{false};
    net::Socket listen_fd_ = net::invalid;
#ifdef _WIN32
    net::Runtime winsock_;
    net::AcceptWait accept_wait_;
#else
    int wake_r_ = -1, wake_w_ = -1;
#endif
    std::atomic<uint16_t> bound_port_{0};
    bool loopback_ = true;
    std::string bound_ip_;
    std::thread accept_thread_;

    struct WorkerEntry {
        std::thread t;
        std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
    };
    std::mutex workers_mu_;
    std::vector<std::unique_ptr<WorkerEntry>> workers_;
    std::unordered_set<net::Socket> active_fds_;
    size_t http_conns_ = 0, ws_conns_ = 0;

    std::mutex tts_mu_;
    std::condition_variable tts_cv_;
    bool tts_running_ = false, tts_stopping_ = false;
    size_t tts_waiting_ = 0;
};

} // namespace arcane::voice::server
