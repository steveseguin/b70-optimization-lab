// arcane/voice/tests/test_voice_p2f_cpu.cpp
// gtest-free CPU tests for Wave-P2F: pure-POSIX HTTP/1.1 + RFC 6455 WebSocket server
// (arcane/voice/voice_server.hpp) and its arcane-voice --serve CLI wiring.
// Zero third-party dependencies; real model tests print SKIPPED when staged weights
// are absent, or fail hard when ARCANE_VOICE_REQUIRE_WEIGHTS=1.
//
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror arcane/voice/tests/test_voice_p2f_cpu.cpp -o /tmp/test_p2f -pthread
// Scalar: add -DARCANE_VOICE_NO_AVX2=1.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#endif
#include "test_temp.hpp"

#include "../audio_io.hpp"
#include "../g2p_en.hpp"
#include "../stt_whisper.hpp"
#include "../tts_kokoro.hpp"
#include "../vad_silero.hpp"
#include "../voice_server.hpp"
#include "../weights.hpp"
#ifdef _WIN32
#include "test_windows.hpp"
#endif

namespace {

namespace fs = std::filesystem;
using namespace arcane::voice;
namespace srv_ns = arcane::voice::server;
using Clock = std::chrono::steady_clock;

constexpr const char* kDefaultText = "Hello world, this is Arcane Voice running completely bare metal.";

struct Skip : std::runtime_error { using std::runtime_error::runtime_error; };
struct TestCase { std::string name; std::function<void()> fn; };
std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
struct Registrar { Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };
size_t g_checks = 0;

#define TEST_CASE(name) \
    static void test_##name(); \
    static ::Registrar reg_##name(#name, test_##name); \
    static void test_##name()

#define CHECK_MSG(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::ostringstream o_; \
        o_ << "line " << __LINE__ << ": " #cond " | " << msg; \
        throw std::runtime_error(o_.str()); \
    } \
} while (0)
#define CHECK(cond) CHECK_MSG(cond, "")

weights::json_detail::JsonValue parse_json(std::string_view s) {
    return weights::json_detail::Parser(s.data(), s.data() + s.size()).parse_root();
}

std::string weights_dir() {
    const char* e = std::getenv("ARCANE_VOICE_WEIGHTS_DIR");
    return e ? e : "/mnt/raid-models/models/voice";
}

std::string need_file(const std::string& rel) {
    const std::string p = weights_dir() + "/" + rel;
    if (!fs::exists(p)) {
        const char* req = std::getenv("ARCANE_VOICE_REQUIRE_WEIGHTS");
        if (req && std::string(req) == "1") throw std::runtime_error("required weights missing: " + p);
        throw Skip("weights not found: " + p);
    }
    return p;
}

struct TempDir {
    std::string path;
    TempDir() {
        path = voice_test_temp("arcane_p2f_");
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

struct ScopedEnv {
    std::string key, old_val;
    bool had_old = false;
    explicit ScopedEnv(std::string k) : key(std::move(k)) {
        const char* v = std::getenv(key.c_str());
        had_old = (v != nullptr);
        if (had_old) old_val = v;
    }
#ifdef _WIN32
    void unset() { ::_putenv_s(key.c_str(), ""); }
    void set(const std::string& v) { ::_putenv_s(key.c_str(), v.c_str()); }
#else
    void unset() { ::unsetenv(key.c_str()); }
    void set(const std::string& v) { ::setenv(key.c_str(), v.c_str(), 1); }
#endif
    ~ScopedEnv() {
        if (had_old) set(old_val);
        else unset();
    }
};

void write_bytes_file(const std::string& p, const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!f) throw std::runtime_error("cannot write " + p);
}

void write_text_file(const std::string& p, const std::string& s) { write_bytes_file(p, s.data(), s.size()); }

// ---------------------------------------------------------------------------
// Socket client helpers (raw HTTP + RFC 6455 masked WebSocket client)
// ---------------------------------------------------------------------------
net::Socket connect_loopback(uint16_t port) {
    const net::Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == net::invalid) throw std::runtime_error("socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        net::close(fd);
        throw std::runtime_error("connect to loopback failed");
    }
#ifdef _WIN32
    net::option(fd, SOL_SOCKET, SO_RCVTIMEO, 30000);
    net::option(fd, SOL_SOCKET, SO_SNDTIMEO, 30000);
#else
    struct timeval tv{30, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    net::option(fd, IPPROTO_TCP, TCP_NODELAY, 1);
    return fd;
}

bool wait_fd(net::Socket fd, short events, int timeout_ms) {
    pollfd pfd{fd, events, 0};
    const int r = net::poll(&pfd, 1, timeout_ms);
    return r > 0;
}

struct BufReader {
    net::Socket fd;
    std::string buf;
    size_t pos = 0;
    bool saw_eof = false;

    explicit BufReader(net::Socket f) : fd(f) {}

    bool fill_more(int timeout_ms = 30000) {
        if (pos > 65536) { buf.erase(0, pos); pos = 0; }
        if (!wait_fd(fd, POLLIN, timeout_ms)) return false;
        char tmp[16384];
        const auto n = net::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) { if (n == 0) saw_eof = true; return false; }
        buf.append(tmp, static_cast<size_t>(n));
        return true;
    }

    bool read_exact_n(size_t n, std::string& out, int timeout_ms = 30000) {
        out.clear();
        while (buf.size() - pos < n) {
            if (!fill_more(timeout_ms)) return false;
        }
        out.append(buf.data() + pos, n);
        pos += n;
        return true;
    }

    bool read_line(std::string& line, int timeout_ms = 30000) {
        for (;;) {
            const size_t eol = buf.find("\r\n", pos);
            if (eol != std::string::npos) {
                line.assign(buf.data() + pos, eol - pos);
                pos = eol + 2;
                return true;
            }
            if (!fill_more(timeout_ms)) return false;
        }
    }

    bool read_head(std::string& head, int timeout_ms = 30000) {
        for (;;) {
            const size_t hend = buf.find("\r\n\r\n", pos);
            if (hend != std::string::npos) {
                head.assign(buf.data() + pos, hend - pos);
                pos = hend + 4;
                return true;
            }
            if (!fill_more(timeout_ms)) return false;
        }
    }
};

struct HttpResp {
    int status = 0;
    std::map<std::string, std::string> headers;
    std::string head_raw, body;
    std::vector<size_t> wire_chunk_sizes;
    bool has(std::string_view k) const { return headers.count(std::string(k)) > 0; }
    std::string get(std::string_view k) const {
        auto it = headers.find(std::string(k));
        return it == headers.end() ? "" : it->second;
    }
};

bool parse_http_head(const std::string& head, int& status, std::map<std::string, std::string>& headers) {
    const size_t eol = head.find("\r\n");
    const std::string_view first = eol == std::string::npos ? std::string_view(head) : std::string_view(head).substr(0, eol);
    const size_t sp1 = first.find(' ');
    if (sp1 == std::string_view::npos) return false;
    const size_t sp2 = first.find(' ', sp1 + 1);
    status = std::atoi(std::string(first.substr(sp1 + 1, sp2 - sp1 - 1)).c_str());
    headers.clear();
    size_t pos = eol == std::string::npos ? head.size() : eol + 2;
    while (pos < head.size()) {
        const size_t e = head.find("\r\n", pos);
        const std::string_view line(head.data() + pos, (e == std::string::npos || e > head.size()) ? head.size() - pos : e - pos);
        const size_t c = line.find(':');
        if (c != std::string_view::npos) {
            std::string k(line.substr(0, c));
            for (char& ch : k) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            std::string_view v = line.substr(c + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
            while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1);
            auto it = headers.find(k);
            if (it == headers.end()) headers.emplace(std::move(k), std::string(v));
            else it->second += ", " + std::string(v);
        }
        if (e == std::string::npos || e >= head.size()) break;
        pos = e + 2;
    }
    return status > 0;
}

bool read_http_response(BufReader& br, int& status, std::map<std::string, std::string>& headers,
                        std::string& body, std::vector<size_t>* wire_chunks = nullptr, bool is_head = false) {
    std::string head;
    if (!br.read_head(head)) return false;
    if (!parse_http_head(head, status, headers)) return false;
    body.clear();
    if (is_head || status == 204 || status == 304 || (status >= 100 && status < 200)) return true;
    const std::string te = headers.count("transfer-encoding") ? headers["transfer-encoding"] : "";
    if (te.find("chunked") != std::string::npos) {
        for (;;) {
            std::string line;
            if (!br.read_line(line)) return false;
            const size_t semi = line.find(';');
            const std::string_view hexpart(line.data(), semi == std::string::npos ? line.size() : semi);
            size_t chunk_len = 0;
            auto r = std::from_chars(hexpart.data(), hexpart.data() + hexpart.size(), chunk_len, 16);
            if (r.ec != std::errc() || chunk_len > 64 * 1024 * 1024) return false;
            if (chunk_len == 0) {
                // consume trailers up to blank line
                std::string tl;
                do { if (!br.read_line(tl)) return false; } while (!tl.empty());
                return true;
            }
            std::string data, crlf;
            if (!br.read_exact_n(chunk_len, data) || !br.read_exact_n(2, crlf) || crlf != "\r\n") return false;
            if (wire_chunks) wire_chunks->push_back(chunk_len);
            body += data;
        }
    }
    if (headers.count("content-length")) {
        size_t cl = 0;
        try { cl = static_cast<size_t>(std::stoull(headers["content-length"])); } catch (...) { return false; }
        return br.read_exact_n(cl, body);
    }
    // Until EOF (must reach real peer EOF, not merely a read timeout)
    for (;;) {
        if (br.pos < br.buf.size()) {
            body.append(br.buf.data() + br.pos, br.buf.size() - br.pos);
            br.pos = br.buf.size();
        }
        std::string b;
        if (!br.read_exact_n(1, b, 5000)) break;
        body += b;
    }
    return br.saw_eof;
}

HttpResp http_raw(uint16_t port, const std::string& raw_bytes, bool is_head = false) {
    const net::Socket fd = connect_loopback(port);
    struct Guard { net::Socket fd; ~Guard() { net::close(fd); } } guard{fd};
    size_t off = 0;
    while (off < raw_bytes.size()) {
        const auto s = net::send(fd, raw_bytes.data() + off, raw_bytes.size() - off, net::send_flags);
        if (s <= 0) throw std::runtime_error("send raw HTTP failed");
        off += static_cast<size_t>(s);
    }
    BufReader br(fd);
    HttpResp r;
    if (!read_http_response(br, r.status, r.headers, r.body, &r.wire_chunk_sizes, is_head)) {
        throw std::runtime_error("incomplete HTTP response (status " + std::to_string(r.status) + ")");
    }
    return r;
}

HttpResp http_req(uint16_t port, const std::string& method, const std::string& target,
                  std::vector<std::pair<std::string, std::string>> headers = {}, const std::string& body = "",
                  bool add_cl = true, const std::string& host_override = "") {
    std::ostringstream os;
    os << method << " " << target << " HTTP/1.1\r\n";
    bool has_host = false, has_cl = false;
    for (const auto& [k, v] : headers) {
        std::string kl = k;
        for (char& c : kl) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (kl == "host") has_host = true;
        if (kl == "content-length") has_cl = true;
        os << k << ": " << v << "\r\n";
    }
    if (!has_host) os << "Host: " << (host_override.empty() ? "127.0.0.1:" + std::to_string(port) : host_override) << "\r\n";
    if (add_cl && !has_cl && (method == "POST" || !body.empty())) os << "Content-Length: " << body.size() << "\r\n";
    os << "\r\n";
    os << body;
    return http_raw(port, os.str(), method == "HEAD");
}

std::string ws_client_frame(uint8_t opcode, std::string_view payload, bool fin = true, bool mask = true, uint8_t rsv = 0) {
    std::vector<uint8_t> out;
    out.push_back(static_cast<uint8_t>((fin ? 0x80u : 0u) | (rsv & 0x70u) | (opcode & 0x0Fu)));
    const uint8_t mbit = mask ? 0x80u : 0u;
    const size_t n = payload.size();
    if (n <= 125) out.push_back(static_cast<uint8_t>(n) | mbit);
    else if (n <= 0xFFFFu) {
        out.push_back(126 | mbit);
        out.push_back(static_cast<uint8_t>((n >> 8) & 0xFF));
        out.push_back(static_cast<uint8_t>(n & 0xFF));
    } else {
        out.push_back(127 | mbit);
        for (int i = 7; i >= 0; --i) out.push_back(static_cast<uint8_t>((static_cast<uint64_t>(n) >> (i * 8)) & 0xFF));
    }
    if (mask) {
        const uint8_t key[4] = {0x37, 0xfa, 0x21, 0x3d};
        for (uint8_t b : key) out.push_back(b);
        for (size_t i = 0; i < n; ++i) out.push_back(static_cast<uint8_t>(payload[i]) ^ key[i % 4]);
    } else {
        out.insert(out.end(), payload.begin(), payload.end());
    }
    return std::string(reinterpret_cast<const char*>(out.data()), out.size());
}

void fd_send_all(net::Socket fd, const void* p, size_t n) {
    const char* c = static_cast<const char*>(p);
    size_t off = 0;
    while (off < n) {
        const auto s = net::send(fd, c + off, n - off, net::send_flags);
        if (s < 0 && net::interrupted()) continue;
        if (s <= 0) throw std::runtime_error("socket send failed");
        off += static_cast<size_t>(s);
    }
}

struct WsFrame {
    bool got = false, eof = false;
    uint8_t opcode = 0;
    bool fin = true;
    std::string payload;
};

struct WsClient {
    net::Socket fd = net::invalid;
    std::unique_ptr<BufReader> br;
    int status = 0;
    std::map<std::string, std::string> hs_headers;
    std::string hs_head;
    std::vector<std::pair<std::string, std::string>> text_history;

    static std::unique_ptr<WsClient> connect_to(uint16_t port, const std::string& path = "/v1/audio/transcriptions/stream",
                                                std::vector<std::pair<std::string, std::string>> extra = {}) {
        auto c = std::make_unique<WsClient>();
        c->fd = connect_loopback(port);
        std::string key = "dGhlIHNhbXBsZSBub25jZQ==";
        for (const auto& [k, v] : extra) if (k == "Sec-WebSocket-Key") key = v;
        std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                          "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: " + key + "\r\n";
        for (const auto& [k, v] : extra) if (k != "Sec-WebSocket-Key") req += k + ": " + v + "\r\n";
        req += "\r\n";
        fd_send_all(c->fd, req.data(), req.size());
        c->br = std::make_unique<BufReader>(c->fd);
        if (!c->br->read_head(c->hs_head) || !parse_http_head(c->hs_head, c->status, c->hs_headers)) {
            c->close();
            return c;
        }
        if (c->status == 101) {
            auto it = c->hs_headers.find("sec-websocket-accept");
            if (it == c->hs_headers.end() || it->second != srv_ns::websocket_accept(key)) {
                throw std::runtime_error("Sec-WebSocket-Accept mismatch in WS handshake");
            }
        }
        return c;
    }

    ~WsClient() { close(); }
    void close() {
        if (fd != net::invalid) { net::close(fd); fd = net::invalid; }
    }

    void send_raw(const std::string& bytes) {
        if (fd == net::invalid) throw std::runtime_error("WS socket closed");
        fd_send_all(fd, bytes.data(), bytes.size());
    }
    void send_frame(uint8_t opcode, std::string_view payload, bool fin = true) {
        send_raw(ws_client_frame(opcode, payload, fin, true));
    }
    void send_text(std::string_view s) { send_frame(0x1, s); }
    void send_binary(std::string_view b) { send_frame(0x2, b); }

    WsFrame recv_frame(int timeout_ms = 30000) {
        WsFrame f;
        if (fd == net::invalid) { f.eof = true; return f; }
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        auto rem_ms = [&]() {
            return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(30000,
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count())));
        };
        std::string hdr;
        if (!br->read_exact_n(2, hdr, rem_ms())) { f.eof = br->saw_eof; return f; }
        if ((static_cast<uint8_t>(hdr[1]) & 0x80u) != 0) throw std::runtime_error("server sent MASK=1 frame (forbidden)");
        f.fin = (static_cast<uint8_t>(hdr[0]) & 0x80u) != 0;
        f.opcode = static_cast<uint8_t>(hdr[0]) & 0x0Fu;
        uint64_t len = static_cast<uint8_t>(hdr[1]) & 0x7Fu;
        if (len == 126) {
            std::string e;
            if (!br->read_exact_n(2, e, rem_ms())) { f.eof = br->saw_eof; return f; }
            len = (static_cast<uint64_t>(static_cast<uint8_t>(e[0])) << 8) | static_cast<uint8_t>(e[1]);
        } else if (len == 127) {
            std::string e;
            if (!br->read_exact_n(8, e, rem_ms())) { f.eof = br->saw_eof; return f; }
            len = 0;
            for (char ch : e) len = (len << 8) | static_cast<uint8_t>(ch);
        }
        if (len > 4 * 1024 * 1024) throw std::runtime_error("server frame unexpectedly huge");
        if (!br->read_exact_n(static_cast<size_t>(len), f.payload, rem_ms())) { f.eof = br->saw_eof; return f; }
        f.got = true;
        return f;
    }

    weights::json_detail::JsonValue recv_json_type(const std::string& want, int timeout_ms = 60000) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) throw std::runtime_error("timed out waiting for WS event type '" + want + "'");
            WsFrame f = recv_frame(static_cast<int>(std::min<int64_t>(rem, 30000)));
            if (!f.got) {
                if (f.eof) throw std::runtime_error("WS closed while waiting for event '" + want + "'");
                continue;
            }
            if (f.opcode != 0x1) continue;
            weights::json_detail::JsonValue j = parse_json(f.payload);
            if (j.kind == weights::json_detail::JsonValue::Kind::Object && j.obj.count("type")) {
                const std::string t = j.obj.at("type").text;
                if (t == want) return j;
                if (t == "error" && want != "error") {
                    throw std::runtime_error("unexpected WS error event while waiting for '" + want + "': " + f.payload);
                }
                text_history.emplace_back(t, f.payload);
            }
        }
    }

    // Strict next-event assertion: the very next text frame MUST be of type expected_type.
    weights::json_detail::JsonValue recv_next_json(const std::string& expected_type, int timeout_ms = 15000) {
        WsFrame f = recv_frame(timeout_ms);
        if (!f.got || f.opcode != 0x1) {
            throw std::runtime_error("expected next WS text frame '" + expected_type + "' (got=" +
                                     std::to_string(f.got) + " opcode=" + std::to_string(f.opcode) + ")");
        }
        weights::json_detail::JsonValue j = parse_json(f.payload);
        if (j.kind != weights::json_detail::JsonValue::Kind::Object || !j.obj.count("type") ||
            j.obj.at("type").text != expected_type) {
            throw std::runtime_error("expected next event '" + expected_type + "', got: " + f.payload);
        }
        return j;
    }

    uint16_t expect_close(int timeout_ms = 10000) {
        WsFrame f = recv_frame(timeout_ms);
        if (!f.got || f.opcode != 0x8 || f.payload.size() < 2) {
            throw std::runtime_error("expected WS close frame, got opcode " + std::to_string(f.opcode) + " got=" +
                                     std::to_string(f.got) + " eof=" + std::to_string(f.eof));
        }
        return static_cast<uint16_t>((static_cast<uint8_t>(f.payload[0]) << 8) | static_cast<uint8_t>(f.payload[1]));
    }
};

// ---------------------------------------------------------------------------
// Shared real model instances (loaded once per test process)
// ---------------------------------------------------------------------------
struct SharedModels {
    g2p::G2P g;
    std::unique_ptr<tts::KokoroTTS> tts;
    std::unique_ptr<stt::WhisperSTT> whisper;
    vad::SileroV5Runner silero;

    static SharedModels& instance() {
        static SharedModels m;
        return m;
    }

    void init() {
        if (tts && whisper) return;
        need_file("kokoro-82m/kokoro-v1_0.safetensors");
        need_file("cmudict/cmudict.dict");
        need_file("whisper-tiny-en/model.safetensors");
        need_file("silero-vad-v5/silero_vad_16k.safetensors");
        g.load_cmudict(weights_dir() + "/cmudict/cmudict.dict");
        tts = std::make_unique<tts::KokoroTTS>(weights_dir() + "/kokoro-82m", tts::KokoroOptions{6});
        tts->load_voice("af_heart");
        whisper = std::make_unique<stt::WhisperSTT>(weights_dir() + "/whisper-tiny-en", stt::WhisperOptions{6});
        silero.load(weights_dir() + "/silero-vad-v5/silero_vad_16k.safetensors");
    }
};

struct RunningServer {
    std::unique_ptr<srv_ns::VoiceServer> srv;
    RunningServer(const srv_ns::ServerConfig& cfg, bool with_models) {
        if (with_models) {
            SharedModels::instance().init();
            auto& m = SharedModels::instance();
            srv = std::make_unique<srv_ns::VoiceServer>(cfg, &m.g, m.tts.get(), m.whisper.get(), &m.silero);
        } else {
            srv = std::make_unique<srv_ns::VoiceServer>(cfg);
        }
        srv->start();
    }
    ~RunningServer() { if (srv) srv->stop(); }
    uint16_t port() const { return srv->port(); }
};

srv_ns::ServerConfig base_cfg(const std::string& wdir = "") {
    srv_ns::ServerConfig c;
    c.host = "127.0.0.1";
    c.port = 0;
    c.weights_dir = wdir.empty() ? weights_dir() : wdir;
    return c;
}

std::string build_multipart(const std::string& boundary,
                            const std::vector<std::tuple<std::string, std::string, std::string>>& fields) {
    std::string out;
    for (const auto& [name, ct, data] : fields) {
        out += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"";
        // filename when field is file
        if (name == "file") out += "; filename=\"upload.wav\"";
        out += "\r\n";
        if (!ct.empty()) out += "Content-Type: " + ct + "\r\n";
        out += "\r\n" + data + "\r\n";
    }
    out += "--" + boundary + "--\r\n";
    return out;
}


std::string s16_bytes_string(const std::vector<float>& x) {
    auto v = encode_pcm16_le(x);
    return std::string(reinterpret_cast<const char*>(v.data()), v.size());
}

std::string s16be_bytes_string(const std::vector<float>& x) {
    auto v = encode_pcm16_le(x);
    for (size_t i = 0; i + 1 < v.size(); i += 2) std::swap(v[i], v[i + 1]);
    return std::string(reinterpret_cast<const char*>(v.data()), v.size());
}

uint16_t read_be16(const std::string& s, size_t off) {
    return static_cast<uint16_t>((static_cast<uint8_t>(s[off]) << 8) | static_cast<uint8_t>(s[off + 1]));
}

WavData read_wav_str(const std::string& s) {
    return read_wav_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

template <class F> bool throws_any(F&& f) {
    try { f(); return false; } catch (...) { return true; }
}

// ---------------------------------------------------------------------------
// Pure crypto / UTF-8 / config / VAD transition hook tests (no weights needed)
// ---------------------------------------------------------------------------
TEST_CASE(sha1_base64_rfc6455_and_utf8) {
    // RFC 6455 section 1.3 handshake vector
    CHECK(srv_ns::websocket_accept("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    // FIPS 180-4 SHA-1 vectors
    CHECK(srv_ns::sha1_hex("") == "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    CHECK(srv_ns::sha1_hex("abc") == "a9993e364706816aba3e25717850c26c9cd0d89d");
    CHECK(srv_ns::sha1_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
    CHECK(srv_ns::sha1_hex("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu") ==
          "a49b2446a02c645bf419f995b67091253a04a259");
    CHECK(srv_ns::sha1_hex(std::string(1000000, 'a')) == "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
    CHECK(srv_ns::base64_encode(std::string_view("")) == "");
    CHECK(srv_ns::base64_encode(std::string_view("f")) == "Zg==");
    CHECK(srv_ns::base64_encode(std::string_view("fo")) == "Zm8=");
    CHECK(srv_ns::base64_encode(std::string_view("foo")) == "Zm9v");

    CHECK(srv_ns::is_valid_utf8("hello world"));
    CHECK(srv_ns::is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
    CHECK(!srv_ns::is_valid_utf8(std::string_view("\xC0\x80", 2)));
    CHECK(!srv_ns::is_valid_utf8(std::string_view("\xED\xA0\x80", 3)));
    CHECK(!srv_ns::is_valid_utf8(std::string_view("\xE2\x82", 2)));
    CHECK(!srv_ns::is_valid_utf8(std::string_view("\xFF\xFE", 2)));

    CHECK(srv_ns::constant_time_equal("secret-token", "secret-token"));
    CHECK(!srv_ns::constant_time_equal("secret-token", "secret-tokeN"));
    CHECK(!srv_ns::constant_time_equal("secret-token", "secret-token-x"));
}

TEST_CASE(pna_and_cors_config_validation) {
    srv_ns::ServerConfig c = base_cfg();
    srv_ns::validate_config(c);
    c.allow_private_network = true;
    c.cors_origins = "*";
    CHECK(throws_any([&] { srv_ns::validate_config(c); }));
    c.cors_origins = "";
    CHECK(throws_any([&] { srv_ns::validate_config(c); }));
    c.cors_origins = "   ,  ";
    CHECK(throws_any([&] { srv_ns::validate_config(c); }));
    c.allow_private_network = false;
    c.cors_origins = "*,http://a.example";
    CHECK(throws_any([&] { srv_ns::validate_config(c); }));
    c.cors_origins = "http://a.example,*";
    CHECK(throws_any([&] { srv_ns::validate_config(c); }));
    c.allow_private_network = true;
    c.cors_origins = "http://localhost:5173, https://app.example.com";
    srv_ns::validate_config(c); // valid exact-origin PNA config
    c.cors_origins = "*";
    c.allow_private_network = false;
    srv_ns::validate_config(c); // wildcard CORS without PNA is allowed
}

TEST_CASE(streaming_vad_transition_hook_precedes_blocking_transcribe) {
    // Custom scorer script: 2 speech frames then 20 quiet frames -> speech_start then speech_end.
    struct Script {
        std::vector<float> probs;
        size_t idx = 0;
    } script;
    for (int i = 0; i < 4; ++i) script.probs.push_back(0.05f);
    script.probs.push_back(0.9f); script.probs.push_back(0.92f);
    for (int i = 0; i < 20; ++i) script.probs.push_back(0.05f);

    std::vector<std::string> order;
    stt::StreamingConfig scfg;
    scfg.pre_roll_frames = 2;
    scfg.overhang_frames = 5;
    scfg.onset_frames = 2;
    scfg.partial_interval_frames = 0; // no partial decodes; only final decode
    stt::StreamingVadStt v(
        [&](const std::vector<float>& pcm) -> std::string {
            CHECK(!pcm.empty());
            order.push_back("transcribe");
            return "hello";
        },
        [&](const float*, size_t n) -> float {
            CHECK(n == stt::StreamingVadStt::kFrame);
            return script.probs[std::min(script.idx++, script.probs.size() - 1)];
        }, scfg);
    v.set_on_vad_transition([&](bool in_speech, uint64_t t_ms, float p) {
        order.push_back(in_speech ? "speech_start" : "speech_end");
        CHECK(p >= 0.0f && p <= 1.0f);
        CHECK(t_ms > 0);
    });
    auto ev = v.push(std::vector<float>(stt::StreamingVadStt::kFrame * script.probs.size(), 0.1f));
    // Expected order: speech_start first, speech_end emitted BEFORE blocking transcribe of final.
    CHECK(order.size() == 3);
    CHECK(order[0] == "speech_start");
    CHECK(order[1] == "speech_end");
    CHECK(order[2] == "transcribe");
    CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "hello");
    CHECK(ev[0].t0_ms <= ev[0].t1_ms);
}

// ---------------------------------------------------------------------------
// Model-less loopback HTTP/Auth/CORS/Host/DoS-cap tests (fast)
// ---------------------------------------------------------------------------
TEST_CASE(health_unready_503_and_dynamic_voices_discovery) {
    TempDir tmp;
    const std::string vdir = tmp.path + "/kokoro-82m/voices";
    fs::create_directories(vdir);
    for (const char* f : {"af_heart.safetensors", "am_adam.safetensors", "bf_emma.safetensors",
                          "bad name.safetensors", "slash!.safetensors"}) {
        write_text_file(vdir + "/" + f, "x");
    }
    write_text_file(vdir + "/not_a_voice.bin", "x");
    fs::create_directories(tmp.path + "/kokoro-82m/voices/dir.safetensors");

    RunningServer rs(base_cfg(tmp.path), false);
    CHECK(rs.port() != 0); // ephemeral port 0 chosen by kernel
    HttpResp h = http_req(rs.port(), "GET", "/health");
    CHECK(h.status == 503);
    auto hj = parse_json(h.body);
    CHECK(hj.at("loaded").b == false && hj.at("stt_enabled").b == false);
    CHECK(hj.at("backend").text == "arcane-voice");

    for (const char* path : {"/v1/audio/voices", "/audio/voices"}) {
        HttpResp r = http_req(rs.port(), "GET", path);
        CHECK(r.status == 200);
        auto j = parse_json(r.body);
        CHECK(j.at("backend").text == "arcane-voice" && j.at("model").text == "kokoro-82m");
        CHECK(j.at("default_voice").text == "af_heart");
        CHECK(j.at("aliases").at("nova").text == "af_bella");
        CHECK(j.at("aliases").at("onyx").text == "am_adam");
        CHECK(j.at("aliases").at("echo").text == "am_adam");
        CHECK(j.at("aliases").at("alloy").text == "af_heart");
        CHECK(j.at("aliases").at("default").text == "af_heart");
        CHECK(j.at("voices").arr.size() == 3); // only valid *.safetensors stems
        std::vector<std::string> ids;
        for (const auto& v : j.at("voices").arr) {
            CHECK(v.at("language").text == "en-US");
            CHECK(v.at("name").kind == weights::json_detail::JsonValue::Kind::String);
            ids.push_back(v.at("id").text);
        }
        CHECK(ids == (std::vector<std::string>{"af_heart", "am_adam", "bf_emma"}));
    }
}

TEST_CASE(auth_token_file_modes_env_caching_and_non_echo) {
    TempDir tmp;
    const std::string token = "pair_secret_8f7e6d5c4b3a2019";
    const std::string tf = tmp.path + "/token";
    write_text_file(tf, token + "\n");
#ifdef _WIN32
    voice_test::protect_token(tf, false);
#else
    ::chmod(tf.c_str(), 0600);
#endif

    // Reject group/world readable token files (0644) and symlinks (O_NOFOLLOW).
    const std::string badf = tmp.path + "/bad_token";
    write_text_file(badf, token);
#ifdef _WIN32
    voice_test::protect_token(badf, true);
#else
    ::chmod(badf.c_str(), 0644);
#endif
    CHECK(throws_any([&] {
        srv_ns::ServerConfig c = base_cfg();
        c.auth_token_file = badf;
        RunningServer r(c, false);
    }));
    const std::string symf = tmp.path + "/sym_token";
    fs::create_symlink(tf, symf);
    CHECK(throws_any([&] {
        srv_ns::ServerConfig c = base_cfg();
        c.auth_token_file = symf;
        RunningServer r(c, false);
    }));

    // Explicit auth_token_file server (unset ARCANE_STUDIO_TOKEN for this test, restored via RAII).
    ScopedEnv env_guard("ARCANE_STUDIO_TOKEN");
    env_guard.unset();
    {
        srv_ns::ServerConfig c = base_cfg();
        c.auth_token_file = tf;
        RunningServer rs(c, false);
        // GET /health and OPTIONS exempt from auth.
        CHECK(http_req(rs.port(), "GET", "/health").status == 503); // unready model-less, NOT 401
        CHECK(http_req(rs.port(), "HEAD", "/health").status == 503);
        CHECK(http_req(rs.port(), "OPTIONS", "/v1/audio/speech").status == 204);

        HttpResp un = http_req(rs.port(), "GET", "/v1/audio/voices");
        CHECK(un.status == 401);
        CHECK(un.body.find(token) == std::string::npos);
        for (const auto& [k, v] : un.headers) CHECK(v.find(token) == std::string::npos);
        CHECK(http_req(rs.port(), "GET", "/v1/audio/voices", {{"Authorization", "Bearer wrong"}}).status == 401);
        CHECK(http_req(rs.port(), "GET", "/v1/audio/voices", {{"Authorization", "Bearer " + token}}).status == 200);
        CHECK(http_req(rs.port(), "GET", "/v1/audio/voices", {{"X-Arcane-Pair-Token", token}}).status == 200);
        CHECK(http_req(rs.port(), "GET", "/v1/audio/voices", {{"X-Arcane-Pair-Token", "bad"}}).status == 401);
        // WS upgrade auth required before upgrade; token never echoed.
        auto ws_no = WsClient::connect_to(rs.port());
        CHECK(ws_no->status == 401);
        auto ws_q_bad = WsClient::connect_to(rs.port(), "/v1/audio/transcriptions/stream?token=wrong_tok");
        CHECK(ws_q_bad->status == 401);
        auto ws_q_tok = WsClient::connect_to(rs.port(), "/v1/audio/transcriptions/stream?token=" + token);
        CHECK(ws_q_tok->status != 401 && ws_q_tok->hs_head.find(token) == std::string::npos);
    }

    // ARCANE_STUDIO_TOKEN read once at startup (clear env right after start; token must stay cached).
    env_guard.set("env_only_token_776655");
    {
        srv_ns::ServerConfig c = base_cfg();
        RunningServer rs(c, false);
        env_guard.unset();
        CHECK(http_req(rs.port(), "GET", "/v1/audio/voices").status == 401);
        CHECK(http_req(rs.port(), "GET", "/v1/audio/voices", {{"Authorization", "Bearer env_only_token_776655"}}).status == 200);
        CHECK(http_req(rs.port(), "GET", "/health").status != 401); // still exempt
    }
}

TEST_CASE(cors_pna_exact_origin_vs_foreign_vs_wildcard) {
    {
        srv_ns::ServerConfig c = base_cfg();
        c.cors_origins = "http://localhost:5173, https://app.example.com";
        c.allow_private_network = true;
        RunningServer rs(c, false);
        // Exact origin + PNA requested -> ACAO exact + PNA true + Vary: Origin.
        auto r1 = http_req(rs.port(), "OPTIONS", "/v1/audio/speech",
                           {{"Origin", "http://localhost:5173"}, {"Access-Control-Request-Private-Network", "true"},
                            {"Access-Control-Request-Method", "POST"}});
        CHECK(r1.status == 204);
        CHECK(r1.get("access-control-allow-origin") == "http://localhost:5173");
        CHECK(r1.get("access-control-allow-private-network") == "true");
        CHECK(r1.get("vary").find("Origin") != std::string::npos);

        // Foreign origin -> 204 but NO ACAO and NO PNA header.
        auto r2 = http_req(rs.port(), "OPTIONS", "/v1/audio/speech",
                           {{"Origin", "https://evil.example.com"}, {"Access-Control-Request-Private-Network", "true"}});
        CHECK(r2.status == 204);
        CHECK(!r2.has("access-control-allow-origin"));
        CHECK(!r2.has("access-control-allow-private-network"));

        // Exact origin without PNA request -> ACAO but NO PNA header.
        auto r3 = http_req(rs.port(), "OPTIONS", "/v1/audio/speech", {{"Origin", "http://localhost:5173"}});
        CHECK(r3.status == 204 && r3.get("access-control-allow-origin") == "http://localhost:5173");
        CHECK(!r3.has("access-control-allow-private-network"));

        // Actual GET with exact origin also carries ACAO.
        auto r4 = http_req(rs.port(), "GET", "/v1/audio/voices", {{"Origin", "https://app.example.com"}});
        CHECK(r4.status == 200 && r4.get("access-control-allow-origin") == "https://app.example.com");
    }
    {
        // Wildcard CORS allowed when PNA is off; never emits PNA true.
        srv_ns::ServerConfig c = base_cfg();
        c.cors_origins = "*";
        c.allow_private_network = false;
        RunningServer rs(c, false);
        auto r = http_req(rs.port(), "OPTIONS", "/v1/audio/speech",
                          {{"Origin", "https://anyone.example"}, {"Access-Control-Request-Private-Network", "true"}});
        CHECK(r.status == 204 && r.get("access-control-allow-origin") == "*");
        CHECK(!r.has("access-control-allow-private-network"));
    }
}

TEST_CASE(loopback_host_dns_rebinding_guard_and_dos_caps) {
    RunningServer rs(base_cfg(), false);
    const uint16_t p = rs.port();
    CHECK(http_req(p, "GET", "/health", {}, "", true, "evil.example.com").status == 403);
    CHECK(http_req(p, "GET", "/health", {}, "", true, "attacker.com:" + std::to_string(p)).status == 403);
    CHECK(http_req(p, "GET", "/health", {}, "", true, "127.0.0.1:" + std::to_string(p)).status != 403);
    CHECK(http_req(p, "GET", "/health", {}, "", true, "localhost").status != 403);
    // Duplicate Host raw request -> 400 (malformed framing, not a valid non-loopback host)
    CHECK(http_raw(p, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: evil.com\r\n\r\n").status == 400);
    // Missing Host raw -> 400
    CHECK(http_raw(p, "GET /health HTTP/1.1\r\nUser-Agent: x\r\n\r\n").status == 400);
    // Malformed bracketed IPv6 Host literals -> 400 (not 403); valid [::1] is accepted.
    CHECK(http_req(p, "GET", "/health", {}, "", true, "[abcd]").status == 400);
    CHECK(http_req(p, "GET", "/health", {}, "", true, "[abcd]:8080").status == 400);
    CHECK(http_req(p, "GET", "/health", {}, "", true, "[127.0.0.1]").status == 400);
    CHECK(http_req(p, "GET", "/v1/audio/voices", {}, "", true, "[::1]").status == 200);

    // Server bound to a non-default loopback IP (127.0.0.2) accepts its own Host and clears port on stop.
    {
        srv_ns::ServerConfig c2 = base_cfg();
        c2.host = "127.0.0.2";
        srv_ns::VoiceServer srv2(c2);
        srv2.start();
        const uint16_t p2 = srv2.port();
        CHECK(p2 != 0);
        CHECK(srv2.url().find("127.0.0.2") != std::string::npos);
        const net::Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(fd != net::invalid);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(p2);
        sa.sin_addr.s_addr = htonl(0x7f000002u); // 127.0.0.2
        CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0);
        const std::string req = "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.2:" + std::to_string(p2) + "\r\nConnection: close\r\n\r\n";
        fd_send_all(fd, req.data(), req.size());
        BufReader br(fd);
        HttpResp r2;
        CHECK(read_http_response(br, r2.status, r2.headers, r2.body));
        CHECK(r2.status == 200);
        srv2.stop();
        CHECK(srv2.port() == 0);
    }

    // 411 Length Required on POST without Content-Length.
    CHECK(http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}}, "", false).status == 411);
    // 501 Not Implemented on Transfer-Encoding: chunked.
    auto te = http_raw(p, "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
    CHECK(te.status == 501);

    // 413 Payload Too Large caps (before sending body).
    const std::string cl_big_speech = std::to_string(srv_ns::kMaxSpeechJsonBytes + 1);
    CHECK(http_raw(p, "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " + cl_big_speech + "\r\n\r\n").status == 413);
    const std::string cl_big_stt = std::to_string(srv_ns::kMaxTranscribeBodyBytes + 1);
    CHECK(http_raw(p, "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: audio/wav\r\nContent-Length: " + cl_big_stt + "\r\n\r\n").status == 413);

    // Expect: 100-continue with oversized Content-Length -> immediate 413, never 100 Continue.
    auto exp413 = http_raw(p, "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                             cl_big_speech + "\r\nExpect: 100-continue\r\n\r\n");
    CHECK(exp413.status == 413);

    // Header count > 64 and header bytes > 16 KiB -> 431.
    std::string many_h = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    for (int i = 0; i < 70; ++i) many_h += "X-H" + std::to_string(i) + ": v\r\n";
    many_h += "\r\n";
    CHECK(http_raw(p, many_h).status == 431);
    std::string big_h = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: " + std::string(17000, 'a') + "\r\n\r\n";
    CHECK(http_raw(p, big_h).status == 431);
}

// ---------------------------------------------------------------------------
// RFC 6455 framing & protocol violation tests (live loopback server)
// ---------------------------------------------------------------------------
TEST_CASE(ws_rfc6455_framing_upgrade_and_close_codes) {
    RunningServer rs(base_cfg(), true);
    const uint16_t port = rs.port();

    auto ws = WsClient::connect_to(port);
    CHECK(ws->status == 101);
    CHECK(ws->hs_headers.at("upgrade") == "websocket");
    auto ready = ws->recv_json_type("ready");
    CHECK(ready.at("sample_rate").as_u64() == 16000);
    CHECK(ready.at("encoding").text == "pcm_s16le");
    CHECK(ready.at("vad").text == "silero");

    // Protocol Ping 0x9 -> Pong 0xA exact payload (MASK=0 on server frame).
    ws->send_frame(0x9, "hello-ping");
    WsFrame pong = ws->recv_frame(5000);
    CHECK(pong.got && pong.opcode == 0xA && pong.payload == "hello-ping");

    // 7-bit length, 16-bit extended length (126), 64-bit extended length (127).
    ws->send_text("{\"type\":\"ping\"}"); // 15 bytes, 7-bit
    CHECK(ws->recv_json_type("pong").at("type").text == "pong");
    std::string pad16 = "{\"type\":\"ping\"}" + std::string(285, ' ');
    CHECK(pad16.size() == 300);
    ws->send_text(pad16);
    CHECK(ws->recv_json_type("pong").at("type").text == "pong");
    std::string pad64 = "{\"type\":\"ping\"}" + std::string(69985, ' ');
    CHECK(pad64.size() == 70000);
    ws->send_text(pad64);
    CHECK(ws->recv_json_type("pong").at("type").text == "pong");

    // Fragmented text frame with an interleaved control Ping between fragments (RFC 6455 §5.4).
    const std::string frag_msg = "{\"type\":\"ping\"}";
    ws->send_frame(0x1, frag_msg.substr(0, 5), false);           // FIN=0 text
    ws->send_frame(0x9, "interleaved");                           // Ping mid-fragment
    ws->send_frame(0x0, frag_msg.substr(5, 4), false);            // FIN=0 continuation
    ws->send_frame(0x0, frag_msg.substr(9), true);                // FIN=1 continuation
    bool saw_pong_ctrl = false, saw_app_pong = false;
    for (int i = 0; i < 5 && !(saw_pong_ctrl && saw_app_pong); ++i) {
        WsFrame f = ws->recv_frame(5000);
        CHECK(f.got);
        if (f.opcode == 0xA) { CHECK(f.payload == "interleaved"); saw_pong_ctrl = true; }
        else if (f.opcode == 0x1) { CHECK(parse_json(f.payload).at("type").text == "pong"); saw_app_pong = true; }
    }
    CHECK(saw_pong_ctrl && saw_app_pong);

    // Binary frame > 128 KiB -> clean JSON error, socket stays alive; odd byte length -> JSON error, stays alive.
    ws->send_binary(std::string(200 * 1024, '\x01')); // 200 KiB > 128 KiB (frame < 256 KiB cap)
    auto err1 = ws->recv_json_type("error");
    CHECK(err1.at("type").text == "error");
    ws->send_binary(std::string(101, '\x02')); // odd byte count
    auto err2 = ws->recv_json_type("error");
    CHECK(err2.at("type").text == "error");
    ws->send_text("{\"type\":\"ping\"}");
    CHECK(ws->recv_json_type("pong").at("type").text == "pong");

    // Close (0x8) echo with exact payload.
    ws->send_frame(0x8, std::string("\x03\xe8", 2) + "bye");
    {
        WsFrame cf = ws->recv_frame(5000);
        CHECK(cf.got && cf.opcode == 0x8 && cf.payload == std::string("\x03\xe8" "bye", 5));
        CHECK(read_be16(cf.payload, 0) == 1000);
    }
    ws->close();
    {
        // Empty Close frame -> server replies with an empty Close frame (no synthetic 1005).
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_frame(0x8, "");
        WsFrame cf = w->recv_frame(5000);
        CHECK(cf.got && cf.opcode == 0x8 && cf.payload.empty());
    }

    // Protocol error close codes on fresh connections.
    {
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_raw(ws_client_frame(0x1, "{\"type\":\"ping\"}", true, false)); // MASK=0
        CHECK(w->expect_close() == 1002);
    }
    {
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_raw(ws_client_frame(0x1, "hi", true, true, 0x40)); // RSV1 != 0
        CHECK(w->expect_close() == 1002);
    }
    {
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_frame(0x3, "bad-op"); // unknown opcode
        CHECK(w->expect_close() == 1002);
    }
    {
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_frame(0x9, std::string(126, 'x')); // ping payload > 125
        CHECK(w->expect_close() == 1002);
    }
    {
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_frame(0x0, "orphan", true); // continuation without initial frame
        CHECK(w->expect_close() == 1002);
    }
    {
        // 64-bit length with MSB=1: header 0x82, 0xFF + 8-byte len 0x8000000000000001 + 4-byte mask
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        std::string bad_hdr("\x82\xFF\x80\x00\x00\x00\x00\x00\x00\x01", 10);
        bad_hdr.append("\x37\xfa\x21\x3d", 4);
        w->send_raw(bad_hdr);
        CHECK(w->expect_close() == 1002);
    }
    {
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        w->send_text(std::string("\xff\xfe\x80", 3)); // invalid UTF-8 in text frame
        CHECK(w->expect_close() == 1007);
    }
    {
        // Single frame > 256 KiB (300000 bytes) -> 1009 without needing to send payload.
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        std::string hdr("\x82\xFF", 2);
        const uint64_t big = 300000;
        for (int i = 7; i >= 0; --i) hdr.push_back(static_cast<char>((big >> (i * 8)) & 0xFF));
        hdr.append("\x37\xfa\x21\x3d", 4);
        w->send_raw(hdr);
        CHECK(w->expect_close() == 1009);
    }
    {
        // Reassembled message > 1 MiB via 256 KiB fragments -> 1009.
        auto w = WsClient::connect_to(port); (void)w->recv_json_type("ready");
        const std::string piece(262144, '\x03'); // exactly 256 KiB
        for (int i = 0; i < 4; ++i) {
            // 4 * 256 KiB = exactly 1 MiB (allowed); send first 3 masked normally, last + extra triggers 1009.
            w->send_frame(i == 0 ? 0x2 : 0x0, piece, false);
        }
        w->send_frame(0x0, std::string(1024, '\x04'), true); // pushes accumulated size over 1 MiB
        CHECK(w->expect_close() == 1009);
    }
}

TEST_CASE(ws_max_sessions_cap) {
    srv_ns::ServerConfig c = base_cfg();
    c.max_ws_sessions = 2;
    RunningServer rs(c, true);
    auto w1 = WsClient::connect_to(rs.port());
    auto w2 = WsClient::connect_to(rs.port());
    CHECK(w1->status == 101 && w2->status == 101);
    (void)w1->recv_json_type("ready");
    (void)w2->recv_json_type("ready");
    auto w3 = WsClient::connect_to(rs.port());
    CHECK(w3->status == 503);
    w3->close();
    w1->close(); // close first session -> server frees WS slot
    bool got_slot = false;
    for (int i = 0; i < 40 && !got_slot; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        auto w = WsClient::connect_to(rs.port());
        if (w->status == 101) got_slot = true;
    }
    CHECK(got_slot);
}

// ---------------------------------------------------------------------------
// HTTP TTS: /v1/audio/speech WAV/PCM, headers, aliases, validation
// ---------------------------------------------------------------------------
TEST_CASE(http_health_voices_and_speech_wav_pcm_validation) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    HttpResp h = http_req(p, "GET", "/health");
    CHECK(h.status == 200);
    auto hj = parse_json(h.body);
    CHECK(hj.at("status").text == "ready" && hj.at("backend").text == "arcane-voice");
    CHECK(hj.at("model").text == "kokoro-82m" && hj.at("sample_rate").as_u64() == 24000);
    CHECK(hj.at("channels").as_u64() == 1 && hj.at("sample_format").text == "s16le");
    CHECK(hj.at("formats").arr.size() == 2 && hj.at("streaming").b && hj.at("loaded").b && hj.at("stt_enabled").b);
    CHECK(hj.at("stt_stream_ws").text == "/v1/audio/transcriptions/stream");
    CHECK(hj.at("voices").arr.size() >= 3);
    HttpResp hh = http_req(p, "HEAD", "/health");
    CHECK(hh.status == 200 && hh.body.empty());
    HttpResp vv = http_req(p, "GET", "/v1/audio/voices");
    CHECK(vv.status == 200 && parse_json(vv.body).at("voices").arr.size() >= 3);

    // WAV synthesis with alias "alloy" -> af_heart and custom request-id echo.
    const std::string wav_body = "{\"input\":\"Hello world from the speech server.\",\"voice\":\"alloy\",\"speed\":1.0,\"response_format\":\"wav\",\"seed\":7}";
    HttpResp wr = http_req(p, "POST", "/v1/audio/speech",
                           {{"Content-Type", "application/json"}, {"X-Arcane-Request-Id", "req-abc-123"}}, wav_body);
    CHECK(wr.status == 200);
    CHECK(wr.get("content-type") == "audio/wav");
    CHECK(wr.get("x-arcane-audio-sample-rate") == "24000");
    CHECK(wr.get("x-arcane-audio-channels") == "1");
    CHECK(wr.get("x-arcane-audio-sample-format") == "s16le");
    CHECK(wr.get("x-arcane-audio-voice") == "af_heart");
    CHECK(wr.get("x-arcane-audio-backend") == "arcane-voice");
    CHECK(!wr.get("x-arcane-audio-duration-ms").empty() && !wr.get("x-arcane-audio-synth-ms").empty());
    CHECK(wr.get("x-arcane-request-id") == "req-abc-123");
    WavData wd = read_wav_str(wr.body);
    CHECK(wd.sample_rate == 24000 && wd.channels == 1 && wd.samples.size() > 12000);

    // Non-streaming raw PCM and /audio/speech alias.
    HttpResp pr = http_req(p, "POST", "/audio/speech", {{"Content-Type", "application/json"}},
                           "{\"input\":\"Short PCM check.\",\"response_format\":\"pcm\"}");
    CHECK(pr.status == 200 && pr.body.size() > 2000 && pr.body.size() % 2 == 0);
    CHECK(pr.get("x-arcane-audio-sample-format") == "s16le");

    // Aliases resolution checks (short text to keep synthesis fast).
    for (const auto& [alias, resolved] : std::vector<std::pair<std::string, std::string>>{
             {"default", "af_heart"}, {"nova", "af_bella"}, {"onyx", "am_adam"}, {"echo", "am_adam"}}) {
        HttpResp r = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                              "{\"input\":\"Hi.\",\"voice\":\"" + alias + "\",\"response_format\":\"pcm\"}");
        CHECK(r.status == 200);
        CHECK(r.get("x-arcane-audio-voice") == resolved);
    }

    // Invalid request bodies -> 400.
    const std::vector<std::string> bad_bodies = {
        "{}", "{\"input\":\"\"}", "{\"input\":\"" + std::string(32769, 'a') + "\"}",
        "{\"input\":\"a\\u0000b\"}", "{\"input\":\"hi\",\"speed\":true}", "{\"input\":\"hi\",\"speed\":false}",
        "{\"input\":\"hi\",\"speed\":0.2}", "{\"input\":\"hi\",\"speed\":4.5}", "{\"input\":\"hi\",\"speed\":\"1.0\"}",
        "{\"input\":\"hi\",\"response_format\":\"mp3\"}", "{\"input\":\"hi\",\"voice\":\"../../etc/passwd\"}",
        "{\"input\":\"hi\",\"voice\":\"no_such_voice_zzz\"}", "{\"input\":\"hi\",\"stream\":\"yes\"}",
        "{\"input\":\"hi\",\"seed\":-1}", "{\"input\":\"hi\",\"seed\":true}", "not json", "[1,2,3]",
    };
    for (const auto& bb : bad_bodies) {
        HttpResp r = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}}, bb);
        CHECK_MSG(r.status == 400, "expected 400 for body prefix '" << bb.substr(0, 40) << "', got " << r.status);
    }
}

// Reads one HTTP chunk on an active chunked stream (returns false on EOF/err, sz_out == 0 on terminal).
bool read_one_http_chunk(BufReader& br, size_t& sz_out, std::string& data_out, int timeout_ms = 60000) {
    std::string line;
    if (!br.read_line(line, timeout_ms)) return false;
    const size_t semi = line.find(';');
    const std::string_view hp(line.data(), semi == std::string::npos ? line.size() : semi);
    size_t sz = 0;
    auto r = std::from_chars(hp.data(), hp.data() + hp.size(), sz, 16);
    if (r.ec != std::errc()) return false;
    sz_out = sz;
    data_out.clear();
    if (sz == 0) return true;
    std::string crlf;
    return br.read_exact_n(sz, data_out, timeout_ms) && br.read_exact_n(2, crlf, timeout_ms) && crlf == "\r\n";
}

TEST_CASE(http_speech_chunked_stream_pcm_abort_and_queue_cap_503) {
    srv_ns::ServerConfig c = base_cfg();
    c.max_tts_queue = 0; // no waiting queue: any concurrent synthesis request must get 503 + Retry-After: 1
    RunningServer rs(c, true);
    const uint16_t p = rs.port();

    const std::string long_text =
        "Sentence number one of the streaming test. Sentence number two continues speaking here. "
        "Sentence number three keeps the voice going. Sentence number four adds more words. "
        "Sentence number five extends the utterance further. Sentence number six still talking. "
        "Sentence number seven is longer still. Sentence number eight keeps going along nicely. "
        "Sentence number nine gives more audio frames. Sentence number ten continues the test. "
        "Sentence number eleven approaches the end slowly. Sentence number twelve finishes it all.";

    // 1) Start streaming request A on raw socket and read headers + first 2 wire chunks incrementally.
    net::Socket fdA = connect_loopback(p);
    const std::string bodyA = "{\"input\":\"" + long_text + "\",\"response_format\":\"pcm\",\"stream\":true}";
    std::string reqA = "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(bodyA.size()) + "\r\n\r\n" + bodyA;
    fd_send_all(fdA, reqA.data(), reqA.size());
    BufReader brA(fdA);
    std::string headA;
    CHECK(brA.read_head(headA, 60000));
    int stA = 0;
    std::map<std::string, std::string> hA;
    CHECK(parse_http_head(headA, stA, hA));
    CHECK(stA == 200 && hA.at("transfer-encoding") == "chunked");
    size_t cz1 = 0, cz2 = 0;
    std::string cd1, cd2;
    CHECK(read_one_http_chunk(brA, cz1, cd1) && cz1 > 0);
    CHECK(read_one_http_chunk(brA, cz2, cd2) && cz2 > 0);
    CHECK(cz1 % 2 == 0 && cz1 <= 16384 && cz2 % 2 == 0 && cz2 <= 16384);
    CHECK(cd1.size() == cz1); // decoded chunk bytes

    // 2) Queue cap: while A holds synthesis, B fails fast with 503 + Retry-After: 1.
    HttpResp qb = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                           "{\"input\":\"Queue full check.\",\"response_format\":\"wav\"}");
    CHECK(qb.status == 503);
    CHECK(qb.get("retry-after") == "1");
    // Streaming B also fails with 503 before 200 streaming headers.
    HttpResp qb2 = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                            "{\"input\":\"Second stream.\",\"response_format\":\"pcm\",\"stream\":true}");
    CHECK(qb2.status == 503 && qb2.get("retry-after") == "1");

    // 3) Barge-in abort via SHUT_RDWR: server checks POLLHUP/POLLERR before every synthesize_ids chunk.
    ::shutdown(fdA, net::both);
    net::close(fdA);
    const auto t_abort = Clock::now();
    bool freed = false;
    for (int i = 0; i < 400 && !freed; ++i) {
        HttpResp after = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                                  "{\"input\":\"Aborted.\",\"response_format\":\"pcm\"}");
        if (after.status == 200) freed = true;
        else { CHECK(after.status == 503); std::this_thread::sleep_for(std::chrono::milliseconds(25)); }
    }
    const double abort_free_s = std::chrono::duration<double>(Clock::now() - t_abort).count();
    std::cout << "  barge-in abort freed TTS slot in " << abort_free_s << " s\n";
#if defined(__SANITIZE_THREAD__)
    constexpr double kAbortFreeLimitS = 30.0;
#else
    const double kAbortFreeLimitS = (std::getenv("TSAN_OPTIONS") != nullptr || std::getenv("TSAN") != nullptr) ? 30.0 : 8.0;
#endif
    CHECK(freed && abort_free_s < kAbortFreeLimitS);
    CHECK(http_req(p, "GET", "/health").status == 200);

    // Half-close (shutdown(SHUT_WR)) after sending request must NOT abort streamed PCM response.
    {
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        const std::string body_hc =
            "{\"input\":\"Half close one sentence. Half close second sentence.\",\"response_format\":\"pcm\",\"stream\":true}";
        std::string req_hc = "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                             std::to_string(body_hc.size()) + "\r\n\r\n" + body_hc;
        fd_send_all(fd, req_hc.data(), req_hc.size());
        CHECK(::shutdown(fd, net::write_side) == 0);
        BufReader br_hc(fd);
        HttpResp r_hc;
        CHECK(read_http_response(br_hc, r_hc.status, r_hc.headers, r_hc.body, &r_hc.wire_chunk_sizes));
        CHECK(r_hc.status == 200);
        CHECK(r_hc.get("transfer-encoding") == "chunked");
        CHECK(r_hc.body.size() > 1000 && r_hc.body.size() % 2 == 0);
        CHECK(!r_hc.wire_chunk_sizes.empty());
    }

    // 4) Complete clean chunked PCM stream on short 2-sentence input via HTTP client decoder.
    const std::string short_stream = "{\"input\":\"First short stream sentence. Second short stream sentence.\","
                                     "\"response_format\":\"pcm\",\"stream\":true}";
    HttpResp full = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}}, short_stream);
    CHECK(full.status == 200);
    CHECK(full.get("transfer-encoding") == "chunked");
    CHECK(full.body.size() > 10000 && full.body.size() % 2 == 0);
    CHECK(!full.wire_chunk_sizes.empty());
    for (size_t n : full.wire_chunk_sizes) CHECK(n > 0 && n % 2 == 0 && n <= 16384);

    // stream:true with response_format:"wav" still returns valid WAV.
    HttpResp sw = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                           "{\"input\":\"Wav stream flag.\",\"response_format\":\"wav\",\"stream\":true}");
    CHECK(sw.status == 200 && sw.get("content-type") == "audio/wav" && !sw.get("transfer-encoding").size());
}

// ---------------------------------------------------------------------------
// HTTP STT: /v1/audio/transcriptions json/text/verbose_json, multipart, Expect
// ---------------------------------------------------------------------------
TEST_CASE(http_transcriptions_formats_multipart_and_expect_continue) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    // Synthesize reference WAV via HTTP TTS (24 kHz) and derive 16 kHz WAV/PCM.
    HttpResp synth = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                              "{\"input\":\"" + std::string(kDefaultText) + "\",\"response_format\":\"wav\"}");
    CHECK(synth.status == 200);
    WavData wd = read_wav_str(synth.body);
    const std::vector<float> pcm16 = resample_kaiser(wd.samples, wd.sample_rate, 16000);
    const std::vector<uint8_t> wav16_v = encode_wav_pcm16(pcm16, 16000);
    const std::string wav16(wav16_v.begin(), wav16_v.end());

    // 1) Raw audio/wav default json.
    HttpResp rj = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "audio/wav"}}, std::string(synth.body));
    CHECK(rj.status == 200);
    const auto jj = parse_json(rj.body);
    CHECK(jj.at("text").kind == weights::json_detail::JsonValue::Kind::String);
    double wer = stt::word_error_rate(kDefaultText, jj.at("text").text, stt::Compounds::joined_or_split);
    std::cout << "  HTTP WAV STT text: \"" << jj.at("text").text << "\" WER=" << wer << "\n";
    CHECK(wer <= 0.25);

    // Raw wav query format text and verbose_json.
    HttpResp rt = http_req(p, "POST", "/v1/audio/transcriptions?response_format=text", {{"Content-Type", "audio/wav"}}, wav16);
    CHECK(rt.status == 200 && rt.get("content-type") == "text/plain; charset=utf-8");
    CHECK(!rt.body.empty() && rt.body.front() != '{');
    HttpResp rv = http_req(p, "POST", "/v1/audio/transcriptions?response_format=verbose_json", {{"Content-Type", "audio/wav"}}, wav16);
    CHECK(rv.status == 200);
    const auto vj = parse_json(rv.body);
    CHECK(vj.at("task").text == "transcribe" && vj.at("language").text == "en");
    CHECK(vj.at("text").text.find("Hello") != std::string::npos || vj.at("text").text.find("hello") != std::string::npos);
    CHECK(vj.at("duration").kind == weights::json_detail::JsonValue::Kind::Number);
    CHECK(vj.at("segments").arr.size() >= 1);
    CHECK(vj.at("x_arcane").at("model").text == "whisper-tiny.en");
    CHECK(vj.at("x_arcane").at("device").text == "cpu");
    CHECK(vj.at("x_arcane").at("windows").as_u64() == 1);
    CHECK(vj.at("x_arcane").at("transcribe_s").kind == weights::json_detail::JsonValue::Kind::Number);

    // Raw audio/pcm and audio/l16 with sample_rate query / header.
    const std::string pcm16_str = s16_bytes_string(pcm16);
    HttpResp rp = http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=16000", {{"Content-Type", "audio/pcm"}}, pcm16_str);
    CHECK(rp.status == 200 && !parse_json(rp.body).at("text").text.empty());
    HttpResp rl = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "audio/l16"}, {"X-Sample-Rate", "16000"}}, s16be_bytes_string(pcm16));
    CHECK(rl.status == 200);
    HttpResp rl16 = http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=16000", {{"Content-Type", "audio/s16le"}}, pcm16_str);
    CHECK(rl16.status == 200);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=abc", {{"Content-Type", "audio/pcm"}}, pcm16_str).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "audio/pcm"}}, "abc").status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "text/plain"}}, "hello").status == 415);

    // 2) Multipart response_format text / verbose_json / language variants.
    const std::string bnd = "ArcaneP2FBoundary42x";
    std::string mp_text = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"response_format", "", "text"}});
    HttpResp mpt = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, mp_text);
    CHECK(mpt.status == 200 && mpt.get("content-type") == "text/plain; charset=utf-8" && !mpt.body.empty());

    std::string mp_vj = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"language", "", "en"}, {"response_format", "", "verbose_json"}});
    HttpResp mpvr = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=\"" + bnd + "\""}}, mp_vj);
    CHECK(mpvr.status == 200);
    CHECK(parse_json(mpvr.body).at("segments").arr.size() >= 1);

    for (const char* lang : {"", "en", "english"}) {
        std::string mp = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"language", "", lang}});
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, mp).status == 200);
    }
    {
        std::string mp_fr = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"language", "", "fr"}});
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, mp_fr).status == 400);
        std::string mp_badfmt = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"response_format", "", "xml"}});
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, mp_badfmt).status == 400);
        // Duplicate boundary= parameters (identical or conflicting) -> 400; extra non-boundary param still fine.
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-data; boundary=" + bnd + "; boundary=" + bnd}}, mp_text).status == 400);
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-data; boundary=" + bnd + "; boundary=otherBnd"}}, mp_text).status == 400);
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-data; charset=utf-8; boundary=" + bnd + "; foo=bar"}}, mp_text).status == 200);
        // > 16 parts rejected.
        std::vector<std::tuple<std::string, std::string, std::string>> many;
        for (int i = 0; i < 17; ++i) many.emplace_back("k" + std::to_string(i), "", "v");
        std::string mp17 = build_multipart(bnd, many);
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, mp17).status == 400);
        // Strict boundary prefix collision inside field value must NOT split as delimiter.
        std::string trap = "json\r\n--" + bnd + "EXTRA";
        std::string mp_trap = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"response_format", "", trap}});
        HttpResp tr = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, mp_trap);
        CHECK(tr.status == 400); // response_format keeps full string including boundary prefix -> rejected
    }

    // 3) Expect: 100-continue -> server sends 100 Continue first, then accepts body and returns 200 JSON.
    {
        std::string mp_body = build_multipart(bnd, {{"file", "audio/wav", wav16}, {"response_format", "", "json"}});
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        std::string hdr = "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: multipart/form-data; boundary=" +
                          bnd + "\r\nContent-Length: " + std::to_string(mp_body.size()) + "\r\nExpect: 100-continue\r\n\r\n";
        fd_send_all(fd, hdr.data(), hdr.size());
        BufReader br(fd);
        std::string cont_head;
        CHECK(br.read_head(cont_head, 5000));
        CHECK(cont_head == "HTTP/1.1 100 Continue");
        fd_send_all(fd, mp_body.data(), mp_body.size());
        int st = 0;
        std::map<std::string, std::string> hh;
        std::string out_body;
        CHECK(read_http_response(br, st, hh, out_body));
        CHECK(st == 200);
        CHECK(parse_json(out_body).at("text").text.find("world") != std::string::npos ||
              parse_json(out_body).at("text").text.find("World") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------
// Full round-trip: HTTP Kokoro -> HTTP STT + WS stream (vad silero + vad off)
// ---------------------------------------------------------------------------
TEST_CASE(round_trip_http_speech_to_http_stt_and_ws_stream) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    // 1) HTTP TTS -> HTTP STT.
    HttpResp sp = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                           "{\"input\":\"" + std::string(kDefaultText) + "\",\"voice\":\"af_heart\",\"speed\":1.0,\"response_format\":\"wav\"}");
    CHECK(sp.status == 200);
    WavData w = read_wav_str(sp.body);
    CHECK(w.sample_rate == 24000);
    const std::vector<float> pcm16 = resample_kaiser(w.samples, w.sample_rate, 16000);
    const std::string pcm16_bytes = s16_bytes_string(pcm16);

    HttpResp tr = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "audio/wav"}}, sp.body);
    CHECK(tr.status == 200);
    const std::string http_text = parse_json(tr.body).at("text").text;
    const double http_wer = stt::word_error_rate(kDefaultText, http_text, stt::Compounds::joined_or_split);
    std::cout << "  Round-trip HTTP STT: \"" << http_text << "\" WER=" << http_wer << "\n";
    CHECK(http_wer <= 0.25);

    // 2) WS vad:"silero": immediate vad lifecycle events BEFORE final transcription, monotonic rev, t0<=t1.
    auto ws = WsClient::connect_to(p);
    CHECK(ws->status == 101);
    (void)ws->recv_json_type("ready");
    ws->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"silero\","
                  "\"overhang_ms\":480,\"pre_roll_ms\":224,\"onset_frames\":2,\"onset_prob\":0.50,"
                  "\"offset_prob\":0.35,\"partial_interval_ms\":640}");
    std::vector<float> stream16(6400, 0.0f); // 0.4 s leading silence
    stream16.insert(stream16.end(), pcm16.begin(), pcm16.end());
    stream16.insert(stream16.end(), 24000, 0.0f); // 1.5 s trailing silence -> VAD closes utterance
    const size_t chunk_s = 1600; // 100 ms frames
    for (size_t i = 0; i < stream16.size(); i += chunk_s) {
        const size_t n = std::min(chunk_s, stream16.size() - i);
        ws->send_binary(s16_bytes_string(std::vector<float>(stream16.begin() + static_cast<std::ptrdiff_t>(i),
                                                            stream16.begin() + static_cast<std::ptrdiff_t>(i + n))));
    }
    ws->send_text("{\"type\":\"ping\"}"); // arrives after all audio processed

    std::vector<weights::json_detail::JsonValue> events;
    bool got_pong = false;
    const auto t_end = Clock::now() + std::chrono::seconds(120);
    while (!got_pong && Clock::now() < t_end) {
        WsFrame f = ws->recv_frame(60000);
        CHECK(f.got && f.opcode == 0x1);
        auto j = parse_json(f.payload);
        const std::string type = j.at("type").text;
        if (type == "pong") { got_pong = true; break; }
        CHECK(type == "vad" || type == "partial" || type == "stable" || type == "final");
        events.push_back(std::move(j));
    }
    CHECK(got_pong);

    long start_idx = -1, end_idx = -1;
    size_t final_count = 0, partial_count = 0;
    uint64_t last_rev = 0;
    std::string vad_final_text;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto& e = events[i];
        const std::string type = e.at("type").text;
        if (type == "vad") {
            const std::string st = e.at("state").text;
            CHECK(st == "speech_start" || st == "speech_end");
            (void)e.at("t_ms").as_u64();
            CHECK(e.at("prob").kind == weights::json_detail::JsonValue::Kind::Number);
            if (st == "speech_start" && start_idx < 0) start_idx = static_cast<long>(i);
            if (st == "speech_end" && end_idx < 0) end_idx = static_cast<long>(i);
        } else {
            CHECK(e.at("rev").as_u64() > last_rev);
            last_rev = e.at("rev").as_u64();
            CHECK(e.at("t0_ms").as_u64() <= e.at("t1_ms").as_u64());
            if (type == "final") {
                CHECK(e.obj.count("reason") && e.at("reason").kind == weights::json_detail::JsonValue::Kind::String);
                ++final_count;
                if (!vad_final_text.empty()) vad_final_text += " ";
                vad_final_text += e.at("text").text;
            } else if (type == "partial") {
                ++partial_count;
            }
        }
    }
    std::cout << "  WS silero events: " << events.size() << " (" << partial_count << " partial, " << final_count
              << " final); start_idx=" << start_idx << " end_idx=" << end_idx << "\n";
    std::cout << "  WS silero finals: \"" << vad_final_text << "\"\n";
    CHECK(start_idx >= 0 && end_idx >= 0 && start_idx < end_idx);
    // Immediate speech_end must have been sent BEFORE the blocking final transcription completed.
    bool final_after_end = false;
    for (size_t i = static_cast<size_t>(end_idx + 1); i < events.size(); ++i) {
        if (events[i].at("type").text == "final") final_after_end = true;
    }
    CHECK(final_after_end && final_count >= 1 && partial_count >= 1);
    const double ws_wer = stt::word_error_rate(kDefaultText, vad_final_text, stt::Compounds::joined_or_split);
    CHECK_MSG(ws_wer <= 0.3, "WS VAD transcript WER too high: " << ws_wer << " text: " << vad_final_text);
    ws->close();

    // 3) True vad:"off" pass-through: no Silero gating events, Whisper runs on manual commit.
    auto off = WsClient::connect_to(p);
    CHECK(off->status == 101);
    (void)off->recv_json_type("ready");
    off->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
    for (size_t i = 0; i < pcm16.size(); i += chunk_s) {
        const size_t n = std::min(chunk_s, pcm16.size() - i);
        off->send_binary(s16_bytes_string(std::vector<float>(pcm16.begin() + static_cast<std::ptrdiff_t>(i),
                                                              pcm16.begin() + static_cast<std::ptrdiff_t>(i + n))));
    }
    // Pass-through buffers raw PCM without emitting VAD or automatic partial/final events.
    WsFrame unexpected = off->recv_frame(300);
    CHECK_MSG(!unexpected.got, "vad:off emitted unexpected unsolicited frame");
    off->send_text("{\"type\":\"commit\"}");
    auto cfin = off->recv_json_type("final", 60000);
    CHECK(cfin.at("reason").text == "commit");
    CHECK(cfin.at("t0_ms").as_u64() <= cfin.at("t1_ms").as_u64());
    const std::string off_text = cfin.at("text").text;
    const double off_wer = stt::word_error_rate(kDefaultText, off_text, stt::Compounds::joined_or_split);
    std::cout << "  WS vad:off commit final: \"" << off_text << "\" WER=" << off_wer << "\n";
    CHECK(off_wer <= 0.3);

    // Odd-length binary in off mode -> JSON error and session still works.
    off->send_binary(std::string(3, '\x00'));
    (void)off->recv_json_type("error", 5000);
    off->send_text("{\"type\":\"ping\"}");
    CHECK(off->recv_json_type("pong", 5000).at("type").text == "pong");

    // 24 kHz input resampled to 16 kHz in pass-through mode also transcribes.
    off->send_text("{\"type\":\"config\",\"sample_rate\":24000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
    const std::string pcm24_bytes = s16_bytes_string(w.samples);
    for (size_t i = 0; i < pcm24_bytes.size(); i += 6400) { // 6.4 KB chunks, well under the 128 KiB WS audio cap
        const size_t n = std::min<size_t>(6400, pcm24_bytes.size() - i);
        off->send_binary(std::string_view(pcm24_bytes).substr(i, n));
    }
    off->send_text("{\"type\":\"commit\"}");
    auto cfin24 = off->recv_json_type("final", 60000);
    CHECK(cfin24.at("reason").text == "commit");
    CHECK(stt::word_error_rate(kDefaultText, cfin24.at("text").text, stt::Compounds::joined_or_split) <= 0.35);

    // reset + ping/pong still healthy.
    off->send_text("{\"type\":\"reset\"}");
    off->send_text("{\"type\":\"ping\"}");
    CHECK(off->recv_json_type("pong", 5000).at("type").text == "pong");
}

TEST_CASE(ws_reset_ack_seq_and_invalid_seq_no_reset) {
    RunningServer rs(base_cfg(), true);
    auto ws = WsClient::connect_to(rs.port());
    CHECK(ws->status == 101);
    (void)ws->recv_json_type("ready");
    ws->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");

    // Buffer 2 s of PCM in manual off mode, then reset without seq -> reset_ack seq 0.
    ws->send_binary(std::string(64000, '\x01')); // 32,000 samples = 2.0 s
    ws->send_text("{\"type\":\"reset\"}");
    auto ack0 = ws->recv_json_type("reset_ack", 5000);
    CHECK(ack0.at("seq").kind == weights::json_detail::JsonValue::Kind::Number);
    CHECK(ack0.at("seq").as_u64() == 0);
    CHECK(ws->text_history.empty());

    // State was cleared: 1.0 s pushed after reset commits with t0_ms=0 and t1_ms=1000.
    ws->send_binary(std::string(32000, '\x01')); // 16,000 samples = 1.0 s
    ws->send_text("{\"type\":\"commit\"}");
    auto fin1 = ws->recv_json_type("final", 60000);
    CHECK(fin1.at("reason").text == "commit");
    CHECK(fin1.at("t0_ms").as_u64() == 0 && fin1.at("t1_ms").as_u64() == 1000);

    // Explicit seq echoed in reset_ack.
    ws->send_text("{\"type\":\"reset\",\"seq\":42}");
    auto ack42 = ws->recv_json_type("reset_ack", 5000);
    CHECK(ack42.at("seq").kind == weights::json_detail::JsonValue::Kind::Number);
    CHECK(ack42.at("seq").as_u64() == 42);
    CHECK(ws->text_history.empty());

    // Buffer 1.0 s before invalid resets; invalid seq must error and NOT reset state.
    ws->send_binary(std::string(32000, '\x01'));
    const std::vector<std::string> bad_resets = {
        "{\"type\":\"reset\",\"seq\":\"bad\"}",
        "{\"type\":\"reset\",\"seq\":1.5}",
        "{\"type\":\"reset\",\"seq\":-1}",
        "{\"type\":\"reset\",\"seq\":true}",
        "{\"type\":\"reset\",\"seq\":1.0}",
        "{\"type\":\"reset\",\"seq\":null}",
    };
    for (const auto& b : bad_resets) ws->send_text(b);
    ws->send_text("{\"type\":\"ping\"}"); // barrier: server processes WS text messages in order
    size_t errors_seen = 0;
    for (;;) {
        WsFrame f = ws->recv_frame(5000);
        CHECK(f.got && f.opcode == 0x1);
        const auto j = parse_json(f.payload);
        const std::string type = j.at("type").text;
        if (type == "pong") break;
        CHECK_MSG(type == "error", "expected error (not reset_ack) for invalid seq, got " << f.payload);
        CHECK(j.at("error").text == "reset seq must be a non-negative integer");
        ++errors_seen;
    }
    CHECK(errors_seen == bad_resets.size());

    ws->send_binary(std::string(32000, '\x01')); // another 1.0 s -> cumulative 2.0 s if not reset
    ws->send_text("{\"type\":\"commit\"}");
    auto fin2 = ws->recv_json_type("final", 60000);
    CHECK(fin2.at("t1_ms").as_u64() == 2000);
}

TEST_CASE(ws_manual_vad_off_30s_capacity_limit) {
    RunningServer rs(base_cfg(), true);
    auto ws = WsClient::connect_to(rs.port());
    CHECK(ws->status == 101);
    (void)ws->recv_json_type("ready");
    ws->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");

    // 64 KiB = 32,768 samples per binary frame. 14 frames = 458,752 samples (< 480,000 = 30 s).
    const std::string frame64k(64 * 1024, '\x02');
    CHECK(64 * 1024 / 2 * 14 < stt::WhisperSTT::kWindowSamples);
    CHECK(64 * 1024 / 2 * 15 > stt::WhisperSTT::kWindowSamples);
    for (int i = 0; i < 14; ++i) ws->send_binary(frame64k);
    ws->send_text("{\"type\":\"ping\"}");
    CHECK(ws->recv_json_type("pong", 5000).at("type").text == "pong");

    // 15th frame would exceed 480,000 samples -> explicit error, no silent truncation/append.
    ws->send_binary(frame64k);
    auto err = ws->recv_json_type("error", 5000);
    CHECK(err.at("code").kind == weights::json_detail::JsonValue::Kind::String);
    CHECK(err.at("code").text == "audio_limit_exceeded");
    CHECK(err.at("error").text == "manual vad=off buffer exceeds 30s limit");

    // Rejected frame was not partially appended: remaining room is exactly
    // 480,000 - 458,752 = 21,248 samples = 42,496 bytes.
    const size_t rem_bytes = (stt::WhisperSTT::kWindowSamples - 14 * 32768) * 2;
    CHECK(rem_bytes == 42496);
    ws->send_binary(std::string(rem_bytes, '\x03')); // fills to exactly 30 s (allowed)
    ws->send_text("{\"type\":\"ping\"}");
    CHECK(ws->recv_json_type("pong", 5000).at("type").text == "pong");
    ws->send_binary(std::string(2, '\x04')); // 1 more sample over 30 s -> error again
    auto err2 = ws->recv_json_type("error", 5000);
    CHECK(err2.at("code").text == "audio_limit_exceeded");

    // Session remains healthy and resettable afterwards.
    ws->send_text("{\"type\":\"reset\",\"seq\":7}");
    CHECK(ws->recv_json_type("reset_ack", 5000).at("seq").as_u64() == 7);
}

TEST_CASE(server_nonblocking_accept_worker_reap_and_restart) {
    RunningServer rs(base_cfg(), false);
    const uint16_t p = rs.port();
    // Many short-lived connections exercise finished-worker reaping during accept.
    for (int i = 0; i < 80; ++i) {
        HttpResp r = http_req(p, "GET", "/health");
        CHECK(r.status == 503);
    }
    // Lingering idle connections must not block stop() or restart().
    std::vector<net::Socket> linger;
    for (int i = 0; i < 4; ++i) linger.push_back(connect_loopback(p));
    const auto t0 = Clock::now();
    rs.srv->stop();
    const double stop_s = std::chrono::duration<double>(Clock::now() - t0).count();
    for (net::Socket fd : linger) net::close(fd);
    CHECK(stop_s < 5.0);

    rs.srv->start();
    CHECK(http_req(rs.port(), "GET", "/health").status == 503);
    rs.srv->stop();
}

// WS token auth via query and Sec-WebSocket-Protocol (never echoing token) + /health 200 exempt.
TEST_CASE(ws_token_auth_query_and_subprotocol_non_echo) {
    TempDir tmp;
    const std::string token = "ws_secret_token_112233445566";
    const std::string tf = tmp.path + "/tok";
    write_text_file(tf, token + "\n");
#ifdef _WIN32
    voice_test::protect_token(tf, false);
#else
    ::chmod(tf.c_str(), 0600);
#endif
    ScopedEnv env_guard("ARCANE_STUDIO_TOKEN");
    env_guard.unset();

    srv_ns::ServerConfig c = base_cfg();
    c.auth_token_file = tf;
    c.max_ws_sessions = 3;
    RunningServer rs(c, true);
    CHECK(http_req(rs.port(), "GET", "/health").status == 200); // /health auth-exempt with 200 ready

    CHECK(WsClient::connect_to(rs.port())->status == 401);
    CHECK(WsClient::connect_to(rs.port(), "/v1/audio/transcriptions/stream?token=wrong")->status == 401);

    auto q = WsClient::connect_to(rs.port(), "/v1/audio/transcriptions/stream?token=" + token);
    CHECK(q->status == 101);
    (void)q->recv_json_type("ready");
    CHECK(q->hs_head.find(token) == std::string::npos);

    auto sp1 = WsClient::connect_to(rs.port(), "/v1/audio/transcriptions/stream",
                                    {{"Sec-WebSocket-Protocol", "arcane-token." + token}});
    CHECK(sp1->status == 101);
    (void)sp1->recv_json_type("ready");
    CHECK(sp1->hs_head.find(token) == std::string::npos);

    auto sp2 = WsClient::connect_to(rs.port(), "/v1/audio/transcriptions/stream",
                                    {{"Sec-WebSocket-Protocol", "other, openai-insecure-api-key." + token}});
    CHECK(sp2->status == 101);
    (void)sp2->recv_json_type("ready");
    CHECK(sp2->hs_head.find(token) == std::string::npos);
}

// ---------------------------------------------------------------------------
// CLI: arcane-voice --serve --port 0 prints listening: URL and exits cleanly on SIGTERM
// ---------------------------------------------------------------------------
std::string cli_binary_path() {
#ifdef ARCANE_VOICE_CLI_PATH
    return ARCANE_VOICE_CLI_PATH;
#else
    const char* e = std::getenv("ARCANE_VOICE_CLI_PATH");
    return e ? e : "";
#endif
}

int run_cli_blocking(const std::vector<std::string>& args, int timeout_s = 20) {
#ifdef _WIN32
    return voice_test::Cli(cli_binary_path(), args).wait(timeout_s);
#else
    std::string bin = cli_binary_path();
    std::vector<std::string> argv_str = {bin};
    for (const auto& a : args) argv_str.push_back(a);
    std::vector<char*> argv;
    for (auto& s : argv_str) argv.push_back(s.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    // Expected usage-error diagnostics are not part of the test protocol output.
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    const int rc = posix_spawn(&pid, bin.c_str(), &fa, &attr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&attr);
    if (rc != 0 || pid < 0) throw std::runtime_error("posix_spawn failed");
    const auto deadline = Clock::now() + std::chrono::seconds(timeout_s);
    for (;;) {
        int st = 0;
        const pid_t w = ::waitpid(pid, &st, WNOHANG);
        if (w == pid) return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        if (Clock::now() > deadline) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &st, 0);
            throw std::runtime_error("CLI process timed out");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
#endif
}

TEST_CASE(cli_serve_port0_listening_output_sigterm_and_flag_validation) {
    const std::string bin = cli_binary_path();
    if (bin.empty() || !fs::exists(bin)) throw Skip("arcane-voice CLI binary path not set");
    need_file("kokoro-82m/kokoro-v1_0.safetensors");

    TempDir tmp;
    // Usage errors exit with status 2 before serving or loading model weights.
    CHECK(run_cli_blocking({"--serve", "--port", "0", "--allow-private-network", "--cors-origins", "*"}, 15) == 2);
    CHECK(run_cli_blocking({"--serve", "--port", "0", "--allow-private-network"}, 15) == 2);
    CHECK(run_cli_blocking({"--serve", "--port", "0", "--cors-origins", "*,http://x.example"}, 15) == 2);
    CHECK(run_cli_blocking({"--serve", "--port", "99999"}, 15) == 2);
    CHECK(run_cli_blocking({"--serve", "--auth-token-file="}, 15) == 2);
    CHECK(run_cli_blocking({"--serve", "--auth-token-file", ""}, 15) == 2);
    CHECK(run_cli_blocking({"--serve", "--auth-token-file", tmp.path + "/nonexistent_token"}, 15) == 2);
    CHECK(run_cli_blocking({"--definitely-unknown-option"}, 15) == 2);
#ifdef _WIN32
    CHECK(run_cli_blocking({"--serve", "--auth-token-file", tmp.path}, 5) == 2); // non-regular file
    voice_test::Cli child(bin, {"--serve", "--host", "127.0.0.1", "--port", "0", "--weights-dir", weights_dir(),
                                "--stt-threads", "2", "--tts-threads", "2"});
#else
    // FIFO token file must fail fast (O_NONBLOCK open + S_ISREG check) rather than hanging.
    const std::string fifo = tmp.path + "/tok.fifo";
    CHECK(::mkfifo(fifo.c_str(), 0600) == 0);
    CHECK(run_cli_blocking({"--serve", "--auth-token-file", fifo}, 5) == 2);

    // Spawn real server on --port 0, parse "listening: http://127.0.0.1:<port>".
    int pfd[2];
    CHECK(::pipe(pfd) == 0);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, pfd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, pfd[0]);
    posix_spawn_file_actions_addclose(&fa, pfd[1]);

    std::vector<std::string> arg_s = {
        bin, "--serve", "--host", "127.0.0.1", "--port", "0", "--weights-dir", weights_dir(),
        "--stt-threads", "2", "--tts-threads", "2"};
    std::vector<char*> argv;
    for (auto& s : arg_s) argv.push_back(s.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, bin.c_str(), &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0 || pid <= 0) {
        ::close(pfd[0]);
        ::close(pfd[1]);
        throw std::runtime_error("posix_spawn failed for CLI serve test");
    }
    ::close(pfd[1]);

    // RAII guard installed immediately after fork/spawn success: on ANY exception or early
    // return it closes the pipe, SIGTERMs (bounded wait), SIGKILLs and reaps the child.
    struct ChildCleanup {
        pid_t pid;
        int read_fd = -1;
        bool reaped = false;
        ~ChildCleanup() {
            if (read_fd >= 0) { ::close(read_fd); read_fd = -1; }
            if (pid > 0 && !reaped) {
                int st = 0;
                if (::waitpid(pid, &st, WNOHANG) != pid) {
                    ::kill(pid, SIGTERM);
                    const auto d = Clock::now() + std::chrono::seconds(5);
                    bool done = false;
                    while (Clock::now() < d) {
                        if (::waitpid(pid, &st, WNOHANG) == pid) { done = true; break; }
                        std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    if (!done) {
                        ::kill(pid, SIGKILL);
                        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
                    }
                }
                reaped = true;
            }
        }
    } child_guard{pid, pfd[0], false};
#endif

    uint16_t bound_port = 0;
    std::string line_buf;
    const auto deadline = Clock::now() + std::chrono::seconds(90);
    while (bound_port == 0 && Clock::now() < deadline) {
#ifdef _WIN32
        char tmp[4096];
        const auto n = child.read_some(tmp, sizeof(tmp));
        if (n == 0) continue;
#else
        if (!wait_fd(pfd[0], POLLIN, 1000)) continue;
        char tmp[4096];
        const auto n = ::read(pfd[0], tmp, sizeof(tmp));
        if (n <= 0) break;
#endif
        line_buf.append(tmp, static_cast<size_t>(n));
        for (;;) {
            const size_t eol = line_buf.find('\n');
            if (eol == std::string::npos) break;
            const std::string line = line_buf.substr(0, eol);
            line_buf.erase(0, eol + 1);
            const std::string prefix = "listening: http://127.0.0.1:";
            if (line.starts_with(prefix)) {
                bound_port = static_cast<uint16_t>(std::stoul(line.substr(prefix.size())));
            }
        }
    }
    CHECK(bound_port != 0);
    HttpResp h = http_req(bound_port, "GET", "/health");
    CHECK(h.status == 200 && parse_json(h.body).at("status").text == "ready");

    // Open a lingering HTTP connection then send SIGTERM -> graceful shutdown exit 0.
    const net::Socket linger_fd = connect_loopback(bound_port);
#ifdef _WIN32
    struct Linger { net::Socket fd; ~Linger() { net::close(fd); } } guard{linger_fd};
    CHECK(child.stop());
    CHECK(child.wait(20) == 0);
#else
    ::kill(pid, SIGTERM);
    int st = 0;
    bool exited = false;
    const auto t_kill = Clock::now() + std::chrono::seconds(20);
    while (Clock::now() < t_kill) {
        if (::waitpid(pid, &st, WNOHANG) == pid) { exited = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    net::close(linger_fd);
    child_guard.reaped = exited;
    ::close(pfd[0]);
    child_guard.read_fd = -1;
    if (!exited) { ::kill(pid, SIGKILL); ::waitpid(pid, &st, 0); child_guard.reaped = true; }
    CHECK(exited);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
#endif
}

// ---------------------------------------------------------------------------
// Wave-P2F R1 audit regression tests
// ---------------------------------------------------------------------------

TEST_CASE(url_authority_and_base64_canonical_padding) {
    CHECK(srv_ns::format_url_authority("127.0.0.1", 8080) == "127.0.0.1:8080");
    CHECK(srv_ns::format_url_authority("::1", 8080) == "[::1]:8080");
    CHECK(srv_ns::format_url_authority("[::1]", 9090) == "[::1]:9090");
    CHECK(srv_ns::base64_decode_strict("Zg==").has_value());
    CHECK(!srv_ns::base64_decode_strict("Zh==").has_value()); // non-zero low 4 bits in 'h'
    CHECK(!srv_ns::base64_decode_strict("Zg= =").has_value());
    CHECK(srv_ns::base64_decode_strict("Zm8=").has_value());
    CHECK(!srv_ns::base64_decode_strict("Zm9=").has_value()); // non-zero low 2 bits
}

TEST_CASE(streaming_vad_callback_throw_state_consistency) {
    stt::StreamingConfig scfg;
    scfg.pre_roll_frames = 2;
    scfg.overhang_frames = 3;
    scfg.onset_frames = 2;
    scfg.partial_interval_frames = 0;

    // 1) Throwing speech_end callback must NOT leave the utterance half-open (EndGuard armed first).
    {
        stt::StreamingVadStt v([](const std::vector<float>&) { return std::string("ok"); },
                               [](const float* f, size_t) { return f[0] > 0.05f ? 0.95f : 0.02f; }, scfg);
        bool throw_cb = true;
        v.set_on_vad_transition([&](bool in_speech, uint64_t, float) {
            if (!in_speech && throw_cb) throw std::runtime_error("cb boom end");
        });
        std::vector<float> pcm(512 * 12, 0.2f); // speech
        pcm.resize(pcm.size() + 512 * 5, 0.0f); // append silence -> overhang close
        CHECK(throws_any([&] { (void)v.push(pcm); }));
        CHECK(!v.in_speech()); // cleaned up by EndGuard even though callback threw
        throw_cb = false;
        (void)v.flush();
    }

    // 2) Throwing speech_start callback: pre-roll ring + onset frames committed exactly once, no duplicates/loss.
    {
        stt::StreamingVadStt v([](const std::vector<float>& a) { return std::string("len_") + std::to_string(a.size()); },
                               [](const float* f, size_t) { return f[0] > 0.05f ? 0.95f : 0.02f; }, scfg);
        bool throw_cb = true;
        v.set_on_vad_transition([&](bool in_speech, uint64_t, float) {
            if (in_speech && throw_cb) throw std::runtime_error("cb boom start");
        });
        // 3 quiet pre-roll frames + 2 speech onset frames (onset_frames=2 triggers on 2nd speech frame).
        // Ring cap is pre_roll_frames + onset_frames = 4, so ring_ = [q2, q3, s1, s2] = 4 frames (2048 samples).
        std::vector<float> quiet_pcm(512 * 3, 0.0f);
        (void)v.push(quiet_pcm);
        std::vector<float> pcm(512 * 2, 0.2f);
        CHECK(throws_any([&] { (void)v.push(pcm); }));
        CHECK(v.in_speech()); // onset committed consistently before callback
        throw_cb = false;
        // Two more in-speech frames -> audio_ = 2048 + 1024 = 3072 samples, samples_seen_ = 3584 samples.
        std::vector<float> more_pcm(512 * 2, 0.2f);
        (void)v.push(more_pcm);
        auto ev = v.flush();
        CHECK(ev.size() == 1 && ev[0].type == "final");
        CHECK_MSG(ev[0].text == "len_3072", "unexpected transcript after onset throw: " << ev[0].text);
        CHECK(ev[0].t0_ms == 32 && ev[0].t1_ms == 224);
    }
}

TEST_CASE(lifecycle_concurrent_run_forever_and_stop) {
    // Immediate run_forever()/stop() overlap plus multiple concurrent stop() callers (all rounds joined safely).
    for (int round = 0; round < 6; ++round) {
        srv_ns::VoiceServer srv(base_cfg());
        std::atomic<bool> rf_done{false};
        std::thread rf([&] {
            srv.run_forever();
            rf_done.store(true, std::memory_order_release);
        });
        std::thread s1([&] { srv.stop(); });
        std::thread s2([&] { srv.stop(); });
        std::thread s3([&] { srv.stop(); });
        s1.join(); s2.join(); s3.join();
        // If s1..s3 all ran before run_forever()'s start(), stop the now-published generation too.
        const auto up_deadline = Clock::now() + std::chrono::seconds(10);
        while (!rf_done.load(std::memory_order_acquire) && srv.port() == 0 && Clock::now() < up_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        srv.stop();
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        while (!rf_done.load(std::memory_order_acquire) && Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const bool finished_ok = rf_done.load(std::memory_order_acquire);
        rf.join(); // always join before any CHECK that could throw
        CHECK(finished_ok);
        CHECK(srv.port() == 0);
        // Restart after full teardown must work cleanly.
        srv.start();
        CHECK(srv.port() != 0);
        CHECK(http_req(srv.port(), "GET", "/v1/audio/voices").status == 200);
        srv.stop();
        CHECK(srv.port() == 0);
    }

    // P1-2: run_forever() from generation 1 must return when gen 1 stops and NEVER tear down replacement gen 2.
    for (int round = 0; round < 10; ++round) {
        srv_ns::VoiceServer srv(base_cfg());
        std::atomic<bool> rf_done{false};
        std::thread rf([&] {
            srv.run_forever();
            rf_done.store(true, std::memory_order_release);
        });
        const auto up_deadline = Clock::now() + std::chrono::seconds(5);
        while (srv.port() == 0 && Clock::now() < up_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(srv.port() != 0); // generation 1 published
        srv.stop();             // stops generation 1 (sets stopped_gen_ = 1)
        srv.start();            // immediately starts replacement generation 2
        CHECK(srv.port() != 0);
        const auto rf_deadline = Clock::now() + std::chrono::seconds(5);
        while (!rf_done.load(std::memory_order_acquire) && Clock::now() < rf_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool rf_stopped = rf_done.load(std::memory_order_acquire);
        rf.join();
        CHECK_MSG(rf_stopped, "run_forever did not exit after its own generation stopped");
        // Replacement generation 2 must still be alive and serving.
        CHECK(srv.port() != 0);
        CHECK(http_req(srv.port(), "GET", "/v1/audio/voices").status == 200);
        srv.stop();
        CHECK(srv.port() == 0);
    }

    // P1-1: concurrent stop() waiters observing in-progress teardown never hang across a concurrent restart.
    for (int round = 0; round < 10; ++round) {
        srv_ns::VoiceServer srv(base_cfg());
        srv.start();
        std::thread stopper([&] { srv.stop(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::thread waiter([&] { srv.stop(); });
        std::thread restarter([&] { srv.start(); });
        stopper.join();
        waiter.join();
        restarter.join();
        srv.stop();
        CHECK(srv.port() == 0);
    }

    // start() racing with an active teardown must wait for teardown and return cleanly.
    {
        srv_ns::VoiceServer srv(base_cfg());
        srv.start();
        std::thread stopper([&] { srv.stop(); });
        srv.start(); // waits for in-progress teardown or returns before stop acquires lock
        stopper.join();
        srv.start(); // deterministic final state: running regardless of race order
        CHECK(srv.port() != 0);
        CHECK(http_req(srv.port(), "GET", "/v1/audio/voices").status == 200);
        srv.stop();
        CHECK(srv.port() == 0);
    }
}

TEST_CASE(http_15k_header_body_split_and_host_and_framing) {
    srv_ns::ServerConfig cfg = base_cfg();
    cfg.cors_origins = "http://localhost:5173";
    RunningServer rs(cfg, false);
    const uint16_t p = rs.port();

    // CORS expose headers present.
    HttpResp vc = http_req(p, "GET", "/v1/audio/voices", {{"Origin", "http://localhost:5173"}});
    CHECK(vc.status == 200);
    CHECK(vc.get("access-control-expose-headers").find("X-Arcane-Audio-Sample-Rate") != std::string::npos);

    // ~15.3 KiB headers followed by a 20 KiB body + pipelined GET in a single >16 KiB write.
    const std::string body(20000, 'x');
    std::string head = "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\nX-Pad: ";
    head += std::string(15200, 'p') + "\r\n\r\n";
    CHECK(head.size() > 15000 && head.size() < srv_ns::kMaxHttpHeaderBytes);

    for (int mode = 0; mode < 2; ++mode) {
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        std::string wire = head + body + "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        if (mode == 0) {
            fd_send_all(fd, wire.data(), wire.size()); // single >35 KiB burst
        } else {
            const size_t cut = head.size() - 11;
            fd_send_all(fd, wire.data(), cut);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            fd_send_all(fd, wire.data() + cut, wire.size() - cut);
        }
        BufReader br(fd);
        HttpResp r1, r2;
        CHECK(read_http_response(br, r1.status, r1.headers, r1.body));
        CHECK(r1.status == 200 && parse_json(r1.body).at("voices").arr.size() >= 1);
        CHECK(read_http_response(br, r2.status, r2.headers, r2.body));
        CHECK(r2.status == 200 && parse_json(r2.body).at("voices").arr.size() >= 1);
    }

    // Exact 16 KiB header boundary accepted; >16 KiB header rejected with 431.
    {
        const std::string prefix = "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
        std::string exact = prefix + std::string(srv_ns::kMaxHttpHeaderBytes - prefix.size() - 4, 'a') + "\r\n\r\n";
        CHECK(exact.size() == srv_ns::kMaxHttpHeaderBytes);
        CHECK(http_raw(p, exact).status == 200);
        std::string over = exact.substr(0, exact.size() - 4) + "bbbb\r\n\r\n";
        CHECK(over.size() > srv_ns::kMaxHttpHeaderBytes);
        CHECK(http_raw(p, over).status == 431);
    }

    // Clean EOF with zero bytes -> socket closed with NO unsolicited 403 response bytes.
    {
        const net::Socket fd = connect_loopback(p);
        ::shutdown(fd, net::write_side);
        char b = 0;
        const auto r = net::recv(fd, &b, 1, 0);
        CHECK(r == 0);
        net::close(fd);
    }

    // Host header 400 vs 403 rules + non-loopback binding Host validation.
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: localhost:abc\r\n\r\n").status == 400);
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: localhost:\r\n\r\n").status == 400);
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: [::1\r\n\r\n").status == 400);
    CHECK(http_req(p, "GET", "/v1/audio/voices", {{"Host", "evil.example.com"}}).status == 403);
    {
        srv_ns::ServerConfig nc = base_cfg();
        nc.host = "0.0.0.0";
        RunningServer nrs(nc, false);
        // Non-loopback bind still validates Host syntax (400) and rejects missing Host (400).
        CHECK(http_raw(nrs.port(), "GET /v1/audio/voices HTTP/1.1\r\n\r\n").status == 400);
        CHECK(http_req(nrs.port(), "GET", "/v1/audio/voices", {{"Host", "custom.example.com:8080"}}).status == 200);
    }

    // tchar header names, control chars in request-target, duplicate singleton headers, list Connection.
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nBad Name: x\r\n\r\n").status == 400);
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nBad\rName: x\r\n\r\n").status == 400);
    CHECK(http_raw(p, "GET /v1/audio/voices?x=a\rb HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").status == 400);
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: a\r\nContent-Type: b\r\n\r\n").status == 400);
    CHECK(http_raw(p, "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://a\r\nOrigin: http://b\r\n\r\n").status == 400);

    // Framing: GET with Content-Length consumes body and keeps pipelined next request in sync.
    {
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        const std::string wire =
            "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 6\r\n\r\nabcdef"
            "GET /v1/audio/voices HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        fd_send_all(fd, wire.data(), wire.size());
        BufReader br(fd);
        int st = 0; std::map<std::string, std::string> hh; std::string b;
        CHECK(read_http_response(br, st, hh, b) && st == 200);
        CHECK(read_http_response(br, st, hh, b) && st == 200);
    }

    // OPTIONS with Content-Length and unconsumed body -> immediate 204 and Connection: close (no desync).
    {
        HttpResp o = http_raw(p, "OPTIONS /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 50\r\n\r\n");
        CHECK(o.status == 204);
        CHECK(o.get("connection") == "close");
    }
    // Non-upgraded GET on WS stream path with Content-Length -> 426 with Upgrade headers and close.
    {
        HttpResp g426 = http_raw(p, "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 20\r\n\r\n");
        CHECK(g426.status == 426);
        CHECK(g426.get("upgrade") == "websocket");
        CHECK(g426.get("connection").find("Upgrade") != std::string::npos);
    }
    // /v1/audio/voices 405 Allow: GET, HEAD.
    {
        HttpResp m = http_req(p, "PUT", "/v1/audio/voices", {{"Content-Length", "0"}}, "");
        CHECK(m.status == 405 && m.get("allow") == "GET, HEAD");
    }
}

TEST_CASE(http_max_http_conns_503) {
    srv_ns::ServerConfig c = base_cfg();
    c.max_http_conns = 2;
    RunningServer rs(c, false);
    const uint16_t p = rs.port();

    const net::Socket fd1 = connect_loopback(p);
    const net::Socket fd2 = connect_loopback(p);
    struct TwoG { net::Socket a, b; ~TwoG() { net::close(a); net::close(b); } } tg{fd1, fd2};
    // Partial header byte keeps both server workers occupied inside read_http_headers.
    fd_send_all(fd1, "G", 1);
    fd_send_all(fd2, "G", 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // Alternate request and accept timing, including peers that have not
    // submitted their full headers when the saturated listener replies.
    for (int i = 0; i < 32; ++i) {
        HttpResp third = http_req(p, "GET", "/v1/audio/voices");
        CHECK(third.status == 503);
        CHECK(third.get("retry-after") == "1");
    }

    tg.a = net::invalid; net::close(fd1);
    tg.b = net::invalid; net::close(fd2);
    bool freed = false;
    for (int i = 0; i < 50 && !freed; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        HttpResp r = http_req(p, "GET", "/v1/audio/voices");
        if (r.status == 200) freed = true;
        else CHECK(r.status == 503);
    }
    CHECK(freed);
}

TEST_CASE(ws_upgrade_version_noncanonical_len_and_close_codes) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    // Wrong Sec-WebSocket-Version -> 426 with Sec-WebSocket-Version: 13.
    {
        HttpResp hv = http_raw(p, "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: 127.0.0.1:" +
            std::to_string(p) + "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 12\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n");
        CHECK(hv.status == 426);
        CHECK(hv.get("sec-websocket-version") == "13");
        CHECK(hv.get("upgrade") == "websocket");
        CHECK(hv.get("connection") == "Upgrade");
    }
    // WS upgrade carrying Content-Length > 0 -> 400 before 101.
    {
        HttpResp hcl = http_raw(p, "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: 127.0.0.1:" +
            std::to_string(p) + "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nContent-Length: 4\r\n\r\nabcd");
        CHECK(hcl.status == 400);
        CHECK(hcl.get("connection") == "close");
    }
    // Non-zero trailing bits in Sec-WebSocket-Key base64 -> 400.
    {
        HttpResp hk = http_raw(p, "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: 127.0.0.1:" +
            std::to_string(p) + "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jQR==\r\n\r\n");
        CHECK(hk.status == 400);
    }
    // Repeated Connection headers combine list tokens across lines -> 101.
    {
        auto c = std::make_unique<WsClient>();
        c->fd = connect_loopback(p);
        std::string req = "GET /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                          "Upgrade: websocket\r\nConnection: keep-alive\r\nConnection: Upgrade\r\n"
                          "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
        fd_send_all(c->fd, req.data(), req.size());
        c->br = std::make_unique<BufReader>(c->fd);
        CHECK(c->br->read_head(c->hs_head));
        int st = 0;
        CHECK(parse_http_head(c->hs_head, st, c->hs_headers));
        CHECK(st == 101);
    }

    // Non-canonical 126/127 extended lengths -> Close 1002.
    for (auto [indicator, wire_len] : std::vector<std::pair<int, uint64_t>>{
             {126, 125}, {126, 0}, {126, 1}, {127, 65535}, {127, 126}, {127, 0}}) {
        auto w = WsClient::connect_to(p);
        CHECK(w->status == 101);
        (void)w->recv_json_type("ready");
        std::string hdr;
        hdr.push_back(static_cast<char>(0x81)); // FIN text frame
        hdr.push_back(static_cast<char>(0x80 | indicator)); // MASK=1
        if (indicator == 126) {
            hdr.push_back(static_cast<char>((wire_len >> 8) & 0xFF));
            hdr.push_back(static_cast<char>(wire_len & 0xFF));
        } else {
            for (int i = 7; i >= 0; --i) hdr.push_back(static_cast<char>((wire_len >> (i * 8)) & 0xFF));
        }
        hdr.append("\x37\xfa\x21\x3d", 4);
        w->send_raw(hdr);
        CHECK(w->expect_close(5000) == 1002);
    }

    // Invalid RFC 6455 Close codes -> Close 1002 (never echo the invalid code).
    for (uint16_t bad : {uint16_t(0), uint16_t(999), uint16_t(1004), uint16_t(1005), uint16_t(1006),
                         uint16_t(1015), uint16_t(1016), uint16_t(2999), uint16_t(5000)}) {
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");
        std::string pl{static_cast<char>(bad >> 8), static_cast<char>(bad & 0xFF)};
        w->send_frame(0x8, pl);
        CHECK_MSG(w->expect_close(5000) == 1002, "bad close code " << bad << " not rejected with 1002");
    }
    // Valid codes with reason -> exact echo of code + reason bytes.
    for (uint16_t good : {uint16_t(1000), uint16_t(1003), uint16_t(1011), uint16_t(3000), uint16_t(4999)}) {
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");
        std::string pl{static_cast<char>(good >> 8), static_cast<char>(good & 0xFF)};
        pl += "bye";
        w->send_frame(0x8, pl);
        WsFrame f = w->recv_frame(5000);
        CHECK(f.got && f.opcode == 0x8 && f.payload == pl);
    }
}

TEST_CASE(ws_config_u32_atomic_manual_timestamps_and_24k_resampler) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();
    const std::string z16_1s = s16_bytes_string(std::vector<float>(16000, 0.0f));
    const std::string z24_half = s16_bytes_string(std::vector<float>(12000, 0.0f)); // 0.5 s @ 24 kHz

    {
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");

        // sample_rate uint32_t overflow (2^32 + 16000) must be rejected, never truncated to 16000.
        w->send_text("{\"type\":\"config\",\"sample_rate\":4294983296,\"vad\":\"off\"}");
        (void)w->recv_next_json("error", 5000);
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000);

        // Configure 24 kHz + vad:off, then send an INVALID config requesting 16000 + bad overhang.
        w->send_text("{\"type\":\"config\",\"sample_rate\":24000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000);
        w->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"vad\":\"off\",\"overhang_ms\":10}");
        (void)w->recv_next_json("error", 5000);

        // Atomicity check: session must STILL be at 24 kHz (max_src_samples = 720,000, not 480,000).
        // 15 x 64 KiB = 983,040 bytes = 491,520 source samples: accepted at 24 kHz (and 16k-out < 480k),
        // whereas at 16 kHz it would exceed the 480,000 source cap. Each WS frame is well under 128 KiB.
        const std::string f64k(65536, '\x00');
        for (int i = 0; i < 15; ++i) w->send_binary(f64k);
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000);

        // cancel resets sample counts + resampler and sets t_offset_ms_ = last_t1_ms_.
        w->send_text("{\"type\":\"cancel\"}");
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000);
        w->close();
    }

    {
        // Monotonic manual timestamps across commit -> config -> cancel.
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");
        w->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
        w->send_binary(z16_1s);
        w->send_text("{\"type\":\"commit\"}");
        auto f1 = w->recv_next_json("final", 15000);
        CHECK(f1.at("t0_ms").as_u64() == 0 && f1.at("t1_ms").as_u64() == 1000);
        CHECK(f1.at("t0_ms").as_u64() <= f1.at("t1_ms").as_u64());

        w->send_binary(z16_1s); // buffered but uncommitted when config arrives
        w->send_text("{\"type\":\"config\",\"sample_rate\":16000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000); // strict barrier: no config error
        w->send_binary(z16_1s); // exactly 1.0 s after config (pre-config buffer dropped, time base preserved)
        w->send_text("{\"type\":\"commit\"}");
        auto f2 = w->recv_next_json("final", 15000);
        CHECK(f2.at("t0_ms").as_u64() == 1000 && f2.at("t1_ms").as_u64() == 2000);

        w->send_binary(z16_1s); // uncommitted when cancel arrives
        w->send_text("{\"type\":\"cancel\"}");
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000);
        w->send_binary(z16_1s);
        w->send_text("{\"type\":\"commit\"}");
        auto f3 = w->recv_next_json("final", 15000);
        CHECK(f3.at("t0_ms").as_u64() == 2000 && f3.at("t1_ms").as_u64() == 3000);
        w->close();
    }

    {
        // 24 kHz commit flushes resampler lookahead and resets state so next commit pushes cleanly.
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");
        w->send_text("{\"type\":\"config\",\"sample_rate\":24000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
        w->send_binary(z24_half);
        w->send_text("{\"type\":\"commit\"}");
        auto a = w->recv_next_json("final", 15000);
        CHECK(a.at("t1_ms").as_u64() >= 498 && a.at("t1_ms").as_u64() <= 502);

        w->send_binary(z24_half); // would throw "push after flush" if commit forgot reset()
        w->send_text("{\"type\":\"commit\"}");
        auto b = w->recv_next_json("final", 15000);
        CHECK(b.at("t1_ms").as_u64() >= 998 && b.at("t1_ms").as_u64() <= 1002);
        CHECK(b.at("t0_ms").as_u64() >= 498 && b.at("t0_ms").as_u64() <= 502);

        // cancel must reset a flushed/partially-fed resampler so subsequent push() never throws.
        w->send_text("{\"type\":\"commit\"}");
        (void)w->recv_next_json("final", 15000);
        w->send_text("{\"type\":\"cancel\"}");
        w->send_binary(z24_half);
        w->send_text("{\"type\":\"cancel\"}");
        w->send_binary(z24_half);
        w->send_text("{\"type\":\"commit\"}");
        auto c = w->recv_next_json("final", 15000);
        CHECK(c.at("t1_ms").as_u64() > c.at("t0_ms").as_u64());
        w->close();
    }

    {
        // 24 kHz manual 30 s capacity checked in SOURCE samples BEFORE advancing resampler.
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");
        w->send_text("{\"type\":\"config\",\"sample_rate\":24000,\"encoding\":\"pcm_s16le\",\"vad\":\"off\"}");
        const std::string frame(65536, '\x00'); // 32,768 source samples per frame
        for (int i = 0; i < 21; ++i) w->send_binary(frame); // 688,128 source samples
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000); // none of first 21 rejected

        w->send_binary(frame); // would reach 720,896 > 720,000 -> rejected atomically
        auto err = w->recv_next_json("error", 5000);
        CHECK(err.at("code").text == "audio_limit_exceeded");

        // Rejected frame did NOT advance resampler or counters: exact remaining room fits cleanly.
        const size_t rem_bytes = (720000 - 688128) * 2; // 63,744 bytes = 31,872 source samples
        w->send_binary(std::string(rem_bytes, '\x00'));
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000);
        w->close();
    }

    {
        // P2-11: accepted max overhang/pre_roll/partial ms values must survive partial config updates.
        auto w = WsClient::connect_to(p);
        (void)w->recv_json_type("ready");
        w->send_text("{\"type\":\"config\",\"overhang_ms\":30000,\"pre_roll_ms\":15000,\"partial_interval_ms\":30000}");
        w->send_text("{\"type\":\"config\",\"onset_frames\":3}");
        w->send_text("{\"type\":\"config\",\"vad\":\"off\"}");
        w->send_text("{\"type\":\"ping\"}");
        (void)w->recv_next_json("pong", 5000); // strict next frame: fails if any config emitted error
        w->close();
    }
}

TEST_CASE(ws_silero_empty_final_is_opt_in_and_config_is_atomic) {
    RunningServer rs(base_cfg(), true);
    auto w = WsClient::connect_to(rs.port());
    (void)w->recv_next_json("ready");
    // Force VAD onset on digital silence. Whisper deterministically returns no words.
    w->send_text(R"({"type":"config","sample_rate":16000,"onset_prob":0,"offset_prob":0,"partial_interval_ms":0})");
    auto start = [&] {
        w->send_binary(std::string(2048, '\0'));
        CHECK(w->recv_next_json("vad").at("state").text == "speech_start");
    };
    auto commit = [&] {
        w->send_text(R"({"type":"commit"})");
        CHECK(w->recv_next_json("vad").at("state").text == "speech_end");
        w->send_text(R"({"type":"ping"})");
    };
    start();
    commit();
    (void)w->recv_next_json("pong"); // direct clients retain the old default

    w->send_text(R"({"type":"config","emit_empty_final":true})");
    w->send_text(R"({"type":"config","pre_roll_ms":0})");
    start();
    for (const char* value : {"null", "1", "\"true\""}) {
        w->send_text(std::string("{\"type\":\"config\",\"emit_empty_final\":") + value + "}");
        (void)w->recv_next_json("error");
    }
    // No rejected update can discard the open utterance or turn off its final.
    commit();
    auto final = w->recv_next_json("final");
    CHECK(final.at("text").text.empty() && final.at("reason").text == "commit");
    CHECK(final.at("t1_ms").as_u64() - final.at("t0_ms").as_u64() == 64);
    (void)w->recv_next_json("pong");

    w->send_text(R"({"type":"config","emit_empty_final":false})");
    start();
    commit();
    (void)w->recv_next_json("pong");
}

TEST_CASE(ws_silero_24k_commit_flushes_and_resets_resampler) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    HttpResp synth = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                              "{\"input\":\"Hello world, testing the voice activity detector endpoint.\",\"response_format\":\"wav\"}");
    CHECK(synth.status == 200);
    WavData wd = read_wav_str(synth.body);
    CHECK(wd.sample_rate == 24000 && wd.samples.size() >= 12000);

    // Pick peak-energy 0.5 s window (12,000 source samples @ 24 kHz = 8,000 samples @ 16 kHz = exactly 500 ms).
    size_t best_off = 0;
    double best_e = -1.0;
    for (size_t off = 0; off + 12000 <= wd.samples.size(); off += 512) {
        double e = 0.0;
        for (size_t i = off; i < off + 12000; ++i) e += static_cast<double>(wd.samples[i]) * wd.samples[i];
        if (e > best_e) { best_e = e; best_off = off; }
    }
    const std::vector<float> speech24(wd.samples.begin() + static_cast<long>(best_off),
                                      wd.samples.begin() + static_cast<long>(best_off + 12000));
    const std::string s24 = s16_bytes_string(speech24);
    CHECK(s24.size() == 24000);

    auto w = WsClient::connect_to(p);
    (void)w->recv_json_type("ready");
    w->send_text("{\"type\":\"config\",\"sample_rate\":24000,\"encoding\":\"pcm_s16le\",\"vad\":\"silero\",\"partial_interval_ms\":0}");
    w->send_text("{\"type\":\"ping\"}");
    (void)w->recv_next_json("pong", 5000);

    auto commit_and_get_final = [&](int timeout_ms) {
        w->send_text("{\"type\":\"commit\"}");
        const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            WsFrame f = w->recv_frame(timeout_ms);
            CHECK_MSG(f.got && f.opcode == 0x1, "expected text event during commit");
            auto j = parse_json(f.payload);
            const std::string t = j.at("type").text;
            CHECK_MSG(t != "error", "unexpected WS error during commit: " << f.payload);
            if (t == "final") return j;
            CHECK(Clock::now() < deadline);
        }
    };

    // First commit must deliver exactly 8000 16 kHz samples to VAD before flush -> final t1_ms == 500 (not 498).
    w->send_binary(s24);
    auto fin1 = commit_and_get_final(15000);
    CHECK(fin1.at("reason").text == "commit");
    CHECK_MSG(fin1.at("t1_ms").as_u64() == 500, "24 kHz commit t1_ms=" << fin1.at("t1_ms").as_u64() << " expected 500");
    CHECK(fin1.at("t1_ms").as_u64() > fin1.at("t0_ms").as_u64());

    // Second push after flush only works if commit reset the resampler; stream clock advances another 500 ms.
    w->send_binary(s24);
    auto fin2 = commit_and_get_final(15000);
    CHECK_MSG(fin2.at("t1_ms").as_u64() == 1000, "second 24 kHz commit t1_ms=" << fin2.at("t1_ms").as_u64() << " expected 1000");
    w->close();
}

// The stream refuses input once 30 s are queued behind a failing VAD. The session must then end with
// an explicit error and close code 1011 instead of going on with a gap in the audio.
TEST_CASE(ws_stream_backpressure_ends_session_with_1011) {
    SharedModels::instance().init();
    auto& m = SharedModels::instance();
    // Finite weights whose output logit overflows on every frame, so each score fails.
    vad::SileroV5Runner failing;
    for (const auto& spec : vad::SileroV5Runner::required_tensors()) {
        size_t numel = 1;
        for (int64_t d : spec.shape) numel *= static_cast<size_t>(d);
        const std::string name = spec.name;
        const float v = name.starts_with("final_conv.") ? std::numeric_limits<float>::max()
                      : name.starts_with("lstm_cell.bias") ? 1.0f : 0.0f;
        failing.set_weight(name, std::vector<float>(numel, v), spec.shape);
    }
    CHECK(failing.ready());
    srv_ns::VoiceServer srv(base_cfg(), &m.g, m.tts.get(), m.whisper.get(), &failing);
    srv.start();

    // Each message is answered by exactly one error, so the exchange is in lockstep.
    const auto send_audio = [](WsClient& w, size_t samples) {
        w.send_binary(std::string(samples * 2, '\0'));
        return w.recv_next_json("error");
    };
    const auto expect_backpressure = [](WsClient& w, const weights::json_detail::JsonValue& j, const std::string& op) {
        CHECK(j.obj.count("code") && j.at("code").text == "stream_backpressure");
        const std::string msg = j.at("message").text;
        CHECK_MSG(msg.starts_with(op + ": ") && msg.find("backlog is full") != std::string::npos &&
                      msg.find("; cause: ") != std::string::npos && msg.find("non-finite pre-sigmoid logit") != std::string::npos, msg);
        CHECK(w.expect_close() == 1011);
        const WsFrame end = w.recv_frame(10000);
        CHECK(!end.got && end.eof);
    };
    constexpr size_t kMsg = 65536, kCap = stt::StreamingVadStt::kMaxBacklog, kFrame = stt::StreamingVadStt::kFrame;

    // Binary message: one frame is held for retry and the rest is queued until it no longer fits.
    auto w = WsClient::connect_to(srv.port());
    (void)w->recv_json_type("ready");
    size_t sent = 0;
    for (; sent + kMsg <= kFrame + kCap; sent += kMsg) CHECK(!send_audio(*w, kMsg).obj.count("code"));
    expect_backpressure(*w, send_audio(*w, kMsg), "streaming audio error");

    // Commit: the 24 kHz audio fits, but the 21 samples still inside the resampler do not (room for 9).
    auto c = WsClient::connect_to(srv.port());
    (void)c->recv_json_type("ready");
    c->send_text("{\"type\":\"config\",\"sample_rate\":24000}");
    for (size_t left = (kFrame + kCap) * 3 / 2 + 18; left > 0;) {
        const size_t n = std::min(left, kMsg);
        CHECK(!send_audio(*c, n).obj.count("code"));
        left -= n;
    }
    c->send_text("{\"type\":\"commit\"}");
    expect_backpressure(*c, c->recv_next_json("error"), "commit failed");

    // Only those sessions ended.
    auto again = WsClient::connect_to(srv.port());
    (void)again->recv_json_type("ready");
    again->close();
    srv.stop();
}

TEST_CASE(http_l16_big_endian_mime_rate_and_transcribe_dos_caps) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    HttpResp synth = http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
                              "{\"input\":\"" + std::string(kDefaultText) + "\",\"response_format\":\"wav\"}");
    CHECK(synth.status == 200);
    WavData w = read_wav_str(synth.body);
    CHECK(w.sample_rate == 24000);

    // audio/L16 big-endian at 24 kHz with RFC 2586 MIME rate=24000.
    const std::string l16_24k = s16be_bytes_string(w.samples);
    HttpResp l16 = http_req(p, "POST", "/v1/audio/transcriptions",
                            {{"Content-Type", "audio/L16; rate=24000"}}, l16_24k);
    CHECK(l16.status == 200);
    const std::string l16_text = parse_json(l16.body).at("text").text;
    std::cout << "  L16 BE 24k text: \"" << l16_text << "\"\n";
    CHECK(stt::word_error_rate(kDefaultText, l16_text, stt::Compounds::joined_or_split) <= 0.25);

    // Case-insensitive media type & MIME rate param, matching query param allowed.
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=24000",
                   {{"Content-Type", "AUDIO/L16; RATE=24000"}}, l16_24k).status == 200);
    // Mismatch MIME rate vs query sample_rate -> 400.
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=16000",
                   {{"Content-Type", "audio/l16; rate=24000"}}, l16_24k).status == 400);
    // Bad rate value / duplicate rate param -> 400.
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/l16; rate=abc"}}, l16_24k).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/l16; rate=24000; rate=16000"}}, l16_24k).status == 400);

    // Mono channels=1 accepted, channels != 1 or duplicate channels rejected with 400.
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/L16; rate=16000; channels=2"}}, l16_24k).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/l16; rate=24000; channels=1"}}, l16_24k).status == 200);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/l16; rate=24000; channels=1; channels=1"}}, l16_24k).status == 400);

    // Duplicate singleton X-Sample-Rate / X-Response-Format headers -> 400.
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/l16"}, {"X-Sample-Rate", "24000"}, {"X-Sample-Rate", "16000"}},
                   l16_24k).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                   {{"Content-Type", "audio/wav"}, {"X-Response-Format", "json"}, {"X-Response-Format", "text"}},
                   std::string()).status == 400);

    // Low/high sample rate DoS and >600 s pre-resample sample cap rejections (400/413, never transcribed).
    const std::string pcm16k = s16_bytes_string(resample_kaiser(w.samples, 24000, 16000));
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=1000", {{"Content-Type", "audio/pcm"}}, pcm16k).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=7999", {{"Content-Type", "audio/pcm"}}, pcm16k).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=192001", {{"Content-Type", "audio/pcm"}}, pcm16k).status == 400);
    CHECK(http_req(p, "POST", "/v1/audio/transcriptions?sample_rate=8000", {{"Content-Type", "audio/pcm"}},
                   s16_bytes_string(std::vector<float>(8000, 0.0f))).status == 200); // 0.5s silence @ 8k accepted

    {
        auto wv = encode_wav_pcm16(std::vector<float>(4000, 0.0f), 4000);
        std::string low_wav(wv.begin(), wv.end());
        const int st = http_req(p, "POST", "/v1/audio/transcriptions", {{"Content-Type", "audio/wav"}}, low_wav).status;
        CHECK(st == 400 || st == 413);
    }

    // Raw PCM at 8 kHz: >600 s (> 4,800,000 source samples -> > 9,600,000 output samples) -> 413 pre-resample.
    {
        const std::string huge_pcm(static_cast<size_t>(4800001) * 2, '\x00');
        HttpResp r = http_req(p, "POST", "/v1/audio/transcriptions",
                              {{"Content-Type", "audio/l16; rate=8000"}}, huge_pcm);
        CHECK(r.status == 413 || r.status == 400);
    }

    // Invalid UTF-8 JSON body on /v1/audio/speech -> 400 (both input and non-input fields; full-body UTF-8 gate).
    {
        std::string bad_body = "{\"input\":\"\xFF\xFE\"}";
        CHECK(http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}}, bad_body).status == 400);
        std::string bad_note = "{\"input\":\"hello\",\"note\":\"\xC0\xAF\"}";
        CHECK(http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}}, bad_note).status == 400);
        std::string bad_voice = "{\"input\":\"hello\",\"voice\":\"af_\xFF\"}";
        CHECK(http_req(p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}}, bad_voice).status == 400);
    }

    // Multipart strictness: exact media type, form-data disposition, closing boundary, duplicate params.
    // Every fixture embeds a valid WAV payload so a 400 can only come from multipart validation itself.
    {
        const std::string bnd = "StrictMpBnd99";
        std::string mp = build_multipart(bnd, {{"file", "audio/wav", synth.body}});
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-datax; boundary=" + bnd}}, mp).status == 415);
        // Missing closing "--" tail
        std::string no_close = mp.substr(0, mp.size() - 4); // strip "--\r\n" end -> invalid closing
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, no_close).status == 400);
        // Content-Disposition without form-data type
        std::string bad_cd = "--" + bnd + "\r\nContent-Disposition: attachment; name=\"file\"\r\nContent-Type: audio/wav\r\n\r\n" +
                             synth.body + "\r\n--" + bnd + "--\r\n";
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, bad_cd).status == 400);
        // Duplicate name param in Content-Disposition
        std::string dup_name = "--" + bnd + "\r\nContent-Disposition: form-data; name=\"file\"; name=\"file\"\r\nContent-Type: audio/wav\r\n\r\n" +
                               synth.body + "\r\n--" + bnd + "--\r\n";
        CHECK(http_req(p, "POST", "/v1/audio/transcriptions",
                       {{"Content-Type", "multipart/form-data; boundary=" + bnd}}, dup_name).status == 400);
    }
}

TEST_CASE(http_head_streaming_http10_and_tts_metadata) {
    srv_ns::ServerConfig c = base_cfg();
    c.cors_origins = "http://localhost:5173";
    RunningServer rs(c, true);
    const uint16_t p = rs.port();

    // True HEAD wire check: Content-Length header advertised, zero body bytes on wire before EOF.
    {
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        const std::string req = "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        fd_send_all(fd, req.data(), req.size());
        BufReader br(fd);
        std::string head;
        CHECK(br.read_head(head, 5000));
        int st = 0; std::map<std::string, std::string> hh;
        CHECK(parse_http_head(head, st, hh));
        CHECK(st == 200 && hh.count("content-length") && std::stoul(hh["content-length"]) > 0);
        CHECK(br.pos == br.buf.size()); // no body bytes buffered alongside headers
        char extra = 0;
        const auto r = net::recv(fd, &extra, 1, 0);
        CHECK(r == 0); // immediate EOF with no body bytes
    }

    // Streaming TTS over HTTP/1.0: no chunked Transfer-Encoding, close-delimited body reaching real EOF,
    // and measured (non-fake) X-Arcane-Audio-Synth-Ms header.
    {
        const std::string body = "{\"input\":\"One short HTTP one point zero sentence.\",\"response_format\":\"pcm\",\"stream\":true}";
        std::string req = "POST /v1/audio/speech HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                          "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        fd_send_all(fd, req.data(), req.size());
        BufReader br(fd);
        HttpResp r;
        CHECK(read_http_response(br, r.status, r.headers, r.body));
        CHECK(br.saw_eof);
        CHECK(r.status == 200);
        CHECK(!r.has("transfer-encoding"));
        CHECK(r.get("connection") == "close");
        CHECK(r.body.size() > 1000 && r.body.size() % 2 == 0);
        CHECK(r.has("x-arcane-audio-synth-ms"));
        CHECK(r.get("x-arcane-audio-synth-ms") != "0");
        CHECK(r.get("access-control-expose-headers").find("X-Arcane-Audio-Synth-Ms") != std::string::npos);
    }

    // HTTP/1.0 + Expect: 100-continue -> server must NOT emit 100 Continue interim response.
    {
        const std::string body = "{\"input\":\"Http ten continue.\",\"response_format\":\"pcm\"}";
        std::string req = "POST /v1/audio/speech HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                          "Expect: 100-continue\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        const net::Socket fd = connect_loopback(p);
        struct G { net::Socket f; ~G() { net::close(f); } } g{fd};
        fd_send_all(fd, req.data(), req.size());
        BufReader br(fd);
        std::string head;
        CHECK(br.read_head(head, 10000));
        CHECK(head.find("100 Continue") == std::string::npos);
        CHECK(head.starts_with("HTTP/1.0 200 OK"));
    }

    // Non-upgrade GET on stream path includes Connection: Upgrade + Upgrade: websocket on 426.
    {
        HttpResp r = http_req(p, "GET", "/v1/audio/transcriptions/stream");
        CHECK(r.status == 426);
        CHECK(r.get("upgrade") == "websocket");
        CHECK(r.get("connection").find("Upgrade") != std::string::npos);
    }
}

TEST_CASE(ws_speculative_silence_ms_and_streaming_first_sentence) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();

    // Streaming TTS keeps short first sentence separate so first audio chunk arrives before the second sentence.
    HttpResp first_short = http_req(
        p, "POST", "/v1/audio/speech", {{"Content-Type", "application/json"}},
        R"({"input":"Hi! How are you today?","response_format":"pcm","stream":true})");
    CHECK(first_short.status == 200 && first_short.get("transfer-encoding") == "chunked");
    CHECK(first_short.wire_chunk_sizes.size() >= 2);

    auto w = WsClient::connect_to(p);
    (void)w->recv_next_json("ready");
    w->send_text(R"({"type":"config","sample_rate":16000,"partial_interval_ms":0,"overhang_ms":384,"speculative_silence_ms":30001})");
    (void)w->recv_next_json("error");
    w->send_text(R"({"type":"config","sample_rate":16000,"partial_interval_ms":0,"overhang_ms":384,"speculative_silence_ms":128})");
    w->send_text(R"({"type":"ping"})");
    (void)w->recv_next_json("pong");
    w->close();
}

// A full-size-window multilingual checkpoint small enough to run in milliseconds, with weights set by
// hand. Embeddings are one-hot, the encoder is zero, and self-attention averages what was fed so far.
// Language and task tokens also carry one text token each, so the output spells out the prompt:
// "langfr transcribed". A script instead forces the given tokens through the position embeddings.
struct ScriptedWhisper {
    static constexpr int kEot = 24, kSot = 25, kEn = 26, kFr = 27, kDe = 28, kHaw = 29, kTranslate = 30,
                         kTranscribe = 31, kNoSpeech = 32, kNoTimestamps = 33;
    static constexpr size_t kDim = 36, kPositions = 60, kVocabSize = 34 + 1501;

    int detected = kFr;        // most likely token after <|startoftranscript|>
    float no_speech = 0.0f;    // strength of <|nospeech|> there; `detected` has 10
    bool confident = true;     // false: the scripted tokens barely beat every other text token
    std::vector<int> script;   // tokens to emit; empty = echo the prompt
    size_t n_mels = 80;

    void write(const std::string& dir) const {
        std::map<std::string, std::pair<std::vector<size_t>, std::vector<float>>> t;
        const auto zeros = [&](const std::string& name, std::vector<size_t> shape) -> std::vector<float>& {
            size_t n = 1;
            for (size_t d : shape) n *= d;
            auto& e = t[name];
            e = {std::move(shape), std::vector<float>(n, 0.0f)};
            return e.second;
        };
        const auto norm = [&](const std::string& p, float scale) {
            for (float& v : zeros(p + ".weight", {kDim})) v = scale;
            zeros(p + ".bias", {kDim});
        };
        const auto identity = [&](const std::string& name) {
            for (size_t i = 0; i < kDim; ++i) t.at(name).second[i * kDim + i] = 1.0f;
        };
        zeros("model.encoder.conv1.weight", {kDim, n_mels, 3});
        zeros("model.encoder.conv1.bias", {kDim});
        zeros("model.encoder.conv2.weight", {kDim, kDim, 3});
        zeros("model.encoder.conv2.bias", {kDim});
        zeros("model.encoder.embed_positions.weight", {1500, kDim});
        norm("model.encoder.layer_norm", 1.0f);
        norm("model.decoder.layer_norm", 12.0f);
        for (const std::string side : {"encoder", "decoder"}) {
            const std::string p = "model." + side + ".layers.0.";
            for (const std::string attn : {"self_attn", "encoder_attn"}) {
                if (side == "encoder" && attn == "encoder_attn") continue;
                for (const std::string proj : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
                    zeros(p + attn + "." + proj + ".weight", {kDim, kDim});
                    if (proj != "k_proj") zeros(p + attn + "." + proj + ".bias", {kDim});
                }
                norm(p + attn + "_layer_norm", 1.0f);
            }
            zeros(p + "fc1.weight", {8, kDim});
            zeros(p + "fc1.bias", {8});
            zeros(p + "fc2.weight", {kDim, 8});
            zeros(p + "fc2.bias", {kDim});
            norm(p + "final_layer_norm", 1.0f);
        }
        identity("model.decoder.layers.0.self_attn.v_proj.weight");
        identity("model.decoder.layers.0.self_attn.out_proj.weight");

        auto& embed = zeros("model.decoder.embed_tokens.weight", {kVocabSize, kDim});
        for (size_t i = 0; i < 34; ++i) embed[i * kDim + i] = 1.0f;
        for (int l = 0; l < 4; ++l) embed[static_cast<size_t>(kEn + l) * kDim + static_cast<size_t>(l)] = 1.5f;
        embed[static_cast<size_t>(kTranslate) * kDim + 4] = embed[static_cast<size_t>(kTranscribe) * kDim + 5] = 1.0f;

        auto& pos = zeros("model.decoder.embed_positions.weight", {kPositions, kDim});
        const auto at = [&](size_t p, int c) -> float& { return pos[p * kDim + static_cast<size_t>(c)]; };
        at(0, detected) = 10.0f;
        at(0, kNoSpeech) = no_speech;
        // The first generated token is scored at position 3, after the four prompt tokens.
        if (script.empty()) {
            for (int l = 0; l < 4; ++l) at(4, l) = -40.0f; // the language was said, now the task
            at(5, kEot) = 40.0f;
        }
        for (size_t i = 0; i < script.size(); ++i) {
            if (!confident) for (int c = 0; c < kEot; ++c) at(3 + i, c) = 37.0f;
            at(3 + i, script[i]) = 40.0f;
        }
        if (!script.empty()) at(3 + script.size(), kEot) = 40.0f;

        std::string head = "{";
        size_t off = 0;
        for (const auto& [name, e] : t) {
            std::string shape;
            for (size_t d : e.first) shape += (shape.empty() ? "" : ",") + std::to_string(d);
            const size_t bytes = e.second.size() * 4;
            head += (off ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                    std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
        }
        head += "}";
        std::ofstream f(dir + "/model.safetensors", std::ios::binary);
        const uint64_t n = head.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(head.data(), static_cast<std::streamsize>(head.size()));
        for (const auto& [name, e] : t) {
            f.write(reinterpret_cast<const char*>(e.second.data()), static_cast<std::streamsize>(e.second.size() * 4));
        }
        if (!f) throw std::runtime_error("cannot write " + dir);

        const auto text = [&](const std::string& name, const std::string& body) {
            std::ofstream o(dir + "/" + name, std::ios::binary);
            o << body;
            if (!o) throw std::runtime_error("cannot write " + name);
        };
        text("config.json",
             R"({"d_model":36,"encoder_attention_heads":2,"decoder_attention_heads":2,"encoder_ffn_dim":8,"decoder_ffn_dim":8,)"
             R"("encoder_layers":1,"decoder_layers":1,"num_mel_bins":)" + std::to_string(n_mels) +
             R"(,"max_source_positions":1500,"max_target_positions":60,"vocab_size":1535,"activation_function":"gelu",)"
             R"("decoder_start_token_id":25,"eos_token_id":24,"suppress_tokens":[25,26,27,28,29,30,31,32,33]})");
        text("generation_config.json",
             R"({"is_multilingual":true,"no_timestamps_token_id":33,"task_to_id":{"transcribe":31,"translate":30},)"
             R"("lang_to_id":{"<|en|>":26,"<|fr|>":27,"<|de|>":28,"<|haw|>":29}})");
        text("added_tokens.json", R"({"<|nospeech|>":32,"<|0.00|>":34})");
        std::string vocab = R"({"":23,"<|endoftext|>":24)";
        const std::vector<std::string> words = {"langen", "langfr", "langde", "langhaw", "translated", "transcribed",
                                                "thank", "you", "good", "night"};
        for (size_t i = 0; i < 23; ++i) {
            vocab += ",\"\\u0120" + (i < words.size() ? words[i] : "w" + std::to_string(i)) + "\":" + std::to_string(i);
        }
        text("vocab.json", vocab + "}");
    }
};

// ---------------------------------------------------------------------------
// Language and task: HTTP, WebSocket and CLI
// ---------------------------------------------------------------------------
struct ScriptedServer {
#ifdef _WIN32
    static constexpr const char* kName = "multi x"; // no quotes in Windows file names
#else
    static constexpr const char* kName = "multi \"x\""; // needs JSON escaping
#endif
    TempDir tmp;
    std::unique_ptr<stt::WhisperSTT> whisper;
    std::unique_ptr<srv_ns::VoiceServer> srv;
    ScriptedServer(const ScriptedWhisper& model, srv_ns::ServerConfig cfg, const std::string& name = kName) {
        const std::string dir = tmp.path + "/" + name;
        fs::create_directories(dir);
        model.write(dir);
        whisper = std::make_unique<stt::WhisperSTT>(dir, stt::WhisperOptions{2});
        auto& silero = SharedModels::instance().silero;
        if (!silero.ready()) silero.load(need_file("silero-vad-v5/silero_vad_16k.safetensors"));
        srv = std::make_unique<srv_ns::VoiceServer>(std::move(cfg), nullptr, nullptr, whisper.get(), &silero);
        srv->start();
    }
    ~ScriptedServer() { srv->stop(); }
    uint16_t port() const { return srv->port(); }
};

std::vector<float> noise_pcm(size_t n, float amp) {
    std::vector<float> x(n);
    uint32_t s = 12345;
    for (float& v : x) {
        s = s * 1664525u + 1013904223u;
        v = amp * (static_cast<float>(s >> 16) / 32768.0f - 1.0f);
    }
    return x;
}

TEST_CASE(http_language_and_task_multilingual) {
    ScriptedServer rs(ScriptedWhisper{}, base_cfg());
    const uint16_t p = rs.port();
    const std::string pcm = s16_bytes_string(noise_pcm(8000, 0.1f)), url = "/v1/audio/transcriptions";
    const auto post = [&](const std::string& query) { return http_req(p, "POST", url + query, {{"Content-Type", "audio/pcm"}}, pcm); };
    struct Want { const char *query, *text, *language; };
    for (const Want& w : {Want{"", "langfr transcribed", "fr"}, Want{"?language=", "langfr transcribed", "fr"},
                          Want{"?language=auto", "langfr transcribed", "fr"}, Want{"?language=de", "langde transcribed", "de"},
                          Want{"?language=German", "langde transcribed", "de"}, Want{"?language=en&task=translate", "langen translated", "en"},
                          Want{"?task=translate", "langfr translated", "fr"}, Want{"?task=transcribe", "langfr transcribed", "fr"}}) {
        const HttpResp r = post(w.query);
        CHECK_MSG(r.status == 200, w.query << ": " << r.status << " " << r.body);
        const auto j = parse_json(r.body);
        CHECK_MSG(j.at("text").text == w.text && j.at("language").text == w.language, w.query << ": " << r.body);
    }
    for (const char* bad : {"?language=es", "?language=klingon", "?language=%22%ff", "?task=", "?task=summarize", "?language=de&task=Translate"}) {
        const HttpResp r = post(bad);
        CHECK_MSG(r.status == 400 && !parse_json(r.body).at("error").text.empty(), bad << ": " << r.status << " " << r.body);
        CHECK(srv_ns::is_valid_utf8(r.body));
    }
    const auto v = parse_json(post("?response_format=verbose_json&task=translate&language=de").body);
    CHECK(v.at("task").text == "translate" && v.at("language").text == "de");
    CHECK(v.at("language_probability").text == "1" && std::stod(v.at("no_speech_prob").text) < 0.1);
    CHECK(std::stod(v.at("avg_logprob").text) <= 0.0 && v.at("x_arcane").at("model").text == ScriptedServer::kName);
    CHECK(post("?response_format=text&language=de").body == "langde transcribed");

    // Multipart fields, which win over the query.
    const std::string bnd = "ArcaneLang1", ct = "multipart/form-data; boundary=" + bnd;
    const std::vector<uint8_t> wav_v = encode_wav_pcm16(noise_pcm(8000, 0.1f), 16000);
    const std::string wav(wav_v.begin(), wav_v.end());
    const HttpResp mp = http_req(p, "POST", url + "?language=en", {{"Content-Type", ct}},
        build_multipart(bnd, {{"file", "audio/wav", wav}, {"language", "", " haw "}, {"task", "", "translate"}}));
    CHECK(mp.status == 200 && parse_json(mp.body).at("text").text == "langhaw translated");
    CHECK(http_req(p, "POST", url, {{"Content-Type", ct}},
        build_multipart(bnd, {{"file", "audio/wav", wav}, {"task", "", "dance"}})).status == 400);

    // Digital silence: no text and no language claimed.
    const auto quiet = parse_json(http_req(p, "POST", url, {{"Content-Type", "audio/pcm"}}, std::string(3200, '\0')).body);
    CHECK(quiet.at("text").text.empty() && quiet.at("language").text.empty());

    const auto h = parse_json(http_req(p, "GET", "/health").body);
    CHECK(h.at("stt_model").text == ScriptedServer::kName && h.at("multilingual").b);
    const auto m = parse_json(http_req(p, "GET", "/v1/models").body);
    CHECK(m.at("object").text == "list" && m.at("stt_model").text == ScriptedServer::kName && m.at("multilingual").b);
    CHECK(m.at("data").arr.size() == 1 && m.at("data").arr[0].at("languages").arr.size() == 4);
    CHECK(http_req(p, "POST", "/v1/models", {}, "x").status == 405);
}

#ifndef _WIN32 // POSIX file names are arbitrary bytes
TEST_CASE(model_name_with_invalid_utf8_is_advertised_as_valid_json) {
    ScriptedServer rs(ScriptedWhisper{}, base_cfg(), "bad\xFF\"\xC3(\xC3\xA9");
    const std::string R = "\xEF\xBF\xBD", want = "bad" + R + "\"" + R + "(\xC3\xA9";
    CHECK(rs.whisper->name() == want);
    const uint16_t p = rs.port();
    const HttpResp h = http_req(p, "GET", "/health"), m = http_req(p, "GET", "/v1/models");
    const HttpResp v = http_req(p, "POST", "/v1/audio/transcriptions?response_format=verbose_json", {{"Content-Type", "audio/pcm"}},
                                s16_bytes_string(noise_pcm(8000, 0.1f)));
    for (const HttpResp* r : {&h, &m, &v}) CHECK_MSG(srv_ns::is_valid_utf8(r->body), r->body);
    CHECK(parse_json(h.body).at("stt_model").text == want);
    CHECK(parse_json(m.body).at("stt_model").text == want && parse_json(m.body).at("data").arr.at(0).at("id").text == want);
    CHECK(v.status == 200 && parse_json(v.body).at("x_arcane").at("model").text == want);
}
#endif

TEST_CASE(http_hallucination_gate_returns_empty_text) {
    ScriptedWhisper w;
    w.no_speech = 14.0f;
    w.confident = false;
    w.script = {6, 7};
    ScriptedServer rs(w, base_cfg());
    const std::string pcm = s16_bytes_string(noise_pcm(8000, 0.1f));
    const HttpResp r = http_req(rs.port(), "POST", "/v1/audio/transcriptions?response_format=verbose_json", {{"Content-Type", "audio/pcm"}}, pcm);
    const auto j = parse_json(r.body);
    CHECK(r.status == 200 && j.at("text").text.empty() && j.at("segments").arr.empty());
    CHECK(std::stod(j.at("no_speech_prob").text) > 0.6);
}

TEST_CASE(server_default_language_and_min_rms) {
    srv_ns::ServerConfig cfg = base_cfg();
    cfg.stt_language = "german";
    cfg.stt_min_rms = 0.001f;
    ScriptedServer rs(ScriptedWhisper{}, cfg);
    const uint16_t p = rs.port();
    const std::string hiss = s16_bytes_string(noise_pcm(8000, 0.0005f)), speech = s16_bytes_string(noise_pcm(8000, 0.1f));
    const auto text = [&](const std::string& query, const std::string& body) {
        return parse_json(http_req(p, "POST", "/v1/audio/transcriptions" + query, {{"Content-Type", "audio/pcm"}}, body).body).at("text").text;
    };
    CHECK(text("", speech) == "langde transcribed" && text("?language=auto", speech) == "langfr transcribed");
    CHECK(text("", hiss) == "langde transcribed"); // uploads are not level-gated

    auto ws = WsClient::connect_to(p);
    (void)ws->recv_next_json("ready");
    const auto commit = [&](const std::string& body) {
        ws->send_binary(body);
        ws->send_text(R"({"type":"commit"})");
        return ws->recv_next_json("final");
    };
    ws->send_text(R"({"type":"config","vad":"off"})");
    CHECK(commit(hiss).at("text").text.empty());
    CHECK(commit(speech).at("text").text == "langde transcribed");
    ws->send_text(R"({"type":"config","language":"auto"})");
    CHECK(commit(speech).at("language").text == "fr");
    ws->send_text(R"({"type":"config","language":""})"); // back to the server default
    CHECK(commit(speech).at("language").text == "de");

    cfg.stt_language = "es";
    CHECK(throws_any([&] { srv_ns::VoiceServer bad(cfg, nullptr, nullptr, rs.whisper.get(), nullptr); }));
    for (float bad : {-0.1f, 1.0f, std::numeric_limits<float>::quiet_NaN()}) {
        srv_ns::ServerConfig c = base_cfg();
        c.stt_min_rms = bad;
        CHECK(throws_any([&] { srv_ns::validate_config(c); }));
    }
}

TEST_CASE(ws_language_and_task_multilingual) {
    ScriptedServer rs(ScriptedWhisper{}, base_cfg());
    auto ws = WsClient::connect_to(rs.port());
    CHECK(ws->recv_next_json("ready").at("multilingual").b);
    const std::string pcm = s16_bytes_string(noise_pcm(8000, 0.1f));
    const auto commit = [&] {
        ws->send_binary(pcm);
        ws->send_text(R"({"type":"commit"})");
        return ws->recv_next_json("final");
    };
    ws->send_text(R"({"type":"config","vad":"off"})");
    auto f = commit();
    CHECK(f.at("text").text == "langfr transcribed" && f.at("language").text == "fr" && f.at("reason").text == "commit");
    ws->send_text(R"({"type":"config","language":"de","task":"translate"})");
    f = commit();
    CHECK(f.at("text").text == "langde translated" && f.at("language").text == "de");
    // A rejected frame changes nothing, including its valid members and buffered audio.
    ws->send_binary(pcm);
    for (const char* bad : {R"("language":"klingon")", R"("language":null)", R"("language":7)", R"("language":"en","task":"sing")",
                            R"("language":"en","task":null)", R"("task":"")", R"("language":"en","overhang_ms":1)"}) {
        ws->send_text(std::string(R"({"type":"config",)") + bad + "}");
        CHECK(!ws->recv_next_json("error").at("message").text.empty());
    }
    ws->send_text(R"({"type":"commit"})");
    CHECK(ws->recv_next_json("final").at("text").text == "langde translated");
    ws->send_text(R"({"type":"config","vad":"off"})"); // absent members keep their values
    CHECK(commit().at("text").text == "langde translated");
    // An empty commit decodes nothing, so it names no language.
    ws->send_text(R"({"type":"commit"})");
    CHECK(ws->recv_next_json("final").obj.count("language") == 0);

    // The same through the VAD path.
    ws->send_text(R"({"type":"config","vad":"silero","onset_prob":0,"offset_prob":0,"partial_interval_ms":0,"language":"auto","task":"transcribe"})");
    ws->send_binary(pcm);
    CHECK(ws->recv_next_json("vad").at("state").text == "speech_start");
    ws->send_text(R"({"type":"commit"})");
    CHECK(ws->recv_next_json("vad").at("state").text == "speech_end");
    f = ws->recv_next_json("final");
    CHECK(f.at("text").text == "langfr transcribed" && f.at("language").text == "fr");
}

TEST_CASE(english_only_language_and_task_contract) {
    RunningServer rs(base_cfg(), true);
    const uint16_t p = rs.port();
    const std::string pcm = s16_bytes_string(noise_pcm(16000, 0.1f)), url = "/v1/audio/transcriptions";
    const auto post = [&](const std::string& query) { return http_req(p, "POST", url + query, {{"Content-Type", "audio/pcm"}}, pcm); };
    // Without a language the body is exactly the original {"text":...}.
    for (const char* plain : {"", "?language=", "?task=transcribe", "?response_format=json"}) {
        const HttpResp r = post(plain);
        CHECK_MSG(r.status == 200, plain << ": " << r.body);
        const auto j = parse_json(r.body);
        CHECK_MSG(j.obj.size() == 1 && r.body == "{\"text\":\"" + srv_ns::detail::json_escape(j.at("text").text) + "\"}", plain << ": " << r.body);
    }
    for (const char* named : {"?language=en", "?language=English", "?language=auto"}) {
        const HttpResp r = post(named);
        const auto j = parse_json(r.body);
        CHECK_MSG(r.status == 200 && j.obj.size() == 2 && j.at("language").text == "en" && j.obj.count("text"), named << ": " << r.body);
    }
    CHECK(parse_json(post("?response_format=verbose_json").body).at("language").text == "en");
    for (const char* bad : {"?language=fr", "?language=xx", "?task=translate", "?task=sing"}) CHECK(post(bad).status == 400);
    const auto h = parse_json(http_req(p, "GET", "/health").body);
    CHECK(h.at("stt_model").text == "whisper-tiny-en" && !h.at("multilingual").b);
    const auto m = parse_json(http_req(p, "GET", "/v1/models").body);
    CHECK(m.at("data").arr.size() == 2 && m.at("data").arr[1].at("id").text == "whisper-tiny-en" && !m.at("multilingual").b);

    auto ws = WsClient::connect_to(p);
    const auto ready = ws->recv_next_json("ready");
    CHECK(ready.at("multilingual").kind == weights::json_detail::JsonValue::Kind::Bool && !ready.at("multilingual").b);
    const auto commit = [&] {
        ws->send_binary(pcm);
        ws->send_text(R"({"type":"commit"})");
        return ws->recv_next_json("final");
    };
    ws->send_text(R"({"type":"config","vad":"off"})");
    CHECK(commit().obj.count("language") == 0); // events are unchanged unless a language was named
    for (const char* bad : {R"("language":"fr")", R"("task":"translate")"}) {
        ws->send_text(std::string(R"({"type":"config",)") + bad + "}");
        (void)ws->recv_next_json("error");
    }
    ws->send_text(R"({"type":"config","language":"en"})");
    CHECK(commit().at("language").text == "en");
}

TEST_CASE(cli_stt_model_language_and_min_rms_flags) {
    const std::string bin = cli_binary_path();
    if (bin.empty() || !fs::exists(bin)) throw Skip("arcane-voice CLI binary path not set");
    TempDir tmp;
    fs::create_directories(tmp.path + "/multi");
    ScriptedWhisper{}.write(tmp.path + "/multi");
    const std::string wav = tmp.path + "/in.wav";
    const std::vector<uint8_t> bytes = encode_wav_pcm16(noise_pcm(8000, 0.1f), 16000);
    write_bytes_file(wav, bytes.data(), bytes.size());
    const auto stt = [&](std::vector<std::string> extra) {
        std::vector<std::string> a = {"--stt", "--in", wav, "--weights-dir", tmp.path, "--threads", "2"};
        a.insert(a.end(), extra.begin(), extra.end());
        return run_cli_blocking(a);
    };
    CHECK(stt({"--stt-model", "multi"}) == 0); // by name
    CHECK(stt({"--stt-model", tmp.path + "/multi", "--language", "french"}) == 0); // by path
    CHECK(stt({"--stt-model=multi", "--language=auto"}) == 0);
    CHECK(stt({"--stt-model", "multi", "--language", "es"}) == 2);
    CHECK(stt({"--stt-model="}) == 2);
    CHECK(stt({"--stt-model", "missing"}) == 1);
    CHECK(stt({}) == 1); // the default model is not in this directory
    // --serve rejects bad values before loading any weights.
    CHECK(run_cli_blocking({"--serve", "--weights-dir", tmp.path, "--stt-model", "multi", "--language", "es"}) == 2);
    for (const char* bad : {"-1", "1", "nan", "x", ""}) CHECK(run_cli_blocking({"--serve", std::string("--stt-min-rms=") + bad}) == 2);
}

} // namespace

int main() {
    ScopedEnv studio_token_env("ARCANE_STUDIO_TOKEN"); // suite-wide clean env; tests override locally
    studio_token_env.unset();
#ifdef _WIN32
    net::Runtime winsock;
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif
    std::cout << "Running " << registry().size() << " Arcane Voice P2F tests (AVX2 runtime="
              << (simd::has_avx2_fma_f16c() ? "yes" : "no") << ")\n";
    size_t passed = 0, failed = 0, skipped = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            ++passed;
            std::cout << "[PASS] " << t.name << "\n";
        } catch (const Skip& e) {
            ++skipped;
            std::cout << "[SKIPPED] " << t.name << ": " << e.what() << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
        std::cout.flush();
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed, " << skipped << " skipped, "
              << registry().size() << " total; " << g_checks << " checks\n";
    return failed == 0 ? 0 : 1;
}
