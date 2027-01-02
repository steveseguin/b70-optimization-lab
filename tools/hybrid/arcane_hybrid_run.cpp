// Hybrid Phase 3A CLI runner: real GGUF weights -> IKRW stage manifests ->
// asymmetric pipeline-parallel execution (Stage 0 -> DoubleBufferedBoundaryRing -> Stage 1),
// host GPT-2 BPE tokenizer + embedding + final RMSNorm + parallel lm_head argmax,
// optional fresh single-stage reference verification, RTLD_NOLOAD unload check, JSON receipt.

#ifdef _WIN32
# ifndef _CRT_SECURE_NO_WARNINGS
#  define _CRT_SECURE_NO_WARNINGS
# endif
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <winsock2.h>
# include <ws2tcpip.h>
# include <windows.h>
# pragma comment(lib, "ws2_32.lib")
#endif

#include "arcane_backend_abi.h"
#include "arcane_gguf_hybrid_loader.hpp"
#include "arcane_hybrid_runtime.hpp"
#include "arcane_pp_planner.hpp"

#ifndef _WIN32
# include <dlfcn.h>
# include <arpa/inet.h>
# include <netinet/in.h>
# include <netinet/tcp.h>
# include <poll.h>
# include <sys/socket.h>
# include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using arcane::hybrid::DoubleBufferedBoundaryRing;
using arcane::hybrid::GgufHybridLoader;
using arcane::hybrid::ModelProfile;
using arcane::hybrid::PlanResult;
using arcane::hybrid::PlannerConfig;
using arcane::hybrid::PluginRegistry;
using arcane::hybrid::plan_asymmetric_pp;

constexpr uint64_t kTimeoutNs = 120ULL * 1000ULL * 1000ULL * 1000ULL;  // 120 s (covers first OpenCL JIT)
constexpr uint64_t kDrainTimeoutNs = 5ULL * 1000ULL * 1000ULL * 1000ULL;  // 5 s post-failure stream drain
constexpr uint32_t kModelFamilyIKC = 0x494B43u;                          // "IKC"

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2u == 1u) return v[n / 2u];
    return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

const char* status_str(ArcStatus st) {
    switch (st) {
        case ARC_OK: return "ARC_OK";
        case ARC_UNSUPPORTED: return "ARC_UNSUPPORTED";
        case ARC_INVALID: return "ARC_INVALID";
        case ARC_OOM: return "ARC_OOM";
        case ARC_DRIVER: return "ARC_DRIVER";
        case ARC_KERNEL: return "ARC_KERNEL";
        case ARC_IO: return "ARC_IO";
        case ARC_TIMEOUT: return "ARC_TIMEOUT";
        default: return "ARC_UNKNOWN";
    }
}

std::string backend_msg(const ArcBackendV1* vt) {
    const char* m = (vt && vt->last_error) ? vt->last_error() : nullptr;
    return (m && m[0]) ? std::string(m) : std::string("no plugin message");
}

void check_st(ArcStatus st, const ArcBackendV1* vt, const std::string& what) {
    if (st != ARC_OK)
        throw std::runtime_error(what + " failed (" + status_str(st) + "): " + backend_msg(vt));
}

// Strict IKC_LM_HEAD_CAP_KEY query: ARC_UNSUPPORTED -> host fallback; any other
// non-ARC_OK status or malformed ABI response is a hard error.
bool query_lm_head_cap(const ArcBackendV1* vt, ArcDevice dev, IkcLmHeadV1& ext_out) {
    if (!vt || !vt->query_capabilities) return false;
    IkcLmHeadV1 ext{};
    uint32_t bytes = static_cast<uint32_t>(sizeof(IkcLmHeadV1));
    const ArcStatus qst = vt->query_capabilities(dev, IKC_LM_HEAD_CAP_KEY, &ext, &bytes);
    if (qst == ARC_UNSUPPORTED) return false;
    if (qst != ARC_OK)
        throw std::runtime_error(std::string("query_capabilities(lm_head_v1) failed (") +
                                 status_str(qst) + "): " + backend_msg(vt));
    if (bytes != sizeof(IkcLmHeadV1) || ext.struct_size != sizeof(IkcLmHeadV1) ||
        ext.abi_version != ARCANE_BACKEND_ABI_V1 || ext.argmax == nullptr)
        throw std::runtime_error("malformed lm_head_v1 capability ABI response");
    ext_out = ext;
    return true;
}

// Probe a device's lm_head_v1 capability on a temporary handle before planning.
bool probe_device_lm_head_cap(const ArcBackendV1* vt, uint32_t device_index,
                              const std::shared_ptr<arcane::hybrid::detail::Library>& lib,
                              bool* quarantined_out = nullptr) {
    if (!vt) throw std::runtime_error("lm_head_v1 probe: null backend table");
    ArcDevice dev = 0;
    const ArcStatus ost = vt->open(device_index, &dev);
    if (ost != ARC_OK) {
        if (ost == ARC_DRIVER || ost == ARC_TIMEOUT) {
            if (lib) lib->quarantined = true;
            if (quarantined_out) *quarantined_out = true;
        }
        throw std::runtime_error(std::string("lm_head probe open failed (") + status_str(ost) +
                                 "): " + backend_msg(vt));
    }
    if (!dev) throw std::runtime_error("lm_head probe open returned null handle");
    bool supported = false;
    std::string probe_err;
    try {
        IkcLmHeadV1 ext{};
        supported = query_lm_head_cap(vt, dev, ext);
    } catch (const std::exception& e) {
        probe_err = e.what();
    } catch (...) {
        probe_err = "lm_head_v1 probe threw unknown exception";
    }
    const ArcStatus cst = vt->close(dev);
    if (cst != ARC_OK) {
        if (lib) lib->quarantined = true;
        if (quarantined_out) *quarantined_out = true;
        throw std::runtime_error(std::string("lm_head probe close failed (") + status_str(cst) + "): " +
                                 backend_msg(vt));
    }
    if (!probe_err.empty()) throw std::runtime_error(probe_err);
    return supported;
}

#ifdef _WIN32
using sock_t = SOCKET;
constexpr sock_t kInvalidSock = INVALID_SOCKET;
inline void sock_close(sock_t s) { ::closesocket(s); }
inline int sock_poll(WSAPOLLFD* fds, ULONG nfds, int timeout_ms) { return ::WSAPoll(fds, nfds, timeout_ms); }
inline int sock_last_err() { return ::WSAGetLastError(); }
inline bool sock_is_eintr(int) { return false; }
inline bool sock_is_again(int e) { return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS; }
inline int sock_send(sock_t s, const char* buf, size_t len) {
    const int chunk = len > static_cast<size_t>(INT_MAX) ? INT_MAX : static_cast<int>(len);
    return ::send(s, buf, chunk, 0);
}
inline int sock_recv(sock_t s, char* buf, size_t len) {
    const int chunk = len > static_cast<size_t>(INT_MAX) ? INT_MAX : static_cast<int>(len);
    return ::recv(s, buf, chunk, 0);
}
inline int sock_set_timeout_s(sock_t s, int opt, int seconds) {
    DWORD ms = static_cast<DWORD>(seconds) * 1000u;
    return ::setsockopt(s, SOL_SOCKET, opt, reinterpret_cast<const char*>(&ms), static_cast<int>(sizeof(ms)));
}
inline void sock_set_int_opt(sock_t s, int level, int opt, int val) {
    (void)::setsockopt(s, level, opt, reinterpret_cast<const char*>(&val), static_cast<int>(sizeof(val)));
}
struct WsaGuard {
    WSADATA wsa{};
    WsaGuard() {
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
            throw std::runtime_error("WSAStartup failed");
    }
    ~WsaGuard() { WSACleanup(); }
    WsaGuard(const WsaGuard&) = delete;
    WsaGuard& operator=(const WsaGuard&) = delete;
};
#else
using sock_t = int;
constexpr sock_t kInvalidSock = -1;
inline void sock_close(sock_t s) { ::close(s); }
inline int sock_poll(struct pollfd* fds, nfds_t nfds, int timeout_ms) { return ::poll(fds, nfds, timeout_ms); }
inline int sock_last_err() { return errno; }
inline bool sock_is_eintr(int e) { return e == EINTR; }
inline bool sock_is_again(int e) { return e == EAGAIN || e == EWOULDBLOCK; }
inline ssize_t sock_send(sock_t s, const char* buf, size_t len) { return ::send(s, buf, len, MSG_NOSIGNAL); }
inline ssize_t sock_recv(sock_t s, char* buf, size_t len) { return ::recv(s, buf, len, 0); }
inline int sock_set_timeout_s(sock_t s, int opt, int seconds) {
    struct timeval tv{};
    tv.tv_sec = seconds;
    return ::setsockopt(s, SOL_SOCKET, opt, &tv, sizeof(tv));
}
inline void sock_set_int_opt(sock_t s, int level, int opt, int val) {
    (void)::setsockopt(s, level, opt, &val, sizeof(val));
}
struct WsaGuard {};
#endif

bool client_disconnected_now(sock_t fd) {
    if (fd == kInvalidSock) return true;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDNORM;
#else
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLERR | POLLHUP;
#endif
    int pr = sock_poll(&pfd, 1, 0);
    if (pr < 0) return !sock_is_eintr(sock_last_err());
    if (pr > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    }
    return false;
}

std::string json_escape(const std::string& s) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"') { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\b') { out += "\\b"; ++i; }
        else if (c == '\f') { out += "\\f"; ++i; }
        else if (c == '\n') { out += "\\n"; ++i; }
        else if (c == '\r') { out += "\\r"; ++i; }
        else if (c == '\t') { out += "\\t"; ++i; }
        else if (c >= 0x20u && c < 0x80u) { out.push_back(static_cast<char>(c)); ++i; }
        else if (c >= 0x80u) {
            // Reuse the loader's strict Unicode scalar UTF-8 validator (rejects overlongs,
            // surrogates and > U+10FFFF; returns sentinel >= 0x110000 on invalid byte).
            size_t next_i = i;
            const uint32_t cp = arcane::hybrid::gguf_detail::utf8_next(s, next_i);
            if (cp < 0x110000u && next_i > i) {
                out.append(s, i, next_i - i);
                i = next_i;
            } else {
                out += "\\u00";
                out.push_back(hex[(c >> 4) & 0xF]);
                out.push_back(hex[c & 0xF]);
                ++i;
            }
        } else {
            out += "\\u00";
            out.push_back(hex[(c >> 4) & 0xF]);
            out.push_back(hex[c & 0xF]);
            ++i;
        }
    }
    out.push_back('"');
    return out;
}

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    if (v == 0.0) v = 0.0;
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(10) << v;
    return os.str();
}

std::string jbool(bool b) { return b ? "true" : "false"; }

std::string jid_array(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s.push_back(',');
        s += std::to_string(ids[i]);
    }
    s.push_back(']');
    return s;
}

struct Options {
    std::string model;
    std::string plugin0;
    std::string plugin1;
    uint32_t device0 = 0;
    uint32_t device1 = 0;
    std::string prompt = "The capital of France is";
    bool chat = false;
    uint32_t max_tokens = 24;
    uint32_t ctx = 128;
    std::string kv = "bf16";
    bool has_split = false;
    uint32_t split_layers = 0;
    bool force_two_stage = false;
    bool ignore_eos = false;
    bool verify_single_stage = false;
    std::string ref_plugin;
    std::string json_out;
    bool help = false;
    bool host_lm_head = false;
    bool serve = false;
    std::string host = "127.0.0.1";
    uint32_t port = 18240;
};

bool is_loopback_host(const std::string& h) {
    return h == "127.0.0.1" || h == "localhost" || h == "::1";
}

uint32_t parse_u32_arg(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("empty value for " + flag);
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') throw std::runtime_error("invalid integer for " + flag + ": " + s);
        v = v * 10u + static_cast<uint64_t>(c - '0');
        if (v > UINT32_MAX) throw std::runtime_error("integer overflow for " + flag);
    }
    return static_cast<uint32_t>(v);
}

void print_usage(const char* prog) {
    std::printf("usage: %s --model <m.gguf> --plugin0 <s0.so> [--plugin1 <s1.so>] [options]\n"
                "  --device0 N              device index for --plugin0 (default 0)\n"
                "  --device1 N              device index for --plugin1 (default 0)\n"
                "  --prompt \"<text>\"       default: \"The capital of France is\"\n"
                "  --chat                   wrap prompt in Qwen2.5 ChatML\n"
                "  --max-tokens N           default 24 (one-shot) / 64 (--serve request default)\n"
                "  --ctx N                  KV context tokens, default 128\n"
                "  --kv bf16|fp16           KV storage dtype, default bf16\n"
                "  --split-layers K         Stage 0 [0,K), Stage 1 [K,n_layers)\n"
                "  --force-two-stage        split n_layers/2 if planner packs all on one device\n"
                "  --ignore-eos             generate all --max-tokens without early EOS stop\n"
                "  --verify-single-stage    compare against fresh single-stage [0,n_layers) reference\n"
                "  --ref-plugin <so>        reference plugin (defaults to --plugin1)\n"
                "  --json-out <path.json>   write strict RFC 8259 JSON receipt\n"
                "  --host-lm-head           use host lm_head fallback instead of on-device lm_head_v1\n"
                "  --serve                  run loopback-only OpenAI HTTP server after loading once\n"
                "  --host <addr>            bind address for --serve (127.0.0.1, localhost, or ::1)\n"
                "  --port N                 bind port for --serve (default 18240, 0 = ephemeral)\n", prog);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") o.help = true;
        else if (a == "--model") o.model = next_val(a);
        else if (a == "--plugin0") o.plugin0 = next_val(a);
        else if (a == "--plugin1") o.plugin1 = next_val(a);
        else if (a == "--device0") o.device0 = parse_u32_arg(next_val(a), a);
        else if (a == "--device1") o.device1 = parse_u32_arg(next_val(a), a);
        else if (a == "--prompt") o.prompt = next_val(a);
        else if (a == "--chat") o.chat = true;
        else if (a == "--max-tokens") o.max_tokens = parse_u32_arg(next_val(a), a);
        else if (a == "--ctx") o.ctx = parse_u32_arg(next_val(a), a);
        else if (a == "--kv") o.kv = next_val(a);
        else if (a == "--split-layers") { o.has_split = true; o.split_layers = parse_u32_arg(next_val(a), a); }
        else if (a == "--force-two-stage") o.force_two_stage = true;
        else if (a == "--ignore-eos") o.ignore_eos = true;
        else if (a == "--verify-single-stage") o.verify_single_stage = true;
        else if (a == "--ref-plugin") o.ref_plugin = next_val(a);
        else if (a == "--json-out") o.json_out = next_val(a);
        else if (a == "--host-lm-head") o.host_lm_head = true;
        else if (a == "--serve") o.serve = true;
        else if (a == "--host") o.host = next_val(a);
        else if (a == "--port") {
            o.port = parse_u32_arg(next_val(a), a);
            if (o.port > 65535u) throw std::runtime_error("--port must be <= 65535");
        }
        else throw std::runtime_error("unknown argument: " + a);
    }
    return o;
}

struct StepTimings {
    double stage0_ms = 0.0;
    double boundary_ms = 0.0;
    double stage1_ms = 0.0;
};

struct StageSpec {
    const ArcBackendV1* vt = nullptr;
    uint32_t device_index = 0;
    uint32_t layer_begin = 0, layer_end = 0;
    std::string backend_label;  // e.g. "plugin0" or "plugin1"
    std::shared_ptr<arcane::hybrid::detail::Library> library;
};

class PipelineSession {
public:
    PipelineSession(const GgufHybridLoader& model, std::vector<StageSpec> specs,
                    uint32_t ctx, ArcDType kv_dtype, bool host_lm_head = false)
        : model_(model), specs_(std::move(specs)), ctx_(ctx), kv_dtype_(kv_dtype),
          host_lm_head_(host_lm_head) {
        for (const auto& sp : specs_)
            if (sp.library) libraries_.push_back(sp.library);
    }

    ~PipelineSession() { (void)teardown(); }
    PipelineSession(const PipelineSession&) = delete;
    PipelineSession& operator=(const PipelineSession&) = delete;

    bool quarantined() const noexcept { return quarantined_; }
    bool session_usable() const noexcept { return session_usable_; }
    bool lm_head_on_device() const noexcept { return lm_head_on_device_; }

    void open() {
        if (specs_.empty() || specs_.size() > 8u)
            throw std::runtime_error("PipelineSession: unsupported stage count");
        max_rows_ = ctx_;
        act_bytes_ = uint64_t{max_rows_} * model_.hidden() * sizeof(float);
        try {
            stages_.reserve(specs_.size());
            for (const auto& sp : specs_) {
                if (sp.layer_begin >= sp.layer_end)
                    throw std::runtime_error("empty stage layer range");
                // Own the StageRes BEFORE acquiring any handles so partial init unwinds cleanly.
                auto s = std::make_unique<StageRes>();
                s->vt = sp.vt;
                s->device_index = sp.device_index;
                s->layer_begin = sp.layer_begin;
                s->layer_end = sp.layer_end;
                s->backend_label = sp.backend_label;
                s->library = sp.library;
                stages_.push_back(std::move(s));
                StageRes& st = *stages_.back();

                // Assign handles only after ARC_OK so failed creations never transfer ownership.
                {
                    ArcDevice tmp = 0;
                    const ArcStatus ost = st.vt->open(sp.device_index, &tmp);
                    if (ost != ARC_OK) {
                        if (ost == ARC_DRIVER || ost == ARC_TIMEOUT) {
                            quarantined_ = true;
                            if (st.library) st.library->quarantined = true;
                        }
                        throw std::runtime_error(std::string("open failed (") + status_str(ost) +
                                                 "): " + backend_msg(st.vt));
                    }
                    if (!tmp) throw std::runtime_error("open returned null handle");
                    st.dev = tmp;
                }
                {
                    ArcStream tmp = 0;
                    check_st(st.vt->stream_create(st.dev, &tmp), st.vt, "stream_create");
                    if (!tmp) throw std::runtime_error("stream_create returned null handle");
                    st.stream = tmp;
                }
                {
                    ArcEvent tmp = 0;
                    check_st(st.vt->event_create(st.dev, &tmp), st.vt, "event_create(done)");
                    if (!tmp) throw std::runtime_error("event_create(done) returned null handle");
                    st.event = tmp;
                }
                {
                    ArcEvent tmp = 0;
                    check_st(st.vt->event_create(st.dev, &tmp), st.vt, "event_create(dma)");
                    if (!tmp) throw std::runtime_error("event_create(dma) returned null handle");
                    st.dma_event = tmp;
                }

                st.pool_manifest = model_.build_pool_manifest();
                ArcStageDesc& d = st.desc;
                d.struct_size = sizeof(ArcStageDesc);
                d.model_family = kModelFamilyIKC;
                d.layer_begin = sp.layer_begin;
                d.layer_end = sp.layer_end;
                d.hidden = model_.hidden();
                d.max_rows = max_rows_;
                d.kv_heads = model_.n_kv_heads();
                d.head_dim = model_.head_dim();
                d.slots = 1;
                d.kv_dtype = kv_dtype_;
                d.wire_dtype = ARC_DT_FP32;
                d.weight_manifest = &st.pool_manifest;
                d.weight_manifest_bytes = sizeof(IkcRealWeightManifest);
                d.kv_tokens = ctx_;
                d.scratch_bytes = 0;
                {
                    ArcKvPool tmp = 0;
                    check_st(st.vt->kv_pool_create(st.dev, &d, &tmp), st.vt, "kv_pool_create");
                    if (!tmp) throw std::runtime_error("kv_pool_create returned null handle");
                    st.pool = tmp;
                }

                bool include_lm_head = false;
                if (!host_lm_head_ && sp.layer_end == model_.n_layers()) {
                    IkcLmHeadV1 ext{};
                    if (query_lm_head_cap(st.vt, st.dev, ext)) {
                        lm_head_ext_ = ext;
                        include_lm_head = true;
                        lm_head_on_device_ = true;
                    }
                }
                st.open_manifest = model_.build_stage_manifest(sp.layer_begin, sp.layer_end,
                                                               st.layer_storage, include_lm_head);
                d.weight_manifest = &st.open_manifest;
                d.weight_manifest_bytes = sizeof(IkcRealWeightManifest);

                ArcStageOpen so{};
                so.struct_size = sizeof(ArcStageOpen);
                so.ikc_profile = nullptr;
                so.weight_digest = nullptr;
                so.kv_pool = st.pool;
                so.desc = &st.desc;
                {
                    ArcStage tmp = 0;
                    const ArcStatus sost = st.vt->stage_open(st.dev, &so, &tmp);
                    if (sost == ARC_DRIVER || sost == ARC_TIMEOUT) {
                        quarantined_ = true;
                        if (st.library) st.library->quarantined = true;
                    }
                    check_st(sost, st.vt, "stage_open");
                    if (!tmp) throw std::runtime_error("stage_open returned null handle");
                    st.stage = tmp;
                }
                {
                    ArcBuffer tmp = 0;
                    check_st(st.vt->alloc(st.dev, act_bytes_, 64, &tmp), st.vt, "alloc(act)");
                    if (!tmp) throw std::runtime_error("alloc(act) returned null handle");
                    st.act_buf = tmp;
                }
                {
                    void* tmp = nullptr;
                    check_st(st.vt->host_pin_alloc(st.dev, act_bytes_, &tmp), st.vt, "host_pin_alloc");
                    if (!tmp) throw std::runtime_error("host_pin_alloc returned null pointer");
                    st.host_buf = tmp;
                }
            }

            for (size_t b = 0; b + 1 < stages_.size(); ++b) {
                rings_.push_back(std::make_unique<DoubleBufferedBoundaryRing>());
                DoubleBufferedBoundaryRing& ring = *rings_.back();
                std::string rerr;
                const StageRes& prod = *stages_[b];
                const StageRes& cons = *stages_[b + 1];
                if (!ring.initialize(prod.vt, prod.dev, act_bytes_, false, &rerr, cons.vt, cons.dev))
                    throw std::runtime_error("DoubleBufferedBoundaryRing init failed: " + rerr);
            }
            next_seq_ = 1;
            opened_ = true;
        } catch (...) {
            (void)teardown();
            throw;
        }
    }

    bool teardown() noexcept {
        if (teardown_done_) return teardown_clean_;
        teardown_done_ = true;
        opened_ = false;
        session_usable_ = false;

        // Failed async submissions/waits must drain streams BEFORE releasing any DMA buffers.
        bool sync_ok = true;
        if (pending_drain_) {
            if (failed_stage_ >= stages_.size()) {
                sync_ok = false;
            } else {
                StageRes& fs = *stages_[failed_stage_];
                if (!fs.stream || !fs.vt ||
                    fs.vt->synchronize(fs.stream, kDrainTimeoutNs) != ARC_OK)
                    sync_ok = false;
            }
            for (size_t i = 0; i < stages_.size(); ++i) {
                if (i == failed_stage_) continue;
                StageRes& st = *stages_[i];
                if (st.stream && st.vt && st.vt->synchronize(st.stream, kDrainTimeoutNs) != ARC_OK)
                    sync_ok = false;
            }
        }
        pending_drain_ = false;

        if (!sync_ok) {
            quarantine();
            // Abandon ring wrappers without invoking ~DoubleBufferedBoundaryRing (which calls release()).
            for (auto& ring : rings_) (void)ring.release();
            rings_.clear();
            // Plugin handles stay unfreed while their libraries remain loaded (quarantined).
            stages_.clear();
            teardown_clean_ = false;
            return false;
        }

        bool clean = true;
        bool ring_clean = true;
        while (!rings_.empty()) {
            if (!rings_.back()->release()) { clean = false; ring_clean = false; }
            rings_.pop_back();
        }
        while (!stages_.empty()) {
            StageRes& s = *stages_.back();
            const ArcBackendV1* vt = s.vt;
            if (vt) {
                // Strict reverse acquisition order; never destroy a borrowed KV pool
                // after stage_close fails, and never close a device with live children
                // or failed boundary-ring releases.
                bool dev_clean = ring_clean;
                bool stage_closed = true;
                if (s.host_buf && vt->host_pin_free(s.dev, s.host_buf) != ARC_OK) {
                    clean = false;
                    dev_clean = false;
                }
                s.host_buf = nullptr;
                if (s.act_buf && vt->free(s.dev, s.act_buf) != ARC_OK) {
                    clean = false;
                    dev_clean = false;
                }
                s.act_buf = 0;
                if (s.stage) {
                    const ArcStatus scst = vt->stage_close(s.stage);
                    if (scst != ARC_OK) {
                        clean = false;
                        dev_clean = false;
                        stage_closed = false;
                        if (scst == ARC_DRIVER || scst == ARC_TIMEOUT) {
                            quarantined_ = true;
                            if (s.library) s.library->quarantined = true;
                        }
                    }
                }
                s.stage = 0;
                if (stage_closed && s.pool && vt->kv_pool_destroy(s.pool) != ARC_OK) {
                    clean = false;
                    dev_clean = false;
                }
                s.pool = 0;
                if (s.dma_event && vt->event_destroy(s.dma_event) != ARC_OK) {
                    clean = false;
                    dev_clean = false;
                }
                s.dma_event = 0;
                if (s.event && vt->event_destroy(s.event) != ARC_OK) {
                    clean = false;
                    dev_clean = false;
                }
                s.event = 0;
                if (s.stream && vt->stream_destroy(s.stream) != ARC_OK) {
                    clean = false;
                    dev_clean = false;
                }
                s.stream = 0;
                if (dev_clean && s.dev) {
                    const ArcStatus clst = vt->close(s.dev);
                    if (clst != ARC_OK) {
                        clean = false;
                        dev_clean = false;
                        if (clst == ARC_DRIVER || clst == ARC_TIMEOUT) {
                            quarantined_ = true;
                            if (s.library) s.library->quarantined = true;
                        }
                    }
                }
                if (dev_clean) s.dev = 0;
            }
            stages_.pop_back();
        }
        if (!clean) quarantine();
        teardown_clean_ = clean && !quarantined_;
        return teardown_clean_;
    }

    void forward(const float* in, uint32_t rows, uint64_t pos, std::vector<float>& out,
                 StepTimings& t, bool want_hidden = true) {
        if (!opened_ || !rows || rows > max_rows_ || pos > ctx_ || rows > ctx_ - pos)
            throw std::runtime_error("forward: rows/position out of context bounds");
        const size_t hidden = model_.hidden();
        const uint64_t xfer_bytes = uint64_t{rows} * hidden * sizeof(float);
        if (want_hidden) out.resize(static_cast<size_t>(rows) * hidden);
        else out.clear();
        t = StepTimings{};

        const uint64_t seq = next_seq_++;
        const size_t slot_idx = DoubleBufferedBoundaryRing::slot_for_sequence(seq);
        bool boundary_timer_running = false;
        Clock::time_point boundary_t0;

        for (size_t s = 0; s < stages_.size(); ++s) {
            try {
                StageRes& st = *stages_[s];
                const void* h2d_ptr = nullptr;
                ArcEvent ready_ev = st.dma_event;
                if (s == 0) {
                    std::memcpy(st.host_buf, in, static_cast<size_t>(xfer_bytes));
                    h2d_ptr = st.host_buf;
                } else {
                    DoubleBufferedBoundaryRing& ring = *rings_[s - 1];
                    if (!ring.occupied(slot_idx) || ring.sequence(slot_idx) != seq ||
                        ring.size_bytes(slot_idx) != xfer_bytes)
                        throw std::runtime_error("boundary ring slot metadata mismatch before H2D");
                    h2d_ptr = ring.slot_data(slot_idx);
                    ready_ev = ring.consumer_event(slot_idx);
                }

                check_st(st.vt->h2d_async(st.stream, st.act_buf, h2d_ptr, xfer_bytes, ready_ev),
                         st.vt, "stage input h2d_async");
                check_st(st.vt->event_wait(ready_ev, kTimeoutNs), st.vt, "stage input event_wait");
                if (s > 0) {
                    if (!rings_[s - 1]->consume_slot(slot_idx))
                        throw std::runtime_error("boundary ring consume_slot failed");
                    if (boundary_timer_running) {
                        const Clock::time_point tnow = Clock::now();
                        t.boundary_ms += ms_since(boundary_t0, tnow);
                        boundary_timer_running = false;
                    }
                }

                const Clock::time_point f0 = Clock::now();
                check_st(st.vt->stage_forward(st.stage, st.act_buf, rows, 0u, pos, st.stream, st.event),
                         st.vt, "stage_forward");
                check_st(st.vt->event_wait(st.event, kTimeoutNs), st.vt, "stage_forward event_wait");
                const Clock::time_point f1 = Clock::now();
                const double fms = ms_since(f0, f1);
                if (s == 0) t.stage0_ms += fms;
                if (s == 1) t.stage1_ms += fms;

                if (s + 1 < stages_.size()) {
                    DoubleBufferedBoundaryRing& ring = *rings_[s];
                    if (ring.occupied(slot_idx) || xfer_bytes > ring.capacity())
                        throw std::runtime_error("boundary ring slot busy or too small");
                    boundary_t0 = Clock::now();
                    boundary_timer_running = true;
                    check_st(st.vt->d2h_async(st.stream, ring.slot_data(slot_idx), st.act_buf,
                                              xfer_bytes, ring.producer_event(slot_idx)),
                             st.vt, "boundary d2h_async");
                    check_st(st.vt->event_wait(ring.producer_event(slot_idx), kTimeoutNs),
                             st.vt, "boundary producer event_wait");
                    std::string rerr;
                    if (!ring.commit_slot(slot_idx, seq, xfer_bytes, &rerr))
                        throw std::runtime_error("boundary commit_slot failed: " + rerr);
                } else if (want_hidden) {
                    check_st(st.vt->d2h_async(st.stream, st.host_buf, st.act_buf, xfer_bytes, st.dma_event),
                             st.vt, "output d2h_async");
                    check_st(st.vt->event_wait(st.dma_event, kTimeoutNs), st.vt, "output event_wait");
                    std::memcpy(out.data(), st.host_buf, static_cast<size_t>(xfer_bytes));
                }
            } catch (...) {
                pending_drain_ = true;
                failed_stage_ = s;
                opened_ = false;
                (void)teardown();
                throw;
            }
        }
    }

    void lm_head_argmax_on_device(uint32_t rows, uint32_t vocab_size,
                                  uint32_t& best_id, float& best_logit) {
        (void)rows;
        if (!opened_ || !lm_head_on_device_ || stages_.empty())
            throw std::runtime_error("on-device lm_head_v1 is not active");
        StageRes& st = *stages_.back();
        try {
#ifdef IKC_LM_HEAD_CAP_KEY
            check_st(lm_head_ext_.argmax(st.stage, st.act_buf, rows, st.stream, st.event,
                                         &best_id, &best_logit), st.vt, "lm_head_v1 argmax");
#endif
            check_st(st.vt->event_wait(st.event, kTimeoutNs), st.vt, "lm_head_v1 event_wait");
        } catch (...) {
            pending_drain_ = true;
            failed_stage_ = stages_.size() - 1;
            opened_ = false;
            (void)teardown();
            throw;
        }
        if (!std::isfinite(best_logit))
            throw std::runtime_error("lm_head_v1 argmax returned nonfinite best_logit");
        if (best_id >= vocab_size)
            throw std::runtime_error("lm_head_v1 argmax returned out-of-range best_id");
    }

private:
    struct StageRes {
        const ArcBackendV1* vt = nullptr;
        uint32_t device_index = 0;
        uint32_t layer_begin = 0, layer_end = 0;
        std::string backend_label;
        std::shared_ptr<arcane::hybrid::detail::Library> library;
        ArcDevice dev = 0;
        ArcStream stream = 0;
        ArcEvent event = 0, dma_event = 0;
        ArcKvPool pool = 0;
        ArcStage stage = 0;
        ArcBuffer act_buf = 0;
        void* host_buf = nullptr;
        ArcStageDesc desc{};
        IkcRealWeightManifest pool_manifest{};
        IkcRealWeightManifest open_manifest{};
        std::vector<IkcRealLayerDesc> layer_storage;
    };

    void quarantine() noexcept {
        quarantined_ = true;
        opened_ = false;
        for (auto& lib : libraries_)
            if (lib) lib->quarantined = true;
    }

    const GgufHybridLoader& model_;
    std::vector<StageSpec> specs_;
    uint32_t ctx_;
    ArcDType kv_dtype_;
    uint32_t max_rows_ = 0;
    uint64_t act_bytes_ = 0;
    uint64_t next_seq_ = 1;
    bool host_lm_head_ = false;
    bool lm_head_on_device_ = false;
#ifdef IKC_LM_HEAD_CAP_KEY
    IkcLmHeadV1 lm_head_ext_{};
#endif
    bool opened_ = false;
    bool quarantined_ = false;
    bool session_usable_ = true;
    bool pending_drain_ = false;
    size_t failed_stage_ = 0;
    bool teardown_done_ = false;
    bool teardown_clean_ = true;
    std::vector<std::shared_ptr<arcane::hybrid::detail::Library>> libraries_;
    std::vector<std::unique_ptr<StageRes>> stages_;
    std::vector<std::unique_ptr<DoubleBufferedBoundaryRing>> rings_;
};

void require_finite_vec(const std::vector<float>& v, const char* what) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i]))
            throw std::runtime_error(std::string(what) + " has nonfinite value at index " +
                                     std::to_string(i));
    }
}

struct GenResult {
    std::vector<int32_t> tokens;
    std::vector<float> prefill_last_hidden;
    std::vector<std::vector<float>> step_hiddens;
    double prefill_ms = 0.0;
    double prefill_stage0_ms = 0.0, prefill_boundary_ms = 0.0, prefill_stage1_ms = 0.0;
    std::vector<double> decode_tok_ms, s0_ms, ring_ms, s1_ms, lm_head_ms;
};

volatile std::sig_atomic_t g_stop_requested = 0;

GenResult run_generation(const GgufHybridLoader& model, PipelineSession& sess,
                         const std::vector<int32_t>& prompt_ids, uint32_t max_tokens,
                         uint32_t ctx, bool ignore_eos, bool collect_hidden = true,
                         const std::function<bool(int32_t)>* on_token = nullptr,
                         const std::function<bool()>* should_cancel = nullptr) {
    if (prompt_ids.empty()) throw std::runtime_error("prompt encoded to zero tokens");
    const size_t hidden = model.hidden();
    const size_t plen = prompt_ids.size();
    if (plen + max_tokens > ctx)
        throw std::runtime_error("prompt_tokens + max_tokens exceeds ctx");

    const bool on_dev_lm = sess.lm_head_on_device();
    const bool want_hidden = collect_hidden || !on_dev_lm;
    GenResult g;
    std::vector<float> emb = model.embed_tokens(prompt_ids);
    std::vector<float> out_all;
    StepTimings pre_t;
    const Clock::time_point pf0 = Clock::now();
    sess.forward(emb.data(), static_cast<uint32_t>(plen), 0u, out_all, pre_t, want_hidden);
    if (want_hidden) require_finite_vec(out_all, "prefill hidden state");
    uint32_t best_id = 0;
    float best_logit = 0.0f;
    std::string lerr;
    if (on_dev_lm) {
        sess.lm_head_argmax_on_device(static_cast<uint32_t>(plen), model.vocab_size(),
                                      best_id, best_logit);
    }
    std::vector<float> last_hidden;
    if (!on_dev_lm) {
        last_hidden.assign(out_all.begin() + static_cast<ptrdiff_t>((plen - 1u) * hidden),
                           out_all.begin() + static_cast<ptrdiff_t>(plen * hidden));
        model.final_rmsnorm(last_hidden.data());
        require_finite_vec(last_hidden, "prefill final_rmsnorm output");
        if (!model.lm_head_argmax(last_hidden.data(), best_id, best_logit, nullptr, &lerr))
            throw std::runtime_error(lerr);
    } else if (collect_hidden) {
        last_hidden.assign(out_all.begin() + static_cast<ptrdiff_t>((plen - 1u) * hidden),
                           out_all.begin() + static_cast<ptrdiff_t>(plen * hidden));
        model.final_rmsnorm(last_hidden.data());
        require_finite_vec(last_hidden, "prefill final_rmsnorm output");
    }
    g.prefill_stage0_ms = pre_t.stage0_ms;
    g.prefill_boundary_ms = pre_t.boundary_ms;
    g.prefill_stage1_ms = pre_t.stage1_ms;
    g.prefill_ms = ms_since(pf0, Clock::now());

    g.tokens.push_back(static_cast<int32_t>(best_id));
    if (!on_dev_lm || collect_hidden) {
        g.prefill_last_hidden = last_hidden;
        g.step_hiddens.push_back(last_hidden);
    }
    if (g_stop_requested || (should_cancel && (*should_cancel)())) return g;
    if (on_token && !(*on_token)(static_cast<int32_t>(best_id))) return g;

    if (max_tokens <= 1u || (model.has_eos() && best_id == model.eos_id() && !ignore_eos)) return g;

    std::vector<float> row_in(hidden), out_one;
    for (uint32_t step = 0; g.tokens.size() < max_tokens; ++step) {
        if (g_stop_requested || (should_cancel && (*should_cancel)())) break;
        const uint64_t pos = static_cast<uint64_t>(plen) + step;
        if (pos + 1u > ctx) break;
        const int32_t tok = g.tokens.back();
        model.embed_tokens(std::vector<int32_t>{tok}, row_in.data());

        StepTimings st;
        const Clock::time_point t0 = Clock::now();
        sess.forward(row_in.data(), 1u, pos, out_one, st, want_hidden);
        if (on_dev_lm) {
            const Clock::time_point hl0 = Clock::now();
            sess.lm_head_argmax_on_device(1u, model.vocab_size(), best_id, best_logit);
            const Clock::time_point t1 = Clock::now();
            g.lm_head_ms.push_back(ms_since(hl0, t1));
            g.decode_tok_ms.push_back(ms_since(t0, t1));
            if (collect_hidden) {
                std::vector<float> norm_h = out_one;
                model.final_rmsnorm(norm_h.data());
                require_finite_vec(norm_h, "decode final_rmsnorm output");
                g.step_hiddens.push_back(std::move(norm_h));
            }
        } else {
            require_finite_vec(out_one, "decode hidden state");
            model.final_rmsnorm(out_one.data());
            require_finite_vec(out_one, "decode final_rmsnorm output");
            const Clock::time_point hl0 = Clock::now();
            if (!model.lm_head_argmax(out_one.data(), best_id, best_logit, nullptr, &lerr))
                throw std::runtime_error(lerr);
            const Clock::time_point t1 = Clock::now();
            g.lm_head_ms.push_back(ms_since(hl0, t1));
            g.decode_tok_ms.push_back(ms_since(t0, t1));
            g.step_hiddens.push_back(out_one);
        }
        g.s0_ms.push_back(st.stage0_ms);
        g.ring_ms.push_back(st.boundary_ms);
        g.s1_ms.push_back(st.stage1_ms);

        g.tokens.push_back(static_cast<int32_t>(best_id));
        if (on_token && !(*on_token)(static_cast<int32_t>(best_id))) break;
        if (g_stop_requested || (should_cancel && (*should_cancel)())) break;
        if (model.has_eos() && best_id == model.eos_id() && !ignore_eos) break;
    }
    return g;
}

// Relative L2 error ||test - ref||_2 / ||ref||_2 using the reference (single-stage) norm.
double rel_l2(const std::vector<float>& test, const std::vector<float>& ref) {
    if (test.size() != ref.size() || test.empty()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < test.size(); ++i) {
        if (!std::isfinite(test[i]) || !std::isfinite(ref[i]))
            return std::numeric_limits<double>::infinity();
        const double d = static_cast<double>(test[i]) - static_cast<double>(ref[i]);
        num += d * d;
        const double vr = static_cast<double>(ref[i]);
        den += vr * vr;
    }
    num = std::sqrt(num);
    den = std::sqrt(den);
    if (!std::isfinite(num) || !std::isfinite(den)) return std::numeric_limits<double>::infinity();
    if (den == 0.0) return num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return num / den;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return std::numeric_limits<double>::infinity();
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
        if (d > m) m = d;
    }
    return m;
}

struct Report {
    std::string arch, model_name, tokenizer_model, kv_dtype = "bf16";
    uint32_t n_layers = 0, hidden = 0, ffn_dim = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, vocab_size = 0;
    uint32_t q_dim = 0, n_experts = 0, top_k = 0, expert_ffn_dim = 0;
    uint32_t ctx = 0, max_tokens = 0, split_layers = 0;
    float rms_eps = 0.0f, rope_theta = 0.0f;
    bool rope_neox = false, two_stage = false, chat = false, ignore_eos = false, has_qk_norm = false;
    bool lm_head_on_device = false;
    std::string prompt, formatted_prompt, generated_text, ref_generated_text;
    std::vector<int32_t> prompt_token_ids, generated_ids, ref_generated_ids;
    std::vector<std::pair<uint32_t, uint32_t>> stage_ranges;
    std::vector<std::string> stage_backends;
    bool planner_ok = false;
    uint64_t planner_stages = 0;
    double planner_est_decode_ms = 0.0, planner_est_transport_ms = 0.0;

    double prefill_ms = 0.0, decode_ms_per_tok_median = 0.0, stage0_gpu_ms_median = 0.0;
    double boundary_ring_ms_median = 0.0, stage1_cpu_ms_median = 0.0, lm_head_ms_median = 0.0;
    double prefill_stage0_ms = 0.0, prefill_boundary_ms = 0.0, prefill_stage1_ms = 0.0;

    bool verify_single_stage = false;
    uint64_t matched_tokens = 0, total_tokens = 0, ref_total_tokens = 0;
    uint64_t lm_head_host_matches = 0, lm_head_host_total = 0;
    bool exact_token_match = false;
    double rel_L2 = 0.0, max_abs = 0.0, max_rel_L2 = 0.0;
    bool teardown_ok = false, unloaded = false, pass = false, quarantined = false;
    std::string error;

    bool finite_metrics() const {
        const double vals[] = {
            rms_eps, rope_theta, planner_est_decode_ms, planner_est_transport_ms, prefill_ms,
            decode_ms_per_tok_median, stage0_gpu_ms_median, boundary_ring_ms_median,
            stage1_cpu_ms_median, lm_head_ms_median, prefill_stage0_ms, prefill_boundary_ms,
            prefill_stage1_ms, rel_L2, max_abs, max_rel_L2
        };
        for (double v : vals) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    }

    std::string json(int indent = 0) const {
        const std::string pad(static_cast<size_t>(indent), ' ');
        const std::string sub(static_cast<size_t>(indent + 2), ' ');
        std::ostringstream o;
        o.imbue(std::locale::classic());
        o << pad << "{\n";
        o << sub << "\"arch\": " << json_escape(arch) << ",\n";
        o << sub << "\"model_name\": " << json_escape(model_name) << ",\n";
        o << sub << "\"tokenizer_model\": " << json_escape(tokenizer_model) << ",\n";
        o << sub << "\"n_layers\": " << n_layers << ", \"hidden\": " << hidden
          << ", \"ffn_dim\": " << ffn_dim << ", \"q_dim\": " << q_dim
          << ", \"n_experts\": " << n_experts << ", \"top_k\": " << top_k
          << ", \"expert_ffn_dim\": " << expert_ffn_dim
          << ", \"n_heads\": " << n_heads
          << ", \"n_kv_heads\": " << n_kv_heads << ", \"head_dim\": " << head_dim
          << ", \"vocab_size\": " << vocab_size << ",\n";
        o << sub << "\"rms_eps\": " << jnum(rms_eps) << ", \"rope_theta\": " << jnum(rope_theta)
          << ", \"rope_neox\": " << jbool(rope_neox) << ", \"has_qk_norm\": " << jbool(has_qk_norm) << ",\n";
        o << sub << "\"ctx\": " << ctx << ", \"max_tokens\": " << max_tokens
          << ", \"kv_dtype\": " << json_escape(kv_dtype) << ",\n";
        o << sub << "\"chat\": " << jbool(chat) << ", \"ignore_eos\": " << jbool(ignore_eos) << ",\n";
        o << sub << "\"prompt\": " << json_escape(prompt) << ",\n";
        o << sub << "\"formatted_prompt\": " << json_escape(formatted_prompt) << ",\n";
        o << sub << "\"prompt_tokens\": " << prompt_token_ids.size() << ",\n";
        o << sub << "\"prompt_token_ids\": " << jid_array(prompt_token_ids) << ",\n";
        o << sub << "\"generated_token_ids\": " << jid_array(generated_ids) << ",\n";
        o << sub << "\"generated_text\": " << json_escape(generated_text) << ",\n";
        o << sub << "\"two_stage\": " << jbool(two_stage) << ", \"split_layers\": " << split_layers << ",\n";
        o << sub << "\"stage_ranges\": [";
        for (size_t i = 0; i < stage_ranges.size(); ++i) {
            if (i) o << ", ";
            o << "[" << stage_ranges[i].first << ", " << stage_ranges[i].second << "]";
        }
        o << "],\n";
        o << sub << "\"stage_backends\": [";
        for (size_t i = 0; i < stage_backends.size(); ++i) {
            if (i) o << ", ";
            o << json_escape(stage_backends[i]);
        }
        o << "],\n";
        o << sub << "\"planner\": {\"ok\": " << jbool(planner_ok) << ", \"stages\": " << planner_stages
          << ", \"estimated_decode_ms_per_tok\": " << jnum(planner_est_decode_ms)
          << ", \"estimated_transport_ms_per_tok\": " << jnum(planner_est_transport_ms) << "},\n";
        o << sub << "\"prefill_ms\": " << jnum(prefill_ms) << ",\n";
        const double decode_tok_s = (std::isfinite(decode_ms_per_tok_median) && decode_ms_per_tok_median > 0.0)
                                        ? (1000.0 / decode_ms_per_tok_median) : 0.0;
        o << sub << "\"decode_ms_per_tok_median\": " << jnum(decode_ms_per_tok_median)
          << ", \"decode_tok_s\": " << jnum(decode_tok_s) << ",\n";
        o << sub << "\"stage0_gpu_ms_median\": " << jnum(stage0_gpu_ms_median) << ",\n";
        o << sub << "\"boundary_ring_ms_median\": " << jnum(boundary_ring_ms_median) << ",\n";
        o << sub << "\"stage1_cpu_ms_median\": " << jnum(stage1_cpu_ms_median) << ",\n";
        o << sub << "\"lm_head_ms_median\": " << jnum(lm_head_ms_median)
          << ", \"lm_head_on_device\": " << jbool(lm_head_on_device) << ",\n";
        o << sub << "\"prefill_stage0_ms\": " << jnum(prefill_stage0_ms)
          << ", \"prefill_boundary_ms\": " << jnum(prefill_boundary_ms)
          << ", \"prefill_stage1_ms\": " << jnum(prefill_stage1_ms) << ",\n";
        o << sub << "\"verify_single_stage\": " << jbool(verify_single_stage) << ",\n";
        o << sub << "\"matched_tokens\": " << matched_tokens << ", \"total_tokens\": " << total_tokens
          << ", \"ref_total_tokens\": " << ref_total_tokens << ",\n";
        o << sub << "\"lm_head_host_matches\": " << lm_head_host_matches
          << ", \"lm_head_host_total\": " << lm_head_host_total << ",\n";
        o << sub << "\"ref_generated_token_ids\": " << jid_array(ref_generated_ids) << ",\n";
        o << sub << "\"ref_generated_text\": " << json_escape(ref_generated_text) << ",\n";
        o << sub << "\"exact_token_match\": " << jbool(exact_token_match) << ",\n";
        o << sub << "\"rel_L2\": " << jnum(rel_L2) << ", \"max_abs\": " << jnum(max_abs)
          << ", \"max_rel_L2\": " << jnum(max_rel_L2) << ",\n";
        o << sub << "\"quarantined\": " << jbool(quarantined) << ",\n";
        o << sub << "\"teardown_ok\": " << jbool(teardown_ok && !quarantined) << ",\n";
        o << sub << "\"unloaded\": " << jbool(unloaded && !quarantined) << ",\n";
        o << sub << "\"pass\": " << jbool(pass && !quarantined && finite_metrics()) << ",\n";
        o << sub << "\"error\": " << json_escape(error) << "\n";
        o << pad << "}";
        return o.str();
    }
};

bool check_module_unloaded(const std::vector<std::string>& paths) {
    bool all_unloaded = true;
    std::set<std::string> uniq(paths.begin(), paths.end());
    for (const auto& p : uniq) {
#ifdef _WIN32
        HMODULE h = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, p.c_str(), &h) && h != nullptr)
            all_unloaded = false;
#elif defined(RTLD_NOLOAD)
        dlerror();
        void* h = ::dlopen(p.c_str(), RTLD_NOLOAD | RTLD_NOW);
        if (h) {
            ::dlclose(h);
            all_unloaded = false;
        }
#else
        (void)p;
        all_unloaded = false;
#endif
    }
    return all_unloaded;
}

// Shared planner + stage routing used by both one-shot CLI and --serve mode.
PlanResult plan_pipeline_stages(
    const Options& opts, uint32_t n_layers, const ModelProfile& profile,
    const std::vector<arcane::hybrid::DeviceProfile>& dev_profiles,
    const ArcBackendV1* vt0, uint32_t dev0_idx,
    const std::shared_ptr<arcane::hybrid::detail::Library>& lib0,
    const ArcBackendV1* vt1, uint32_t dev1_idx,
    const std::shared_ptr<arcane::hybrid::detail::Library>& lib1,
    bool has_plugin1, std::vector<StageSpec>& out_specs, uint32_t& out_split_layers) {
    PlannerConfig pcfg;
    pcfg.ctx_tokens = opts.ctx;
    pcfg.slots = 1;
    pcfg.activation_elem_bytes = sizeof(float);
    PlanResult plan = plan_asymmetric_pp(profile, dev_profiles, pcfg);

    std::printf("planner: ok=%d stages=%zu est_decode_ms=%.3f transport_ms=%.3f err=%s\n",
                plan.ok ? 1 : 0, plan.stages.size(), plan.estimated_decode_ms_per_tok,
                plan.estimated_transport_ms_per_tok, plan.error.c_str());
    for (const auto& sp : plan.stages) {
        std::printf("  plan stage: device_idx=%d layers=[%u,%u) weights=%.2f MiB kv=%.2f MiB est_ms=%.3f\n",
                    sp.device_idx, sp.layer_begin, sp.layer_end, sp.weight_bytes / 1048576.0,
                    sp.kv_bytes / 1048576.0, sp.estimated_step_ms);
    }

    struct Route {
        const ArcBackendV1* vt;
        uint32_t device_index;
        const char* label;
        std::shared_ptr<arcane::hybrid::detail::Library> library;
    };
    std::vector<Route> routes;
    routes.push_back(Route{vt0, dev0_idx, "plugin0", lib0});
    if (has_plugin1) routes.push_back(Route{vt1, dev1_idx, "plugin1", lib1});

    std::vector<StageSpec> specs;
    auto add_stage = [&](size_t route_idx, uint32_t lb, uint32_t le) {
        StageSpec s;
        s.vt = routes[route_idx].vt;
        s.device_index = routes[route_idx].device_index;
        s.layer_begin = lb;
        s.layer_end = le;
        s.backend_label = routes[route_idx].label;
        s.library = routes[route_idx].library;
        specs.push_back(std::move(s));
    };

    uint32_t split_layers = 0;
    if (opts.has_split) {
        if (opts.split_layers > n_layers)
            throw std::runtime_error("--split-layers exceeds n_layers");
        const uint32_t k = opts.split_layers;
        split_layers = k;
        if (k == n_layers) {
            add_stage(0, 0, n_layers);
        } else if (k == 0) {
            if (routes.size() < 2) throw std::runtime_error("--split-layers 0 requires --plugin1");
            add_stage(1, 0, n_layers);
        } else {
            if (routes.size() < 2) throw std::runtime_error("two-stage --split-layers requires --plugin1");
            add_stage(0, 0, k);
            add_stage(1, k, n_layers);
        }
    } else if (opts.force_two_stage && plan.stages.size() < 2) {
        if (routes.size() < 2)
            throw std::runtime_error("--force-two-stage requires --plugin1 when planner packs one stage");
        if (n_layers < 2) throw std::runtime_error("--force-two-stage needs n_layers >= 2");
        const uint32_t k = n_layers / 2u;
        split_layers = k;
        add_stage(0, 0, k);
        add_stage(1, k, n_layers);
    } else {
        if (!plan.ok || plan.stages.empty())
            throw std::runtime_error("plan_asymmetric_pp failed: " + plan.error);
        uint32_t expected_begin = 0;
        for (const auto& sp : plan.stages) {
            if (sp.device_idx < 0 || static_cast<size_t>(sp.device_idx) >= routes.size() ||
                sp.layer_begin != expected_begin || sp.layer_begin >= sp.layer_end)
                throw std::runtime_error("planner returned non-contiguous or unroutable stages");
            add_stage(static_cast<size_t>(sp.device_idx), sp.layer_begin, sp.layer_end);
            expected_begin = sp.layer_end;
        }
        if (expected_begin != n_layers)
            throw std::runtime_error("planner did not cover all model layers");
        if (plan.stages.size() >= 2) split_layers = plan.stages[0].layer_end;
        else split_layers = n_layers;
    }

    out_specs = std::move(specs);
    out_split_layers = split_layers;
    return plan;
}

// ---------------- Strict RFC 8259 JSON parser (no external deps) ----------------

struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    bool is_exact_int = false;
    int64_t int_val = 0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* find(const std::string& key) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class StrictJsonParser {
public:
    explicit StrictJsonParser(const std::string& src) : src_(src) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) fail("trailing characters after JSON value");
        return v;
    }

private:
    const std::string& src_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const char* msg) const {
        throw std::runtime_error(std::string("invalid JSON: ") + msg);
    }

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    bool consume(char c) {
        if (pos_ < src_.size() && src_[pos_] == c) { ++pos_; return true; }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) fail("unexpected character");
    }

    static bool hex_val(char c, uint32_t& out) {
        if (c >= '0' && c <= '9') { out = static_cast<uint32_t>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { out = static_cast<uint32_t>(c - 'a' + 10); return true; }
        if (c >= 'A' && c <= 'F') { out = static_cast<uint32_t>(c - 'A' + 10); return true; }
        return false;
    }

    uint32_t parse_u4() {
        if (src_.size() - pos_ < 4u) fail("short unicode escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            uint32_t h = 0;
            if (!hex_val(src_[pos_++], h)) fail("bad hex in unicode escape");
            v = (v << 4) | h;
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20u) fail("unescaped control character in string");
            if (c == '\\') {
                if (pos_ >= src_.size()) fail("truncated escape");
                const char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_u4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u')
                                fail("missing low surrogate");
                            pos_ += 2;
                            const uint32_t lo = parse_u4();
                            if (lo < 0xDC00u || lo > 0xDFFFu) fail("invalid low surrogate");
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            fail("lone low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: fail("invalid escape");
                }
            } else if (c < 0x80u) {
                out.push_back(static_cast<char>(c));
            } else {
                const size_t start = pos_ - 1u;
                int len = 0;
                uint32_t cp = 0;
                if (c >= 0xC2u && c <= 0xDFu) { len = 2; cp = c & 0x1Fu; }
                else if (c >= 0xE0u && c <= 0xEFu) { len = 3; cp = c & 0x0Fu; }
                else if (c >= 0xF0u && c <= 0xF4u) { len = 4; cp = c & 0x07u; }
                else fail("invalid UTF-8 lead byte");
                if (src_.size() - pos_ < static_cast<size_t>(len - 1)) fail("truncated UTF-8");
                for (int k = 1; k < len; ++k) {
                    const unsigned char cc = static_cast<unsigned char>(src_[pos_++]);
                    if ((cc & 0xC0u) != 0x80u) fail("invalid UTF-8 continuation");
                    cp = (cp << 6) | (cc & 0x3Fu);
                }
                if ((len == 3 && cp < 0x800u) || (len == 4 && cp < 0x10000u) ||
                    (cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu)
                    fail("invalid UTF-8 scalar");
                out.append(src_, start, static_cast<size_t>(len));
            }
        }
        fail("unterminated string");
    }

    JsonVal parse_number() {
        const size_t start = pos_;
        consume('-');
        if (pos_ >= src_.size()) fail("bad number");
        if (consume('0')) {
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9')
                fail("leading zero in number");
        } else {
            if (src_[pos_] < '1' || src_[pos_] > '9') fail("bad number integer part");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        bool has_frac_exp = false;
        if (consume('.')) {
            has_frac_exp = true;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') fail("bad number fraction");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            has_frac_exp = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') fail("bad number exponent");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        JsonVal v;
        v.type = JsonVal::Num;
        const std::string tok = src_.substr(start, pos_ - start);
        char* endp = nullptr;
        errno = 0;
        const double d = std::strtod(tok.c_str(), &endp);
        if (!endp || *endp != '\0' || errno == ERANGE || !std::isfinite(d)) fail("number out of range");
        v.n = d;
        if (!has_frac_exp) {
            size_t ti = 0;
            bool neg = false;
            if (tok[ti] == '-') { neg = true; ++ti; }
            const uint64_t limit = neg ? (uint64_t{1} << 63) : static_cast<uint64_t>(INT64_MAX);
            uint64_t mag = 0;
            bool ok = ti < tok.size();
            for (; ok && ti < tok.size(); ++ti) {
                const uint64_t dig = static_cast<uint64_t>(tok[ti] - '0');
                if (mag > (limit - dig) / 10u) { ok = false; break; }
                mag = mag * 10u + dig;
            }
            if (ok) {
                v.is_exact_int = true;
                v.int_val = neg ? (mag == (uint64_t{1} << 63) ? INT64_MIN : -static_cast<int64_t>(mag))
                                : static_cast<int64_t>(mag);
            }
        }
        return v;
    }

    JsonVal parse_value(int depth) {
        if (depth > 128) fail("nesting depth limit exceeded");
        skip_ws();
        if (pos_ >= src_.size()) fail("unexpected end of input");
        const char c = src_[pos_];
        if (c == '"') { JsonVal v; v.type = JsonVal::Str; v.s = parse_string(); return v; }
        if (c == '{') {
            ++pos_;
            JsonVal v;
            v.type = JsonVal::Obj;
            skip_ws();
            if (consume('}')) return v;
            while (true) {
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != '"') fail("expected object key string");
                std::string key = parse_string();
                skip_ws();
                expect(':');
                JsonVal val = parse_value(depth + 1);
                if (!v.obj.emplace(std::move(key), std::move(val)).second)
                    fail("duplicate object key");
                skip_ws();
                if (consume('}')) return v;
                expect(',');
            }
        }
        if (c == '[') {
            ++pos_;
            JsonVal v;
            v.type = JsonVal::Arr;
            skip_ws();
            if (consume(']')) return v;
            while (true) {
                v.arr.push_back(parse_value(depth + 1));
                skip_ws();
                if (consume(']')) return v;
                expect(',');
            }
        }
        if (src_.compare(pos_, 4, "true") == 0) { pos_ += 4; JsonVal v; v.type = JsonVal::Bool; v.b = true; return v; }
        if (src_.compare(pos_, 5, "false") == 0) { pos_ += 5; JsonVal v; v.type = JsonVal::Bool; v.b = false; return v; }
        if (src_.compare(pos_, 4, "null") == 0) { pos_ += 4; return JsonVal{}; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail("unexpected token");
    }
};

// ---------------- Loopback-only HTTP server helpers ----------------

void on_serve_signal(int) {
    g_stop_requested = 1;
}

struct FdGuard {
    sock_t fd = kInvalidSock;
    FdGuard() = default;
    explicit FdGuard(sock_t f) : fd(f) {}
    ~FdGuard() { if (fd != kInvalidSock) sock_close(fd); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

bool send_all(sock_t fd, const std::string& data) {
    size_t off = 0;
    unsigned eagain_retries = 0;
    while (off < data.size()) {
        if (g_stop_requested) return false;
        const auto n = sock_send(fd, data.data() + off, data.size() - off);
        if (n > 0) { off += static_cast<size_t>(n); eagain_retries = 0; continue; }
        if (n < 0) {
            const int e = sock_last_err();
            if (sock_is_eintr(e)) {
                if (g_stop_requested) return false;
                continue;
            }
            if (sock_is_again(e)) {
                if (g_stop_requested) return false;
                if (++eagain_retries > 8u) return false;
                continue;
            }
        }
        return false;
    }
    return true;
}

const char* http_reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

std::string http_json_response(int code, const std::string& body, const std::string& extra_headers = "") {
    std::string r = "HTTP/1.1 " + std::to_string(code) + " " + http_reason(code) + "\r\n";
    r += "Content-Type: application/json\r\n";
    r += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    r += "Connection: close\r\n";
    r += extra_headers;
    r += "\r\n";
    r += body;
    return r;
}

std::string error_json(const std::string& msg) {
    return std::string("{\"error\":{\"message\":") + json_escape(msg) +
           ",\"type\":\"invalid_request_error\"}}";
}

std::string lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t')) --b;
    return s.substr(a, b - a);
}

enum class HttpReadResult { Ok, Closed, BadRequest, TooLarge };

struct HttpRequest {
    std::string method, path, body, connection;
};

HttpReadResult read_http_request(sock_t fd, HttpRequest& out) {
    constexpr size_t kMaxHeaderBytes = 64u * 1024u;
    constexpr uint64_t kMaxBodyBytes = 1024u * 1024u;
    std::string raw;
    raw.reserve(8192);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    unsigned hdr_eagain_retries = 0;
    while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
        if (g_stop_requested) return HttpReadResult::Closed;
        if (raw.size() >= kMaxHeaderBytes) return HttpReadResult::BadRequest;
        const auto n = sock_recv(fd, buf, sizeof(buf));
        if (n == 0) return raw.empty() ? HttpReadResult::Closed : HttpReadResult::BadRequest;
        if (n < 0) {
            const int e = sock_last_err();
            if (sock_is_eintr(e)) {
                if (g_stop_requested) return HttpReadResult::Closed;
                continue;
            }
            if (sock_is_again(e)) {
                if (g_stop_requested || ++hdr_eagain_retries > 4u) return HttpReadResult::Closed;
                continue;
            }
            return HttpReadResult::Closed;
        }
        hdr_eagain_retries = 0;
        raw.append(buf, static_cast<size_t>(n));
    }
    if (hdr_end + 4u > kMaxHeaderBytes) return HttpReadResult::BadRequest;

    const std::string head = raw.substr(0, hdr_end);
    size_t line_end = head.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? head : head.substr(0, line_end);
    if (req_line.find('\t') != std::string::npos) return HttpReadResult::BadRequest;
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1u);
    if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 + 1u >= req_line.size() ||
        req_line.find(' ', sp2 + 1u) != std::string::npos)
        return HttpReadResult::BadRequest;
    out.method = req_line.substr(0, sp1);
    std::string target = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);
    const std::string http_ver = req_line.substr(sp2 + 1u);
    if (http_ver != "HTTP/1.1" && http_ver != "HTTP/1.0") return HttpReadResult::BadRequest;
    const size_t qpos = target.find('?');
    out.path = (qpos == std::string::npos) ? target : target.substr(0, qpos);
    if (out.path.empty() || out.path[0] != '/') return HttpReadResult::BadRequest;

    bool have_cl = false;
    uint64_t content_length = 0;
    bool have_te = false;
    bool have_conn = false;

    size_t pos = (line_end == std::string::npos) ? head.size() : line_end + 2u;
    while (pos < head.size()) {
        const size_t eol = head.find("\r\n", pos);
        const size_t stop = (eol == std::string::npos) ? head.size() : eol;
        const std::string line = head.substr(pos, stop - pos);
        pos = (eol == std::string::npos) ? head.size() : eol + 2u;
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) return HttpReadResult::BadRequest;
        const std::string name = lower_ascii(trim_ascii(line.substr(0, colon)));
        const std::string value = trim_ascii(line.substr(colon + 1u));
        if (name.find(' ') != std::string::npos) return HttpReadResult::BadRequest;
        if (name == "content-length") {
            if (have_cl || value.empty()) return HttpReadResult::BadRequest;
            uint64_t v = 0;
            for (char ch : value) {
                if (ch < '0' || ch > '9') return HttpReadResult::BadRequest;
                const uint64_t digit = static_cast<uint64_t>(ch - '0');
                if (v > (UINT64_MAX - digit) / 10u) return HttpReadResult::BadRequest;
                v = v * 10u + digit;
            }
            have_cl = true;
            content_length = v;
        } else if (name == "transfer-encoding") {
            if (!value.empty()) have_te = true;
        } else if (name == "connection") {
            have_conn = true;
            out.connection = value;
        }
    }
    (void)have_conn;
    if (have_te) return HttpReadResult::BadRequest;  // chunked / TE bodies rejected cleanly
    if (content_length > kMaxBodyBytes) return HttpReadResult::TooLarge;

    out.body = raw.substr(hdr_end + 4u);
    unsigned body_eagain_retries = 0;
    while (out.body.size() < content_length) {
        if (g_stop_requested) return HttpReadResult::BadRequest;
        const size_t need = static_cast<size_t>(content_length - out.body.size());
        const size_t chunk = need < sizeof(buf) ? need : sizeof(buf);
        const auto n = sock_recv(fd, buf, chunk);
        if (n == 0) return HttpReadResult::BadRequest;
        if (n < 0) {
            const int e = sock_last_err();
            if (sock_is_eintr(e)) {
                if (g_stop_requested) return HttpReadResult::BadRequest;
                continue;
            }
            if (sock_is_again(e)) {
                if (g_stop_requested || ++body_eagain_retries > 4u) return HttpReadResult::BadRequest;
                continue;
            }
            return HttpReadResult::BadRequest;
        }
        body_eagain_retries = 0;
        out.body.append(buf, static_cast<size_t>(n));
    }
    if (out.body.size() > content_length) out.body.resize(static_cast<size_t>(content_length));
    return HttpReadResult::Ok;
}

// Extract longest prefix consisting of complete UTF-8 sequences (or stray bytes handled by json_escape).
size_t complete_utf8_prefix_len(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t next_i = i;
        const uint32_t cp = arcane::hybrid::gguf_detail::utf8_next(s, next_i);
        if (cp < 0x110000u) { i = next_i; continue; }
        const unsigned char lead = static_cast<unsigned char>(s[i]);
        const size_t need = (lead >= 0xC2u && lead <= 0xDFu) ? 2u :
                            (lead >= 0xE0u && lead <= 0xEFu) ? 3u :
                            (lead >= 0xF0u && lead <= 0xF4u) ? 4u : 0u;
        if (need > 0 && s.size() - i < need) {
            bool cont_ok = true;
            for (size_t k = i + 1u; k < s.size(); ++k) {
                if ((static_cast<unsigned char>(s[k]) & 0xC0u) != 0x80u) { cont_ok = false; break; }
            }
            if (cont_ok) return i;
        }
        ++i;
    }
    return i;
}

sock_t create_loopback_listener(const std::string& host, uint32_t port, uint16_t& bound_port,
                                std::string& ready_url) {
    sock_t fd = kInvalidSock;
    if (host == "::1") {
        struct sockaddr_in6 sa{};
        sa.sin6_family = AF_INET6;
        sa.sin6_addr = in6addr_loopback;
        sa.sin6_port = htons(static_cast<uint16_t>(port));
        fd = ::socket(AF_INET6, SOCK_STREAM, 0);
        if (fd == kInvalidSock) throw std::runtime_error("socket(AF_INET6) failed");
        sock_set_int_opt(fd, SOL_SOCKET, SO_REUSEADDR, 1);
        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&sa), static_cast<int>(sizeof(sa))) != 0 || ::listen(fd, 16) != 0) {
            sock_close(fd);
            throw std::runtime_error("bind/listen on ::1 failed");
        }
    } else {
        struct sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sa.sin_port = htons(static_cast<uint16_t>(port));
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd == kInvalidSock) throw std::runtime_error("socket(AF_INET) failed");
        sock_set_int_opt(fd, SOL_SOCKET, SO_REUSEADDR, 1);
        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&sa), static_cast<int>(sizeof(sa))) != 0 || ::listen(fd, 16) != 0) {
            sock_close(fd);
            throw std::runtime_error("bind/listen on 127.0.0.1 failed");
        }
    }
    struct sockaddr_storage ss{};
    socklen_t slen = static_cast<socklen_t>(sizeof(ss));
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&ss), &slen) != 0) {
        sock_close(fd);
        throw std::runtime_error("getsockname failed");
    }
    if (ss.ss_family == AF_INET6) {
        bound_port = ntohs(reinterpret_cast<struct sockaddr_in6*>(&ss)->sin6_port);
        ready_url = "http://[::1]:" + std::to_string(bound_port);
    } else {
        bound_port = ntohs(reinterpret_cast<struct sockaddr_in*>(&ss)->sin_port);
        ready_url = "http://127.0.0.1:" + std::to_string(bound_port);
    }
    return fd;
}

int run_serve_mode(const Options& opts, ArcDType kv_dtype) {
    if (!is_loopback_host(opts.host)) {
        std::fprintf(stderr, "arcane_hybrid_run --serve error: --host must be 127.0.0.1, localhost, or ::1\n");
        return 2;
    }

#ifdef _WIN32
    ::signal(SIGINT, &on_serve_signal);
    ::signal(SIGTERM, &on_serve_signal);
#else
    ::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = &on_serve_signal;
    ::sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // no SA_RESTART so poll/recv wake promptly on SIGINT/SIGTERM
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
#endif
    g_stop_requested = 0;
#ifdef _WIN32
    WsaGuard wsa_guard;
#endif

    // Declaration order guarantees reverse-order teardown: session/specs -> devices -> registries (dlclose) -> model.
    GgufHybridLoader model(opts.model);
    PluginRegistry reg0, reg1;
    std::vector<arcane::hybrid::EnumeratedDevice> devs0, devs1;
    std::vector<std::string> plugin_paths;
    bool quarantined = false;
    int exit_code = 1;
    struct ServeRegQuarGuard {
        const PluginRegistry& a;
        const PluginRegistry& b;
        bool& out;
        ~ServeRegQuarGuard() { out = out || a.any_quarantined() || b.any_quarantined(); }
    } reg_guard{reg0, reg1, quarantined};

    try {
        std::string err;
        if (!reg0.load_plugin(opts.plugin0, err))
            throw std::runtime_error("load --plugin0 failed: " + err);
        plugin_paths.push_back(opts.plugin0);
        devs0 = reg0.probe_devices(&err);
        if (devs0.empty() || !err.empty())
            throw std::runtime_error("probe --plugin0 devices failed: " + err);
        if (opts.device0 >= devs0.size())
            throw std::runtime_error("--device0 index out of range (" + std::to_string(opts.device0) +
                                     " >= " + std::to_string(devs0.size()) + ")");
        if (!opts.plugin1.empty()) {
            if (!reg1.load_plugin(opts.plugin1, err))
                throw std::runtime_error("load --plugin1 failed: " + err);
            plugin_paths.push_back(opts.plugin1);
            devs1 = reg1.probe_devices(&err);
            if (devs1.empty() || !err.empty())
                throw std::runtime_error("probe --plugin1 devices failed: " + err);
            if (opts.device1 >= devs1.size())
                throw std::runtime_error("--device1 index out of range (" + std::to_string(opts.device1) +
                                         " >= " + std::to_string(devs1.size()) + ")");
        }

        const auto& dev0 = devs0[opts.device0];
        const auto* dev1 = devs1.empty() ? nullptr : &devs1[opts.device1];
        std::printf("plugin0 device[%u]: idx=%u name=\"%s\" vendor=%u\n",
                    opts.device0, dev0.device_index,
                    dev0.info.name ? dev0.info.name : "", static_cast<unsigned>(dev0.vendor));
        if (dev1) {
            std::printf("plugin1 device[%u]: idx=%u name=\"%s\" vendor=%u\n",
                        opts.device1, dev1->device_index,
                        dev1->info.name ? dev1->info.name : "", static_cast<unsigned>(dev1->vendor));
        }

        std::vector<arcane::hybrid::DeviceProfile> dev_profiles;
        dev_profiles.push_back(dev0.to_device_profile());
        if (dev1) dev_profiles.push_back(dev1->to_device_profile());

        bool cap0 = false, cap1 = false;
        if (!opts.host_lm_head) {
            cap0 = probe_device_lm_head_cap(reg0.table(0), dev0.device_index,
                                            dev0.library, &quarantined);
            if (dev1) {
                cap1 = probe_device_lm_head_cap(reg1.table(0), dev1->device_index,
                                                dev1->library, &quarantined);
            }
        }
        auto final_cap_for_specs = [&](const std::vector<StageSpec>& sp) {
            if (sp.empty() || opts.host_lm_head) return false;
            return (sp.back().backend_label == "plugin1") ? cap1 : cap0;
        };
        bool profile_lm_head = !opts.host_lm_head && (!dev1 ? cap0 : (cap0 || cap1));
        bool forced_host_fallback = false;
        std::vector<StageSpec> specs;
        uint32_t split_layers = 0;
        PlanResult plan;
        try {
            plan = plan_pipeline_stages(
                opts, model.n_layers(), model.build_model_profile(opts.ctx, profile_lm_head), dev_profiles,
                reg0.table(0), dev0.device_index, dev0.library,
                reg1.table(0), dev1 ? dev1->device_index : 0u,
                dev1 ? dev1->library : nullptr, dev1 != nullptr, specs, split_layers);
        } catch (const std::exception&) {
            if (!profile_lm_head) throw;
            profile_lm_head = false;
            forced_host_fallback = true;
            specs.clear();
            plan = plan_pipeline_stages(
                opts, model.n_layers(), model.build_model_profile(opts.ctx, false), dev_profiles,
                reg0.table(0), dev0.device_index, dev0.library,
                reg1.table(0), dev1 ? dev1->device_index : 0u,
                dev1 ? dev1->library : nullptr, dev1 != nullptr, specs, split_layers);
        }
        bool actual_final_cap = final_cap_for_specs(specs);
        if (!forced_host_fallback && actual_final_cap != profile_lm_head) {
            profile_lm_head = actual_final_cap;
            specs.clear();
            plan = plan_pipeline_stages(
                opts, model.n_layers(), model.build_model_profile(opts.ctx, profile_lm_head), dev_profiles,
                reg0.table(0), dev0.device_index, dev0.library,
                reg1.table(0), dev1 ? dev1->device_index : 0u,
                dev1 ? dev1->library : nullptr, dev1 != nullptr, specs, split_layers);
            actual_final_cap = final_cap_for_specs(specs);
            if (actual_final_cap != profile_lm_head) {
                profile_lm_head = false;
                specs.clear();
                plan = plan_pipeline_stages(
                    opts, model.n_layers(), model.build_model_profile(opts.ctx, false), dev_profiles,
                    reg0.table(0), dev0.device_index, dev0.library,
                    reg1.table(0), dev1 ? dev1->device_index : 0u,
                    dev1 ? dev1->library : nullptr, dev1 != nullptr, specs, split_layers);
            }
        }
        const bool force_host_lm_head = opts.host_lm_head || !profile_lm_head;

        bool has_qk_norm = false;
        for (const IkcRealLayerDesc& ld : model.layers()) {
            if (ld.attn_q_norm.data || ld.attn_k_norm.data) has_qk_norm = true;
        }
        const std::string model_name = model.model_name().empty() ? model.arch() : model.model_name();
        const std::string kv_name = (opts.kv == "fp16") ? "fp16" : "bf16";

        FdGuard listener;
        uint16_t bound_port = 0;
        std::string ready_url;
        listener.fd = create_loopback_listener(opts.host, opts.port, bound_port, ready_url);

        {
            PipelineSession sess(model, specs, opts.ctx, kv_dtype, force_host_lm_head);
            try {
                sess.open();
            } catch (...) {
                (void)sess.teardown();
                quarantined = quarantined || sess.quarantined() || reg0.any_quarantined() || reg1.any_quarantined();
                throw;
            }

            std::printf("model: %s arch=%s layers=%u ctx=%u lm_head_on_device=%d has_qk_norm=%d\n",
                        model_name.c_str(), model.arch().c_str(), model.n_layers(), opts.ctx,
                        sess.lm_head_on_device() ? 1 : 0, has_qk_norm ? 1 : 0);
            std::printf("SERVE_READY %s\n", ready_url.c_str());
            std::fflush(stdout);

            std::mutex infer_mu;
            uint64_t chat_seq = 0;
            bool fatal_request_failure = false;

            std::string split_json = "[";
            for (size_t i = 0; i < specs.size(); ++i) {
                if (i) split_json.push_back(',');
                split_json += std::to_string(specs[i].layer_end);
            }
            split_json.push_back(']');

            const std::string health_json =
                std::string("{\"status\":\"ok\",\"model\":") + json_escape(model_name) +
                ",\"arch\":" + json_escape(model.arch()) +
                ",\"n_layers\":" + std::to_string(model.n_layers()) +
                ",\"split\":" + split_json +
                ",\"lm_head_on_device\":" + jbool(sess.lm_head_on_device()) +
                ",\"has_qk_norm\":" + jbool(has_qk_norm) +
                ",\"kv_dtype\":" + json_escape(kv_name) + "}";
            const std::string models_json =
                std::string("{\"object\":\"list\",\"data\":[{\"id\":") + json_escape(model_name) +
                ",\"object\":\"model\",\"owned_by\":\"arcane-hybrid\"}]}";

            while (!g_stop_requested && !fatal_request_failure) {
#ifdef _WIN32
                WSAPOLLFD pfd{};
#else
                struct pollfd pfd{};
#endif
                pfd.fd = listener.fd;
                pfd.events = POLLIN;
                const int pr = sock_poll(&pfd, 1, 200);
                if (pr < 0) {
                    if (sock_is_eintr(sock_last_err())) continue;
                    break;
                }
                if (pr == 0 || !(pfd.revents & POLLIN)) continue;

                FdGuard client(::accept(listener.fd, nullptr, nullptr));
                if (client.fd == kInvalidSock) {
                    const int e = sock_last_err();
                    if (sock_is_eintr(e) || sock_is_again(e)) continue;
                    if (g_stop_requested) break;
                    continue;
                }
                if (sock_set_timeout_s(client.fd, SO_RCVTIMEO, 30) != 0 ||
                    sock_set_timeout_s(client.fd, SO_SNDTIMEO, 30) != 0) {
                    continue;  // FdGuard closes the client fd cleanly
                }
                sock_set_int_opt(client.fd, IPPROTO_TCP, TCP_NODELAY, 1);

                bool headers_committed = false;
                bool client_disconnected = false;
                HttpRequest req;
                const HttpReadResult rr = read_http_request(client.fd, req);
                if (rr == HttpReadResult::Closed) continue;
                if (rr == HttpReadResult::TooLarge) {
                    (void)send_all(client.fd, http_json_response(413, error_json("request body exceeds 1 MiB limit")));
                    continue;
                }
                if (rr == HttpReadResult::BadRequest) {
                    (void)send_all(client.fd, http_json_response(400, error_json("malformed HTTP request")));
                    continue;
                }

                if (req.path == "/health" || req.path == "/v1/models") {
                    if (req.method != "GET") {
                        headers_committed = true;
                        (void)send_all(client.fd, http_json_response(405, error_json("method not allowed"),
                                                                   "Allow: GET\r\n"));
                    } else if (req.path == "/health") {
                        headers_committed = true;
                        (void)send_all(client.fd, http_json_response(sess.session_usable() ? 200 : 503,
                                                                   health_json));
                    } else {
                        headers_committed = true;
                        (void)send_all(client.fd, http_json_response(200, models_json));
                    }
                    continue;
                }
                if (req.path != "/v1/chat/completions") {
                    (void)send_all(client.fd, http_json_response(404, error_json("unknown route")));
                    continue;
                }
                if (req.method != "POST") {
                    (void)send_all(client.fd, http_json_response(405, error_json("method not allowed"),
                                                               "Allow: POST\r\n"));
                    continue;
                }

                // Parse & validate JSON body -> 400 on invalid input.
                std::vector<std::pair<std::string, std::string>> msgs;
                uint32_t req_max_tokens = 64;
                bool do_stream = false;
                try {
                    JsonVal root = StrictJsonParser(req.body).parse();
                    if (root.type != JsonVal::Obj) throw std::runtime_error("body must be a JSON object");
                    const JsonVal* jm = root.find("messages");
                    if (!jm || jm->type != JsonVal::Arr || jm->arr.empty())
                        throw std::runtime_error("messages must be a non-empty array");
                    for (const JsonVal& m : jm->arr) {
                        if (m.type != JsonVal::Obj) throw std::runtime_error("each message must be an object");
                        const JsonVal* role = m.find("role");
                        const JsonVal* content = m.find("content");
                        if (!role || role->type != JsonVal::Str || !content || content->type != JsonVal::Str)
                            throw std::runtime_error("message requires string role and content");
                        if (role->s != "system" && role->s != "user" && role->s != "assistant")
                            throw std::runtime_error("unsupported role: " + role->s);
                        msgs.emplace_back(role->s, content->s);
                    }
                    if (const JsonVal* mt = root.find("max_tokens")) {
                        if (mt->type != JsonVal::Num || !mt->is_exact_int || mt->int_val < 1 ||
                            mt->int_val > 1000000000LL)
                            throw std::runtime_error("max_tokens must be an exact integer >= 1");
                        req_max_tokens = static_cast<uint32_t>(mt->int_val);
                    }
                    if (const JsonVal* st = root.find("stream")) {
                        if (st->type != JsonVal::Bool) throw std::runtime_error("stream must be a boolean");
                        do_stream = st->b;
                    }
                } catch (const std::exception& e) {
                    (void)send_all(client.fd, http_json_response(400, error_json(e.what())));
                    continue;
                }

                std::vector<int32_t> prompt_ids;
                try {
                    const std::string formatted = model.format_chatml_messages(msgs);
                    prompt_ids = model.encode(formatted, false);
                } catch (const std::exception& e) {
                    (void)send_all(client.fd, http_json_response(400, error_json(e.what())));
                    continue;
                }
                const size_t plen = prompt_ids.size();
                if (plen == 0 || plen >= opts.ctx) {
                    (void)send_all(client.fd, http_json_response(
                        400, error_json(plen == 0 ? "prompt encoded to zero tokens"
                                                  : "prompt_tokens >= ctx")));
                    continue;
                }
                const uint32_t eff_max_tokens = std::min<uint32_t>(req_max_tokens,
                    static_cast<uint32_t>(opts.ctx - plen));

                ++chat_seq;
                const std::string req_id = "chatcmpl-hybrid-" + std::to_string(chat_seq);
                const long long created = static_cast<long long>(std::time(nullptr));

                try {
                    std::function<bool()> cancel_fn = [&]() -> bool {
                        if (client_disconnected || g_stop_requested) return true;
                        if (client_disconnected_now(client.fd)) {
                            client_disconnected = true;
                            return true;
                        }
                        return false;
                    };
                    if (!do_stream) {
                        GenResult g;
                        {
                            std::lock_guard<std::mutex> lk(infer_mu);
                            g = run_generation(model, sess, prompt_ids, eff_max_tokens,
                                               opts.ctx, opts.ignore_eos, false, nullptr, &cancel_fn);
                        }
                        if (!sess.session_usable() || sess.quarantined())
                            throw std::runtime_error("inference session is not usable");
                        if (g_stop_requested) break;
                        if (client_disconnected) continue;
                        const bool stopped_on_eos = model.has_eos() && !opts.ignore_eos &&
                            !g.tokens.empty() && static_cast<uint32_t>(g.tokens.back()) == model.eos_id();
                        const std::string finish_reason = stopped_on_eos ? "stop" : "length";
                        const std::string content = model.decode(g.tokens, true);
                        const double dec_med = median_of(g.decode_tok_ms);
                        const double tok_s = (std::isfinite(dec_med) && dec_med > 0.0) ? (1000.0 / dec_med) : 0.0;
                        std::ostringstream os;
                        os.imbue(std::locale::classic());
                        os << "{\"id\":" << json_escape(req_id)
                           << ",\"object\":\"chat.completion\",\"created\":" << created
                           << ",\"model\":" << json_escape(model_name)
                           << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
                           << json_escape(content) << "},\"finish_reason\":" << json_escape(finish_reason) << "}]"
                           << ",\"usage\":{\"prompt_tokens\":" << plen
                           << ",\"completion_tokens\":" << g.tokens.size()
                           << ",\"total_tokens\":" << (plen + g.tokens.size()) << "}"
                           << ",\"timings\":{\"prefill_ms\":" << jnum(g.prefill_ms)
                           << ",\"decode_ms_per_tok_median\":" << jnum(dec_med)
                           << ",\"decode_tok_s\":" << jnum(tok_s)
                           << ",\"lm_head_ms_median\":" << jnum(median_of(g.lm_head_ms))
                           << ",\"lm_head_on_device\":" << jbool(sess.lm_head_on_device()) << "}}";
                        headers_committed = true;
                        (void)send_all(client.fd, http_json_response(200, os.str()));
                    } else {
                        // Real-time SSE with lazy header send so pre-prefill failures can still return HTTP 500.
                        bool send_ok = true;
                        bool first_chunk = true;
                        std::string utf8_buf;
                        std::string sse_buf;

                        auto flush_piece = [&](const std::string& piece, bool force_all) {
                            utf8_buf += piece;
                            const size_t n = force_all ? utf8_buf.size() : complete_utf8_prefix_len(utf8_buf);
                            if (n == 0) return;
                            const std::string text = utf8_buf.substr(0, n);
                            utf8_buf.erase(0, n);
                            std::string chunk = std::string("{\"id\":") + json_escape(req_id) +
                                ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                ",\"model\":" + json_escape(model_name) +
                                ",\"choices\":[{\"index\":0,\"delta\":{";
                            if (first_chunk) chunk += "\"role\":\"assistant\",";
                            chunk += "\"content\":" + json_escape(text) +
                                "},\"finish_reason\":null}]}";
                            sse_buf += "data: " + chunk + "\n\n";
                            first_chunk = false;
                            if (headers_committed && send_ok) {
                                send_ok = send_all(client.fd, sse_buf);
                                sse_buf.clear();
                                if (!send_ok) client_disconnected = true;
                            }
                        };

                        std::function<bool(int32_t)> on_tok = [&](int32_t tok) -> bool {
                            if (!send_ok || client_disconnected || g_stop_requested) return false;
                            if (model.has_eos() && static_cast<uint32_t>(tok) == model.eos_id()) return true;
                            const std::string piece = model.decode({tok}, true);
                            if (piece.empty()) return true;
                            if (!headers_committed) {
                                std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                                    "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
                                hdr += sse_buf;
                                sse_buf.clear();
                                headers_committed = true;
                                send_ok = send_all(client.fd, hdr);
                                if (!send_ok) {
                                    client_disconnected = true;
                                    return false;
                                }
                                // Send current decoded piece below as its own chunk.
                                utf8_buf += piece;
                                flush_piece("", false);
                            } else {
                                flush_piece(piece, false);
                            }
                            return send_ok && !client_disconnected;
                        };

                        GenResult g;
                        bool gen_failed = false;
                        std::string gen_err;
                        try {
                            std::lock_guard<std::mutex> lk(infer_mu);
                            g = run_generation(model, sess, prompt_ids, eff_max_tokens,
                                               opts.ctx, opts.ignore_eos, false, &on_tok, &cancel_fn);
                        } catch (const std::exception& e) {
                            gen_failed = true;
                            gen_err = e.what();
                        } catch (...) {
                            gen_failed = true;
                            gen_err = "inference failed";
                        }
                        if (!sess.session_usable() || sess.quarantined()) {
                            fatal_request_failure = true;
                            if (!headers_committed) {
                                headers_committed = true;
                                (void)send_all(client.fd, http_json_response(
                                    500, error_json(gen_err.empty() ? "inference session is not usable" : gen_err)));
                            }
                            break;
                        }
                        if (g_stop_requested) break;
                        if (client_disconnected) continue;
                        if (gen_failed) {
                            if (!headers_committed) {
                                headers_committed = true;
                                (void)send_all(client.fd, http_json_response(500, error_json(gen_err)));
                            } else {
                                const std::string sse_err =
                                    std::string("data: {\"error\":{\"message\":") +
                                    json_escape(gen_err) + "}}\n\n";
                                (void)send_all(client.fd, sse_err);
                            }
                            continue;
                        }
                        flush_piece("", true);
                        if (client_disconnected || !send_ok) continue;
                        const bool stopped_on_eos = model.has_eos() && !opts.ignore_eos &&
                            !g.tokens.empty() && static_cast<uint32_t>(g.tokens.back()) == model.eos_id();
                        const std::string finish_reason = stopped_on_eos ? "stop" : "length";
                        std::string tail;
                        if (!headers_committed) {
                            tail = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                                "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
                            tail += sse_buf;
                            headers_committed = true;
                        } else if (send_ok) {
                            tail = sse_buf;
                        }
                        sse_buf.clear();
                        std::string fin = std::string("{\"id\":") + json_escape(req_id) +
                            ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":" + json_escape(model_name) +
                            ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" +
                            json_escape(finish_reason) + "}]}";
                        tail += "data: " + fin + "\n\ndata: [DONE]\n\n";
                        if (!send_all(client.fd, tail)) client_disconnected = true;
                    }
                    if (fatal_request_failure) break;
                } catch (const std::exception& e) {
                    if (!sess.session_usable() || sess.quarantined()) fatal_request_failure = true;
                    if (!headers_committed) {
                        headers_committed = true;
                        (void)send_all(client.fd, http_json_response(500, error_json(e.what())));
                    } else if (do_stream && !client_disconnected) {
                        const std::string sse_err =
                            std::string("data: {\"error\":{\"message\":") +
                            json_escape(e.what()) + "}}\n\n";
                        (void)send_all(client.fd, sse_err);
                    }
                    if (fatal_request_failure || g_stop_requested) break;
                }
            }

            const bool clean_teardown = sess.teardown() && !sess.quarantined();
            quarantined = quarantined || sess.quarantined() || reg0.any_quarantined() || reg1.any_quarantined();
            exit_code = (!clean_teardown || quarantined || fatal_request_failure) ? 1 : 0;
            std::printf("serve exit: quarantined=%d teardown_ok=%d\n",
                        quarantined ? 1 : 0, clean_teardown ? 1 : 0);
            std::fflush(stdout);
        }

        devs1.clear();
        devs0.clear();
        specs.clear();
        reg1.unload_all();
        reg0.unload_all();
        if (!quarantined) {
            const bool unloaded = check_module_unloaded(plugin_paths);
            std::printf("unloaded=%d\n", unloaded ? 1 : 0);
            std::fflush(stdout);
            if (!unloaded) exit_code = 1;
        }
        return exit_code;
    } catch (const std::exception& e) {
        quarantined = quarantined || reg0.any_quarantined() || reg1.any_quarantined();
        std::fprintf(stderr, "arcane_hybrid_run --serve error (quarantined=%d): %s\n",
                     quarantined ? 1 : 0, e.what());
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    Report rep;
    std::vector<std::string> plugin_paths;
    std::string json_out_path;
    bool any_quarantined = false;
    bool main_teardown_ok = false;
    bool ref_teardown_ok = true;
    try {
        Options opts = parse_args(argc, argv);
        if (opts.help) {
            print_usage(argv[0]);
            return 0;
        }
        if (!is_loopback_host(opts.host))
            throw std::runtime_error("--host must be loopback (127.0.0.1, localhost, or ::1)");
        if (opts.kv != "bf16" && opts.kv != "fp16")
            throw std::runtime_error("--kv must be bf16 or fp16");
        if (opts.model.empty() || opts.plugin0.empty())
            throw std::runtime_error("--model and --plugin0 are required (use --help)");
        if (opts.ctx == 0 || (!opts.serve && opts.max_tokens == 0))
            throw std::runtime_error(opts.serve ? "--ctx must be >= 1"
                                               : "--max-tokens and --ctx must be >= 1");
        if (opts.has_split && opts.split_layers == 0 && opts.plugin1.empty())
            throw std::runtime_error("--split-layers 0 requires --plugin1");
        ArcDType kv_dtype = (opts.kv == "fp16") ? ARC_DT_FP16 : ARC_DT_BF16;
        if (opts.serve && opts.verify_single_stage)
            throw std::runtime_error("--serve cannot be combined with --verify-single-stage");
        if (opts.serve)
            return run_serve_mode(opts, kv_dtype);
        if (opts.ref_plugin.empty()) opts.ref_plugin = opts.plugin1;
        json_out_path = opts.json_out;
        rep.kv_dtype = opts.kv;
        rep.ctx = opts.ctx;
        rep.max_tokens = opts.max_tokens;
        rep.chat = opts.chat;
        rep.ignore_eos = opts.ignore_eos;
        rep.prompt = opts.prompt;
        rep.verify_single_stage = opts.verify_single_stage;

        GgufHybridLoader model(opts.model);
        rep.arch = model.arch();
        rep.model_name = model.model_name();
        rep.tokenizer_model = model.tokenizer_model();
        rep.n_layers = model.n_layers();
        rep.hidden = model.hidden();
        rep.ffn_dim = model.ffn_dim();
        rep.q_dim = model.q_dim();
        rep.n_experts = model.n_experts();
        rep.top_k = model.top_k();
        rep.expert_ffn_dim = model.expert_ffn_dim();
        rep.n_heads = model.n_heads();
        rep.n_kv_heads = model.n_kv_heads();
        rep.head_dim = model.head_dim();
        rep.vocab_size = model.vocab_size();
        rep.rms_eps = model.rms_eps();
        rep.rope_theta = model.rope_theta();
        rep.rope_neox = model.rope_neox();
        for (const IkcRealLayerDesc& ld : model.layers()) {
            if (ld.attn_q_norm.data || ld.attn_k_norm.data) rep.has_qk_norm = true;
        }

        std::printf("model: %s arch=%s layers=%u hidden=%u ffn=%u q_dim=%u experts=%u top_k=%u exp_ffn=%u heads=%u/%u hd=%u vocab=%u\n",
                    rep.model_name.c_str(), rep.arch.c_str(), rep.n_layers, rep.hidden, rep.ffn_dim,
                    rep.q_dim, rep.n_experts, rep.top_k, rep.expert_ffn_dim,
                    rep.n_heads, rep.n_kv_heads, rep.head_dim, rep.vocab_size);
        std::printf("tokenizer=%s rope_theta=%g rms_eps=%g rope_neox=%d has_qk_norm=%d bos=%u eos=%u add_bos=%d\n",
                    rep.tokenizer_model.c_str(), static_cast<double>(rep.rope_theta),
                    static_cast<double>(rep.rms_eps), rep.rope_neox ? 1 : 0, rep.has_qk_norm ? 1 : 0,
                    model.bos_id(), model.eos_id(), model.add_bos() ? 1 : 0);

        const std::string text_in = opts.chat ? model.format_chatml(opts.prompt) : opts.prompt;
        rep.formatted_prompt = text_in;
        std::vector<int32_t> prompt_ids = model.encode(text_in, false);
        rep.prompt_token_ids = prompt_ids;
        if (prompt_ids.empty()) throw std::runtime_error("prompt encoded to 0 tokens");
        if (uint64_t{prompt_ids.size()} + opts.max_tokens > opts.ctx) {
            throw std::runtime_error("prompt_tokens (" + std::to_string(prompt_ids.size()) +
                                     ") + max_tokens (" + std::to_string(opts.max_tokens) +
                                     ") exceeds ctx (" + std::to_string(opts.ctx) + ")");
        }
        std::printf("prompt tokens: %zu\n", prompt_ids.size());

        GenResult hyb_gen;

        // ---------------- Main hybrid pipeline ----------------
        {
            PluginRegistry reg0, reg1;
            struct RegQuarGuard {
                const PluginRegistry& a;
                const PluginRegistry& b;
                bool& out;
                ~RegQuarGuard() { out = out || a.any_quarantined() || b.any_quarantined(); }
            } reg_guard{reg0, reg1, any_quarantined};
            std::string err;
            if (!reg0.load_plugin(opts.plugin0, err))
                throw std::runtime_error("load --plugin0 failed: " + err);
            plugin_paths.push_back(opts.plugin0);
            std::vector<arcane::hybrid::EnumeratedDevice> devs0 = reg0.probe_devices(&err);
            if (devs0.empty() || !err.empty())
                throw std::runtime_error("probe --plugin0 devices failed: " + err);
            if (opts.device0 >= devs0.size())
                throw std::runtime_error("--device0 index out of range (" + std::to_string(opts.device0) +
                                         " >= " + std::to_string(devs0.size()) + ")");

            std::vector<arcane::hybrid::EnumeratedDevice> devs1;
            if (!opts.plugin1.empty()) {
                if (!reg1.load_plugin(opts.plugin1, err))
                    throw std::runtime_error("load --plugin1 failed: " + err);
                plugin_paths.push_back(opts.plugin1);
                devs1 = reg1.probe_devices(&err);
                if (devs1.empty() || !err.empty())
                    throw std::runtime_error("probe --plugin1 devices failed: " + err);
                if (opts.device1 >= devs1.size())
                    throw std::runtime_error("--device1 index out of range (" + std::to_string(opts.device1) +
                                             " >= " + std::to_string(devs1.size()) + ")");
            }

            const auto& dev0 = devs0[opts.device0];
            const auto* dev1 = devs1.empty() ? nullptr : &devs1[opts.device1];
            std::printf("plugin0 device[%u]: idx=%u name=\"%s\" vendor=%u\n",
                        opts.device0, dev0.device_index,
                        dev0.info.name ? dev0.info.name : "", static_cast<unsigned>(dev0.vendor));
            if (dev1) {
                std::printf("plugin1 device[%u]: idx=%u name=\"%s\" vendor=%u\n",
                            opts.device1, dev1->device_index,
                            dev1->info.name ? dev1->info.name : "", static_cast<unsigned>(dev1->vendor));
            }

            std::vector<arcane::hybrid::DeviceProfile> dev_profiles;
            dev_profiles.push_back(dev0.to_device_profile());
            if (dev1) dev_profiles.push_back(dev1->to_device_profile());

            bool cap0 = false, cap1 = false;
            if (!opts.host_lm_head) {
                cap0 = probe_device_lm_head_cap(reg0.table(0), dev0.device_index,
                                                dev0.library, &any_quarantined);
                if (dev1) {
                    cap1 = probe_device_lm_head_cap(reg1.table(0), dev1->device_index,
                                                    dev1->library, &any_quarantined);
                }
            }
            auto final_cap_for_specs = [&](const std::vector<StageSpec>& sp) {
                if (sp.empty() || opts.host_lm_head) return false;
                return (sp.back().backend_label == "plugin1") ? cap1 : cap0;
            };
            bool profile_lm_head = !opts.host_lm_head && (!dev1 ? cap0 : (cap0 || cap1));
            bool forced_host_fallback = false;
            std::vector<StageSpec> specs;
            PlanResult plan;
            try {
                plan = plan_pipeline_stages(
                    opts, model.n_layers(), model.build_model_profile(opts.ctx, profile_lm_head), dev_profiles,
                    reg0.table(0), dev0.device_index, dev0.library,
                    reg1.table(0), dev1 ? dev1->device_index : 0u,
                    dev1 ? dev1->library : nullptr, dev1 != nullptr,
                    specs, rep.split_layers);
            } catch (const std::exception&) {
                if (!profile_lm_head) throw;
                profile_lm_head = false;
                forced_host_fallback = true;
                specs.clear();
                plan = plan_pipeline_stages(
                    opts, model.n_layers(), model.build_model_profile(opts.ctx, false), dev_profiles,
                    reg0.table(0), dev0.device_index, dev0.library,
                    reg1.table(0), dev1 ? dev1->device_index : 0u,
                    dev1 ? dev1->library : nullptr, dev1 != nullptr,
                    specs, rep.split_layers);
            }
            bool actual_final_cap = final_cap_for_specs(specs);
            if (!forced_host_fallback && actual_final_cap != profile_lm_head) {
                profile_lm_head = actual_final_cap;
                specs.clear();
                plan = plan_pipeline_stages(
                    opts, model.n_layers(), model.build_model_profile(opts.ctx, profile_lm_head), dev_profiles,
                    reg0.table(0), dev0.device_index, dev0.library,
                    reg1.table(0), dev1 ? dev1->device_index : 0u,
                    dev1 ? dev1->library : nullptr, dev1 != nullptr,
                    specs, rep.split_layers);
                actual_final_cap = final_cap_for_specs(specs);
                if (actual_final_cap != profile_lm_head) {
                    profile_lm_head = false;
                    specs.clear();
                    plan = plan_pipeline_stages(
                        opts, model.n_layers(), model.build_model_profile(opts.ctx, false), dev_profiles,
                        reg0.table(0), dev0.device_index, dev0.library,
                        reg1.table(0), dev1 ? dev1->device_index : 0u,
                        dev1 ? dev1->library : nullptr, dev1 != nullptr,
                        specs, rep.split_layers);
                }
            }
            const bool force_host_lm_head = opts.host_lm_head || !profile_lm_head;
            rep.planner_ok = plan.ok;
            rep.planner_stages = plan.stages.size();
            rep.planner_est_decode_ms = plan.estimated_decode_ms_per_tok;
            rep.planner_est_transport_ms = plan.estimated_transport_ms_per_tok;

            rep.two_stage = (specs.size() >= 2);
            for (const auto& s : specs) {
                rep.stage_ranges.emplace_back(s.layer_begin, s.layer_end);
                rep.stage_backends.push_back(s.backend_label);
            }

            try {
                {
                    PipelineSession sess(model, specs, opts.ctx, kv_dtype, force_host_lm_head);
                    try {
                        sess.open();
                        rep.lm_head_on_device = sess.lm_head_on_device();
                        hyb_gen = run_generation(model, sess, prompt_ids, opts.max_tokens,
                                                 opts.ctx, opts.ignore_eos,
                                                 opts.verify_single_stage);
                    } catch (...) {
                        main_teardown_ok = sess.teardown() && !sess.quarantined();
                        any_quarantined = any_quarantined || sess.quarantined();
                        throw;
                    }
                    main_teardown_ok = sess.teardown() && !sess.quarantined();
                    any_quarantined = any_quarantined || sess.quarantined();
                }
                rep.prefill_ms = hyb_gen.prefill_ms;
                rep.prefill_stage0_ms = hyb_gen.prefill_stage0_ms;
                rep.prefill_boundary_ms = hyb_gen.prefill_boundary_ms;
                rep.prefill_stage1_ms = hyb_gen.prefill_stage1_ms;
                rep.decode_ms_per_tok_median = median_of(hyb_gen.decode_tok_ms);
                rep.stage0_gpu_ms_median = median_of(hyb_gen.s0_ms);
                rep.boundary_ring_ms_median = median_of(hyb_gen.ring_ms);
                rep.stage1_cpu_ms_median = median_of(hyb_gen.s1_ms);
                rep.lm_head_ms_median = median_of(hyb_gen.lm_head_ms);
                rep.generated_ids = hyb_gen.tokens;
                rep.generated_text = model.decode(rep.generated_ids, true);
            } catch (...) {
                devs1.clear();
                devs0.clear();
                reg1.unload_all();
                reg0.unload_all();
                throw;
            }

            // Explicitly drop device/library references and unload all plugins in this scope.
            devs1.clear();
            devs0.clear();
            reg1.unload_all();
            reg0.unload_all();
        }

        // ---------------- Optional fresh single-stage reference ----------------
        bool verify_ok = true;
        if (opts.verify_single_stage) {
            if (any_quarantined)
                throw std::runtime_error("main session teardown quarantined; refusing to run reference verification");
            if (opts.ref_plugin.empty())
                throw std::runtime_error("--verify-single-stage requires --ref-plugin or --plugin1");
            try {
                PluginRegistry reg_ref;
                struct RefRegQuarGuard {
                    const PluginRegistry& r;
                    bool& out;
                    ~RefRegQuarGuard() { out = out || r.any_quarantined(); }
                } ref_guard{reg_ref, any_quarantined};
                std::string rerr;
                if (!reg_ref.load_plugin(opts.ref_plugin, rerr))
                    throw std::runtime_error("load --ref-plugin failed: " + rerr);
                plugin_paths.push_back(opts.ref_plugin);
                std::vector<arcane::hybrid::EnumeratedDevice> rdevs = reg_ref.probe_devices(&rerr);
                if (rdevs.empty() || !rerr.empty())
                    throw std::runtime_error("probe --ref-plugin failed: " + rerr);

                StageSpec rs;
                rs.vt = reg_ref.table(0);
                rs.device_index = rdevs[0].device_index;
                rs.layer_begin = 0;
                rs.layer_end = model.n_layers();
                rs.backend_label = "ref_plugin";
                rs.library = rdevs[0].library;

                GenResult rg;
                {
                    PipelineSession rsess(model, {rs}, opts.ctx, kv_dtype, opts.host_lm_head);
                    try {
                        rsess.open();
                        rg = run_generation(model, rsess, prompt_ids, opts.max_tokens,
                                            opts.ctx, opts.ignore_eos, true);
                    } catch (...) {
                        ref_teardown_ok = rsess.teardown() && !rsess.quarantined();
                        any_quarantined = any_quarantined || rsess.quarantined();
                        throw;
                    }
                    ref_teardown_ok = rsess.teardown() && !rsess.quarantined();
                    any_quarantined = any_quarantined || rsess.quarantined();
                }
                rdevs.clear();
                reg_ref.unload_all();

                rep.ref_generated_ids = rg.tokens;
                rep.ref_generated_text = model.decode(rep.ref_generated_ids, true);
                rep.total_tokens = rep.generated_ids.size();
                rep.ref_total_tokens = rg.tokens.size();
                uint64_t matched = 0;
                const size_t common = std::min(rep.generated_ids.size(), rg.tokens.size());
                for (size_t i = 0; i < common; ++i)
                    if (rep.generated_ids[i] == rg.tokens[i]) ++matched;
                rep.matched_tokens = matched;
                rep.exact_token_match = (rep.generated_ids == rg.tokens);

                rep.rel_L2 = rel_l2(hyb_gen.prefill_last_hidden, rg.prefill_last_hidden);
                rep.max_abs = max_abs_diff(hyb_gen.prefill_last_hidden, rg.prefill_last_hidden);
                double max_rl2 = rep.rel_L2;
                const size_t hc = std::min(hyb_gen.step_hiddens.size(), rg.step_hiddens.size());
                for (size_t k = 0; k < hc; ++k) {
                    const double r = rel_l2(hyb_gen.step_hiddens[k], rg.step_hiddens[k]);
                    if (!std::isfinite(r)) { max_rl2 = r; break; }
                    if (r > max_rl2) max_rl2 = r;
                }
                rep.max_rel_L2 = max_rl2;
                if (!std::isfinite(rep.rel_L2) || !std::isfinite(rep.max_abs) ||
                    !std::isfinite(rep.max_rel_L2))
                    throw std::runtime_error("nonfinite verification metric: rel_L2/max_abs/max_rel_L2");

                if (rep.lm_head_on_device) {
                    const size_t nh = std::min(hyb_gen.step_hiddens.size(), hyb_gen.tokens.size());
                    for (size_t k = 0; k < nh; ++k) {
                        uint32_t host_id = 0;
                        float host_logit = 0.0f;
                        std::string herr;
                        if (!model.lm_head_argmax(hyb_gen.step_hiddens[k].data(), host_id,
                                                  host_logit, nullptr, &herr))
                            throw std::runtime_error("host lm_head_argmax failed: " + herr);
                        ++rep.lm_head_host_total;
                        if (static_cast<int32_t>(host_id) == hyb_gen.tokens[k]) {
                            ++rep.lm_head_host_matches;
                        } else {
                            std::fprintf(stderr,
                                         "lm_head_v1 vs host argmax mismatch at pos %zu: on_device=%d host=%u (host_logit=%g)\n",
                                         k, hyb_gen.tokens[k], host_id,
                                         static_cast<double>(host_logit));
                        }
                    }
                }
            } catch (const std::exception& e) {
                verify_ok = false;
                rep.error = std::string("verify_single_stage error: ") + e.what();
            }
        }

        rep.quarantined = any_quarantined;
        rep.unloaded = !rep.quarantined && check_module_unloaded(plugin_paths);
        rep.teardown_ok = !rep.quarantined && main_teardown_ok && ref_teardown_ok;
        const bool lm_host_ok = !rep.lm_head_on_device ||
            (rep.lm_head_host_total > 0 && rep.lm_head_host_matches == rep.lm_head_host_total);
        if (opts.verify_single_stage) {
            if (!lm_host_ok && rep.error.empty())
                rep.error = "lm_head_v1 vs host argmax mismatch";
            rep.pass = verify_ok && rep.exact_token_match && lm_host_ok && rep.unloaded &&
                       rep.teardown_ok && rep.finite_metrics();
        } else {
            rep.pass = rep.unloaded && rep.teardown_ok && rep.finite_metrics();
        }
    } catch (const std::exception& e) {
        rep.error = e.what();
        rep.pass = false;
        rep.quarantined = any_quarantined;
        rep.teardown_ok = false;
        rep.unloaded = !rep.quarantined && check_module_unloaded(plugin_paths);
    }

    if (!rep.finite_metrics()) {
        rep.pass = false;
        if (rep.error.empty()) rep.error = "nonfinite metric in report";
    }

    const std::string js = rep.json(0);
    if (!rep.error.empty())
        std::fprintf(stderr, "arcane_hybrid_run error: %s\n", rep.error.c_str());
    std::printf("generated text: %s\n", rep.generated_text.c_str());
    if (rep.verify_single_stage)
        std::printf("verify single-stage: matched=%llu/%llu exact=%d rel_L2=%g max_abs=%g max_rel_L2=%g lm_head_host=%llu/%llu\n",
                    static_cast<unsigned long long>(rep.matched_tokens),
                    static_cast<unsigned long long>(rep.total_tokens),
                    rep.exact_token_match ? 1 : 0, rep.rel_L2, rep.max_abs, rep.max_rel_L2,
                    static_cast<unsigned long long>(rep.lm_head_host_matches),
                    static_cast<unsigned long long>(rep.lm_head_host_total));
    const double decode_tok_s = (std::isfinite(rep.decode_ms_per_tok_median) && rep.decode_ms_per_tok_median > 0.0)
                                    ? (1000.0 / rep.decode_ms_per_tok_median) : 0.0;
    std::printf("decode_ms_per_tok_median=%.6f decode_tok_s=%.6f has_qk_norm=%d lm_head_on_device=%d\n",
                rep.decode_ms_per_tok_median, decode_tok_s, rep.has_qk_norm ? 1 : 0,
                rep.lm_head_on_device ? 1 : 0);
    std::printf("unloaded=%d teardown_ok=%d pass=%d\n",
                rep.unloaded ? 1 : 0, rep.teardown_ok ? 1 : 0, rep.pass ? 1 : 0);
    std::printf("%s\n", js.c_str());
    std::fflush(stdout);

    if (!json_out_path.empty()) {
        try {
            std::ofstream f(json_out_path, std::ios::out | std::ios::trunc | std::ios::binary);
            if (!f) throw std::runtime_error("cannot open json-out for write");
            f << js << "\n";
            f.close();
            if (!f) throw std::runtime_error("write failed for json-out");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "json-out error: %s\n", e.what());
            return 2;
        }
    }
    return rep.pass ? 0 : 1;
}
