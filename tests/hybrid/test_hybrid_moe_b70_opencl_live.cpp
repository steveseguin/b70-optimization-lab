#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

#include "arcane_backend_abi.h"
#include "ikc_moe_common.h"
#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "ikc_transformer_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #expr); } while (false)

constexpr uint32_t kHidden = 256;
constexpr uint32_t kExpertFfn = 256;
constexpr uint32_t kNExperts = 8;
constexpr uint32_t kTopK = 2;
constexpr uint32_t kLayers = 6;
constexpr uint32_t kStage0End = 4;
constexpr uint32_t kHeadDim = 64;
constexpr uint32_t kNHeads = kHidden / kHeadDim;   // 4
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kKvDim = kKvHeads * kHeadDim;   // 128
constexpr uint32_t kSlots = 2;
constexpr uint32_t kKvTokens = 16;
constexpr uint32_t kMaxRows = 8;
constexpr uint32_t kModelFamily = 0x4D4F4553u;     // 'MOES'
constexpr double kTfRelTol = 1e-3, kTfAbsTol = 1e-2;
constexpr double kKvEquivRelTol = 1e-4, kKvEquivAbsTol = 1e-3;

using Matrix = std::vector<float>;
using SnapPair = std::array<std::vector<uint8_t>, 2>;

double fin(double x) { return std::isfinite(x) ? x : 0.0; }

std::string json_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    static const char hex[] = "0123456789abcdef";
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
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// Direct dlopen wrapper (permits identical CPU .so in both slots for CPU-only checks).
struct PluginLib {
    void* handle = nullptr;
    const ArcBackendV1* vt = nullptr;
    std::string path;
    bool quarantined = false;

    ~PluginLib() { close(); }

    void quarantine() { quarantined = true; }

    void open_lib(const char* p) {
        path = p;
        handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
        dlerror();
        void* sym = dlsym(handle, ARCANE_BACKEND_GET_TABLE_SYMBOL);
        const char* serr = dlerror();
        if (serr || !sym) {
            throw std::runtime_error(std::string("missing arcane_backend_get_v1 in ") + p +
                                     ": " + (serr ? serr : "symbol lookup failed"));
        }
        auto fn = reinterpret_cast<arcane_backend_get_table_fn>(sym);
        vt = fn(ARCANE_BACKEND_ABI_V1);
        if (!arcane_backend_validate_table(vt, ARCANE_BACKEND_ABI_V1))
            throw std::runtime_error("invalid ArcBackendV1 table in " + path);
    }

    bool close() {
        if (quarantined) return false;
        bool ok = true;
        if (handle) {
            void* h = std::exchange(handle, nullptr);
            vt = nullptr;
            if (dlclose(h) != 0) ok = false;
        }
        return ok;
    }
};

// Independent IEEE-754 binary16 -> double conversion. Never calls ikc_* helpers.
double fp16_bits_to_double_indep(uint16_t h) {
    const bool neg = (h & 0x8000u) != 0;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    double v = 0.0;
    if (e == 0u) {
        v = std::ldexp(double(m), -24);
    } else if (e == 31u) {
        v = m ? std::numeric_limits<double>::quiet_NaN()
              : std::numeric_limits<double>::infinity();
    } else {
        v = std::ldexp(1.0 + double(m) / 1024.0, int(e) - 15);
    }
    return neg ? -v : v;
}

void ggml_q6k_decode_block_indep(const uint8_t* blk210, double out[256]) {
    CHECK(blk210 && out);
    const uint16_t d_bits = uint16_t(blk210[208]) | (uint16_t(uint16_t(blk210[209]) << 8));
    const double d = fp16_bits_to_double_indep(d_bits);
    const uint8_t* ql = blk210;
    const uint8_t* qh = blk210 + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk210 + 192);
    for (uint32_t n = 0; n < 2u; ++n) {
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t is = l >> 4;
            const uint8_t q1 = uint8_t((ql[64u * n + l] & 0xFu) |
                                       (((qh[32u * n + l] >> 0) & 3u) << 4));
            const uint8_t q2 = uint8_t((ql[64u * n + l + 32u] & 0xFu) |
                                       (((qh[32u * n + l] >> 2) & 3u) << 4));
            const uint8_t q3 = uint8_t((ql[64u * n + l] >> 4) |
                                       (((qh[32u * n + l] >> 4) & 3u) << 4));
            const uint8_t q4 = uint8_t((ql[64u * n + l + 32u] >> 4) |
                                       (((qh[32u * n + l] >> 6) & 3u) << 4));
            out[n * 128u + l +  0u] = d * double(scales[n * 8u + is + 0u]) * double(int(q1) - 32);
            out[n * 128u + l + 32u] = d * double(scales[n * 8u + is + 2u]) * double(int(q2) - 32);
            out[n * 128u + l + 64u] = d * double(scales[n * 8u + is + 4u]) * double(int(q3) - 32);
            out[n * 128u + l + 96u] = d * double(scales[n * 8u + is + 6u]) * double(int(q4) - 32);
        }
    }
}

void ggml_q4k_decode_block_indep(const uint8_t* blk144, double out[256]) {
    const double d = fp16_bits_to_double_indep(uint16_t(blk144[0]) | (uint16_t(uint16_t(blk144[1]) << 8)));
    const double dmin = fp16_bits_to_double_indep(uint16_t(blk144[2]) | (uint16_t(uint16_t(blk144[3]) << 8)));
    const uint8_t* sc = blk144 + 4;
    const uint8_t* qs = blk144 + 16;
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t s = 0, m = 0;
        if (g < 4u) {
            s = sc[g] & 63u;
            m = sc[g + 4u] & 63u;
        } else {
            s = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
            m = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
        }
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t q = (qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
            out[g * 32u + l] = (d * double(s)) * double(q) - (dmin * double(m));
        }
    }
}

IkcMoeManifest make_moe_manifest(uint32_t layout, uint32_t flags, uint32_t seed) {
    IkcMoeManifest m{};
    m.struct_size = sizeof(IkcMoeManifest);
    m.magic = IKC_MOE_MANIFEST_MAGIC;
    m.version = IKC_MOE_MANIFEST_VERSION;
    m.layout = layout;
    m.n_layers = kLayers;
    m.hidden = kHidden;
    m.expert_ffn = kExpertFfn;
    m.n_heads = kNHeads;
    m.n_kv_heads = kKvHeads;
    m.head_dim = kHeadDim;
    m.n_experts = kNExperts;
    m.top_k = kTopK;
    m.flags = flags;
    m.rms_eps = 1e-5f;
    m.rope_theta = 10000.0f;
    m.seed = seed;
    return m;
}

ArcStageDesc make_moe_desc(uint32_t lb, uint32_t le, ArcDType kv_dtype, const IkcMoeManifest* m) {
    ArcStageDesc d{};
    d.struct_size = sizeof(d);
    d.model_family = kModelFamily;
    d.layer_begin = lb;
    d.layer_end = le;
    d.hidden = m ? m->hidden : kHidden;
    d.max_rows = kMaxRows;
    d.kv_heads = m ? m->n_kv_heads : kKvHeads;
    d.head_dim = m ? m->head_dim : kHeadDim;
    d.slots = kSlots;
    d.kv_dtype = kv_dtype;
    d.wire_dtype = ARC_DT_FP32;
    d.kv_tokens = kKvTokens;
    d.weight_manifest = m;
    d.weight_manifest_bytes = m ? sizeof(*m) : 0;
    return d;
}

bool expect_pool_invalid(PluginLib& lib, ArcDevice dev, const ArcStageDesc& d) {
    const ArcBackendV1& v = *lib.vt;
    ArcKvPool pool = 0;
    const ArcStatus st = v.kv_pool_create(dev, &d, &pool);
    const bool ok = (st == ARC_INVALID && pool == 0);
    if (pool && v.kv_pool_destroy(pool) != ARC_OK) {
        lib.quarantine();
        return false;
    }
    return ok;
}

bool expect_stage_invalid(PluginLib& lib, ArcDevice dev, ArcKvPool pool,
                          const ArcStageDesc& sd) {
    const ArcBackendV1& v = *lib.vt;
    ArcStageOpen so{};
    so.struct_size = sizeof(so);
    so.kv_pool = pool;
    so.desc = &sd;
    ArcStage stage = 0;
    const ArcStatus st = v.stage_open(dev, &so, &stage);
    const bool ok = (st == ARC_INVALID && stage == 0);
    if (stage && v.stage_close(stage) != ARC_OK) {
        lib.quarantine();
        return false;
    }
    return ok;
}

bool check_moe_caps(PluginLib& lib) {
    const ArcBackendV1& v = *lib.vt;
    ArcDeviceInfo info{};
    info.struct_size = sizeof(info);
    if (v.device_info(0, &info) != ARC_OK || !(info.capability_flags & ARCANE_CAP_MOE_STAGE))
        return false;
    ArcDevice dev = 0;
    if (v.open(0, &dev) != ARC_OK || !dev) return false;
    uint64_t caps = 0;
    uint32_t cb = sizeof(caps);
    const ArcStatus st = v.query_capabilities(dev, "capability_flags", &caps, &cb);
    const bool ok = (st == ARC_OK && cb == sizeof(caps) && (caps & ARCANE_CAP_MOE_STAGE) != 0);
    if (v.close(dev) != ARC_OK) {
        lib.quarantine();
        return false;
    }
    return ok;
}

bool run_negative_checks(PluginLib& lib) {
    const ArcBackendV1& v = *lib.vt;
    bool ok = true;
    auto req = [&](bool cond) { if (!cond) ok = false; };
    ArcDevice dev = 0;
    req(v.open(0, &dev) == ARC_OK && dev != 0);
    if (!dev) return false;

    const IkcMoeManifest base_q4 = make_moe_manifest(IKC_MOE_LAYOUT_Q4_K, 0u, 0x1234ABCDu);
    const IkcMoeManifest base_q6 = make_moe_manifest(IKC_MOE_LAYOUT_Q6_K, IKC_MOE_FLAG_RENORM_TOPK, 0x1234ABCEu);

    // Positive controls for both layouts, BF16/Q4_K and FP16/Q6_K.
    {
        ArcStageDesc pd = make_moe_desc(0u, 2u, ARC_DT_BF16, &base_q4);
        ArcKvPool pool = 0;
        req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
        if (pool) {
            ArcStageOpen so{};
            so.struct_size = sizeof(so);
            so.kv_pool = pool;
            so.desc = &pd;
            ArcStage st = 0;
            req(v.stage_open(dev, &so, &st) == ARC_OK && st != 0);
            if (st && v.stage_close(st) != ARC_OK) {
                lib.quarantine();
                return false;
            }
            if (v.kv_pool_destroy(pool) != ARC_OK) {
                lib.quarantine();
                return false;
            }
        }
    }
    {
        ArcStageDesc pd = make_moe_desc(4u, 6u, ARC_DT_FP16, &base_q6);
        ArcKvPool pool = 0;
        req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
        if (pool && v.kv_pool_destroy(pool) != ARC_OK) {
            lib.quarantine();
            return false;
        }
    }

    // Create a valid MoE pool (Q4_K, BF16, [0,2)) reused for stage_open negative checks.
    ArcStageDesc good_pd = make_moe_desc(0u, 2u, ARC_DT_BF16, &base_q4);
    ArcKvPool good_pool = 0;
    req(v.kv_pool_create(dev, &good_pd, &good_pool) == ARC_OK && good_pool != 0);

    auto bad_field = [&](const IkcMoeManifest& m, uint32_t override_desc_hidden = 0,
                         ArcDType desc_kv = ARC_DT_BF16) {
        if (lib.quarantined) return;
        ArcStageDesc pd = make_moe_desc(0u, 2u, desc_kv, &m);
        if (override_desc_hidden) pd.hidden = override_desc_hidden;
        req(expect_pool_invalid(lib, dev, pd));
        if (lib.quarantined) return;
        if (good_pool) {
            ArcStageDesc sd = make_moe_desc(0u, 2u, desc_kv, &m);
            if (override_desc_hidden) sd.hidden = override_desc_hidden;
            req(expect_stage_invalid(lib, dev, good_pool, sd));
        }
    };

    { IkcMoeManifest m = base_q4; m.magic = 0xDEADBEEFu; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.version = 2u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.version = 0u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.struct_size = 16u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.struct_size = uint32_t(sizeof(m)) + 8u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.layout = 1u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.layout = 4u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.layout = 0u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.flags = 2u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.flags = 0x80000000u; bad_field(m); }
    for (uint32_t e : {0u, 1u, 65u}) {
        IkcMoeManifest m = base_q4; m.n_experts = e; bad_field(m);
    }
    for (uint32_t tk : {0u, 9u, base_q4.n_experts + 1u}) {
        IkcMoeManifest m = base_q4; m.top_k = tk; bad_field(m);
    }
    {   // top_k > E while top_k <= IKC_MOE_MAX_TOPK (E=4, top_k=5).
        IkcMoeManifest m = base_q4; m.n_experts = 4u; m.top_k = 5u; bad_field(m);
    }
    { IkcMoeManifest m = base_q4; m.n_layers = 1u; bad_field(m); }  // layer_end=2 > n_layers=1
    { IkcMoeManifest m = base_q4; m.expert_ffn = 384u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.expert_ffn = 130u; bad_field(m); }
    { IkcMoeManifest m = base_q4; m.expert_ffn = 0u; bad_field(m); }
    if (!lib.quarantined) {   // Unaligned hidden = 384 (multiple of 32 and head_dim, but not 256).
        IkcMoeManifest m = base_q4;
        m.hidden = 384u; m.n_heads = 6u;
        ArcStageDesc pd = make_moe_desc(0u, 2u, ARC_DT_BF16, &m);
        req(expect_pool_invalid(lib, dev, pd));
        if (!lib.quarantined && good_pool) req(expect_stage_invalid(lib, dev, good_pool, pd));
    }
    { IkcMoeManifest m = base_q4; m.hidden = 128u; m.n_heads = 2u; bad_field(m, 128u); }
    { IkcMoeManifest m = base_q4; m.hidden = 512u; bad_field(m); }  // manifest hidden != desc hidden
    {   // n_heads * head_dim != hidden and n_heads % n_kv_heads != 0.
        IkcMoeManifest m = base_q4; m.n_heads = 8u; bad_field(m);
        IkcMoeManifest m2 = base_q4; m2.n_kv_heads = 3u; bad_field(m2);
    }
    const ArcDType bad_kds[2] = {ARC_DT_FP32, 0u};
    for (ArcDType kd : bad_kds) {
        bad_field(base_q4, 0u, kd);
    }
    for (float val : {0.0f, -0.0f, -1e-5f, std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        IkcMoeManifest m = base_q4; m.rms_eps = val; bad_field(m);
        IkcMoeManifest t = base_q4; t.rope_theta = val; bad_field(t);
    }
    if (!lib.quarantined) {   // Wrong weight_manifest_bytes size.
        ArcStageDesc pd = make_moe_desc(0u, 2u, ARC_DT_BF16, &base_q4);
        pd.weight_manifest_bytes = sizeof(IkcMoeManifest) - 4u;
        req(expect_pool_invalid(lib, dev, pd));
        if (!lib.quarantined && good_pool) req(expect_stage_invalid(lib, dev, good_pool, pd));
        if (!lib.quarantined) {
            pd.weight_manifest_bytes = 16u;
            req(expect_pool_invalid(lib, dev, pd));
        }
    }

    // Pool/stage manifest mismatch: every stage manifest below is individually valid.
    if (!lib.quarantined && good_pool) {
        {
            IkcMoeManifest ms = base_q4; ms.seed = base_q4.seed ^ 1u;
            ArcStageDesc sd = make_moe_desc(0u, 2u, ARC_DT_BF16, &ms);
            req(expect_stage_invalid(lib, dev, good_pool, sd));
        }
        if (!lib.quarantined) {
            IkcMoeManifest ms = base_q4; ms.top_k = 3u;
            ArcStageDesc sd = make_moe_desc(0u, 2u, ARC_DT_BF16, &ms);
            req(expect_stage_invalid(lib, dev, good_pool, sd));
        }
        if (!lib.quarantined) {
            IkcMoeManifest ms = base_q4; ms.flags = IKC_MOE_FLAG_RENORM_TOPK;
            ArcStageDesc sd = make_moe_desc(0u, 2u, ARC_DT_BF16, &ms);
            req(expect_stage_invalid(lib, dev, good_pool, sd));
        }
        if (!lib.quarantined) {
            IkcMoeManifest ms = base_q4; ms.expert_ffn = 512u;
            ArcStageDesc sd = make_moe_desc(0u, 2u, ARC_DT_BF16, &ms);
            req(expect_stage_invalid(lib, dev, good_pool, sd));
        }
        if (!lib.quarantined) {   // Non-MoE (NULL manifest, mode 0) stage on an MoE pool.
            ArcStageDesc sd = make_moe_desc(0u, 2u, ARC_DT_BF16, nullptr);
            req(expect_stage_invalid(lib, dev, good_pool, sd));
        }
        if (!lib.quarantined && v.kv_pool_destroy(good_pool) != ARC_OK) {
            lib.quarantine();
            return false;
        }
    }

    if (lib.quarantined) return false;
    if (v.close(dev) != ARC_OK) {
        lib.quarantine();
        return false;
    }
    return ok;
}

// Independent FP64 oracle weights (Q4_K/Q6_K decoded into double via independent decoders).
struct MoeLayerRefWeights {
    std::vector<double> attn_norm, ffn_norm, router;  // router [E][H]
    std::vector<double> wq, wk, wv, wo;               // [n][k] row-major
    std::vector<std::vector<double>> wg, wu, wd;      // [E][expert_ffn][H] / [E][H][expert_ffn]
};

struct MoeRefWeights {
    IkcMoeManifest m{};
    uint32_t layer_begin = 0, n_local = 0, H = 0, ffn = 0, kv_dim = 0, E = 0;

    static std::vector<double> decode_qmat(uint32_t layout, uint32_t n_out, uint32_t k_cols,
                                           uint32_t gl, uint32_t role, uint32_t e, uint32_t seed) {
        uint64_t bytes64 = 0;
        CHECK(ikc_moe_mat_bytes(layout, n_out, k_cols, &bytes64));
        std::vector<uint8_t> raw(static_cast<size_t>(bytes64));
        CHECK(ikc_moe_fill_qmat(raw.data(), layout, n_out, k_cols, gl, role, e, seed) == 1);
        const size_t blk_bytes = layout == IKC_MOE_LAYOUT_Q4_K ? IKC_Q4_K_BLOCK_BYTES : IKC_Q6_K_BLOCK_BYTES;
        const size_t row_bytes = (size_t)(k_cols / 256u) * blk_bytes;
        std::vector<double> out(size_t(n_out) * k_cols, 0.0);
        double vals[256];
        for (uint32_t n = 0; n < n_out; ++n) {
            const uint8_t* row = raw.data() + size_t(n) * row_bytes;
            for (uint32_t k = 0; k < k_cols; ++k) {
                if (k % 256u == 0u) {
                    const uint8_t* blk = row + size_t(k / 256u) * blk_bytes;
                    if (layout == IKC_MOE_LAYOUT_Q4_K) ggml_q4k_decode_block_indep(blk, vals);
                    else ggml_q6k_decode_block_indep(blk, vals);
                }
                out[size_t(n) * k_cols + k] = vals[k % 256u];
            }
        }
        return out;
    }

    void init(const IkcMoeManifest& m_, uint32_t lb, uint32_t le) {
        m = m_;
        layer_begin = lb;
        n_local = le - lb;
        H = m.hidden;
        ffn = m.expert_ffn;
        kv_dim = m.n_kv_heads * m.head_dim;
        E = m.n_experts;
        layers.resize(n_local);
        std::vector<float> fnorm(H), router(size_t(E) * H);
        for (uint32_t l = 0; l < n_local; ++l) {
            const uint32_t gl = layer_begin + l;
            MoeLayerRefWeights& w = layers[l];
            w.attn_norm.resize(H);
            w.ffn_norm.resize(H);
            ikc_moe_fill_norm(fnorm.data(), gl, IKC_MOE_ROLE_ATTN_NORM, H, m.seed);
            for (uint32_t c = 0; c < H; ++c) w.attn_norm[c] = double(fnorm[c]);
            ikc_moe_fill_norm(fnorm.data(), gl, IKC_MOE_ROLE_FFN_NORM, H, m.seed);
            for (uint32_t c = 0; c < H; ++c) w.ffn_norm[c] = double(fnorm[c]);
            CHECK(ikc_moe_fill_router(router.data(), gl, E, H, m.seed) == 1);
            w.router.assign(router.begin(), router.end());
            w.wq = decode_qmat(m.layout, H, H, gl, IKC_MOE_ROLE_WQ, 0u, m.seed);
            w.wk = decode_qmat(m.layout, kv_dim, H, gl, IKC_MOE_ROLE_WK, 0u, m.seed);
            w.wv = decode_qmat(m.layout, kv_dim, H, gl, IKC_MOE_ROLE_WV, 0u, m.seed);
            w.wo = decode_qmat(m.layout, H, H, gl, IKC_MOE_ROLE_WO, 0u, m.seed);
            w.wg.resize(E);
            w.wu.resize(E);
            w.wd.resize(E);
            for (uint32_t e = 0; e < E; ++e) {
                w.wg[e] = decode_qmat(m.layout, ffn, H, gl, IKC_MOE_ROLE_WGATE, e, m.seed);
                w.wu[e] = decode_qmat(m.layout, ffn, H, gl, IKC_MOE_ROLE_WUP, e, m.seed);
                w.wd[e] = decode_qmat(m.layout, H, ffn, gl, IKC_MOE_ROLE_WDOWN, e, m.seed);
            }
        }
    }

    std::vector<MoeLayerRefWeights> layers;
};

struct MoeRefState {
    const MoeRefWeights* w = nullptr;
    uint32_t kv_dtype = ARC_DT_BF16, slots = kSlots, kv_tokens = kKvTokens;
    std::vector<double> K, V;

    MoeRefState(const MoeRefWeights& w_, uint32_t kv_dtype_)
        : w(&w_), kv_dtype(kv_dtype_),
          K(size_t(w_.n_local) * slots * kv_tokens * w_.kv_dim, 0.0),
          V(size_t(w_.n_local) * slots * kv_tokens * w_.kv_dim, 0.0) {}

    double round_kv(double x) const {
        const float f = static_cast<float>(x);
        if (kv_dtype == ARC_DT_BF16)
            return double(ikc_tf_bf16_to_fp32(ikc_tf_fp32_to_bf16(f)));
        return double(ikc_tf_fp16_to_fp32(ikc_tf_fp32_to_fp16(f)));
    }

    size_t kidx(uint32_t l, uint32_t slot, uint32_t t, uint32_t j) const {
        return ((size_t(l) * slots + slot) * kv_tokens + t) * w->kv_dim + j;
    }

    static void matvec(const std::vector<double>& W, uint32_t n_out, uint32_t k_in,
                       const double* in, double* out) {
        for (uint32_t n = 0; n < n_out; ++n) {
            const double* wr = W.data() + size_t(n) * k_in;
            double acc = 0.0;
            for (uint32_t k = 0; k < k_in; ++k) acc += wr[k] * in[k];
            out[n] = acc;
        }
    }

    void forward(std::vector<double>& x, uint32_t rows, uint32_t slot, uint64_t position,
                 std::vector<std::vector<uint32_t>>* row0_experts = nullptr) {
        const IkcMoeManifest& m = w->m;
        const uint32_t H = w->H, hd = m.head_dim, kv_heads = m.n_kv_heads;
        const uint32_t n_heads = m.n_heads, kv_dim = w->kv_dim, gqa_group = n_heads / kv_heads;
        const uint32_t E = w->E, top_k = m.top_k, ffn = w->ffn;
        CHECK(slot < slots && position + rows <= kv_tokens && x.size() == size_t(rows) * H);

        std::vector<double> xn(size_t(rows) * H), q(size_t(rows) * H), k(size_t(rows) * kv_dim);
        std::vector<double> v(size_t(rows) * kv_dim), attn(size_t(rows) * H), o_buf(size_t(rows) * H);
        std::vector<double> xn2(size_t(rows) * H), sc(kv_tokens), gate(ffn), up(ffn), act(ffn), down(H);

        for (uint32_t l = 0; l < w->n_local; ++l) {
            const MoeLayerRefWeights& lw = w->layers[l];
            // 1. Pre-attn RMSNorm.
            for (uint32_t r = 0; r < rows; ++r) {
                double ms = 0.0;
                for (uint32_t c = 0; c < H; ++c) {
                    const double v0 = x[size_t(r) * H + c];
                    ms += v0 * v0;
                }
                const double inv = 1.0 / std::sqrt(ms / double(H) + double(m.rms_eps));
                for (uint32_t c = 0; c < H; ++c)
                    xn[size_t(r) * H + c] = x[size_t(r) * H + c] * inv * lw.attn_norm[c];
            }
            // 2. Q/K/V projections.
            for (uint32_t r = 0; r < rows; ++r) {
                matvec(lw.wq, H, H, &xn[size_t(r) * H], &q[size_t(r) * H]);
                matvec(lw.wk, kv_dim, H, &xn[size_t(r) * H], &k[size_t(r) * kv_dim]);
                matvec(lw.wv, kv_dim, H, &xn[size_t(r) * H], &v[size_t(r) * kv_dim]);
            }
            // 3. Interleaved RoPE (neox = 0) with m.rope_theta.
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t j = 0; j < hd / 2u; ++j) {
                    const double freq = 1.0 / std::pow(double(m.rope_theta),
                                                       double(2u * j) / double(hd));
                    const double ang = double(position + r) * freq;
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    for (uint32_t h = 0; h < n_heads; ++h) {
                        const size_t idx = size_t(r) * H + size_t(h) * hd + 2u * j;
                        const double a0 = q[idx], a1 = q[idx + 1u];
                        q[idx] = a0 * cs - a1 * sn;
                        q[idx + 1u] = a0 * sn + a1 * cs;
                    }
                    for (uint32_t h = 0; h < kv_heads; ++h) {
                        const size_t idx = size_t(r) * kv_dim + size_t(h) * hd + 2u * j;
                        const double a0 = k[idx], a1 = k[idx + 1u];
                        k[idx] = a0 * cs - a1 * sn;
                        k[idx + 1u] = a0 * sn + a1 * cs;
                    }
                }
            }
            // 4. KV RNE 16-bit round-trip store.
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t t = uint32_t(position) + r;
                for (uint32_t j = 0; j < kv_dim; ++j) {
                    K[kidx(l, slot, t, j)] = round_kv(k[size_t(r) * kv_dim + j]);
                    V[kidx(l, slot, t, j)] = round_kv(v[size_t(r) * kv_dim + j]);
                }
            }
            // 5. Causal GQA.
            const double inv_hd_scale = 1.0 / std::sqrt(double(hd));
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t max_t = uint32_t(position) + r;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / gqa_group;
                    double mx = -std::numeric_limits<double>::infinity(), lsum = 0.0;
                    for (uint32_t t = 0; t <= max_t; ++t) {
                        double dot = 0.0;
                        for (uint32_t j = 0; j < hd; ++j)
                            dot += q[size_t(r) * H + h * hd + j] * K[kidx(l, slot, t, kvh * hd + j)];
                        sc[t] = dot * inv_hd_scale;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    for (uint32_t t = 0; t <= max_t; ++t) {
                        sc[t] = std::exp(sc[t] - mx);
                        lsum += sc[t];
                    }
                    for (uint32_t j = 0; j < hd; ++j) {
                        double acc = 0.0;
                        for (uint32_t t = 0; t <= max_t; ++t)
                            acc += sc[t] * V[kidx(l, slot, t, kvh * hd + j)];
                        attn[size_t(r) * H + h * hd + j] = acc / lsum;
                    }
                }
            }
            // 6. O projection + residual.
            for (uint32_t r = 0; r < rows; ++r) {
                matvec(lw.wo, H, H, &attn[size_t(r) * H], &o_buf[size_t(r) * H]);
                for (uint32_t c = 0; c < H; ++c) x[size_t(r) * H + c] += o_buf[size_t(r) * H + c];
            }
            // 7. Pre-FFN RMSNorm.
            for (uint32_t r = 0; r < rows; ++r) {
                double ms = 0.0;
                for (uint32_t c = 0; c < H; ++c) {
                    const double v0 = x[size_t(r) * H + c];
                    ms += v0 * v0;
                }
                const double inv = 1.0 / std::sqrt(ms / double(H) + double(m.rms_eps));
                for (uint32_t c = 0; c < H; ++c)
                    xn2[size_t(r) * H + c] = x[size_t(r) * H + c] * inv * lw.ffn_norm[c];
            }
            // 8. Router + top-k + ordered expert residuals.
            for (uint32_t r = 0; r < rows; ++r) {
                const double* xr = &xn2[size_t(r) * H];
                std::vector<double> probs(E);
                for (uint32_t e = 0; e < E; ++e) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < H; ++k)
                        acc += lw.router[size_t(e) * H + k] * xr[k];
                    probs[e] = acc;
                }
                double mx = probs[0], denom = 0.0;
                for (uint32_t e = 1; e < E; ++e) if (probs[e] > mx) mx = probs[e];
                for (uint32_t e = 0; e < E; ++e) { probs[e] = std::exp(probs[e] - mx); denom += probs[e]; }
                for (uint32_t e = 0; e < E; ++e) probs[e] /= denom;

                uint64_t used = 0;
                uint32_t sel_e[IKC_MOE_MAX_TOPK];
                double sel_w[IKC_MOE_MAX_TOPK];
                for (uint32_t j = 0; j < top_k; ++j) {
                    uint32_t best = E;
                    for (uint32_t e = 0; e < E; ++e) {
                        if (used & (uint64_t(1) << e)) continue;
                        if (best == E || probs[e] > probs[best]) best = e;
                    }
                    CHECK(best < E);
                    used |= (uint64_t(1) << best);
                    sel_e[j] = best;
                    sel_w[j] = probs[best];
                }
                if (row0_experts && r == 0) {
                    row0_experts->emplace_back(sel_e, sel_e + top_k);
                }
                if (m.flags & IKC_MOE_FLAG_RENORM_TOPK) {
                    double wsum = 0.0;
                    for (uint32_t j = 0; j < top_k; ++j) wsum += sel_w[j];
                    for (uint32_t j = 0; j < top_k; ++j) sel_w[j] /= wsum;
                }
                double* out_r = &x[size_t(r) * H];
                for (uint32_t j = 0; j < top_k; ++j) {
                    const uint32_t e = sel_e[j];
                    matvec(lw.wg[e], ffn, H, xr, gate.data());
                    matvec(lw.wu[e], ffn, H, xr, up.data());
                    for (uint32_t c = 0; c < ffn; ++c) {
                        const double g = gate[c];
                        act[c] = (g / (1.0 + std::exp(-g))) * up[c];
                    }
                    matvec(lw.wd[e], H, ffn, act.data(), down.data());
                    for (uint32_t c = 0; c < H; ++c) out_r[c] += sel_w[j] * down[c];
                }
            }
        }
    }
};

struct ErrorStat {
    double relative_L2 = 0, max_abs_err = 0;
    double rel_tol = kTfRelTol, abs_tol = kTfAbsTol;
    bool ok() const {
        return std::isfinite(relative_L2) && std::isfinite(max_abs_err) &&
               relative_L2 >= 0.0 && max_abs_err >= 0.0 &&
               relative_L2 <= rel_tol && max_abs_err <= abs_tol;
    }
};

ErrorStat compare_err(const std::vector<float>& actual, const std::vector<double>& ref,
                      double rel_tol, double abs_tol) {
    CHECK(actual.size() == ref.size() && !actual.empty());
    double max_abs = 0.0, diff2 = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i], e = ref[i];
        CHECK(std::isfinite(a) && std::isfinite(e));
        const double delta = a - e;
        max_abs = std::max(max_abs, std::abs(delta));
        diff2 += delta * delta;
        norm2 += e * e;
    }
    CHECK(norm2 > 0.0 && std::isfinite(norm2) && std::isfinite(diff2));
    return {std::sqrt(diff2 / norm2), max_abs, rel_tol, abs_tol};
}

// Single-backend stage fixture (used for tie-break and nonfinite checks).
struct SingleStageRig {
    PluginLib& lib;
    const ArcBackendV1& v;
    ArcDevice dev = 0;
    ArcStream stream = 0;
    ArcEvent event = 0;
    ArcEvent aux_event = 0;
    ArcBuffer buf = 0;
    ArcKvPool pool = 0;
    ArcStage stage = 0;
    std::unique_ptr<Matrix> xfer_in;
    std::unique_ptr<Matrix> xfer_out;
    bool released = false;

    explicit SingleStageRig(PluginLib& l) : lib(l), v(*l.vt) {}
    SingleStageRig(const SingleStageRig&) = delete;
    SingleStageRig& operator=(const SingleStageRig&) = delete;
    ~SingleStageRig() { (void)release(); }

    bool drain_or_quarantine() {
        if (stream && v.synchronize(stream, UINT64_MAX) != ARC_OK) {
            lib.quarantine();
            (void)xfer_in.release();
            (void)xfer_out.release();
            stage = 0; pool = 0; buf = 0; aux_event = 0; event = 0; stream = 0; dev = 0;
            released = true;
            return false;
        }
        return true;
    }

    bool release() {
        if (released) return !lib.quarantined;
        released = true;
        bool ok = true;
        if (!drain_or_quarantine()) return false;
        bool stage_closed = true;
        if (stage) {
            const ArcStatus s = v.stage_close(std::exchange(stage, 0));
            if (s != ARC_OK) { ok = false; stage_closed = false; lib.quarantine(); }
        }
        if (stage_closed && pool) {
            const ArcStatus s = v.kv_pool_destroy(std::exchange(pool, 0));
            if (s != ARC_OK) { ok = false; lib.quarantine(); }
        } else {
            pool = 0;
        }
        if (buf) {
            const ArcStatus s = v.free(dev, std::exchange(buf, 0));
            if (s != ARC_OK) { ok = false; lib.quarantine(); }
        }
        if (aux_event) {
            const ArcStatus s = v.event_destroy(std::exchange(aux_event, 0));
            if (s != ARC_OK) { ok = false; lib.quarantine(); }
        }
        if (event) {
            const ArcStatus s = v.event_destroy(std::exchange(event, 0));
            if (s != ARC_OK) { ok = false; lib.quarantine(); }
        }
        if (stream) {
            const ArcStatus s = v.stream_destroy(std::exchange(stream, 0));
            if (s != ARC_OK) { ok = false; lib.quarantine(); }
        }
        if (ok && dev) {
            const ArcStatus s = v.close(std::exchange(dev, 0));
            if (s != ARC_OK) { ok = false; lib.quarantine(); }
        } else {
            dev = 0;
        }
        return ok;
    }

    void init(uint32_t lb, uint32_t le, ArcDType kv_dtype, const IkcMoeManifest& m) {
        CHECK(v.open(0, &dev) == ARC_OK && dev != 0);
        CHECK(v.stream_create(dev, &stream) == ARC_OK && stream != 0);
        CHECK(v.event_create(dev, &event) == ARC_OK && event != 0);
        CHECK(v.alloc(dev, size_t(kMaxRows) * kHidden * sizeof(float), 64, &buf) == ARC_OK && buf != 0);
        ArcStageDesc d = make_moe_desc(lb, le, kv_dtype, &m);
        CHECK(v.kv_pool_create(dev, &d, &pool) == ARC_OK && pool != 0);
        ArcStageOpen so{};
        so.struct_size = sizeof(so);
        so.kv_pool = pool;
        so.desc = &d;
        CHECK(v.stage_open(dev, &so, &stage) == ARC_OK && stage != 0);
    }

    void forward(uint32_t rows, uint32_t slot, uint64_t pos, const Matrix& in, Matrix& out) {
        CHECK(in.size() == size_t(rows) * kHidden);
        const size_t bytes = in.size() * sizeof(float);
        xfer_in = std::make_unique<Matrix>(in);
        xfer_out = std::make_unique<Matrix>(in.size(), 0.0f);
        if (v.h2d_async(stream, buf, xfer_in->data(), bytes, event) != ARC_OK ||
            v.event_wait(event, UINT64_MAX) != ARC_OK ||
            v.stage_forward(stage, buf, rows, slot, pos, stream, event) != ARC_OK ||
            v.event_wait(event, UINT64_MAX) != ARC_OK ||
            v.d2h_async(stream, xfer_out->data(), buf, bytes, event) != ARC_OK ||
            v.event_wait(event, UINT64_MAX) != ARC_OK) {
            (void)drain_or_quarantine();
            CHECK(false);
        }
        out = *xfer_out;
    }
};

bool run_tie_break_check(PluginLib& lib_cpu) {
    for (uint32_t flags : {0u, uint32_t(IKC_MOE_FLAG_RENORM_TOPK)}) {
        IkcMoeManifest m = make_moe_manifest(IKC_MOE_LAYOUT_Q4_K, flags, 0x7E1B4EA5u);
        m.n_experts = 8u;
        m.top_k = 2u;
        m.hidden = 256u;
        SingleStageRig rig(lib_cpu);
        rig.init(0u, 2u, ARC_DT_BF16, m);
        Matrix out;
        rig.forward(4u, 0u, 0u, Matrix(size_t(4) * kHidden, 0.0f), out);
        for (float f : out) CHECK(f == 0.0f && std::isfinite(f));
        Matrix out_dec;
        rig.forward(1u, 0u, 4u, Matrix(kHidden, 0.0f), out_dec);
        for (float f : out_dec) CHECK(f == 0.0f && std::isfinite(f));
        CHECK(rig.release());

        MoeRefWeights rw;
        rw.init(m, 0u, 2u);
        MoeRefState ref(rw, ARC_DT_BF16);
        std::vector<double> xd(size_t(4) * kHidden, 0.0);
        std::vector<std::vector<uint32_t>> trace;
        ref.forward(xd, 4u, 0u, 0u, &trace);
        CHECK(trace.size() == 2u);
        for (const auto& sel : trace) {
            CHECK(sel.size() == 2u && sel[0] == 0u && sel[1] == 1u);
        }
        for (double v : xd) CHECK(v == 0.0 && std::isfinite(v));
        std::vector<double> xd1(kHidden, 0.0);
        trace.clear();
        ref.forward(xd1, 1u, 0u, 4u, &trace);
        CHECK(trace.size() == 2u);
        for (const auto& sel : trace) CHECK(sel.size() == 2u && sel[0] == 0u && sel[1] == 1u);
        for (double v : xd1) CHECK(v == 0.0 && std::isfinite(v));
    }
    return true;
}

// strict_invalid=true for CPU (must return ARC_INVALID); OpenCL may return ARC_INVALID
// or ARC_OK with NaN propagated into originally finite elements of the affected row.
bool run_nonfinite_check(PluginLib& lib, bool strict_invalid) {
    const ArcBackendV1& v = *lib.vt;
    IkcMoeManifest m = make_moe_manifest(IKC_MOE_LAYOUT_Q4_K, 0u, 0x51F1A1E1u);
    SingleStageRig rig(lib);
    rig.init(0u, 2u, ARC_DT_BF16, m);
    rig.xfer_in = std::make_unique<Matrix>(size_t(4) * kHidden, 0.25f);
    (*rig.xfer_in)[17] = std::numeric_limits<float>::quiet_NaN();
    const size_t bytes = rig.xfer_in->size() * sizeof(float);
    if (v.h2d_async(rig.stream, rig.buf, rig.xfer_in->data(), bytes, rig.event) != ARC_OK ||
        v.event_wait(rig.event, UINT64_MAX) != ARC_OK) {
        (void)rig.drain_or_quarantine();
        CHECK(false);
    }

    rig.xfer_out = std::make_unique<Matrix>(rig.xfer_in->size(), 0.0f);
    CHECK(v.event_create(rig.dev, &rig.aux_event) == ARC_OK && rig.aux_event != 0);
    const ArcStatus st = v.stage_forward(rig.stage, rig.buf, 4u, 0u, 0u, rig.stream, rig.aux_event);
    bool ok = false;
    if (st == ARC_INVALID) {
        ok = true;
    } else if (!strict_invalid && st == ARC_OK) {
        if (v.event_wait(rig.aux_event, UINT64_MAX) == ARC_OK &&
            v.d2h_async(rig.stream, rig.xfer_out->data(), rig.buf, bytes, rig.event) == ARC_OK &&
            v.event_wait(rig.event, UINT64_MAX) == ARC_OK) {
            for (size_t c = 0; c < kHidden; ++c) {
                if (c != 17u && std::isnan((*rig.xfer_out)[c])) { ok = true; break; }
            }
        } else {
            (void)rig.drain_or_quarantine();
        }
    }
    CHECK(rig.release());
    return ok;
}

// Manual 2-stage pipeline over backend 0 layers [0,4) and backend 1 layers [4,6).
struct TwoStageRig {
    PluginLib& lib0;
    PluginLib& lib1;
    const ArcBackendV1& v0;
    const ArcBackendV1& v1;
    ArcDevice dev0 = 0, dev1 = 0;
    ArcStream s0 = 0, s1 = 0;
    ArcEvent e0 = 0, e1 = 0;
    ArcBuffer b0 = 0, b1 = 0;
    ArcKvPool p0 = 0, p1 = 0;
    ArcStage st0 = 0, st1 = 0;
    std::unique_ptr<Matrix> xfer0, xfer1;
    ArcKvSnapshotV1 snap[2]{};
    bool initialized = false, split_verified = false, released = false;

    TwoStageRig(PluginLib& a, PluginLib& b) : lib0(a), lib1(b), v0(*a.vt), v1(*b.vt) {}
    TwoStageRig(const TwoStageRig&) = delete;
    TwoStageRig& operator=(const TwoStageRig&) = delete;
    ~TwoStageRig() { (void)release(); }

    void init(const IkcMoeManifest& m, ArcDType kv_dtype) {
        CHECK(v0.open(0, &dev0) == ARC_OK && dev0 != 0);
        CHECK(v1.open(0, &dev1) == ARC_OK && dev1 != 0);
        CHECK(v0.stream_create(dev0, &s0) == ARC_OK && s0 != 0);
        CHECK(v0.event_create(dev0, &e0) == ARC_OK && e0 != 0);
        CHECK(v0.alloc(dev0, size_t(kMaxRows) * kHidden * sizeof(float), 64, &b0) == ARC_OK && b0 != 0);
        CHECK(v1.stream_create(dev1, &s1) == ARC_OK && s1 != 0);
        CHECK(v1.event_create(dev1, &e1) == ARC_OK && e1 != 0);
        CHECK(v1.alloc(dev1, size_t(kMaxRows) * kHidden * sizeof(float), 64, &b1) == ARC_OK && b1 != 0);

        for (int i = 0; i < 2; ++i) {
            uint32_t sb = sizeof(ArcKvSnapshotV1);
            const ArcBackendV1& v = i == 0 ? v0 : v1;
            ArcDevice d = i == 0 ? dev0 : dev1;
            CHECK(v.query_capabilities(d, "kv_snapshot_v1", &snap[i], &sb) == ARC_OK &&
                  sb == sizeof(ArcKvSnapshotV1) && snap[i].struct_size == sizeof(ArcKvSnapshotV1) &&
                  snap[i].abi_version == ARCANE_BACKEND_ABI_V1 &&
                  snap[i].bytes && snap[i].save && snap[i].restore);
        }

        ArcStageDesc d0 = make_moe_desc(0u, kStage0End, kv_dtype, &m);
        ArcStageDesc d1 = make_moe_desc(kStage0End, kLayers, kv_dtype, &m);
        CHECK(v0.kv_pool_create(dev0, &d0, &p0) == ARC_OK && p0 != 0);
        CHECK(v1.kv_pool_create(dev1, &d1, &p1) == ARC_OK && p1 != 0);
        ArcStageOpen so0{}, so1{};
        so0.struct_size = sizeof(so0); so0.kv_pool = p0; so0.desc = &d0;
        so1.struct_size = sizeof(so1); so1.kv_pool = p1; so1.desc = &d1;
        CHECK(v0.stage_open(dev0, &so0, &st0) == ARC_OK && st0 != 0);
        CHECK(v1.stage_open(dev1, &so1, &st1) == ARC_OK && st1 != 0);
        initialized = true;
        split_verified = d0.layer_begin == 0u && d0.layer_end == 4u &&
                         d1.layer_begin == 4u && d1.layer_end == 6u;
        CHECK(split_verified);
    }

    bool drain_stage_or_quarantine(int idx) {
        if (idx == 0) {
            if (s0 && v0.synchronize(s0, UINT64_MAX) != ARC_OK) {
                lib0.quarantine();
                (void)xfer0.release();
                st0 = 0; p0 = 0; b0 = 0; e0 = 0; s0 = 0; dev0 = 0;
                return false;
            }
        } else {
            if (s1 && v1.synchronize(s1, UINT64_MAX) != ARC_OK) {
                lib1.quarantine();
                (void)xfer1.release();
                st1 = 0; p1 = 0; b1 = 0; e1 = 0; s1 = 0; dev1 = 0;
                return false;
            }
        }
        return true;
    }

    void forward(uint32_t rows, uint32_t slot, uint64_t pos, const Matrix& in, Matrix& out) {
        CHECK(initialized && in.size() == size_t(rows) * kHidden);
        const size_t bytes = in.size() * sizeof(float);
        xfer0 = std::make_unique<Matrix>(in);
        if (v0.h2d_async(s0, b0, xfer0->data(), bytes, e0) != ARC_OK ||
            v0.event_wait(e0, UINT64_MAX) != ARC_OK ||
            v0.stage_forward(st0, b0, rows, slot, pos, s0, e0) != ARC_OK ||
            v0.event_wait(e0, UINT64_MAX) != ARC_OK ||
            v0.d2h_async(s0, xfer0->data(), b0, bytes, e0) != ARC_OK ||
            v0.event_wait(e0, UINT64_MAX) != ARC_OK) {
            (void)drain_stage_or_quarantine(0);
            CHECK(false);
        }

        xfer1 = std::make_unique<Matrix>(*xfer0);
        if (v1.h2d_async(s1, b1, xfer1->data(), bytes, e1) != ARC_OK ||
            v1.event_wait(e1, UINT64_MAX) != ARC_OK ||
            v1.stage_forward(st1, b1, rows, slot, pos, s1, e1) != ARC_OK ||
            v1.event_wait(e1, UINT64_MAX) != ARC_OK ||
            v1.d2h_async(s1, xfer1->data(), b1, bytes, e1) != ARC_OK ||
            v1.event_wait(e1, UINT64_MAX) != ARC_OK) {
            (void)drain_stage_or_quarantine(1);
            CHECK(false);
        }
        out = *xfer1;
    }

    bool save_snap(SnapPair& s) {
        for (int i = 0; i < 2; ++i) {
            uint64_t nb = 0;
            if (snap[i].bytes(i == 0 ? p0 : p1, &nb) != ARC_OK || nb == 0 || nb > (1u << 28))
                return false;
            s[i].assign(static_cast<size_t>(nb), 0u);
            if (snap[i].save(i == 0 ? p0 : p1, s[i].data(), nb) != ARC_OK) return false;
        }
        return true;
    }

    bool restore_snap(const SnapPair& s) {
        if (snap[0].restore(p0, s[0].data(), s[0].size()) != ARC_OK) return false;
        if (snap[1].restore(p1, s[1].data(), s[1].size()) != ARC_OK) return false;
        return true;
    }

    bool release() {
        if (released) return !lib0.quarantined && !lib1.quarantined;
        released = true;
        bool ok1 = drain_stage_or_quarantine(1);
        bool ok0 = drain_stage_or_quarantine(0);
        bool st1_closed = true, st0_closed = true;
        if (st1) {
            const ArcStatus s = v1.stage_close(std::exchange(st1, 0));
            if (s != ARC_OK) { ok1 = false; st1_closed = false; lib1.quarantine(); }
        }
        if (st0) {
            const ArcStatus s = v0.stage_close(std::exchange(st0, 0));
            if (s != ARC_OK) { ok0 = false; st0_closed = false; lib0.quarantine(); }
        }
        if (st1_closed && p1) {
            const ArcStatus s = v1.kv_pool_destroy(std::exchange(p1, 0));
            if (s != ARC_OK) { ok1 = false; lib1.quarantine(); }
        } else { p1 = 0; }
        if (st0_closed && p0) {
            const ArcStatus s = v0.kv_pool_destroy(std::exchange(p0, 0));
            if (s != ARC_OK) { ok0 = false; lib0.quarantine(); }
        } else { p0 = 0; }
        if (b1) {
            const ArcStatus s = v1.free(dev1, std::exchange(b1, 0));
            if (s != ARC_OK) { ok1 = false; lib1.quarantine(); }
        }
        if (b0) {
            const ArcStatus s = v0.free(dev0, std::exchange(b0, 0));
            if (s != ARC_OK) { ok0 = false; lib0.quarantine(); }
        }
        if (e1) {
            const ArcStatus s = v1.event_destroy(std::exchange(e1, 0));
            if (s != ARC_OK) { ok1 = false; lib1.quarantine(); }
        }
        if (e0) {
            const ArcStatus s = v0.event_destroy(std::exchange(e0, 0));
            if (s != ARC_OK) { ok0 = false; lib0.quarantine(); }
        }
        if (s1) {
            const ArcStatus s = v1.stream_destroy(std::exchange(s1, 0));
            if (s != ARC_OK) { ok1 = false; lib1.quarantine(); }
        }
        if (s0) {
            const ArcStatus s = v0.stream_destroy(std::exchange(s0, 0));
            if (s != ARC_OK) { ok0 = false; lib0.quarantine(); }
        }
        if (ok1 && dev1) {
            const ArcStatus s = v1.close(std::exchange(dev1, 0));
            if (s != ARC_OK) { ok1 = false; lib1.quarantine(); }
        } else { dev1 = 0; }
        if (ok0 && dev0) {
            const ArcStatus s = v0.close(std::exchange(dev0, 0));
            if (s != ARC_OK) { ok0 = false; lib0.quarantine(); }
        } else { dev0 = 0; }
        initialized = false;
        return ok0 && ok1;
    }
};

static bool snap_pair_equal(const SnapPair& a, const SnapPair& b) {
    for (size_t i = 0; i < 2; ++i) {
        if (a[i].size() != b[i].size() || a[i].size() == 0u) return false;
        if (std::memcmp(a[i].data(), b[i].data(), a[i].size()) != 0) return false;
    }
    return true;
}

struct CaseResult {
    uint32_t layout = 0, kv_dtype = 0, renorm = 0, seed = 0;
    bool split_verified = false, fp64_checked = false, kv_equiv_checked = false;
    bool rollback_ok = false, teardown_ok = false;
    double worst_rel = 0.0, worst_abs = 0.0;
    ErrorStat worst_fp64{0.0, 0.0, kTfRelTol, kTfAbsTol};
    std::vector<ErrorStat> step_errors;
    ErrorStat kv_equiv{0.0, 0.0, kKvEquivRelTol, kKvEquivAbsTol};
    ErrorStat slot1_pre_fp64, slot1_dec_fp64;

    bool pass() const {
        if (!split_verified || !fp64_checked || !worst_fp64.ok() || !kv_equiv_checked ||
            !kv_equiv.ok() || !slot1_pre_fp64.ok() || !slot1_dec_fp64.ok() ||
            !rollback_ok || !teardown_ok || step_errors.size() != 5u) return false;
        for (const auto& e : step_errors) if (!e.ok()) return false;
        return true;
    }
};

Matrix make_tokens(uint32_t count) {
    Matrix tokens(size_t(count) * kHidden);
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t c = 0; c < kHidden; ++c) {
            tokens[size_t(t) * kHidden + c] = static_cast<float>(
                0.6 * std::sin(double(t) * 0.37 + double(c) * 0.11) +
                0.4 * std::cos(double(t) * 0.19 - double(c) * 0.07));
        }
    }
    return tokens;
}

Matrix slice_tokens(const Matrix& tokens, uint32_t start, uint32_t count) {
    return Matrix(tokens.begin() + size_t(start) * kHidden,
                  tokens.begin() + size_t(start + count) * kHidden);
}

void run_moe_case(PluginLib& lib0, PluginLib& lib1, CaseResult& r) {
    const IkcMoeManifest m = make_moe_manifest(r.layout, r.renorm, r.seed);
    MoeRefWeights rw;
    rw.init(m, 0u, kLayers);
    MoeRefState ref_slot0(rw, r.kv_dtype);
    MoeRefState ref_slot1_pre(rw, r.kv_dtype);
    MoeRefState ref_slot1_dec(rw, r.kv_dtype);
    const Matrix tokens = make_tokens(8u);

    auto ref_forward = [](MoeRefState& st, const Matrix& in, uint32_t rows, uint32_t slot,
                          uint64_t pos) {
        std::vector<double> xd(in.begin(), in.end());
        st.forward(xd, rows, slot, pos);
        return xd;
    };

    TwoStageRig rig(lib0, lib1);
    rig.init(m, r.kv_dtype);
    r.split_verified = rig.split_verified;

    // 1. Prefill rows=4 pos=0 slot=0 + 4 incremental decode steps pos=4..7 vs FP64 oracle.
    Matrix out4;
    rig.forward(4u, 0u, 0u, slice_tokens(tokens, 0u, 4u), out4);
    {
        const ErrorStat e = compare_err(out4, ref_forward(ref_slot0, slice_tokens(tokens, 0u, 4u), 4u, 0u, 0u),
                                        kTfRelTol, kTfAbsTol);
        CHECK(e.ok());
        r.step_errors.push_back(e);
        r.worst_rel = std::max(r.worst_rel, e.relative_L2);
        r.worst_abs = std::max(r.worst_abs, e.max_abs_err);
    }

    SnapPair snap_pre, snap_after4, snap_after5;
    CHECK(rig.save_snap(snap_pre));
    Matrix out_after4, out_after5;

    for (uint32_t pos = 4u; pos <= 7u; ++pos) {
        Matrix out1;
        const Matrix in1 = slice_tokens(tokens, pos, 1u);
        rig.forward(1u, 0u, pos, in1, out1);
        const ErrorStat e = compare_err(out1, ref_forward(ref_slot0, in1, 1u, 0u, pos),
                                        kTfRelTol, kTfAbsTol);
        CHECK(e.ok());
        r.step_errors.push_back(e);
        r.worst_rel = std::max(r.worst_rel, e.relative_L2);
        r.worst_abs = std::max(r.worst_abs, e.max_abs_err);
        if (pos == 4u) { out_after4 = out1; CHECK(rig.save_snap(snap_after4)); }
        if (pos == 5u) { out_after5 = out1; CHECK(rig.save_snap(snap_after5)); }
    }
    r.worst_fp64.relative_L2 = r.worst_rel;
    r.worst_fp64.max_abs_err = r.worst_abs;
    r.fp64_checked = true;

    // 2. Snapshot save -> corrupt with extra decode step(s) -> restore -> replay bit-exactly.
    {
        bool rb = true;
        Matrix corrupt_out;
        Matrix corrupt_in = slice_tokens(tokens, 3u, 1u);
        for (float& f : corrupt_in) f = -1.5f * f + 0.25f;
        rig.forward(1u, 0u, 8u, corrupt_in, corrupt_out);  // extra decode step beyond pos=7
        rig.forward(1u, 0u, 2u, corrupt_in, corrupt_out);  // overwrite a saved prefix position
        SnapPair snap_corrupt;
        rb = rb && rig.save_snap(snap_corrupt) &&
             snap_corrupt[0] != snap_pre[0] && snap_corrupt[1] != snap_pre[1];
        rb = rb && rig.restore_snap(snap_pre);
        SnapPair snap_restored;
        rb = rb && rig.save_snap(snap_restored) && snap_pair_equal(snap_restored, snap_pre);

        Matrix r4, r5;
        rig.forward(1u, 0u, 4u, slice_tokens(tokens, 4u, 1u), r4);
        rb = rb && (std::memcmp(r4.data(), out_after4.data(), r4.size() * sizeof(float)) == 0);
        SnapPair snap_replay4;
        rb = rb && rig.save_snap(snap_replay4) && snap_pair_equal(snap_replay4, snap_after4);

        rig.forward(1u, 0u, 5u, slice_tokens(tokens, 5u, 1u), r5);
        rb = rb && (std::memcmp(r5.data(), out_after5.data(), r5.size() * sizeof(float)) == 0);
        SnapPair snap_replay5;
        rb = rb && rig.save_snap(snap_replay5) && snap_pair_equal(snap_replay5, snap_after5);

        r.rollback_ok = rb;
        CHECK(rb);
    }

    // 3. Slot 1: prefill of 4 tokens vs 4 single-token steps at pos=0..3 (KV equivalence).
    {
        SnapPair snap_before_slot1;
        CHECK(rig.save_snap(snap_before_slot1));
        Matrix pre4, inc4, tmp;
        rig.forward(4u, 1u, 0u, slice_tokens(tokens, 0u, 4u), pre4);
        CHECK(rig.restore_snap(snap_before_slot1));
        inc4.reserve(size_t(4) * kHidden);
        std::vector<double> dec_ref;
        for (uint32_t pos = 0; pos < 4u; ++pos) {
            const Matrix t1 = slice_tokens(tokens, pos, 1u);
            rig.forward(1u, 1u, pos, t1, tmp);
            inc4.insert(inc4.end(), tmp.begin(), tmp.end());
            const auto dr = ref_forward(ref_slot1_dec, t1, 1u, 1u, pos);
            dec_ref.insert(dec_ref.end(), dr.begin(), dr.end());
        }
        r.kv_equiv = compare_err(pre4, std::vector<double>(inc4.begin(), inc4.end()),
                                 kKvEquivRelTol, kKvEquivAbsTol);
        r.kv_equiv_checked = true;
        CHECK(r.kv_equiv.ok());
        r.slot1_pre_fp64 = compare_err(pre4, ref_forward(ref_slot1_pre, slice_tokens(tokens, 0u, 4u), 4u, 1u, 0u),
                                       kTfRelTol, kTfAbsTol);
        r.slot1_dec_fp64 = compare_err(inc4, dec_ref, kTfRelTol, kTfAbsTol);
        CHECK(r.slot1_pre_fp64.ok() && r.slot1_dec_fp64.ok());
    }

    std::fprintf(stderr,
                 "MoE layout=%u kv=%s renorm=%u split[4,2] FP64 worst rel_L2=%.9g max_abs=%.9g "
                 "slot1 kv_equiv rel_L2=%.9g max_abs=%.9g rollback=1\n",
                 r.layout, r.kv_dtype == ARC_DT_BF16 ? "BF16" : "FP16", r.renorm,
                 r.worst_fp64.relative_L2, r.worst_fp64.max_abs_err,
                 r.kv_equiv.relative_L2, r.kv_equiv.max_abs_err);

    r.teardown_ok = rig.release();
    CHECK(r.teardown_ok && r.pass());
}

struct Report {
    std::string stage0_device, stage1_device;
    bool moe_caps_pass = false, cap0_pass = false, cap1_pass = false;
    bool negative_checks_pass = false, neg0_pass = false, neg1_pass = false;
    bool tie_break_pass = false, nonfinite_pass = false;
    std::array<CaseResult, 4> cases{};
    bool teardown_pass = false, unloaded = false;

    bool pass() const {
        if (stage0_device.empty() || stage1_device.empty() || !moe_caps_pass || !cap0_pass || !cap1_pass ||
            !negative_checks_pass || !neg0_pass || !neg1_pass || !tie_break_pass || !nonfinite_pass ||
            !teardown_pass || !unloaded) return false;
        for (const auto& c : cases) if (!c.pass()) return false;
        return true;
    }

    std::string json() const {
        std::ostringstream f;
        f.imbue(std::locale::classic());
        f << std::boolalpha << std::setprecision(17);
        auto emit_err = [&](const ErrorStat& e, bool valid) {
            if (!valid) { f << "null"; return; }
            f << "{\"relative_L2\":" << fin(e.relative_L2)
              << ",\"max_abs_err\":" << fin(e.max_abs_err)
              << ",\"rel_L2_tol\":" << fin(e.rel_tol)
              << ",\"max_abs_tol\":" << fin(e.abs_tol)
              << ",\"pass\":" << e.ok() << '}';
        };

        f << "{\"mode\":3,\"stage0_device_name\":" << json_quote(stage0_device)
          << ",\"stage1_device_name\":" << json_quote(stage1_device)
          << ",\"device_name\":" << json_quote(stage0_device)
          << ",\"moe_caps_pass\":" << moe_caps_pass
          << ",\"stage0_moe_caps_pass\":" << cap0_pass
          << ",\"stage1_moe_caps_pass\":" << cap1_pass
          << ",\"negative_checks_pass\":" << negative_checks_pass
          << ",\"stage0_negative_pass\":" << neg0_pass
          << ",\"stage1_negative_pass\":" << neg1_pass
          << ",\"tie_break_pass\":" << tie_break_pass
          << ",\"nonfinite_input_pass\":" << nonfinite_pass
          << ",\"cases\":[";
        for (size_t i = 0; i < cases.size(); ++i) {
            if (i) f << ',';
            const auto& r = cases[i];
            f << "{\"mode\":3,\"layout\":" << r.layout
              << ",\"kv_dtype\":" << r.kv_dtype
              << ",\"kv_dtype_name\":" << json_quote(r.kv_dtype == ARC_DT_BF16 ? "BF16" : "FP16")
              << ",\"renorm_topk\":" << r.renorm
              << ",\"E\":" << kNExperts << ",\"top_k\":" << kTopK
              << ",\"hidden\":" << kHidden << ",\"expert_ffn\":" << kExpertFfn
              << ",\"n_heads\":" << kNHeads << ",\"n_kv_heads\":" << kKvHeads
              << ",\"head_dim\":" << kHeadDim << ",\"N_layers\":" << kLayers
              << ",\"max_rows\":" << kMaxRows << ",\"kv_tokens\":" << kKvTokens
              << ",\"slots\":" << kSlots << ",\"seed\":" << r.seed
              << ",\"split\":[4,2],\"split_verified\":" << r.split_verified
              << ",\"worst_rel_L2\":" << fin(r.worst_fp64.relative_L2)
              << ",\"worst_max_abs\":" << fin(r.worst_fp64.max_abs_err)
              << ",\"fp64_oracle\":";
            emit_err(r.worst_fp64, r.fp64_checked);
            f << ",\"steps_vs_fp64\":[";
            for (size_t j = 0; j < r.step_errors.size(); ++j) {
                if (j) f << ',';
                emit_err(r.step_errors[j], true);
            }
            f << "],\"prefill_vs_decode_kv_equivalence\":";
            emit_err(r.kv_equiv, r.kv_equiv_checked);
            f << ",\"slot1_prefill_vs_fp64\":";
            emit_err(r.slot1_pre_fp64, r.kv_equiv_checked);
            f << ",\"slot1_decode_vs_fp64\":";
            emit_err(r.slot1_dec_fp64, r.kv_equiv_checked);
            f << ",\"kv_snapshot_rollback_pass\":" << r.rollback_ok
              << ",\"teardown_pass\":" << r.teardown_ok
              << ",\"pass\":" << r.pass() << '}';
        }
        f << "],\"teardown_pass\":" << teardown_pass
          << ",\"unloaded\":" << unloaded << ",\"pass\":" << pass() << "}\n";
        return f.str();
    }
};

void live(Report& report, char** argv) {
    PluginLib libs[2];
    libs[0].open_lib(argv[1]);
    libs[1].open_lib(argv[2]);
    const ArcBackendV1& v0 = *libs[0].vt;
    const ArcBackendV1& v1 = *libs[1].vt;

    report.cap0_pass = check_moe_caps(libs[0]);
    report.cap1_pass = check_moe_caps(libs[1]);
    report.moe_caps_pass = report.cap0_pass && report.cap1_pass;
    CHECK(report.moe_caps_pass);

    {
        ArcDeviceInfo i0{}, i1{};
        i0.struct_size = sizeof(i0);
        i1.struct_size = sizeof(i1);
        CHECK(v0.device_info(0, &i0) == ARC_OK && v1.device_info(0, &i1) == ARC_OK);
        report.stage0_device = i0.name ? i0.name : "";
        report.stage1_device = i1.name ? i1.name : "";
        CHECK(!report.stage0_device.empty() && !report.stage1_device.empty());
    }

    report.neg0_pass = run_negative_checks(libs[0]);
    report.neg1_pass = run_negative_checks(libs[1]);
    report.negative_checks_pass = report.neg0_pass && report.neg1_pass;
    CHECK(report.negative_checks_pass);

    report.tie_break_pass = run_tie_break_check(libs[1]);
    CHECK(report.tie_break_pass);

    const bool nf0 = run_nonfinite_check(libs[0], false);
    const bool nf1 = run_nonfinite_check(libs[1], true);
    report.nonfinite_pass = nf0 && nf1;
    std::fprintf(stderr, "MoE nonfinite NaN check: plugin0=%d cpu=%d; tie_break=1 negative=%d\n",
                 (int)nf0, (int)nf1, (int)report.negative_checks_pass);
    CHECK(report.nonfinite_pass);

    struct CaseSpec { uint32_t layout, kv_dtype, renorm, seed; };
    static const CaseSpec specs[4] = {
        {IKC_MOE_LAYOUT_Q4_K, ARC_DT_BF16, 0u, 0x4A4B5131u},
        {IKC_MOE_LAYOUT_Q4_K, ARC_DT_BF16, 1u, 0x4A4B5132u},
        {IKC_MOE_LAYOUT_Q6_K, ARC_DT_FP16, 0u, 0x4A364B33u},
        {IKC_MOE_LAYOUT_Q6_K, ARC_DT_FP16, 1u, 0x4A364B34u}
    };
    for (size_t i = 0; i < 4; ++i) {
        report.cases[i].layout = specs[i].layout;
        report.cases[i].kv_dtype = specs[i].kv_dtype;
        report.cases[i].renorm = specs[i].renorm;
        report.cases[i].seed = specs[i].seed;
        run_moe_case(libs[0], libs[1], report.cases[i]);
        CHECK(report.cases[i].pass());
    }

    report.teardown_pass = true;
    CHECK(libs[1].close());
    CHECK(libs[0].close());
#ifdef RTLD_NOLOAD
    for (int i = 1; i >= 0; --i) {
        void* module = dlopen(argv[i + 1], RTLD_NOLOAD | RTLD_NOW);
        if (module) dlclose(module);
        CHECK(!module);
    }
#endif
    report.unloaded = true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fputs("usage: test_hybrid_moe_b70_opencl_live <libikc_opencl.so> <libref_ikc_cpu.so> [out.json]\n",
                   stderr);
        return 2;
    }
    Report report;
    try {
        live(report, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Live Hybrid 4A MoE check failed: %s\n", e.what());
    } catch (...) {
        std::fputs("Live Hybrid 4A MoE check failed (unknown exception)\n", stderr);
    }
    const std::string text = report.json();
    std::fputs(text.c_str(), stdout);
    std::fflush(stdout);
    if (argc == 4) {
        try {
            std::ofstream file;
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.imbue(std::locale::classic());
            file.open(argv[3]);
            file << text;
            file.close();
        } catch (...) {
            std::fputs("Could not write JSON summary\n", stderr);
            return 1;
        }
    }
    if (!report.pass()) return 1;
    std::fputs("PASS Hybrid 4A MoE Q4_K/Q6_K router renorm 2-stage FP64 oracle, tie-break, negatives, rollback\n",
               stderr);
    return 0;
}
