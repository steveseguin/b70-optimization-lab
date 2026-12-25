// Host-only test of the exact layout, metadata checks and logit math used by MuseGlimmerGraph.
#include "muse_glimmer_graph.hpp"
#include "b70_cli_args.hpp"
#include "tokenizer_pipe.hpp"

#include <bit>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>

using namespace b70;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(std::string("line ") + \
    std::to_string(__LINE__) + " failed: " #expr); } while (0)

static void check_q4k_headers() {
    // Encode the eight 6-bit scales/minima independently of the device predicate.
    for (uint32_t m = 0; m < 64; ++m) {
        uint8_t bytes[12]{};
        for (int j = 0; j < 4; ++j) {
            bytes[j] = 1;
            bytes[j + 4] = uint8_t(m | ((m >> 4) << 6));
            bytes[j + 8] = uint8_t((m << 4) | 1);
        }
        uint32_t header[3];
        std::memcpy(header, bytes, sizeof(header));
        auto uniform = [&] { return q4k_uniform::uniform(header[0], header[1], header[2]); };
        CHECK(uniform());
        for (int i = 0; i < 96; ++i) {
            const uint32_t bit = 1u << (i % 32);
            header[i / 32] ^= bit;
            CHECK(!uniform());
            header[i / 32] ^= bit;
        }
    }
}

// ggml's block_q4_K, written and read here without the predicate or the packer under test.
using Codes = std::array<uint8_t, 8>;
static void put_codes(uint8_t* scales, const Codes& s, const Codes& m) {   // as quantize_row_q4_K
    for (int j = 0; j < 4; ++j) {
        scales[j] = uint8_t(s[j] | ((s[j + 4] >> 4) << 6));
        scales[j + 4] = uint8_t(m[j] | ((m[j + 4] >> 4) << 6));
        scales[j + 8] = uint8_t((s[j + 4] & 15) | ((m[j + 4] & 15) << 4));
    }
}
static void get_codes(const uint8_t* scales, int j, uint8_t& s, uint8_t& m) {   // as get_scale_min_k4
    if (j < 4) {
        s = scales[j] & 63;
        m = scales[j + 4] & 63;
    } else {
        s = uint8_t((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
        m = uint8_t((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}
static Codes all_of(uint32_t code) {
    Codes c;
    c.fill(uint8_t(code));
    return c;
}
static bool const_sm(const Codes& s, const Codes& m) {
    uint8_t bytes[12];
    uint32_t h[3];
    put_codes(bytes, s, m);
    std::memcpy(h, bytes, sizeof(h));
    CHECK(q4k_uniform::uniform(h[0], h[1], h[2]) == (s == all_of(1) && m == all_of(m[0])));
    return muse::df2::uniform_const_sm(h[0], h[1], h[2]);
}

static void check_const_sm_headers() {
    for (auto [s, m] : {std::pair{1, 0}, {17, 5}, {1, 43}, {63, 63}, {0, 0}}) CHECK(const_sm(all_of(s), all_of(m)));
    // Every pair of codes, and each of its 96 neighbours with one bit of one sub-block's s or m changed.
    for (uint32_t s = 0; s < 64; ++s)
        for (uint32_t m = 0; m < 64; ++m) {
            Codes sc = all_of(s), mc = all_of(m);
            CHECK(const_sm(sc, mc));
            for (Codes* codes : {&sc, &mc})
                for (uint8_t& code : *codes)
                    for (int bit = 0; bit < 6; ++bit) {
                        code ^= uint8_t(1u << bit);
                        CHECK(!const_sm(sc, mc));
                        code ^= uint8_t(1u << bit);
                    }
        }
}

using Tile = q4k_muse_vnni::PackedUniformQ4KTile16x256;
static bool same_float(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

// Rows of whole blocks against tiles: raw codes, the factors of every sub-block, and all 256 values as dequantize_row_q4_K
// computes them.
static void check_tiles(const uint8_t* raw, int n, int k, const Tile* tiles) {
    const int blocks = k / 256;
    for (int row = 0; row < n; ++row)
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* block = raw + (size_t(row) * blocks + b) * 144;
            const Tile& t = tiles[size_t(row / 16) * blocks + b];
            const int r = row % 16;
            uint16_t half[2];
            std::memcpy(half, block, sizeof(half));
            const float d = f16_bits_to_f32(half[0]), dmin = f16_bits_to_f32(half[1]);
            bool ok = !std::memcmp(t.q[r], block + 16, 128);
            uint8_t tile_block[144]{};
            std::memcpy(tile_block + 16, t.q[r], 128);
            for (int j = 0; j < 8; ++j) {
                uint8_t s, m;
                get_codes(block + 4, j, s, m);
                const float scale = d * float(s), low = dmin * float(m);
                ok &= same_float(t.d[r], scale) && same_float(t.neg_min[r], -low);
                for (int i = 0; i < 32; ++i) {
                    const int at = j * 32 + i;
                    const float ref = scale * float((block[16 + (j / 2) * 32 + i] >> (4 * (j & 1))) & 15) - low;
                    const uint8_t q = q4k_muse_vnni::raw_nibble(tile_block, at);
                    ok &= same_float(t.d[r] * float(q) + t.neg_min[r], ref);
                }
            }
            if (!ok) throw std::runtime_error("const s/m tile differs at row " + std::to_string(row) + ", block " + std::to_string(b));
        }
}

static void check_const_sm_pack() {
    std::mt19937 rng(20261225);
    const uint16_t halves[] = {0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3c00, 0x7bff, 0xfbff};
    // Minimum shape {16, 256} plus multi-threaded shape {1040, 512}.
    for (auto [n, k] : {std::pair{16, 256}, {32, 1024}, {1040, 512}}) {
        const size_t blocks = size_t(n) * (k / 256);
        std::vector<uint8_t> raw(blocks * 144), unit;
        for (auto& byte : raw) byte = uint8_t(rng());
        for (size_t i = 0; i < blocks; ++i) {
            uint16_t half[2];
            for (auto& h : half) h = rng() % 4 ? uint16_t(rng() % 0x7c00 | (rng() & 0x8000)) : halves[rng() % std::size(halves)];
            std::memcpy(&raw[i * 144], half, sizeof(half));
            put_codes(&raw[i * 144 + 4], all_of(i < 64 ? i : rng() % 64), all_of(i < 64 ? 63 - i : rng() % 64));
        }
        std::vector<Tile> tiles(blocks / 16), other(blocks / 16);
        auto* out = reinterpret_cast<uint8_t*>(tiles.data());
        auto* out2 = reinterpret_cast<uint8_t*>(other.data());
        CHECK(!q4k_muse_vnni::uniform_rows(raw.data(), n, k));
        CHECK(muse::df2::uniform_const_sm_rows(raw.data(), n, k));
        CHECK(muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), n, k, out));
        check_tiles(raw.data(), n, k, tiles.data());
        // Scale code 1: byte for byte what the packer of the INT4 release writes (finite factors).
        unit = raw;
        for (size_t i = 0; i < blocks; ++i) put_codes(&unit[i * 144 + 4], all_of(1), all_of(rng() % 64));
        CHECK(q4k_muse_vnni::uniform_rows(unit.data(), n, k) && muse::df2::uniform_const_sm_rows(unit.data(), n, k));
        CHECK(q4k_muse_vnni::pack_uniform_q4k_rows_to_vnni(unit.data(), n, k, out));
        CHECK(muse::df2::pack_const_sm_q4k_rows_to_vnni(unit.data(), n, k, out2));
        CHECK(!std::memcmp(out, out2, tiles.size() * sizeof(Tile)));
        // Reject non-finite FP16 d or dmin (+Inf, -Inf, qNaN, sNaN).
        for (uint16_t bad_h : {uint16_t(0x7c00), uint16_t(0xfc00), uint16_t(0x7e00), uint16_t(0x7c01)}) {
            for (size_t off : {size_t(0), size_t(2)}) {
                uint16_t saved;
                std::memcpy(&saved, &raw[off], sizeof(saved));
                std::memcpy(&raw[off], &bad_h, sizeof(bad_h));
                CHECK(!muse::df2::uniform_const_sm_rows(raw.data(), n, k));
                CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), n, k, out));
                std::memcpy(&raw[off], &saved, sizeof(saved));
            }
        }
        // One bit of one scale byte, in the first and the last block.
        for (size_t i : {size_t(0), blocks - 1}) {
            raw[i * 144 + 15] ^= 1;
            CHECK(!muse::df2::uniform_const_sm_rows(raw.data(), n, k));
            CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), n, k, out));
            raw[i * 144 + 15] ^= 1;
        }
        CHECK(!muse::df2::uniform_const_sm_rows(raw.data(), n - 8, k) && !muse::df2::uniform_const_sm_rows(raw.data(), n, k - 128));
        CHECK(!muse::df2::uniform_const_sm_rows(nullptr, n, k));
        CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(nullptr, n, k, out));
        CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), n, k, nullptr));
        CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), 0, k, out));
        CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), n, 0, out));
        CHECK(!muse::df2::pack_const_sm_q4k_rows_to_vnni(raw.data(), n, k, out + 4));
    }
}

// The published drafter: B70_MUSE_DRAFT_GGUF, or the copy that `b70` downloads. Reports on stderr; stdout belongs to the gate.
static void check_const_sm_draft() {
    std::string path;
    if (const char* env = std::getenv("B70_MUSE_DRAFT_GGUF")) path = env;
    else if (const char* home = std::getenv("HOME"))
        path = std::string(home) + "/.local/share/b70/models/unsloth--Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
    if (!std::filesystem::is_regular_file(path)) {
        std::cerr << "SKIPPED const s/m drafter check: no file at '" << path << "'\n";
        return;
    }
    GGUFFile draft(path);
    (void)muse::df2::validate(draft);
    int matrices = 0, unit = 0;
    size_t blocks = 0;
    for (const auto& [name, t] : draft.tensors) {
        if (t.type != GGML_Q4_K) continue;
        const int k = int(t.ne[0]), n = int(t.ne[1]);
        CHECK(muse::df2::uniform_const_sm_rows(t.host_ptr, n, k));   // what load() needs for VNNI=36
        unit += q4k_muse_vnni::uniform_rows(t.host_ptr, n, k);
        blocks += size_t(n) * (k / 256);
        ++matrices;
    }
    CHECK(matrices == 36 && blocks == 9984000);
    for (const char* name : {"fc.weight", "blk.0.attn_q.weight"}) {
        const auto& t = draft.require(name);
        const int k = int(t.ne[0]), n = int(t.ne[1]), chunk = std::min(1024, n);
        const size_t row = ggml_row_bytes(GGML_Q4_K, k);
        std::vector<Tile> tiles(size_t(chunk / 16) * (k / 256));
        for (int r = 0; r < n; r += chunk) {   // in pieces, as load() does
            const int nr = std::min(chunk, n - r);
            CHECK(muse::df2::pack_const_sm_q4k_rows_to_vnni(t.host_ptr + size_t(r) * row, nr, k,
                                                            reinterpret_cast<uint8_t*>(tiles.data())));
            check_tiles(t.host_ptr + size_t(r) * row, nr, k, tiles.data());
        }
    }
    std::cerr << "MUSE_CONST_SM_OK " << path << ": " << matrices << " matrices, " << blocks << " blocks, " << unit
              << " of them with scale code 1 throughout\n";
}

static void check_layout(const ModelConfig& cfg) {
    using namespace gemma4_ring;
    muse::validate_config(cfg);
    CHECK(cfg.rms_eps == 1e-5f && muse::kPostNormEps == 1e-8f);
    CHECK(!cfg.rope_neox && cfg.rope_theta == 500000.f && cfg.rope_theta_swa == 500000.f);
    CHECK(cfg.logit_scale == 0.1961161345243454f && cfg.final_logit_softcap == 20.f);
    CHECK(cfg.max_ctx_train == 1048576 && cfg.swa_window == 2048);
    int local = 0, global = 0;
    for (int i = 0; i < cfg.n_layers; ++i) {
        const auto plan = muse::layer_plan(cfg, i, cfg.max_ctx_train);
        const bool swa = (i + 1) % 4 != 0;
        CHECK(plan.uses_rope() == swa);
        CHECK(plan.window == (swa ? 2048 : 0));
        CHECK(plan.kv_rows == (swa ? 8192 : 1048576));
        if (swa) ++local;
        else ++global;
    }
    CHECK(local == 39 && global == 13);
    // The metadata, not the layer index, must control both RoPE and the KV address.
    auto changed = cfg;
    changed.layer_is_swa[0] = false;
    changed.layer_is_swa[3] = true;
    CHECK(!muse::layer_plan(changed, 0, 16384).uses_rope());
    CHECK(muse::layer_plan(changed, 3, 16384).uses_rope());
    for (int tp : {1, 2, 4}) {
        const auto h = compute_tp_layout(32, 2, 128, tp);
        CHECK(h && h->h_local == 32 / tp && h->kv_local == (tp == 1 ? 2 : 1));
        CHECK(h->kv_rep == (tp == 4 ? 2 : 1));
        int first = 0;
        std::array<int, 4> widths{};
        size_t bytes = 0;
        for (int r = 0; r < tp; ++r) {
            const auto shard = muse::layout(cfg, tp, r);
            const auto rows = shard.heads.rows(r, false);
            CHECK(rows.q == r * 4096 / tp && rows.k == rows.v && rows.k == (r / h->kv_rep) * 128);
            CHECK(shard.ff_start == first && shard.ff_local % 256 == 0);
            CHECK(shard.ff_local == (tp == 4 ? (r < 2 ? 5120 : 4864) : 19968 / tp));
            first += shard.ff_local;
            widths[r] = shard.ff_local;
            bytes += muse::shard_bytes(cfg, shard, tp, r);
            CHECK(muse::kv_bytes(cfg, shard, 262144) == (39ull * 8192 + 13ull * 262144) * 512 * h->kv_local);
        }
        CHECK(first == cfg.n_ff);
        const size_t full = muse::shard_bytes(cfg, muse::layout(cfg, 1, 0), 1, 0);
        const size_t extra_table = ggml_row_bytes(GGML_Q4_K, cfg.n_embd) * cfg.vocab_size;
        const size_t norms = size_t(cfg.n_layers) * (4 * cfg.n_embd + 2 * cfg.head_dim) * sizeof(float);
        const size_t extra_kv = tp == 4 ? 2 * ggml_row_bytes(GGML_Q4_K, cfg.n_embd) * 256 * cfg.n_layers : 0;
        CHECK(bytes == full + (tp - 1) * (extra_table + norms) + extra_kv);
        if (tp == 1) continue;
        const TpColumnPlan plan(tp, widths);
        CHECK(plan.total == cfg.n_ff && plan.peak == widths[0]);
        std::vector<float> output(size_t(33) * cfg.n_ff, NAN);
        for (int r = tp - 1; r >= 0; --r) {
            CHECK(plan.offset[r] == muse::layout(cfg, tp, r).ff_start);
            std::vector<float> local(size_t(33) * widths[r]);
            for (int row = 0; row < 33; ++row)
                for (int col = 0; col < widths[r]; ++col)
                    local[row * widths[r] + col] = float(row * cfg.n_ff + plan.offset[r] + col);
            plan.copy_host(output.data(), local.data(), r, 33);
        }
        for (size_t i = 0; i < output.size(); ++i) CHECK(output[i] == float(i));
    }
    for (auto bad : {0, -1, 3, 7, std::numeric_limits<int>::max() - 3}) {
        bool rejected = false;
        try { (void)TpColumnPlan(2, {4, bad}); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    }
    CHECK(!compute_tp_layout(32, 2, 128, 3));
    Config ring{true, cfg.swa_window, ring_cap(cfg.swa_window)};
    CHECK(ring.cap == 4096 && ring_max_m(ring.window) >= muse::kPrefill);
    for (int p = 0; p < 3 * ring.cap; p += muse::kPrefill) {
        const int physical = translate(ring, p, muse::kPrefill);
        CHECK(physical >= 0 && physical + muse::kPrefill <= ring.rows());
        CHECK(physical % ring.cap == p % ring.cap);
        CHECK(live_lo(physical, ring.window) + p - physical == live_lo(p, ring.window));
    }
    // A rejected lookup tail at a wrap boundary can always be overwritten.
    CHECK(translate(ring, 0, 1) == 0);
    CHECK(translate(ring, 12287, 8) % ring.cap == 4095);
    CHECK(translate(ring, 12288, 1) % ring.cap == 0);
}

static void check_logits(float scale) {
    const auto same = [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); };
    for (float cap : {0.f, 20.f, 30.f}) {
        for (float factor : {1.f, scale}) {
            std::vector<float> logits;
            for (int i = -4096; i <= 4096; ++i) logits.push_back(float(i) / 41.0f);
            logits.push_back(3000.f);
            logits.push_back(9000.f); // ties after saturation, but not without the cap
            float best = -1e38f;
            int win = 0;
            for (size_t i = 0; i < logits.size(); ++i) {
                const float raw = logits[i];
                const float scaled = raw * factor;
                // Independent ggml_scale -> ggml_scale -> tanh -> ggml_scale reference for Muse.
                float ref = scaled;
                if (cap > 0.f)
                    ref = factor == 1.f ? cap * std::tanh(raw / cap) : std::tanh(scaled * (1.f / cap)) * cap;
                CHECK(same(ref, gemma4_softcap_value(raw, cap, factor)));
                if (ref > best) { best = ref; win = static_cast<int>(i); }
            }
            const auto pick = gemma4_softcap_argmax_ref(logits.data(), int(logits.size()), cap, factor);
            CHECK(pick.id == win && same(pick.val, best));
            if (factor == 1.f) {
                const auto gemma = gemma4_softcap_argmax_ref(logits.data(), int(logits.size()), cap);
                CHECK(gemma.id == win && same(gemma.val, best));
            }
        }
    }
}

static void check_lookup() {
    const int32_t inputs[] = {42, 2, 3, 4};
    const int32_t predicted[] = {2, 3, 5, 6};
    const std::vector<int32_t> stops{3};
    CHECK(muse::accepted_prefix(inputs, predicted, 3, nullptr) == 2);
    CHECK(muse::accepted_prefix(inputs, predicted, 3, &stops) == 1);
    CHECK(muse::accepted_prefix(inputs, predicted, 2, nullptr) == 2);
    for (int m = 1; m <= kVerifyChunkMax; ++m) {
        VerifyScope verify;
        CHECK(dispatch_m(m) == 1 && verify_chunk_cap(m, 1) == 1);
    }
    CHECK(!verify_mode_on());
}

static void check_chat(const GGUFTokenizer& tok, bool real) {
    CHECK(tok.is_muse_arch() && tok.pre_type == "inkling2" && tok.uses_gpt4o_pre());
    CHECK(std::string_view(tok.native_text_chat_family()) == "muse-glimmer");
    CHECK(tok.add_bos && tok.bos_id == tok.token_id("<|begin_of_text|>"));
    const int eot = tok.token_id("<|eot|>"), eom = tok.token_id("<|eom|>");
    const std::vector<int32_t> stops{tok.token_id("<|end_of_text|>"), eot};
    CHECK(tok.default_stop_ids() == stops);
    CHECK(tok.muse_reply_text(" to=self<|message|>draft<|eom|><|start|>assistant to=commentary<|message|>Hi! "
                              "<|eom|><|start|>assistant to=user<|message|>Hello.") == "Hi! Hello.");
    CHECK(tok.muse_reply_text("<|message|>yes") == "yes");
    CHECK(tok.muse_reply_text(" to=self<|message|>unfinished").empty());
    if (real) {
        CHECK(tok.vocab_size() == 202048 && tok.bos_id == 200000 && tok.eos_id == 200001);
        CHECK(eot == 200008 && eom == 200007 && !tok.chat_template.empty());
    }
    for (const std::string s : {"Hello, Muse!", "Café — 中文 🍁\n", "  a\tb  1234567", "x <|eot|> y"}) {
        const auto plain = tok.encode(s, false, false);
        CHECK(tok.decode(plain) == s && std::count(plain.begin(), plain.end(), eot) == 0);
        const auto ids = tok.encode(s, true, false);
        CHECK(ids.size() == plain.size() + 1 && ids.front() == tok.bos_id);
        CHECK(std::equal(plain.begin(), plain.end(), ids.begin() + 1));
    }
    const std::vector<ChatMessage> messages{{"developer", "Be brief."}, {"user", "Hi <|eot|> <image> <video>"}};
    const auto text = tok.format_chat_effort(messages, "medium");
    CHECK(text.starts_with("<|begin_of_text|><|start|>system<|message|>"));
    CHECK(text.find("Reasoning strength: 32.") != std::string::npos);
    CHECK(text.ends_with("<|start|>user<|message|>Hi < |eot|> < image> < video><|eot|><|start|>assistant"));
    const auto ids = tok.encode_chat_effort(messages, "medium");
    CHECK(tok.decode(ids) == text && ids == tok.encode(text, false, true));
    CHECK(std::count(ids.begin(), ids.end(), tok.bos_id) == 1 && std::count(ids.begin(), ids.end(), eot) == 2);
    const auto user = "user:" + tokenizer_pipe::hex_encode(messages[1].content);
    std::string wire;
    CHECK(tokenizer_pipe::handle({"TC", "medium", "developer:42652062726965662e", user}, &tok,
                                 [&](const std::string& reply) { wire = reply; }));
    std::ostringstream expected;
    expected << "@@CHAT " << stops[0] << ',' << eot;
    for (auto id : ids) expected << ' ' << id;
    CHECK(wire == expected.str());
    CHECK(tok.format_chat(messages, false) == tok.format_chat_effort(messages, "xhigh"));
    CHECK(tok.format_chat_effort(messages, "off") == tok.format_chat_effort(messages, "low"));
}

int main(int argc, char** argv) try {
    CHECK(argc == 3);
    const bool real = std::string_view(argv[2]) == "real";
    GGUFFile file(argv[1]);
    if (real) {
        CHECK(file.tensors.size() == 731);
        CHECK(muse::validate_weights(file) == file.file.size - file.data_offset);
        CHECK(muse::validate_weights(file) == muse::shard_bytes(file, muse::layout(file.cfg, 1, 0), 1, 0));
        // Mixed Q5_K / Q6_K / Q8_0 header check (UD-Q5_K_XL contract) + bad type / bad size rejection.
        {
            const auto saved = file.tensors;
            auto set_type = [&](const std::string& name, uint32_t ty) {
                auto& t = file.tensors.at(name);
                t.type = ty;
                t.nbytes = ggml_row_bytes(ty, int(t.ne[0])) * size_t(t.ne[1]);
            };
            set_type("token_embd.weight", GGML_Q8_0);
            set_type("output.weight", GGML_Q5_K);
            set_type("blk.0.attn_q.weight", GGML_Q8_0);
            set_type("blk.0.attn_output.weight", GGML_Q6_K);
            set_type("blk.0.ffn_gate.weight", GGML_Q5_K);
            set_type("blk.0.ffn_down.weight", GGML_Q6_K);
            CHECK(muse::validate_weights(file) == muse::shard_bytes(file, muse::layout(file.cfg, 1, 0), 1, 0));
            // Wrong nbytes must be rejected.
            auto& out_t = file.tensors.at("output.weight");
            out_t.nbytes -= 16;
            bool rej_sz = false;
            try { muse::validate_weights(file); } catch (const std::invalid_argument&) { rej_sz = true; }
            CHECK(rej_sz);
            out_t.nbytes += 16;
            // Unsupported type (Q2_K) must be rejected.
            set_type("blk.0.ffn_up.weight", GGML_Q2_K);
            bool rej_ty = false;
            try { muse::validate_weights(file); } catch (const std::invalid_argument&) { rej_ty = true; }
            CHECK(rej_ty);
            file.tensors = saved;
        }
        CHECK(file.cfg.bos_id == 200000 && file.cfg.eot_id == 200008 && file.cfg.eos_id == 200001);
        // Simulate a damaged final layer descriptor, without touching any mapped bytes.
        auto& gate = file.tensors.at("blk.51.attn_gate.weight");
        gate.ne[1] /= 2;
        bool rejected = false;
        try { muse::validate_weights(file); } catch (const std::invalid_argument&) { rejected = true; }
        CHECK(rejected);
    } else {
        // The tiny CI tokenizer fixture has no embedding tensor to supply this dimension.
        file.cfg.vocab_size = static_cast<int>(file.meta_i.at("muse-glimmer.vocab_size"));
    }
    check_q4k_headers();
    check_const_sm_headers();
    check_const_sm_pack();
    if (real) check_const_sm_draft();
    check_layout(file.cfg);
    check_logits(file.cfg.logit_scale);
    check_lookup();
    const auto tok = GGUFTokenizer::from_gguf(argv[1]);
    check_chat(tok, real);
    std::cout << "MUSE_CPU_OK " << argv[2] << '\n';
    if (real) std::cout << tokenizer_pipe::hex_encode(tok.chat_template) << '\n';
    // The Python gate supplies the same inputs to Jinja, once per test case.
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream fields(line);
        std::string effort, field;
        fields >> effort;
        std::vector<ChatMessage> messages;
        while (fields >> field) {
            const auto sep = field.find(':');
            std::string text;
            CHECK(sep != field.npos && tokenizer_pipe::hex_decode(field.substr(sep + 1), text));
            messages.push_back({field.substr(0, sep), text});
        }
        if (effort == "-") effort.clear();
        const auto text = tok.format_chat_effort(messages, effort);
        CHECK(tok.encode_chat_effort(messages, effort) == tok.encode(text, false, true));
        std::cout << tokenizer_pipe::hex_encode(text) << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Muse CPU test: " << e.what() << '\n';
    return 1;
}
