// Host-only test of the exact layout, metadata checks and logit math used by MuseGlimmerGraph.
#include "muse_glimmer_graph.hpp"
#include "b70_cli_args.hpp"
#include "tokenizer_pipe.hpp"

#include <bit>
#include <iostream>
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
