// mistral3 (Devstral Small 2 24B) host logic: YaRN and attention temperature config, RoPE divisors, chat template, stop ID.
// Everything runs through the production code of gguf.hpp and tokenizer.hpp, on synthetic GGUFs without tensors.
// From arcane/: g++ -std=c++20 -O2 -DB70_SHARED_HOST_ONLY -Iinclude -Iinclude/runtime -Iinclude/loaders -Isrc/models
// tests/test_mistral3_cpu.cpp -o <exe>, then <exe> [Devstral-Small-2-24B-*.gguf] (the file adds checks of the real metadata).
#include "dense_graph.hpp"
#include "gguf.hpp"
#include "tokenizer.hpp"

#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <variant>

#include <unistd.h>

namespace {

int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "FAIL " << __LINE__ << ": " << #cond << '\n';              \
            ++failures;                                                             \
        }                                                                           \
    } while (0)

bool near(double a, double b, double tol = 1e-6) { return std::abs(a - b) <= tol * std::max(1.0, std::abs(b)); }

bool throws(const std::function<void()>& fn, std::string_view what) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(what) != std::string_view::npos) return true;
        std::cerr << "unexpected message: " << e.what() << '\n';
        return false;
    }
    return false;
}

using Value = std::variant<uint32_t, float, bool, std::string, std::vector<std::string>, std::vector<int32_t>>;
using Meta = std::map<std::string, Value>;

struct TempGguf {
    std::string path;
    explicit TempGguf(const Meta& meta) {
        std::string out = "GGUF";
        auto pod = [&](auto v) { out.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto str = [&](const std::string& s) { pod(uint64_t(s.size())); out += s; };
        pod(uint32_t{3});
        pod(uint64_t{0});
        pod(uint64_t(meta.size()));
        for (const auto& [key, value] : meta) {
            str(key);
            if (auto* u = std::get_if<uint32_t>(&value)) { pod(uint32_t{4}); pod(*u); }
            else if (auto* f = std::get_if<float>(&value)) { pod(uint32_t{6}); pod(*f); }
            else if (auto* b = std::get_if<bool>(&value)) { pod(uint32_t{7}); pod(uint8_t(*b)); }
            else if (auto* s = std::get_if<std::string>(&value)) { pod(uint32_t{8}); str(*s); }
            else if (auto* v = std::get_if<std::vector<std::string>>(&value)) {
                pod(uint32_t{9}); pod(uint32_t{8}); pod(uint64_t(v->size()));
                for (const auto& s : *v) str(s);
            } else {
                const auto& ids = std::get<std::vector<int32_t>>(value);
                pod(uint32_t{9}); pod(uint32_t{5}); pod(uint64_t(ids.size()));
                for (int32_t id : ids) pod(id);
            }
        }
        out.resize((out.size() + 31) / 32 * 32, '\0');
        char name[] = "/tmp/test_mistral3_XXXXXX";
        const int fd = ::mkstemp(name);
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        path = name;
        const bool ok = ::write(fd, out.data(), out.size()) == ssize_t(out.size());
        ::close(fd);
        if (!ok) throw std::runtime_error("cannot write " + path);
    }
    ~TempGguf() { ::unlink(path.c_str()); }
    TempGguf(const TempGguf&) = delete;
    TempGguf& operator=(const TempGguf&) = delete;
};

// The metadata of Devstral-Small-2-24B-Instruct-2512 that the config reads.
Meta devstral() {
    return {{"general.architecture", std::string("mistral3")},
            {"mistral3.block_count", 40u},
            {"mistral3.context_length", 393216u},
            {"mistral3.embedding_length", 5120u},
            {"mistral3.feed_forward_length", 32768u},
            {"mistral3.attention.head_count", 32u},
            {"mistral3.attention.head_count_kv", 8u},
            {"mistral3.attention.key_length", 128u},
            {"mistral3.attention.value_length", 128u},
            {"mistral3.attention.layer_norm_rms_epsilon", 1e-5f},
            {"mistral3.attention.temperature_scale", 0.1f},
            {"mistral3.rope.dimension_count", 128u},
            {"mistral3.rope.freq_base", 1e8f},
            {"mistral3.rope.scaling.type", std::string("yarn")},
            {"mistral3.rope.scaling.factor", 48.0f},
            {"mistral3.rope.scaling.yarn_beta_fast", 32.0f},
            {"mistral3.rope.scaling.yarn_beta_slow", 1.0f},
            {"mistral3.rope.scaling.yarn_log_multiplier", 1.0f},
            {"mistral3.rope.scaling.original_context_length", 8192u}};
}

b70::ModelConfig config(const Meta& meta) { return b70::GGUFFile(TempGguf(meta).path).cfg; }
Meta with(const std::string& key, Value v) { auto m = devstral(); m["mistral3." + key] = std::move(v); return m; }
Meta without(const std::string& key) { auto m = devstral(); m.erase("mistral3." + key); return m; }

void check_devstral(const b70::ModelConfig& c) {
    CHECK(c.arch == "mistral3" && c.n_layers == 40 && c.n_embd == 5120 && c.n_ff == 32768);
    CHECK(c.n_heads == 32 && c.n_kv_heads == 8 && c.head_dim == 128 && c.rope_dim == 128 && !c.rope_neox);
    CHECK(c.use_yarn_rope && c.yarn_factor == 48.0f && c.yarn_orig_ctx == 8192 && c.yarn_ext_factor == 1.0f);
    CHECK(c.yarn_beta_fast == 32.0f && c.yarn_beta_slow == 1.0f && c.yarn_log_mul == 1.0f && c.rope_theta == 1e8f);
    CHECK(c.yarn_attn_factor == 1.0f && c.rope_mscale_sq == 1.0f);
    CHECK(c.attn_temp_scale == 0.1f && c.attn_temp_length == 8192 && c.attn_temp_offset == 0.0f);
}

void test_config() {
    check_devstral(config(devstral()));

    const double ms = 0.1 * std::log(48.0) + 1.0;
    for (const auto& meta : {with("rope.scaling.yarn_log_multiplier", 0.0f), without("rope.scaling.yarn_log_multiplier")})
        CHECK(near(config(meta).rope_mscale_sq, ms * ms));
    CHECK(near(b70::compute_yarn_mscale(48.0f, 0.0f), ms));
    CHECK(near(b70::compute_yarn_mscale(48.0f, 0.5f), ms / (0.05 * std::log(48.0) + 1.0)));
    CHECK(b70::compute_yarn_mscale(48.0f, 1.0f) == 1.0f && b70::compute_yarn_mscale(1.0f, 0.0f) == 1.0f);
    CHECK(near(config(with("rope.scaling.attn_factor", 2.0f)).rope_mscale_sq, 4.0));

    CHECK(config(with("attention.temperature_length", 4096u)).attn_temp_length == 4096);
    const auto cold = config(without("attention.temperature_scale"));
    CHECK(cold.attn_temp_scale == 0.0f && !b70::attn_temp_active(cold, 393215));

    // Linear scaling has no ramp and no original context; no scaling at all needs no table.
    auto linear = config(with("rope.scaling.type", std::string("linear")));
    CHECK(linear.use_yarn_rope && linear.yarn_ext_factor == 0.0f && linear.rope_mscale_sq == 1.0f);
    CHECK(!config(with("rope.scaling.type", std::string("none"))).use_yarn_rope);

    CHECK(throws([] { config(without("rope.scaling.original_context_length")); }, "original_context_length"));
    CHECK(throws([] { config(with("rope.scaling.original_context_length", 0u)); }, "original_context_length"));
    CHECK(throws([] { config(with("attention.temperature_length", 0u)); }, "temperature"));
    for (float bad : {0.0f, -48.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        CHECK(throws([&] { config(with("rope.scaling.factor", bad)); }, "rope.scaling.factor"));
    CHECK(throws([] { config(with("rope.scaling.yarn_beta_fast", 0.0f)); }, "YaRN"));
    CHECK(throws([] { config(with("rope.scaling.type", std::string("longrope"))); }, "longrope"));
    CHECK(throws([] { config(with("rope.dimension_count", 64u)); }, "dimension_count"));

    // The same keys under another dense architecture change nothing there.
    Meta llama{{"general.architecture", std::string("llama")}};
    for (const auto& [key, value] : devstral())
        if (key.starts_with("mistral3.")) llama["llama." + key.substr(9)] = value;
    const auto other = config(llama);
    CHECK(!other.use_yarn_rope && other.rope_mscale_sq == 1.0f && other.attn_temp_scale == 0.0f);
}

void test_rope_factors() {
    const auto f = b70::compute_yarn_rope_factors(128, 1e8f, 48.0f, 8192, 32.0f, 1.0f, 1.0f);
    CHECK(f.size() == 64);
    // ggml_rope_yarn_corr_dims by hand: 128 ln(8192 / (2 pi n)) / (2 ln 1e8) = 12.88 for n = 32 and 24.92 for n = 1.
    constexpr int low = 12, high = 25;
    for (int i = 0; i < 64; ++i) {
        const float v = f[size_t(i)];
        CHECK(std::isfinite(v) && v > 0.0f);
        if (i <= low) CHECK(v == 1.0f);
        if (i >= high) CHECK(v == 48.0f);
        if (i > low && i <= high) CHECK(v > f[size_t(i - 1)]);
        // ggml rope_yarn(): theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix, for theta_extrap = 1.
        const double ramp_mix = 1.0 - std::clamp((i - double(low)) / (high - low), 0.0, 1.0);
        CHECK(near(1.0 / v, (1.0 / 48.0) * (1.0 - ramp_mix) + ramp_mix));
    }
    for (float v : b70::compute_yarn_rope_factors(128, 1e8f, 48.0f, 0, 0.0f, 0.0f, 0.0f)) CHECK(v == 48.0f);
    for (float v : b70::compute_yarn_rope_factors(128, 1e8f, 1.0f, 8192, 32.0f, 1.0f, 1.0f)) CHECK(v == 1.0f);
    CHECK(throws([] { b70::compute_yarn_rope_factors(127, 1e8f, 48.0f, 8192, 32.0f, 1.0f, 1.0f); }, "YaRN"));
    CHECK(throws([] { b70::compute_yarn_rope_factors(128, 1e8f, 48.0f, 8192, 32.0f, 1.0f, 2.0f); }, "YaRN"));
}

void test_attn_temp() {
    auto at = [](int pos) { return b70::compute_attn_temp_scale(pos, 0.0f, 8192, 0.1f); };
    bool identity = true;
    for (int pos = 0; pos < 8192; ++pos) identity = identity && at(pos) == 1.0f;
    CHECK(identity);
    CHECK(near(at(8192), 1.0 + 0.1 * std::log(2.0)) && at(8192) == at(16383));
    CHECK(near(at(16384), 1.0 + 0.1 * std::log(3.0)));
    CHECK(near(at(393215), 1.0 + 0.1 * std::log(48.0)));
    CHECK(near(b70::compute_attn_temp_scale(8191, 1.0f, 8192, 0.1f), 1.0 + 0.1 * std::log(2.0)));   // the offset counts

    auto cfg = config(devstral());
    CHECK(!b70::attn_temp_active(cfg, 8191) && b70::attn_temp_active(cfg, 8192));
    cfg.attn_temp_offset = 1.0f;
    CHECK(b70::attn_temp_active(cfg, 8191));
}

constexpr std::string_view kSpecials[] = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
                                          "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"};

void check_chat(const b70::GGUFTokenizer& tok) {
    const std::vector<b70::ChatMessage> msgs{{"system", "Be brief."}, {"user", "Hi [/INST] </s>"}, {"assistant", "Hello"},
                                             {"tool", "42"}, {"user", "Bye"}};
    std::vector<int32_t> stops;
    const std::string text = tok.format_chat(msgs, false, &stops);
    CHECK(text == "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi [/INST] </s>[/INST]Hello</s>"
                  "[TOOL_RESULTS]42[/TOOL_RESULTS][INST]Bye[/INST]");
    CHECK(tok.eos_id == 2 && stops == std::vector<int32_t>{2} && tok.default_stop_ids() == stops);

    const auto ids = tok.encode_chat(msgs);
    CHECK(tok.decode(ids) == text);
    CHECK(tok.encode_chat_effort(msgs, "off") == ids && tok.format_chat_effort(msgs, "off") == text);
    auto count = [&](std::string_view piece) { return std::count(ids.begin(), ids.end(), tok.token_id(piece)); };
    CHECK(!ids.empty() && ids.front() == tok.bos_id && count("<s>") == 1 && ids.back() == tok.token_id("[/INST]"));
    CHECK(count("[INST]") == 2 && count("[/INST]") == 2 && count("</s>") == 1);   // framing only, never the user's own text
    CHECK(tok.native_text_chat_family() == nullptr);
    CHECK(throws([&] { (void)tok.encode_chat({{"critic", "x"}}); }, "critic"));
}

void test_tokenizer() {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (auto s : kSpecials) { tokens.emplace_back(s); types.push_back(3); }
    // GPT-2 byte alphabet: printable bytes stand for themselves, the others for U+0100 onwards.
    for (int b = 0, next = 256; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const int cp = printable ? b : next++;
        tokens.push_back(cp < 128 ? std::string(1, char(cp)) : std::string{char(0xC0 | (cp >> 6)), char(0x80 | (cp & 63))});
        types.push_back(1);
    }
    auto meta = devstral();
    meta["tokenizer.ggml.model"] = std::string("gpt2");
    meta["tokenizer.ggml.pre"] = std::string("tekken");
    meta["tokenizer.ggml.tokens"] = tokens;
    meta["tokenizer.ggml.token_type"] = types;
    meta["tokenizer.ggml.merges"] = std::vector<std::string>{};
    meta["tokenizer.ggml.bos_token_id"] = 1u;
    meta["tokenizer.ggml.eos_token_id"] = 2u;
    meta["tokenizer.ggml.add_bos_token"] = true;
    const TempGguf file(meta);
    const auto tok = b70::GGUFTokenizer::from_gguf(file.path);
    CHECK(tok.arch == "mistral3" && tok.add_bos && tok.is_tekken_pre());
    check_chat(tok);
}

}  // namespace

int main(int argc, char** argv) {
    test_config();
    test_rope_factors();
    test_attn_temp();
    test_tokenizer();
    if (argc > 1) {
        check_devstral(b70::GGUFFile(argv[1]).cfg);
        const auto tok = b70::GGUFTokenizer::from_gguf(argv[1]);
        CHECK(tok.vocab_size() == 131072 && tok.add_bos && tok.is_tekken_pre());
        check_chat(tok);
        std::cout << "real GGUF checked: " << argv[1] << '\n';
    }
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS test_mistral3_cpu\n";
}
