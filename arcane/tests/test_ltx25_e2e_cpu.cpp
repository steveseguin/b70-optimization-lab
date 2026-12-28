// tests/test_ltx25_e2e_cpu.cpp — host-only gates for ltx25_e2e.hpp.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include
//       -Iarcane/include/loaders -Iarcane/src/models arcane/tests/test_ltx25_e2e_cpu.cpp -o test_ltx25_e2e_cpu
//
// The graph runs on fake backends and is compared bit for bit with the same graph built from the sampler of ltx25_model.hpp.
// The memory table is compared with the planners the real models allocate with. The factories are not compiled by this test.
#include "ltx25_e2e.hpp"        // first: it must compile on its own

#if defined(SYCL_LANGUAGE_VERSION) || defined(__SYCL_COMPILER_VERSION)
#error "ltx25_e2e.hpp must not include SYCL"
#endif

#include "ltx25_audio_vae.hpp"
#include "ltx25_model.hpp"
#include "ltx25_text_enc.hpp"
#include "ltx25_video_vae.hpp"

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sys/resource.h>

using namespace b70::ltx25;
namespace fs = std::filesystem;

static int g_failures = 0, g_checks = 0;

#define CHECK(...)                                                                     \
    do {                                                                               \
        ++g_checks;                                                                    \
        if (!(__VA_ARGS__)) {                                                          \
            ++g_failures;                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
        }                                                                              \
    } while (0)

// The expression must throw E (or a type derived from it) with `text` in its message.
#define CHECK_THROWS(E, text, ...)                                                                                           \
    do {                                                                                                                     \
        ++g_checks;                                                                                                          \
        std::string got = "no exception";                                                                                    \
        bool right_type = false;                                                                                             \
        try {                                                                                                                \
            (void)(__VA_ARGS__);                                                                                             \
        } catch (const E& e) {                                                                                               \
            right_type = true;                                                                                               \
            got = e.what();                                                                                                  \
        } catch (const std::exception& e) {                                                                                  \
            got = e.what();                                                                                                  \
        }                                                                                                                    \
        if (!right_type || got.find(text) == std::string::npos) {                                                            \
            ++g_failures;                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: wanted %s \"%s\", got: %s\n", __FILE__, __LINE__, #E, text, got.c_str());       \
        }                                                                                                                    \
    } while (0)

static bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) { return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y); });
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_config() {
    const Ltx25E2eConfig published;
    published.validate();
    CHECK(published.audio_samples() == 288480);
    CHECK(published.rgb_elems() == size_t{3} * 145 * 256 * 256);
    CHECK(published.audio_latent_elems() == size_t{8} * 151 * 16);
    const Ltx25E2eDitLimits limits = published.dit_limits();
    CHECK(limits.frames == 19 && limits.v_tokens == 1216 && limits.a_tokens == 151);
    CHECK(published.clip_a().grid.cells() == 304 && published.clip_b().grid.cells() == 1216 && published.clip_b().audio_tokens == 151);

    Ltx25E2eConfig derived;
    derived.stage_a_frames = derived.stage_a_h = derived.stage_b_w = derived.audio_frames = 0;
    CHECK_THROWS(std::invalid_argument, "stage A", derived.validate());
    derived.derive();
    derived.validate();
    CHECK(derived.stage_a_frames == 19 && derived.stage_a_h == 4 && derived.stage_b_w == 8 && derived.audio_frames == 151);
    derived.width = 768;
    derived.height = 512;
    derived.frames = 97;
    CHECK_THROWS(std::invalid_argument, "stage A", derived.validate());
    derived.derive();
    derived.validate();
    CHECK(derived.stage_a_frames == 13 && derived.stage_a_h == 8 && derived.stage_a_w == 12 && derived.stage_b_h == 16 && derived.stage_b_w == 24);
    CHECK(derived.audio_frames == 101);

    const auto refuses = [](const char* text, auto&& change) {
        Ltx25E2eConfig c;
        change(c);
        CHECK_THROWS(std::invalid_argument, text, c.validate());
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    refuses("multiples of 64", [](auto& c) { c.width = 288; });
    refuses("multiples of 64", [](auto& c) { c.height = 0; });
    refuses("multiples of 64", [](auto& c) { c.height = -64; });
    refuses("8n + 1", [](auto& c) { c.frames = 144; });
    refuses("8n + 1", [](auto& c) { c.frames = 0; });
    for (const float bad : {0.0f, -1.0f, nan, inf}) {
        refuses("fps", [&](auto& c) { c.fps = bad; });
        refuses("eta", [&](auto& c) { c.eta = bad; });
        refuses("s_noise", [&](auto& c) { c.s_noise = bad; });
    }
    refuses("eta", [](auto& c) { c.eta = 1.5f; });
    refuses("stage B", [](auto& c) { c.stage_b_h = 4; });
    refuses("audio_frames", [](auto& c) { c.audio_frames = 150; });
    refuses("audio_frames", [](auto& c) { c.fps = 25.0f; });
    refuses("48 kHz", [](auto& c) { c.audio_sample_rate = 44100; });
    refuses("channel", [](auto& c) { c.video_channels = 0; });
    refuses("sampler", [](auto& c) { c.sampler = static_cast<Ltx25Sampler>(7); });
    refuses("topology", [](auto& c) { c.topology = static_cast<Ltx25E2eTopology>(7); });
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_placement() {
    const Ltx25E2eFootprint f;
    const Ltx25E2eConfig cfg;

    // The table against the planners of the models.
    const Ltx25GemmaConfig gemma;
    CHECK(f.text_single == ltx25_text_card_bytes(gemma, 0, 48, true, 1024).total());
    CHECK(f.text_first == ltx25_text_card_bytes(gemma, 0, kLtx25E2eTextSplit, true, 1024).total());
    CHECK(f.text_second == ltx25_text_card_bytes(gemma, kLtx25E2eTextSplit, 48, false, 1024).total());
    for (int split = 1; split < 48; ++split)
        CHECK(std::max(ltx25_text_card_bytes(gemma, 0, split, true, 1024).total(), ltx25_text_card_bytes(gemma, split, 48, false, 1024).total()) >=
              std::max(f.text_first, f.text_second));
    const Ltx25ModelConfig model;
    CHECK(f.dit_block == 2 * ltx25_av_block_elems(model.block, vid::WeightLayout::Vnni16));
    CHECK(f.dit_non_block == 2 * ltx25_non_block_elems(model, vid::WeightLayout::Vnni16));
    const Ltx25E2eDitLimits limits = cfg.dit_limits();
    const Ltx25AvLimits block_limits{limits.v_tokens, limits.a_tokens, 1024, 1024, limits.ff_rows};
    Ltx25AvScratch scratch;
    Ltx25HeadScratch head;
    CHECK(f.dit_workspace > 2 * (plan_ltx25_scratch(model.block, block_limits, nullptr, scratch) +
                                 plan_ltx25_head_scratch(model, limits.frames, limits.a_tokens, 1024, limits.ff_rows, nullptr, head)));
    CHECK(f.dit_workspace > 12927885312u - 12620760320u);       // card 0 in results/ltx25-m1c-pipeline-dit-wave55.json
    const Ltx25VideoVaeConfig vae;
    CHECK(f.video_vae == plan_ltx25_video_vae(vae, ltx25_video_vae_capacity(vae, {19, 8, 8})).total());
    CHECK(f.upscaler > ltx25_upscaler_weight_bytes({}, Ltx25ConvLayout::Packed));
    CHECK(f.audio_vae > ltx25_audio_vae_weight_bytes({}, Ltx25ConvLayout::Packed));

    const std::vector<uint64_t> free6(6, 34'112'442'368), free4(4, 34'112'442'368);     // a B70 after a driver start
    const Ltx25E2ePlacement six = plan_ltx25_e2e_placement(Ltx25E2eTopology::SixCard), four = plan_ltx25_e2e_placement(Ltx25E2eTopology::FourCard);
    CHECK(six.dit_devices == std::vector<int>{0, 1, 2, 3} && six.text_devices == std::vector<int>{4} && six.aux_device == 5 && !six.sequential_aux);
    CHECK(four.dit_devices == six.dit_devices && four.text_devices == std::vector<int>{2, 3} && four.aux_device == 1 && !four.sequential_aux);
    CHECK(six.dit_split == ltx25_default_split(4) && four.dit_split == six.dit_split);
    CHECK_THROWS(std::invalid_argument, "topology", plan_ltx25_e2e_placement(static_cast<Ltx25E2eTopology>(9)));

    const uint64_t aux = f.upscaler + f.video_vae + f.audio_vae, reserve = uint64_t{1} << 30;
    const std::vector<uint64_t> b6 = verify_ltx25_e2e_vram_plan(six, free6), b4 = verify_ltx25_e2e_vram_plan(four, free4);
    CHECK(b6[0] == 10 * f.dit_block + f.dit_non_block + f.dit_workspace && b6[1] == 13 * f.dit_block + f.dit_workspace && b6[4] == f.text_single && b6[5] == aux);
    CHECK(b4[0] == b6[0] && b4[1] == b6[1] + aux && b4[2] == b6[2] + f.text_first && b4[3] == b6[3] + f.text_second);

    // Exactly enough passes on every card, one byte less does not.
    for (size_t i = 0; i < 4; ++i) {
        std::vector<uint64_t> tight = b4;
        for (uint64_t& v : tight) v += reserve;
        (void)verify_ltx25_e2e_vram_plan(four, tight);
        --tight[i];
        CHECK_THROWS(std::runtime_error, ("device " + std::to_string(i)).c_str(), verify_ltx25_e2e_vram_plan(four, tight));
    }
    CHECK_THROWS(std::runtime_error, "device 0", verify_ltx25_e2e_vram_plan(four, std::vector<uint64_t>(4, 0)));
    CHECK_THROWS(std::invalid_argument, "out of range", verify_ltx25_e2e_vram_plan(six, free4));
    CHECK_THROWS(std::invalid_argument, "out of range", verify_ltx25_e2e_vram_plan(four, {}));
    Ltx25E2ePlacement p = four;
    p.sequential_aux = true;
    CHECK(verify_ltx25_e2e_vram_plan(p, free4)[1] == b6[1] + f.video_vae);
    const auto refuses = [&](const char* text, auto&& change) {
        Ltx25E2ePlacement bad = four;
        change(bad);
        CHECK_THROWS(std::invalid_argument, text, verify_ltx25_e2e_vram_plan(bad, free4));
    };
    refuses("twice", [](auto& b) { b.dit_devices[1] = 0; });
    refuses("twice", [](auto& b) { b.text_devices = {2, 2}; });
    refuses("out of range", [](auto& b) { b.aux_device = -1; });
    refuses("48 blocks", [](auto& b) { b.dit_split[0] = 11; });
    refuses("needs a block", [](auto& b) { b.dit_split = {0, 23, 13, 12}; });
    refuses("one or two", [](auto& b) { b.text_devices.clear(); });
    refuses("one block count", [](auto& b) { b.dit_split.pop_back(); });
    Ltx25E2eFootprint huge;
    huge.dit_block = std::numeric_limits<uint64_t>::max() / 2;
    CHECK_THROWS(std::overflow_error, "overflow", verify_ltx25_e2e_vram_plan(four, free4, reserve, huge));
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_noise() {
    using S = Ltx25NoiseStream;
    const auto make = [](uint64_t seed, S stream, uint64_t step, size_t nv, size_t na) {
        std::pair<std::vector<float>, std::vector<float>> out{std::vector<float>(nv), std::vector<float>(na)};
        Ltx25E2eNoise(seed).fill(stream, step, out.first, out.second);
        return out;
    };
    const auto base = make(42, S::StageAInit, 0, 200001, 200001);
    CHECK(same_bits(base.first, make(42, S::StageAInit, 0, 200001, 0).first));
    CHECK(same_bits(std::span(base.first).first(777), make(42, S::StageAInit, 0, 777, 5).first));

    // Every key differs from every other one, also where the fields of two keys add up to the same number.
    std::vector<std::vector<float>> all = {base.first, base.second};
    for (const uint64_t seed : {uint64_t{42}, uint64_t{43}, uint64_t{0}, ~uint64_t{0}})
        for (const S s : {S::StageAInit, S::StageAStep, S::StageBInit, S::StageBStep, S::VideoVaeInit})
            for (uint64_t step = 0; step < 4; ++step) {
                if (seed == 42 && s == S::StageAInit && step == 0) continue;
                auto [v, a] = make(seed, s, step, 512, 512);
                all.push_back(std::move(v));
                all.push_back(std::move(a));
            }
    size_t repeated = 0;
    for (size_t i = 0; i < all.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            for (size_t k = 0; k < 512; ++k) repeated += all[i][k] == all[j][k];
    CHECK(all.size() == 160 && repeated < 40);       // 6.5 million pairs; a shared stream would add 512

    for (const std::vector<float>* v : {&base.first, &base.second}) {
        double m1 = 0, m2 = 0, m4 = 0, lag = 0;
        for (size_t i = 0; i < v->size(); ++i) {
            const double x = (*v)[i];
            m1 += x;
            m2 += x * x;
            m4 += x * x * x * x;
            if (i) lag += x * (*v)[i - 1];
        }
        const double n = static_cast<double>(v->size());
        CHECK(detail::all_finite(*v) && std::abs(m1 / n) < 0.012 && std::abs(m2 / n - 1) < 0.016 && std::abs(m4 / n - 3) < 0.12 && std::abs(lag / n) < 0.012);
    }
    double cross = 0;
    for (size_t i = 0; i < base.first.size(); ++i) cross += double{base.first[i]} * base.second[i];
    CHECK(std::abs(cross / static_cast<double>(base.first.size())) < 0.012);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fake backends. They record their calls and compute something that depends on every input.
// ---------------------------------------------------------------------------------------------------------------------
struct Fakes {
    std::vector<std::string> calls;
    std::vector<float> sigmas;
    std::string poison;                     // the call whose output gets a NaN
    int prompt_rows = 3, sample_error = 0, vae_channels = 128;
    std::vector<float> seen_x_t;

    void done(const std::string& name, std::span<float> out) {
        calls.push_back(name);
        if (name == poison) out[out.size() / 2] = std::numeric_limits<float>::quiet_NaN();
    }
};

static void fake_velocity(std::span<const float> v, std::span<const float> a, float sigma, std::span<float> dv, std::span<float> da) {
    for (size_t i = 0; i < v.size(); ++i) dv[i] = 0.7f * v[i] - 0.2f * a[i % a.size()] + 0.1f * sigma;
    for (size_t i = 0; i < a.size(); ++i) da[i] = 0.4f * a[i] + 0.3f * v[i % v.size()] - 0.2f * sigma;
}
static void fake_unnorm(std::span<const float> in, std::span<float> out) { std::transform(in.begin(), in.end(), out.begin(), [](float x) { return 2.5f * x + 0.25f; }); }
static void fake_norm(std::span<const float> in, std::span<float> out) { std::transform(in.begin(), in.end(), out.begin(), [](float x) { return (x - 0.25f) / 2.5f; }); }
static void fake_upscale(std::span<const float> in, std::span<float> out, const Ltx25E2eGrid& g) {
    const size_t w = static_cast<size_t>(g.width), h = static_cast<size_t>(g.height), planes = in.size() / (w * h);
    for (size_t p = 0; p < planes; ++p)
        for (size_t y = 0; y < 2 * h; ++y)
            for (size_t x = 0; x < 2 * w; ++x) out[(p * 2 * h + y) * 2 * w + x] = in[(p * h + y / 2) * w + x / 2] + 0.01f * static_cast<float>(x % 2);
}
static void fake_decode(std::span<const float> latent, std::span<const float> x_t, std::span<float> rgb) {
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = std::clamp(0.3f * latent[i % latent.size()] + 0.1f * x_t[i], -1.0f, 1.0f);
}
static void fake_audio(std::span<const float> latent, std::span<float> out) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = std::clamp(0.2f * latent[i % latent.size()], -1.0f, 1.0f);
}

struct FakeText : Ltx25TextBackend {
    Fakes& f;
    explicit FakeText(Fakes& fakes) : f(fakes) {}
    Ltx25EncodedPrompt encode(const std::vector<int>& tokens) override {
        Ltx25EncodedPrompt p{std::vector<float>(tokens.size() * 4, 0.5f), std::vector<float>(tokens.size() * 2, 0.25f), f.prompt_rows, 4, 2};
        f.done("encode", p.audio);
        return p;
    }
};
struct FakeDit : Ltx25DitBackend {
    Fakes& f;
    std::string clip;
    explicit FakeDit(Fakes& fakes) : f(fakes) {}
    void set_context(const Ltx25EncodedPrompt& p) override { f.calls.push_back("context " + std::to_string(p.rows)); }
    void set_clip(const Ltx25E2eClip& c) override {
        clip = std::to_string(c.grid.frames) + "x" + std::to_string(c.grid.height) + "x" + std::to_string(c.grid.width) + "/" + std::to_string(c.audio_tokens);
        f.calls.push_back("clip " + clip);
    }
    void forward(std::span<const float> v, std::span<const float> a, float sigma, std::span<float> dv, std::span<float> da) override {
        fake_velocity(v, a, sigma, dv, da);
        f.sigmas.push_back(sigma);
        f.done("forward " + clip, da);
    }
};
struct FakeAux : Ltx25AuxBackend {
    Fakes& f;
    explicit FakeAux(Fakes& fakes) : f(fakes) {}
    int video_in_channels() const override { return f.vae_channels; }
    void un_normalize_video_latent(std::span<const float> in, std::span<float> out) const override {
        fake_unnorm(in, out);
        f.calls.push_back("unnorm " + std::to_string(in.size()));
    }
    void normalize_video_latent(std::span<const float> in, std::span<float> out) const override {
        fake_norm(in, out);
        f.calls.push_back("norm " + std::to_string(in.size()));
    }
    void upscale_video_latent(std::span<const float> in, std::span<float> out, const Ltx25E2eGrid& g) override {
        CHECK(in.size() == 128 * g.cells() && out.size() == 4 * in.size());
        fake_upscale(in, out, g);
        f.done("upscale", out);
    }
    void decode_video(std::span<const float> latent, std::span<const float> x_t, std::span<float> rgb, const Ltx25E2eGrid& g, Ltx25E2eVideoTimings* t) override {
        CHECK(latent.size() == 128 * g.cells() && x_t.size() == rgb.size() && t != nullptr);
        fake_decode(latent, x_t, rgb);
        f.seen_x_t.assign(x_t.begin(), x_t.end());
        t->diffusion_ms = 7.0;
        f.done("video", rgb);
    }
    int decode_audio(std::span<const float> latent, int frames, std::span<float> out, Ltx25E2eAudioTimings* t) override {
        CHECK(latent.size() == size_t{8} * static_cast<size_t>(frames) * 16 && t != nullptr);
        fake_audio(latent, out);
        t->bwe_ms = 3.0;
        f.done("audio", out);
        return static_cast<int>(out.size() / 2) + f.sample_error;
    }
};

static Ltx25E2eConfig small_config() {
    Ltx25E2eConfig c;
    c.width = 128;
    c.height = 64;
    c.frames = 17;
    c.derive();
    return c;
}

static Ltx25E2eResult run(Fakes& f, const Ltx25E2eConfig& c, const Ltx25E2eNoiseOverrides* o = nullptr, const std::vector<int>& tokens = {2, 5, 9}) {
    FakeText text(f);
    FakeDit dit(f);
    FakeAux aux(f);
    return run_ltx25_e2e(text, dit, aux, tokens, c, o);
}

using StepNoise = std::function<void(int, std::span<float>, std::span<float>)>;

// The expected result, on the sampler and the noising of ltx25_model.hpp.
static Ltx25E2eResult reference(const Ltx25E2eConfig& c, const StepNoise& init, const StepNoise& step_a, const StepNoise& step_b, std::span<const float> x_t) {
    Ltx25E2eResult r;
    Ltx25DenoiseWork work;
    const auto forward = [](int, std::span<const float> v, std::span<const float> a, float sigma, std::span<float> dv, std::span<float> da) { fake_velocity(v, a, sigma, dv, da); };
    r.video_latent_a.resize(128 * c.grid_a().cells());
    r.audio_latent_a.resize(c.audio_latent_elems());
    init(0, r.video_latent_a, r.audio_latent_a);
    ltx25_denoise(forward, r.video_latent_a, r.audio_latent_a, SIGMAS_A, {c.sampler, c.eta, c.s_noise, step_a}, work);
    std::vector<float> small(r.video_latent_a.size()), big(4 * small.size()), nv(big.size()), na(r.audio_latent_a.size());
    fake_unnorm(r.video_latent_a, small);
    fake_upscale(small, big, c.grid_a());
    r.video_latent_b.resize(big.size());
    fake_norm(big, r.video_latent_b);
    r.audio_latent_b = r.audio_latent_a;
    init(1, nv, na);
    flow_add_noise(r.video_latent_b, nv, SIGMAS_B[0]);
    flow_add_noise(r.audio_latent_b, na, SIGMAS_B[0]);
    ltx25_denoise(forward, r.video_latent_b, r.audio_latent_b, SIGMAS_B, {c.sampler, c.eta, c.s_noise, step_b}, work);
    fake_unnorm(r.video_latent_b, big);
    r.rgb_frames.resize(c.rgb_elems());
    fake_decode(big, x_t, r.rgb_frames);
    r.audio_48k.resize(2 * static_cast<size_t>(c.audio_samples()));
    fake_audio(r.audio_latent_b, r.audio_48k);
    return r;
}

static bool same_result(const Ltx25E2eResult& a, const Ltx25E2eResult& b) {
    return same_bits(a.video_latent_a, b.video_latent_a) && same_bits(a.audio_latent_a, b.audio_latent_a) && same_bits(a.video_latent_b, b.video_latent_b) &&
           same_bits(a.audio_latent_b, b.audio_latent_b) && same_bits(a.rgb_frames, b.rgb_frames) && same_bits(a.audio_48k, b.audio_48k);
}

static void test_graph() {
    using S = Ltx25NoiseStream;
    for (const Ltx25Sampler sampler : {Ltx25Sampler::EulerAncestral, Ltx25Sampler::Euler}) {
        Ltx25E2eConfig c = small_config();
        c.sampler = sampler;
        c.eta = 0.75f;
        c.s_noise = 1.25f;
        c.seed = 1234;
        const Ltx25E2eNoise noise(c.seed);
        std::vector<float> x_t(c.rgb_elems());
        noise.fill(S::VideoVaeInit, 0, x_t);
        Fakes f;
        const Ltx25E2eResult r = run(f, c);
        CHECK(same_result(r, reference(
                                 c, [&](int stage, auto v, auto a) { noise.fill(stage == 0 ? S::StageAInit : S::StageBInit, 0, v, a); },
                                 [&](int i, auto v, auto a) { noise.fill(S::StageAStep, static_cast<uint64_t>(i), v, a); },
                                 [&](int i, auto v, auto a) { noise.fill(S::StageBStep, static_cast<uint64_t>(i), v, a); }, x_t)));
        CHECK(same_bits(f.seen_x_t, x_t));

        std::vector<std::string> want = {"encode", "context 3", "clip 3x1x2/18"};
        want.insert(want.end(), 8, "forward 3x1x2/18");
        for (const char* s : {"unnorm 768", "upscale", "norm 3072", "clip 3x2x4/18", "forward 3x2x4/18", "forward 3x2x4/18", "forward 3x2x4/18", "unnorm 3072", "video", "audio"})
            want.push_back(s);
        CHECK(f.calls == want);
        std::vector<float> sigmas(SIGMAS_A.begin(), SIGMAS_A.end() - 1);
        sigmas.insert(sigmas.end(), SIGMAS_B.begin(), SIGMAS_B.end() - 1);
        CHECK(f.sigmas == sigmas);

        CHECK(r.frames == 17 && r.height == 64 && r.width == 128 && r.audio_samples == 69 * 480 && r.audio_sample_rate == 48000);
        const Ltx25E2eTimings& t = r.timings;
        const double sum = t.text_encode_ms + t.dit_context_ms + t.stage_a_ms + t.upscale_handoff_ms + t.stage_b_ms + t.video_vae_ms + t.audio_vae_ms;
        CHECK(std::abs(t.total_generate_ms - sum) < 1e-9 && t.stage_a_ms > 0.0 && t.video_vae_ms > 0.0 && t.export_ms == 0.0);
        CHECK(t.video_detail.diffusion_ms == 7.0 && t.audio_detail.bwe_ms == 3.0);

        Fakes again;
        CHECK(same_result(r, run(again, c)));
        c.seed = 1235;
        Fakes other;
        CHECK(!same_result(r, run(other, c)));
    }
}

static void test_overrides() {
    const Ltx25E2eConfig c = small_config();
    std::vector<std::string> asked;
    // A different constant per stream and step, so a mixed-up callback changes the result.
    const auto constant = [&](std::string name, float base) {
        return [&asked, name, base](int i, std::span<float> v, std::span<float> a) {
            asked.push_back(name + std::to_string(i));
            for (size_t k = 0; k < v.size(); ++k) v[k] = base + 0.1f * static_cast<float>(i) + 0.001f * static_cast<float>(k % 7);
            for (size_t k = 0; k < a.size(); ++k) a[k] = -base - 0.1f * static_cast<float>(i) - 0.002f * static_cast<float>(k % 5);
        };
    };
    const StepNoise init_a = constant("A", 0.5f), init_b = constant("B", -0.5f), step_a = constant("a", 0.2f), step_b = constant("b", 0.9f);
    Ltx25E2eNoiseOverrides o;
    o.stage_a_init = [&](auto v, auto a) { init_a(0, v, a); };
    o.stage_b_init = [&](auto v, auto a) { init_b(0, v, a); };
    o.stage_a_step = step_a;
    o.stage_b_step = step_b;
    o.video_vae_init = [&](std::span<float> x) {
        asked.push_back("V");
        std::fill(x.begin(), x.end(), 0.125f);
    };
    Fakes f;
    const Ltx25E2eResult r = run(f, c, &o);
    // The last step of a stage ends at sigma 0 and takes no noise.
    CHECK(asked == std::vector<std::string>{"A0", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "B0", "b0", "b1", "V"});
    const std::vector<float> x_t(c.rgb_elems(), 0.125f);
    CHECK(same_result(r, reference(c, [&](int stage, auto v, auto a) { (stage == 0 ? init_a : init_b)(0, v, a); }, step_a, step_b, x_t)));

    // One callback alone leaves the other streams on the generator.
    Ltx25E2eNoiseOverrides only_vae;
    only_vae.video_vae_init = [](std::span<float> x) { std::fill(x.begin(), x.end(), 0.0f); };
    Fakes f1, f2;
    const Ltx25E2eResult plain = run(f1, c), changed = run(f2, c, &only_vae);
    CHECK(same_bits(plain.video_latent_b, changed.video_latent_b) && same_bits(plain.audio_48k, changed.audio_48k) && !same_bits(plain.rgb_frames, changed.rgb_frames));
}

static void test_graph_failures() {
    const Ltx25E2eConfig c = small_config();
    const auto fails = [&](const char* text, size_t calls, auto&& change) {
        Fakes f;
        change(f);
        CHECK_THROWS(std::runtime_error, text, run(f, c));
        CHECK(f.calls.size() == calls);         // nothing runs after the fault
    };
    fails("audio prompt", 1, [](Fakes& f) { f.poison = "encode"; });
    fails("stage A audio", 11, [](Fakes& f) { f.poison = "forward 3x1x2/18"; });
    fails("upscaled", 14, [](Fakes& f) { f.poison = "upscale"; });
    fails("stage B video", 18, [](Fakes& f) { f.poison = "forward 3x2x4/18"; });
    fails("the video has", 20, [](Fakes& f) { f.poison = "video"; });
    fails("the audio has", 21, [](Fakes& f) { f.poison = "audio"; });
    fails("inconsistent prompt", 1, [](Fakes& f) { f.prompt_rows = 4; });
    fails("inconsistent prompt", 1, [](Fakes& f) { f.prompt_rows = 0; });
    fails("number of samples", 21, [](Fakes& f) { f.sample_error = 1; });

    Fakes f;
    CHECK_THROWS(std::invalid_argument, "no tokens", run(f, c, nullptr, {}));
    f.vae_channels = 64;
    CHECK_THROWS(std::invalid_argument, "latent channels", run(f, c));
    Ltx25E2eConfig bad = c;
    bad.frames = 18;
    CHECK_THROWS(std::invalid_argument, "8n + 1", run(f, bad));
    CHECK(f.calls.empty());
}

// ---------------------------------------------------------------------------------------------------------------------
static std::vector<uint8_t> read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
static uint32_t le(const std::vector<uint8_t>& b, size_t at, int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; ++i) v |= static_cast<uint32_t>(b.at(at + static_cast<size_t>(i))) << (8 * i);
    return v;
}

static void test_files(const fs::path& dir) {
    const auto count = [&] { return std::distance(fs::directory_iterator(dir), fs::directory_iterator()); };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();

    const std::string wav = dir / "a.wav";
    const std::vector<float> audio = {0.0f, 1.0f, -1.0f, 2.0f, /* right */ 0.5f, -3.0f, 1.0f / 32767.0f, -0.25f};
    write_wav_pcm16(wav, audio, 4);
    const std::vector<uint8_t> w = read_file(wav);
    CHECK(w.size() == 44 + 16);
    CHECK(std::memcmp(w.data(), "RIFF", 4) == 0 && std::memcmp(w.data() + 8, "WAVEfmt ", 8) == 0 && std::memcmp(w.data() + 36, "data", 4) == 0);
    CHECK(le(w, 4, 4) == w.size() - 8 && le(w, 16, 4) == 16 && le(w, 20, 2) == 1 && le(w, 22, 2) == 2 && le(w, 24, 4) == 48000 && le(w, 28, 4) == 192000);
    CHECK(le(w, 32, 2) == 4 && le(w, 34, 2) == 16 && le(w, 40, 4) == 16);
    const int want[8] = {0, 16384, 32767, -32767, -32767, 1, 32767, -8192};
    for (size_t i = 0; i < 8; ++i) CHECK(static_cast<int16_t>(le(w, 44 + 2 * i, 2)) == want[i]);
    CHECK((fs::status(wav).permissions() & fs::perms::all) == static_cast<fs::perms>(0644));

    CHECK_THROWS(std::invalid_argument, "no samples", write_wav_pcm16(dir / "x", {}, 0));
    CHECK_THROWS(std::invalid_argument, "sample count", write_wav_pcm16(dir / "x", audio, 3));
    CHECK_THROWS(std::invalid_argument, "sample rate", write_wav_pcm16(dir / "x", audio, 4, 0));
    for (const float bad : {nan, inf, -inf}) {
        std::vector<float> broken = audio;
        broken[7] = bad;
        CHECK_THROWS(std::runtime_error, "NaN", write_wav_pcm16(dir / "x", broken, 4));
    }
    CHECK(count() == 1);

    // 2.1 MB per frame, so the packed video crosses the write buffer.
    const int F = 3, H = 640, W = 1100;
    const size_t plane = static_cast<size_t>(F) * H * W;
    std::vector<float> rgb(3 * plane);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<float>((i * 7919) % 5003) / 2000.0f - 1.25f;
    rgb[0] = -1.0f;
    rgb[1] = 1.0f;
    rgb[2] = 0.0f;
    write_rgb24_frames(dir / "v.rgb", rgb, F, H, W);
    const std::vector<uint8_t> v = read_file(dir / "v.rgb");
    CHECK(v.size() == 3 * plane && v.size() > detail::AtomicFile::kBuffer && detail::AtomicFile::kBuffer <= (size_t{16} << 20));
    size_t wrong = 0;
    for (size_t i = 0; i < plane; ++i)
        for (size_t c = 0; c < 3; ++c) {
            const double x = std::clamp((double{rgb[c * plane + i]} * 0.5 + 0.5) * 255.0, 0.0, 255.0);
            wrong += std::abs(x - v[3 * i + c]) > 0.5 + 1e-4;
        }
    CHECK(wrong == 0 && v[0] == 0 && v[3] == 255 && v[6] == 128);

    write_ppm_frame(dir / "f.ppm", rgb, F, H, W, 1);
    const std::vector<uint8_t> p = read_file(dir / "f.ppm");
    const std::string head = "P6\n1100 640\n255\n";
    const size_t frame = static_cast<size_t>(3 * H * W);
    CHECK(p.size() == head.size() + frame && std::equal(head.begin(), head.end(), p.begin()));
    CHECK(std::equal(p.begin() + static_cast<ptrdiff_t>(head.size()), p.end(), v.begin() + static_cast<ptrdiff_t>(frame)));

    CHECK_THROWS(std::out_of_range, "no such frame", write_ppm_frame(dir / "x", rgb, F, H, W, 3));
    CHECK_THROWS(std::out_of_range, "no such frame", write_ppm_frame(dir / "x", rgb, F, H, W, -1));
    CHECK_THROWS(std::invalid_argument, "empty", write_rgb24_frames(dir / "x", {}, 0, H, W));
    CHECK_THROWS(std::invalid_argument, "does not match", write_rgb24_frames(dir / "x", rgb, F, H, W + 1));
    rgb.back() = inf;
    CHECK_THROWS(std::runtime_error, "NaN", write_rgb24_frames(dir / "x", rgb, F, H, W));
    CHECK_THROWS(std::runtime_error, "NaN", write_ppm_frame(dir / "x", rgb, F, H, W, 2));
    rgb.back() = 0.0f;
    CHECK(count() == 3);

    // Overwriting works. What is not a regular file is refused and left alone.
    write_ppm_frame(dir / "v.rgb", rgb, F, H, W, 0);
    CHECK(fs::file_size(dir / "v.rgb") == p.size() && count() == 3);
    fs::create_symlink(wav, dir / "link");
    fs::create_directory(dir / "sub");
    CHECK_THROWS(std::runtime_error, "not a regular file", write_wav_pcm16(dir / "link", audio, 4));
    CHECK_THROWS(std::runtime_error, "not a regular file", write_wav_pcm16(dir / "sub", audio, 4));
    CHECK(fs::is_symlink(dir / "link") && read_file(wav) == w);
    CHECK_THROWS(std::runtime_error, "cannot create", write_wav_pcm16(dir / "missing" / "a.wav", audio, 4));
    CHECK_THROWS(std::invalid_argument, "bad output path", write_wav_pcm16("", audio, 4));
    CHECK(count() == 5);

    // A write that fails half way keeps the old file and removes the temporary one.
    rlimit old{};
    CHECK(::getrlimit(RLIMIT_FSIZE, &old) == 0);
    const auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
    rlimit low = old;
    low.rlim_cur = size_t{5} << 20;
    CHECK(::setrlimit(RLIMIT_FSIZE, &low) == 0);
    CHECK_THROWS(std::runtime_error, "cannot write", write_rgb24_frames(dir / "a.wav", rgb, F, H, W));
    CHECK(::setrlimit(RLIMIT_FSIZE, &old) == 0);
    std::signal(SIGXFSZ, old_handler);
    CHECK(count() == 5 && read_file(wav) == w);
}

int main() {
    std::string dir = "/tmp/ltx25_e2e_XXXXXX";
    if (!::mkdtemp(dir.data())) {
        std::perror("mkdtemp");
        return 1;
    }
    try {
        test_config();
        test_placement();
        test_noise();
        test_graph();
        test_overrides();
        test_graph_failures();
        test_files(dir);
    } catch (const std::exception& e) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    std::printf("test_ltx25_e2e_cpu: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
