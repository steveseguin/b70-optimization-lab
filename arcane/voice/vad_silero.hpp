#pragma once
// arcane/voice/vad_silero.hpp
// Stage 1 zero-weight real-time VAD (20 ms frames = 320 samples @ 16 kHz):
// energy (dBFS) + ZCR + spectral flatness (via simd_avx2 FFT), adaptive noise floor,
// 200 ms (10-frame) pre-roll ring, configurable onset/hangover, and clean events.
// Stage 2: Silero VAD v6.3 neural VAD (STFT conv + 4x Conv1d + LSTMCell, no onnxruntime).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "simd_avx2.hpp"
#include "weights.hpp"

namespace arcane::voice::vad {

enum class VadEventType { silence, speech_start, speech, speech_end };

inline const char* event_type_name(VadEventType t) noexcept {
    switch (t) {
        case VadEventType::silence: return "silence";
        case VadEventType::speech_start: return "speech_start";
        case VadEventType::speech: return "speech";
        case VadEventType::speech_end: return "speech_end";
    }
    return "unknown";
}

struct FrameFeatures {
    float dbfs = -120.0f;
    float zcr = 0.0f;
    float spectral_flatness = 1.0f;
    bool speech = false;
};

struct VadConfig {
    uint32_t sample_rate = 16000;      // frame_samples = sample_rate / 50 (320 @ 16 kHz)
    size_t pre_roll_frames = 10;       // 10 * 20 ms = 200 ms pre-roll
    size_t onset_frames = 3;           // consecutive speech frames to open a segment
    size_t hangover_frames = 15;       // consecutive non-speech frames to close (300 ms)
    float speech_margin_db = 10.0f;    // dB above adaptive noise floor
    float min_speech_dbfs = -50.0f;    // absolute dBFS gate (never trigger on digital silence)
    float max_spectral_flatness = 0.65f; // harmonic/tone bursts have low flatness vs white noise
    float initial_noise_dbfs = -70.0f;
};

struct VadEvent {
    VadEventType type = VadEventType::silence;
    size_t start_sample = 0; // absolute sample index (inclusive)
    size_t end_sample = 0;   // absolute sample index (exclusive); audio.size() == end_sample - start_sample
    // Incremental audio contributed by this event. To assemble a drained utterance,
    // concatenate audio of speech_start + following speech events, or use `segment`
    // on speech_end (both are identical and non-overlapping; silence audio is idle-only).
    std::vector<float> audio;
    std::vector<float> segment; // populated on speech_end: full drained utterance (incl. pre-roll)
};

class EnergyVad {
public:
    explicit EnergyVad(VadConfig cfg = {}) : cfg_(cfg) {
        if (cfg.sample_rate < 1000 || cfg.sample_rate > 384000 || cfg.sample_rate % 50 != 0) {
            throw std::invalid_argument("VAD: sample_rate must be in [1000, 384000] and a multiple of 50");
        }
        if (cfg.pre_roll_frames == 0) {
            throw std::invalid_argument("VAD: pre_roll_frames must be >= 1");
        }
        if (cfg.onset_frames == 0 || cfg.hangover_frames == 0) {
            throw std::invalid_argument("VAD: onset_frames and hangover_frames must be >= 1");
        }
        if (cfg.pre_roll_frames < cfg.onset_frames) {
            throw std::invalid_argument("VAD: pre_roll_frames must be >= onset_frames");
        }
        if (!std::isfinite(cfg.initial_noise_dbfs)) {
            throw std::invalid_argument("VAD: initial_noise_dbfs must be finite");
        }
        frame_samples_ = static_cast<size_t>(cfg.sample_rate) / 50;
        fft_n_ = 64;
        while (fft_n_ < frame_samples_) fft_n_ <<= 1;
        noise_floor_db_ = cfg.initial_noise_dbfs;
        win_ = simd::hann_window(frame_samples_);
    }

    size_t frame_samples() const noexcept { return frame_samples_; }
    size_t pre_roll_samples() const noexcept { return frame_samples_ * cfg_.pre_roll_frames; }
    float noise_floor_dbfs() const noexcept { return noise_floor_db_; }
    bool in_speech() const noexcept { return in_speech_; }
    const FrameFeatures& last_features() const noexcept { return last_features_; }

    void reset() {
        pre_roll_.clear();
        partial_.clear();
        utterance_.clear();
        in_speech_ = false;
        onset_run_ = 0;
        hangover_run_ = 0;
        total_frames_seen_ = 0;
        noise_floor_db_ = cfg_.initial_noise_dbfs;
        last_features_ = FrameFeatures{};
    }

    FrameFeatures compute_features(const float* samples, size_t n) const {
        FrameFeatures ff;
        if (n == 0) return ff;
        if (n > frame_samples_) {
            throw std::invalid_argument("VAD compute_features: n exceeds frame_samples()");
        }
        if (samples == nullptr) {
            throw std::invalid_argument("VAD compute_features: null samples with n > 0");
        }
        double energy = 0.0;
        size_t zc = 0;
        bool finite_samples = true;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(samples[i])) finite_samples = false;
            energy += static_cast<double>(samples[i]) * samples[i];
            if (i > 0 && ((samples[i - 1] >= 0.0f) != (samples[i] >= 0.0f))) ++zc;
        }
        if (!finite_samples || !std::isfinite(energy)) {
            ff.dbfs = std::numeric_limits<float>::quiet_NaN();
            ff.zcr = 0.0f;
            ff.spectral_flatness = 1.0f;
            ff.speech = false;
            return ff;
        }
        const double rms = std::sqrt(energy / static_cast<double>(n));
        ff.dbfs = static_cast<float>(20.0 * std::log10(std::max(rms, 1e-12)));
        ff.zcr = (n > 1) ? static_cast<float>(static_cast<double>(zc) / static_cast<double>(n - 1)) : 0.0f;

        // Spectral flatness via Hann-windowed power spectrum on zero-padded power-of-two FFT.
        std::vector<simd::complex_f> spec(fft_n_, simd::complex_f(0.0f, 0.0f));
        for (size_t i = 0; i < n; ++i) {
            spec[i] = simd::complex_f(samples[i] * win_[i], 0.0f);
        }
        simd::fft_inplace(spec, false);
        const size_t bins = fft_n_ / 2;
        double log_sum = 0.0;
        double lin_sum = 0.0;
        for (size_t k = 1; k <= bins; ++k) {
            const double p = static_cast<double>(std::norm(spec[k])) + 1e-20;
            log_sum += std::log(p);
            lin_sum += p;
        }
        const double cnt = static_cast<double>(bins);
        const double geo = std::exp(log_sum / cnt);
        const double arith = lin_sum / cnt;
        ff.spectral_flatness = static_cast<float>(geo / std::max(arith, 1e-30));
        ff.speech = classify(ff);
        return ff;
    }

    bool classify(const FrameFeatures& ff) const noexcept {
        if (!std::isfinite(ff.dbfs) || !std::isfinite(ff.spectral_flatness)) return false;
        const float thresh = std::max(cfg_.min_speech_dbfs, noise_floor_db_ + cfg_.speech_margin_db);
        return ff.dbfs >= thresh && ff.spectral_flatness <= cfg_.max_spectral_flatness;
    }

    // Feed arbitrary-sized chunks of mono float PCM; emits events on 20 ms frame boundaries.
    std::vector<VadEvent> push(const float* data, size_t n) {
        std::vector<VadEvent> events;
        if (n == 0 || data == nullptr) return events;
        size_t consumed = 0;
        while (consumed < n) {
            const size_t need = frame_samples_ - partial_.size();
            const size_t take = std::min(need, n - consumed);
            partial_.insert(partial_.end(), data + consumed, data + consumed + take);
            consumed += take;
            if (partial_.size() == frame_samples_) {
                auto evs = process_frame(partial_.data(), partial_.size());
                for (auto& e : evs) events.push_back(std::move(e));
                partial_.clear();
            }
        }
        return events;
    }

    std::vector<VadEvent> push(const std::vector<float>& chunk) {
        return push(chunk.data(), chunk.size());
    }

    std::vector<VadEvent> push_frame(const float* frame, size_t n) {
        if (n != frame_samples_) throw std::invalid_argument("VAD push_frame: n must equal frame_samples()");
        return process_frame(frame, n);
    }

    // Close any open utterance at end-of-stream.
    std::vector<VadEvent> flush() {
        std::vector<VadEvent> events;
        if (in_speech_) {
            VadEvent end_ev;
            end_ev.type = VadEventType::speech_end;
            end_ev.start_sample = total_frames_seen_ * frame_samples_;
            end_ev.end_sample = end_ev.start_sample;
            end_ev.segment = std::move(utterance_);
            utterance_.clear();
            events.push_back(std::move(end_ev));
            in_speech_ = false;
        }
        onset_run_ = 0;
        hangover_run_ = 0;
        pre_roll_.clear();
        partial_.clear();
        return events;
    }

private:
    struct BufferedFrame {
        size_t start_sample = 0;
        std::vector<float> samples;
    };

    std::vector<VadEvent> process_frame(const float* frame, size_t n) {
        std::vector<VadEvent> events;
        const size_t frame_start = total_frames_seen_ * frame_samples_;
        ++total_frames_seen_;
        FrameFeatures ff = compute_features(frame, n);
        last_features_ = ff;

        if (!in_speech_) {
            BufferedFrame bf;
            bf.start_sample = frame_start;
            bf.samples.assign(frame, frame + n);
            pre_roll_.push_back(std::move(bf));
            while (pre_roll_.size() > cfg_.pre_roll_frames && !pre_roll_.empty()) {
                pre_roll_.pop_front();
            }

            if (ff.speech) {
                ++onset_run_;
            } else {
                onset_run_ = 0;
                // Slow adaptive noise-floor tracking only on confirmed non-speech, finite frames.
                if (std::isfinite(ff.dbfs)) {
                    noise_floor_db_ = 0.97f * noise_floor_db_ + 0.03f * ff.dbfs;
                }
            }

            if (onset_run_ >= cfg_.onset_frames) {
                in_speech_ = true;
                onset_run_ = 0;
                hangover_run_ = 0;
                VadEvent ev;
                ev.type = VadEventType::speech_start;
                ev.start_sample = pre_roll_.empty() ? frame_start : pre_roll_.front().start_sample;
                ev.end_sample = frame_start + frame_samples_;
                ev.audio.reserve((ev.end_sample - ev.start_sample));
                for (const auto& b : pre_roll_) {
                    ev.audio.insert(ev.audio.end(), b.samples.begin(), b.samples.end());
                }
                utterance_ = ev.audio;
                pre_roll_.clear();
                events.push_back(std::move(ev));
            } else {
                VadEvent ev;
                ev.type = VadEventType::silence;
                ev.start_sample = frame_start;
                ev.end_sample = frame_start + n;
                ev.audio.assign(frame, frame + n);
                events.push_back(std::move(ev));
            }
        } else {
            // In speech (speech frames and hangover frames both extend current utterance).
            utterance_.insert(utterance_.end(), frame, frame + n);
            VadEvent ev;
            ev.type = VadEventType::speech;
            ev.start_sample = frame_start;
            ev.end_sample = frame_start + n;
            ev.audio.assign(frame, frame + n);
            events.push_back(std::move(ev));

            if (ff.speech) {
                hangover_run_ = 0;
            } else {
                ++hangover_run_;
                if (hangover_run_ >= cfg_.hangover_frames) {
                    VadEvent end_ev;
                    end_ev.type = VadEventType::speech_end;
                    end_ev.start_sample = frame_start + n;
                    end_ev.end_sample = frame_start + n;
                    end_ev.segment = std::move(utterance_);
                    utterance_.clear();
                    events.push_back(std::move(end_ev));
                    in_speech_ = false;
                    hangover_run_ = 0;
                    onset_run_ = 0;
                }
            }
        }
        return events;
    }

    VadConfig cfg_;
    size_t frame_samples_ = 320;
    size_t fft_n_ = 512;
    std::vector<float> win_;
    float noise_floor_db_ = -70.0f;
    bool in_speech_ = false;
    size_t onset_run_ = 0;
    size_t hangover_run_ = 0;
    size_t total_frames_seen_ = 0;
    std::deque<BufferedFrame> pre_roll_;
    std::vector<float> partial_;
    std::vector<float> utterance_;
    FrameFeatures last_features_{};
};

// ---------------------------------------------------------------------------
// Stage 2: Silero VAD v6.3 (16 kHz) forward pass over the 15 published F32 tensors.
//
//   [64 context | 512 new] -> reflect-pad right 64 -> stft_conv (k=256, s=128) -> [258, 4]
//   magnitude -> [129, 4]
//   conv1 s=1 -> [128, 4]   conv2 s=2 -> [64, 2]   conv3 s=2 -> [64, 1]   conv4 s=1 -> [128, 1]
//   (all k=3, pad=1, ReLU) -> LSTMCell(128) -> ReLU(h) -> final_conv (1x1) -> sigmoid
//
// The last 64 input samples and the LSTM (h, c) pair carry over between calls.
// ---------------------------------------------------------------------------
struct SileroV5Config {
    uint32_t sample_rate = 16000;
    size_t window_samples = 512; // new samples per call (32 ms @ 16 kHz)
    size_t context_samples = 64; // samples carried over from the previous call
    size_t lstm_hidden = 128;
    size_t lstm_layers = 1;      // v6.3 uses a single LSTMCell
};

class SileroV5Runner {
public:
    static constexpr size_t kWindow = 512;
    static constexpr size_t kContext = 64;
    static constexpr size_t kReflectPad = 64;
    static constexpr size_t kPadded = kContext + kWindow + kReflectPad; // 640
    static constexpr size_t kStftKernel = 256;
    static constexpr size_t kStftHop = 128;
    static constexpr size_t kBins = 129;
    static constexpr size_t kFrames = (kPadded - kStftKernel) / kStftHop + 1; // 4
    static constexpr size_t kHidden = 128;

    struct TensorSpec {
        const char* name;
        std::vector<int64_t> shape;
    };

    // The complete tensor set of silero_vad_16k.safetensors.
    static const std::vector<TensorSpec>& required_tensors() {
        static const std::vector<TensorSpec> specs = {
            {"stft_conv.weight", {258, 1, 256}},
            {"conv1.weight", {128, 129, 3}}, {"conv1.bias", {128}},
            {"conv2.weight", {64, 128, 3}},  {"conv2.bias", {64}},
            {"conv3.weight", {64, 64, 3}},   {"conv3.bias", {64}},
            {"conv4.weight", {128, 64, 3}},  {"conv4.bias", {128}},
            {"lstm_cell.weight_ih", {512, 128}}, {"lstm_cell.weight_hh", {512, 128}},
            {"lstm_cell.bias_ih", {512}},        {"lstm_cell.bias_hh", {512}},
            {"final_conv.weight", {1, 128, 1}},  {"final_conv.bias", {1}},
        };
        return specs;
    }

    explicit SileroV5Runner(SileroV5Config cfg = {}) : cfg_(cfg) {
        reset_state();
        refresh_ready();
    }

    // Copies re-resolve the cached weight pointers against their own buffers.
    // Copy-and-swap: allocation failure leaves the destination completely unchanged.
    SileroV5Runner(const SileroV5Runner& o)
        : cfg_(o.cfg_), named_weights_(o.named_weights_), named_shapes_(o.named_shapes_),
          h_state_(o.h_state_), c_state_(o.c_state_), context_(o.context_) {
        refresh_ready();
    }
    SileroV5Runner& operator=(const SileroV5Runner& o) {
        if (this != &o) {
            SileroV5Runner tmp(o);
            swap(tmp);
        }
        return *this;
    }

    void swap(SileroV5Runner& o) noexcept {
        using std::swap;
        swap(cfg_, o.cfg_);
        swap(named_weights_, o.named_weights_);
        swap(named_shapes_, o.named_shapes_);
        swap(ptr_, o.ptr_);
        swap(ready_, o.ready_);
        swap(h_state_, o.h_state_);
        swap(c_state_, o.c_state_);
        swap(context_, o.context_);
    }

    const SileroV5Config& config() const noexcept { return cfg_; }
    // True only when every required tensor is bound with its exact shape and element count.
    bool ready() const noexcept { return ready_; }
    // True once at least one weight tensor has been bound/loaded into the runner.
    bool has_weights() const noexcept { return !named_weights_.empty(); }

    // Load the full 15-tensor set. All-or-nothing: on a missing tensor or a shape
    // mismatch this throws and leaves previously bound weights and state untouched.
    void load(const weights::SafeTensorsFile& st) {
        std::unordered_map<std::string, std::vector<float>> w;
        std::unordered_map<std::string, std::vector<int64_t>> sh;
        for (const auto& spec : required_tensors()) {
            const weights::TensorView view = st.tensor(spec.name, spec.shape);
            if (view.dtype() != weights::DType::F32) {
                throw std::invalid_argument(std::string("silero: expected F32 tensor: ") + spec.name);
            }
            w[spec.name] = view.read_f32();
            for (float f : w[spec.name]) {
                if (!std::isfinite(f)) {
                    throw std::invalid_argument(std::string("silero: non-finite value in tensor: ") + spec.name);
                }
            }
            sh[spec.name] = view.shape();
        }
        named_weights_ = std::move(w);
        named_shapes_ = std::move(sh);
        refresh_ready();
        reset_state();
    }

    void load(const std::string& path) { load(weights::SafeTensorsFile(path)); }

    // Bind one named weight tensor from safetensors.
    void bind_tensor(const weights::SafeTensorsFile& st, const std::string& name,
                     const std::vector<int64_t>& expected_shape = {}) {
        const weights::TensorView view = expected_shape.empty() ? st.tensor(name)
                                                                : st.tensor(name, expected_shape);
        if (view.dtype() != weights::DType::F32) {
            throw std::invalid_argument("silero: expected F32 tensor: " + name);
        }
        set_weight(name, view.read_f32(), view.shape());
    }

    void set_weight(const std::string& name, std::vector<float> data, std::vector<int64_t> shape) {
        for (float f : data) {
            if (!std::isfinite(f)) throw std::invalid_argument("silero: non-finite weight value for " + name);
        }
        named_weights_[name] = std::move(data);
        named_shapes_[name] = std::move(shape);
        refresh_ready();
    }

    const std::vector<float>* weight(const std::string& name) const noexcept {
        auto it = named_weights_.find(name);
        return it == named_weights_.end() ? nullptr : &it->second;
    }

    void reset_state() {
        h_state_.assign(kHidden, 0.0f);
        c_state_.assign(kHidden, 0.0f);
        context_.assign(kContext, 0.0f);
    }

    // Speech probability in [0, 1] for the next 512 samples of a 16 kHz mono stream.
    // On error returns NaN, sets *err, and leaves the stream state unchanged.
    float infer_frame(const float* samples, size_t n, std::string* err = nullptr) {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        auto fail = [&](const char* msg) {
            if (err) *err = std::string("SileroV5Runner::infer_frame: ") + msg;
            return nan;
        };
        if (!ready_) return fail("not ready; all 15 Silero v6.3 tensors must be bound with exact shapes");
        if (samples == nullptr || n != kWindow) return fail("expected exactly 512 samples at 16 kHz");
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(samples[i])) return fail("non-finite input sample");
        }

        // Context + new samples, then reflection padding on the right (edge not repeated).
        constexpr size_t kChunk = kContext + kWindow;
        std::vector<float> x(kPadded);
        std::copy(context_.begin(), context_.end(), x.begin());
        std::copy(samples, samples + n, x.begin() + static_cast<std::ptrdiff_t>(kContext));
        for (size_t i = 0; i < kReflectPad; ++i) x[kChunk + i] = x[kChunk - 2 - i];

        std::vector<float> spec = conv1d(x, 1, ptr_.stft, nullptr, 2 * kBins, kStftKernel, kStftHop, 0);
        std::vector<float> a(kBins * kFrames);
        for (size_t i = 0; i < a.size(); ++i) {
            const float re = spec[i];
            const float im = spec[kBins * kFrames + i];
            a[i] = std::hypot(re, im);
        }
        static constexpr size_t kCh[5] = {kBins, 128, 64, 64, 128};
        static constexpr size_t kStride[4] = {1, 2, 2, 1};
        for (size_t l = 0; l < 4; ++l) { // time steps 4 -> 4 -> 2 -> 1 -> 1
            a = conv1d(a, kCh[l], ptr_.conv_w[l], ptr_.conv_b[l], kCh[l + 1], 3, kStride[l], 1);
            for (float& v : a) v = std::max(v, 0.0f);
        }

        // LSTMCell, PyTorch gate order [input, forget, cell, output].
        std::vector<float> gates(4 * kHidden);
        for (size_t i = 0; i < gates.size(); ++i) gates[i] = ptr_.b_ih[i] + ptr_.b_hh[i];
        simd::gemv_f32(ptr_.w_ih, a.data(), gates.data(), 4 * kHidden, kHidden, true);
        simd::gemv_f32(ptr_.w_hh, h_state_.data(), gates.data(), 4 * kHidden, kHidden, true);
        std::vector<float> h(kHidden), c(kHidden);
        float logit = ptr_.out_b[0];
        for (size_t i = 0; i < kHidden; ++i) {
            const float gi = sigmoid(gates[i]);
            const float gf = sigmoid(gates[kHidden + i]);
            const float gg = std::tanh(gates[2 * kHidden + i]);
            const float go = sigmoid(gates[3 * kHidden + i]);
            c[i] = gf * c_state_[i] + gi * gg;
            h[i] = go * std::tanh(c[i]);
            logit += ptr_.out_w[i] * std::max(h[i], 0.0f); // decoder: ReLU -> 1x1 conv
        }
        if (!std::isfinite(logit)) return fail("non-finite pre-sigmoid logit");
        const float prob = sigmoid(logit);
        if (!std::isfinite(prob)) return fail("non-finite output (corrupt weights?)");

        h_state_ = std::move(h);
        c_state_ = std::move(c);
        std::copy(samples + n - kContext, samples + n, context_.begin());
        if (err) err->clear();
        return prob;
    }

private:
    struct WeightPtrs {
        const float* stft = nullptr;
        const float* conv_w[4] = {};
        const float* conv_b[4] = {};
        const float *w_ih = nullptr, *w_hh = nullptr, *b_ih = nullptr, *b_hh = nullptr;
        const float *out_w = nullptr, *out_b = nullptr;
    };

    static float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

    // Signals here are at most 4 frames long after the STFT, so vectorize over the kernel
    // window: gather [in_ch][k] for each output step and take one dot product per channel.
    static std::vector<float> conv1d(const std::vector<float>& in, size_t in_ch, const float* w, const float* b,
                                     size_t out_ch, size_t k, size_t stride, size_t pad) {
        const size_t len = in.size() / in_ch;
        const size_t out_len = simd::conv1d_out_len(len, k, stride, 1, pad);
        std::vector<float> out(out_ch * out_len), win(in_ch * k), y(out_ch);
        for (size_t t = 0; t < out_len; ++t) {
            for (size_t c = 0; c < in_ch; ++c) {
                for (size_t j = 0; j < k; ++j) {
                    const size_t pos = t * stride + j; // in padded coordinates
                    win[c * k + j] = pos >= pad && pos - pad < len ? in[c * len + pos - pad] : 0.0f;
                }
            }
            simd::gemv_f32(w, win.data(), y.data(), out_ch, in_ch * k);
            for (size_t o = 0; o < out_ch; ++o) out[o * out_len + t] = y[o] + (b ? b[o] : 0.0f);
        }
        return out;
    }

    void refresh_ready() {
        ready_ = false;
        ptr_ = WeightPtrs{};
        if (cfg_.sample_rate != 16000 || cfg_.window_samples != kWindow ||
            cfg_.context_samples != kContext || cfg_.lstm_hidden != kHidden || cfg_.lstm_layers != 1) {
            return;
        }
        for (const auto& spec : required_tensors()) {
            const auto w = named_weights_.find(spec.name);
            const auto s = named_shapes_.find(spec.name);
            if (w == named_weights_.end() || s == named_shapes_.end() || s->second != spec.shape) return;
            size_t numel = 1;
            for (int64_t d : spec.shape) numel *= static_cast<size_t>(d);
            if (w->second.size() != numel) return;
        }
        auto p = [&](const char* name) { return named_weights_.find(name)->second.data(); };
        ptr_.stft = p("stft_conv.weight");
        ptr_.conv_w[0] = p("conv1.weight"); ptr_.conv_b[0] = p("conv1.bias");
        ptr_.conv_w[1] = p("conv2.weight"); ptr_.conv_b[1] = p("conv2.bias");
        ptr_.conv_w[2] = p("conv3.weight"); ptr_.conv_b[2] = p("conv3.bias");
        ptr_.conv_w[3] = p("conv4.weight"); ptr_.conv_b[3] = p("conv4.bias");
        ptr_.w_ih = p("lstm_cell.weight_ih"); ptr_.w_hh = p("lstm_cell.weight_hh");
        ptr_.b_ih = p("lstm_cell.bias_ih");   ptr_.b_hh = p("lstm_cell.bias_hh");
        ptr_.out_w = p("final_conv.weight");  ptr_.out_b = p("final_conv.bias");
        ready_ = true;
    }

    SileroV5Config cfg_;
    std::unordered_map<std::string, std::vector<float>> named_weights_;
    std::unordered_map<std::string, std::vector<int64_t>> named_shapes_;
    WeightPtrs ptr_;
    bool ready_ = false;
    std::vector<float> h_state_, c_state_, context_;
};

using SileroVadConfig = SileroV5Config;
using SileroVadRunner = SileroV5Runner;

} // namespace arcane::voice::vad
