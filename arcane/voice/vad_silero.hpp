#pragma once
// arcane/voice/vad_silero.hpp
// Stage 1 zero-weight real-time VAD (20 ms frames = 320 samples @ 16 kHz):
// energy (dBFS) + ZCR + spectral flatness (via simd_avx2 FFT), adaptive noise floor,
// 200 ms (10-frame) pre-roll ring, configurable onset/hangover, and clean events.
// Also defines the clean Stage-2 hook for Silero VAD v5 Conv1d+LSTM (no onnxruntime).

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
// Stage 2 hook placeholder for Silero VAD v5 (Conv1d + LSTM, no onnxruntime).
// Holds configuration, converted F32 weight buffers bound from safetensors, and
// LSTM state tensors; model graph execution is wired in Stage 2.
// ---------------------------------------------------------------------------
struct SileroV5Config {
    uint32_t sample_rate = 16000;
    size_t window_samples = 512; // Silero v5 uses 512-sample context window @ 16 kHz (512 + 64 context)
    size_t context_samples = 64;
    size_t lstm_hidden = 128;
    size_t lstm_layers = 2;
};

class SileroV5Runner {
public:
    explicit SileroV5Runner(SileroV5Config cfg = {}) : cfg_(cfg) {
        reset_state();
    }

    const SileroV5Config& config() const noexcept { return cfg_; }
    // Stage-2 Conv1d+LSTM graph execution is not implemented yet, so never claim ready.
    bool ready() const noexcept { return false; }
    // True once at least one weight tensor has been bound/loaded into the runner.
    bool has_weights() const noexcept { return !named_weights_.empty(); }

    // Bind a named weight tensor (e.g. "conv1.weight", "lstm.weight_ih_l0") from safetensors.
    void bind_tensor(const weights::SafeTensorsFile& st, const std::string& name,
                     const std::vector<int64_t>& expected_shape = {}) {
        const weights::TensorView view = expected_shape.empty() ? st.tensor(name)
                                                                : st.tensor(name, expected_shape);
        named_weights_[name] = view.read_f32();
        named_shapes_[name] = view.shape();
    }

    void set_weight(const std::string& name, std::vector<float> data, std::vector<int64_t> shape) {
        named_weights_[name] = std::move(data);
        named_shapes_[name] = std::move(shape);
    }

    const std::vector<float>* weight(const std::string& name) const noexcept {
        auto it = named_weights_.find(name);
        return it == named_weights_.end() ? nullptr : &it->second;
    }

    void reset_state() {
        const size_t n = cfg_.lstm_layers * cfg_.lstm_hidden;
        h_state_.assign(n, 0.0f);
        c_state_.assign(n, 0.0f);
    }

    // Stage-2 integration hook: Conv1d frontend + LSTM inference will be wired here.
    // Until wired, returns NaN (never a fabricated probability) and sets err message.
    float infer_frame(const float* /*samples*/, size_t /*n*/, std::string* err = nullptr) const noexcept {
        if (err) {
            *err = "SileroV5Runner::infer_frame: Stage-2 Conv1d+LSTM graph not wired yet; "
                   "use vad::EnergyVad (Stage 1) for zero-weight real-time VAD";
        }
        return std::numeric_limits<float>::quiet_NaN();
    }

private:
    SileroV5Config cfg_;
    std::unordered_map<std::string, std::vector<float>> named_weights_;
    std::unordered_map<std::string, std::vector<int64_t>> named_shapes_;
    std::vector<float> h_state_, c_state_;
};

} // namespace arcane::voice::vad
