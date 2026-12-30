#pragma once
// models/qwen35_tap.hpp — Host-only read-out of Qwen35Graph's last forward_chunk() (oracle checks, omni consumers),
// and its audio input. The CLI finds both with dynamic_cast on ModelGraphBase, so they must stay free of SYCL and of the
// graph header.

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

struct Qwen35TapInterface {
    virtual ~Qwen35TapInterface() = default;

    // Last row of the last forward_chunk(compute_logits = true): post-output_norm hidden state, and raw logits over the
    // whole vocabulary (vocab shards joined). n must be exactly tap_hidden_size() / tap_vocab_size(). False, with
    // nothing written, when that row is gone (reset, new prefill, MTP verify) or sampling / a JSON mask changed the
    // logits. Device errors throw.
    virtual bool copy_last_hidden_state(float* out, size_t n) = 0;
    virtual bool copy_last_logits(float* out, size_t n) = 0;

    // While non-null, every forward_chunk() of M rows replaces *sink with its [M, tap_hidden_size()] post-output_norm
    // rows. The caller owns *sink and must detach it (nullptr) before destroying it. Rows restored from the host prefix
    // cache are not evaluated and never arrive.
    virtual void set_hidden_state_sink(std::vector<float>* sink) = 0;

    virtual size_t tap_hidden_size() const = 0;
    virtual size_t tap_vocab_size() const = 0;
};

// The serve loop answers it with "@@ERR no_audio" (NoVisionError's counterpart).
struct NoAudioError : std::runtime_error {
    NoAudioError() : std::runtime_error("audio encoder not loaded") {}
};

struct Qwen35AudioInterface {
    virtual ~Qwen35AudioInterface() = default;
    virtual bool supports_audio() const = 0;
    // Encodes a 16 kHz WAV and registers its rows under key, like ModelGraphBase::add_picture. Audio and picture keys are
    // separate; the row ids come from one range. reply: "@@AUD <key> <rows> <first id> <seconds>[ cached]".
    virtual void add_audio(int key, const std::string& wav_path, std::string& reply) = 0;
};

} // namespace b70
