#pragma once
// models/qwen35_tap.hpp — Host-only read-out of Qwen35Graph's last forward_chunk() (oracle checks, omni consumers),
// its audio input, its speech output and its duplex rewind. The CLI finds them with dynamic_cast on ModelGraphBase, so they
// must stay free of SYCL and of the graph header.

#include <cstddef>
#include <cstdint>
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

// The serve loop answers these with "@@ERR no_tts", "@@ERR no_token2wav" and "@@ERR no_duplex".
struct NoTtsError : std::runtime_error {
    NoTtsError() : std::runtime_error("TTS talker not loaded") {}
};
struct NoToken2WavError : std::runtime_error {
    NoToken2WavError() : std::runtime_error("token2wav not loaded") {}
};
struct NoDuplexError : std::runtime_error {
    NoDuplexError() : std::runtime_error("duplex snapshots not supported") {}
};

// MiniCPM-o 5.5 speech: Talker (text + Thinker hidden rows -> speech codes) and token2wav (codes -> 24 kHz mono PCM).
// Either can be loaded without the other. One voice turn at a time. None of it changes the text sequence.
struct Qwen35TtsInterface {
    virtual ~Qwen35TtsInterface() = default;
    virtual bool supports_tts() const = 0;
    virtual bool supports_token2wav() const = 0;
    virtual size_t tts_vram_bytes() const = 0;
    virtual size_t token2wav_vram_bytes() const = 0;
    // Empties the Talker's K/V and opens a new token2wav turn, for whichever is loaded.
    virtual void tts_reset(uint32_t seed = 42) = 0;
    // thinker_hidden_f32 is [n_text, tap_hidden_size()]: the post-output_norm row of each text id. At most max_new - 1
    // codes. The Talker's K/V carries over to the next unit until tts_reset().
    virtual void tts_synthesize_unit(const int32_t* text_ids, const float* thinker_hidden_f32, int n_text,
                                     bool end_of_turn, int min_new, int max_new, float temp, float rep_pen, uint32_t seed,
                                     std::vector<int32_t>& out_codes) = 0;
    virtual void token2wav_begin_turn(uint32_t seed = 42) = 0;
    // Buffers the codes and replaces out_pcm_24k with the audio of every window they complete (often none). is_final
    // flushes the rest and closes the turn. After an exception other than std::invalid_argument, begin a new turn.
    virtual void token2wav_feed_codes(const int32_t* codes, int n_codes, bool is_final, std::vector<float>& out_pcm_24k) = 0;
    virtual bool tts_write_wav_24k(const std::string& path, const float* pcm, size_t n_samples) const = 0;
};

// Host copies of the recurrent state, so that a sequence can go back to an earlier position (full-attention K/V rows past
// that position are simply stale), and MiniCPM-o's 2D rope positions for pictures.
struct Qwen35DuplexInterface {
    virtual ~Qwen35DuplexInterface() = default;
    virtual bool supports_duplex() const = 0;
    virtual size_t recurrent_snapshot_bytes() const = 0;
    // slot_id is 0..3. Both return the position. reset() drops every snapshot; a rewind drops those of later positions.
    virtual int snapshot_recurrent(int slot_id) = 0;
    virtual int restore_recurrent_and_rewind(int slot_id) = 0;
    virtual void drop_recurrent_snapshot(int slot_id) = 0;
    virtual void set_canvas_mrope(bool enable) = 0;
    virtual bool canvas_mrope_enabled() const = 0;
    // Rope position of the next text row: the sequence position itself while Canvas M-RoPE is off.
    virtual int canvas_stream_pos() const = 0;
};

} // namespace b70
