#pragma once
// runtime/muse_copy_spec_policy.hpp — Strictly opt-in (default-OFF), request-local copy-first
// speculative decoding policy & assistant-KV sync contract for Muse DFlash-2 (#650).
// Pure C++20, zero SYCL/GPU dependencies, zero global cross-request corpus, zero disk persistence,
// zero host environment queries in headers, zero edits to muse_glimmer_graph.hpp.
//
// Invariants enforced by construction:
//   1. Strictly opt-in (default OFF) and strictly REQUEST-LOCAL: each request owns its own
//      non-copyable MuseCopySpecSession carrying a process-wide atomic monotonic non-zero
//      session_instance_id; there is NO global/static cross-request corpus and NO disk storage.
//   2. Bounded exact-ID suffix lookup & copy-first candidate selection:
//        - Caps candidate length by min(max_draft_len, remaining_output, remaining_context, verifier_budget).
//        - Requires a validated non-empty candidate of length >= min_match before bypassing neural propose;
//          otherwise returns FallbackNeural so the caller runs neural DFlash-2 propose unchanged.
//        - Excludes picture sentinel tokens ([1<<29, 1<<30)) AND out-of-vocab IDs (< 0 or >= vocab_size)
//          strictly from both lookup history and any copy candidate.
//        - Never copies across stop/EOS tokens (stops candidate extension before any stop/EOS token).
//        - Remembers rejected suffixes at the current sequence position so repeated rejection falls
//          through to neural propose instead of re-proposing the same rejected copy span.
//   3. Strict separation of neural adaptive depth & neural acceptance stats from copy rounds:
//        - Copy rounds update CopySpecStats ONLY; NeuralAdaptiveState (depth, neural proposed/accepted/rounds)
//          remains bit-for-bit unchanged across full/partial/zero copy accepts.
//   4. Target-feature tap / assistant KV commit synchronization, poison/recovery & reentrancy invariants:
//        - Every accepted copy round advances target_pos while keeping assistant_kv_pos lagging until
//          sync_assistant_kv() commits the exact contiguous span [assistant_kv_pos, target_pos).
//        - NEVER promotes assistant_kv_pos = target_pos when pending_sync is empty if positions differ;
//          fails closed until explicit reconstruction/reset.
//        - Rejects append_tokens(..., assistant_also_synced=true) whenever pending_sync is non-empty,
//          assistant is poisoned, or assistant_kv_pos != target_pos.
//        - Sync callbacks receive an immutable owned snapshot copy of the pending token span (never a
//          dangling non-owning view over mutable pending_sync_.tokens) AND an active in_callback_
//          reentrancy guard rejects any reentrant mutating call while poisoning the assistant fail-closed.
//        - If a sync/commit callback returns false, throws, or triggers reentrancy/state drift, marks
//          assistant state POISONED, refusing all further proposals & syncs until explicit precommit
//          checkpoint restore (bound to session_instance_id + retained checkpoint_id) or full
//          reconstruction/reset clears the poison flag.
//   5. Fail-closed ticket, payload, budget & EOS-bonus binding:
//        - All verify/commit operations bind to (session_instance_id, request_generation, target_pos,
//          proposal_ticket, kind, max_verified_rows, reserved_output_budget, reserved_context_budget,
//          expected_candidate_len, candidate_digest) plus exact active candidate token IDs.
//        - Rejects foreign-session, stale, forged, duplicate, or mismatched candidate payloads,
//          accepted_count > planned/max_verified_rows, committed count exceeding reserved output/context
//          budget, accepted tokens past stop/EOS, or a +1 bonus token following an accepted stop/EOS —
//          strictly BEFORE any state mutation (ZERO silent clamping!).

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace b70::muse_copy_spec {

inline constexpr int32_t kPictureTokenId0 = 1 << 29;
inline constexpr int32_t kPictureTokenIdEnd = 1 << 30;
inline constexpr size_t kMaxDflashDraftLen = 15u; // matches muse::df2::max_rows - 1

inline constexpr bool is_picture_sentinel(int32_t tok) noexcept {
    return tok >= kPictureTokenId0 && tok < kPictureTokenIdEnd;
}

inline constexpr bool is_valid_text_token(int32_t tok, int32_t vocab_size) noexcept {
    return tok >= 0 && tok < vocab_size && !is_picture_sentinel(tok);
}

// Deterministic 64-bit FNV-1a digest over length + exact token ID sequence (non-zero when mixed).
inline constexpr uint64_t compute_token_span_digest(std::span<const int32_t> tokens) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (int shift = 0; shift < 64; shift += 8) {
            h ^= (v >> shift) & 0xFFu;
            h *= 1099511628211ULL;
        }
    };
    mix_u64(static_cast<uint64_t>(tokens.size()));
    for (int32_t tok : tokens) {
        mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(tok)));
    }
    return h == 0 ? 1ULL : h;
}

inline uint64_t next_session_instance_id() noexcept {
    static std::atomic<uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

struct MuseCopySpecConfig {
    bool enabled = false;              // STRICTLY OPT-IN (default OFF)
    int32_t vocab_size = 202048;       // Muse Glimmer 1.5 vocabulary size
    size_t ngram_len = 4;              // Suffix anchor length for exact-ID lookup
    size_t min_match = 3;              // Minimum validated copy candidate length required to bypass neural propose
    size_t max_draft_len = 15;         // Hard cap on copy candidate length (<= kMaxDflashDraftLen)
    size_t max_history_tokens = 32768; // Bounded request-local lookup window
    size_t max_rejected_per_pos = 16;  // Bounded rejected-suffix tracking at current position
    int32_t depth_lo = 1;
    int32_t depth_hi = 15;
    int32_t initial_neural_depth = 8;
};

struct MuseCopySpecEnvStrings {
    const char* flag = nullptr;        // B70_MUSE_COPY_SPEC
    const char* min_match = nullptr;   // B70_MUSE_COPY_MIN_MATCH
    const char* ngram = nullptr;       // B70_MUSE_COPY_NGRAM
    const char* max_draft = nullptr;   // B70_MUSE_COPY_MAX_DRAFT
    const char* max_history = nullptr; // B70_MUSE_COPY_MAX_HISTORY
};

struct MuseCopySpecEnvResult {
    MuseCopySpecConfig config{};
    bool invalid_flag = false;
    std::string raw_flag;
    bool invalid_param = false;
    std::string raw_param;
};

// Pure opt-in parser (zero OS environment lookups in header):
// NEVER enables copy-first spec unless env.flag is 1/true/on (case-insensitive).
inline MuseCopySpecEnvResult parse_muse_copy_spec_env(const MuseCopySpecEnvStrings& env = {}) {
    MuseCopySpecEnvResult res{};
    if (!env.flag || !*env.flag) return res;

    std::string flag(env.flag);
    for (char& c : flag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    res.raw_flag = flag;
    if (flag == "0" || flag == "false" || flag == "off") return res;
    if (flag != "1" && flag != "true" && flag != "on") {
        res.invalid_flag = true;
        return res;
    }

    auto parse_pos = [&](const char* env_name, const char* raw, size_t lo, size_t hi, size_t def_val) -> size_t {
        if (!raw || !*raw) return def_val;
        const std::string_view sv(raw);
        uint64_t v = 0;
        const char* first = sv.data();
        const char* last = sv.data() + sv.size();
        const auto [ptr, ec] = std::from_chars(first, last, v, 10);
        if (ec == std::errc{} && ptr == last && v >= lo && v <= hi) {
            return static_cast<size_t>(v);
        }
        res.invalid_param = true;
        res.raw_param = std::string(env_name) + "=" + raw;
        return def_val;
    };

    const size_t min_m = parse_pos("B70_MUSE_COPY_MIN_MATCH", env.min_match, 1, kMaxDflashDraftLen, 3);
    const size_t ngram = parse_pos("B70_MUSE_COPY_NGRAM", env.ngram, 1, 32, 4);
    const size_t max_d = parse_pos("B70_MUSE_COPY_MAX_DRAFT", env.max_draft, 1, kMaxDflashDraftLen, 15);
    const size_t max_h = parse_pos("B70_MUSE_COPY_MAX_HISTORY", env.max_history, 16, 1u << 20, 32768);
    if (res.invalid_param) return res;

    res.config.enabled = true;
    res.config.min_match = std::min(min_m, max_d);
    res.config.ngram_len = ngram;
    res.config.max_draft_len = max_d;
    res.config.max_history_tokens = max_h;
    return res;
}

struct RoundBudget {
    size_t remaining_output = 0;
    size_t remaining_context = 0;
    size_t verifier_budget = 0;

    size_t max_candidate_len(size_t max_draft_len) const noexcept {
        return std::min({max_draft_len, remaining_output, remaining_context, verifier_budget});
    }
};

enum class ProposalKind : uint8_t {
    None = 0,
    Copy = 1,
    Neural = 2,
    AssistantSync = 3,
};

// Fail-closed ticket binding every verify/commit operation to:
//   - owning session instance (session_instance_id)
//   - request generation & exact target_pos
//   - unique monotonic proposal_ticket & ProposalKind
//   - max_verified_rows, reserved_output_budget, reserved_context_budget
//   - expected_candidate_len & 64-bit candidate_digest (paired with exact token IDs on session)
struct ProposalTicket {
    uint64_t session_instance_id = 0;
    uint64_t request_generation = 0;
    size_t target_pos = 0;
    uint64_t proposal_ticket = 0;
    ProposalKind kind = ProposalKind::None;
    size_t max_verified_rows = 0;
    size_t reserved_output_budget = 0;
    size_t reserved_context_budget = 0;
    size_t expected_candidate_len = 0;
    uint64_t candidate_digest = 0;

    bool valid() const noexcept {
        return session_instance_id != 0 &&
               request_generation != 0 &&
               proposal_ticket != 0 &&
               kind != ProposalKind::None;
    }
    bool operator==(const ProposalTicket&) const = default;
};

struct AssistantPrecommitCheckpoint {
    uint64_t session_instance_id = 0;
    uint64_t checkpoint_id = 0;
    uint64_t request_generation = 0;
    size_t assistant_kv_pos = 0;
    size_t target_pos = 0;
    bool valid = false;

    bool operator==(const AssistantPrecommitCheckpoint&) const = default;
};

enum class CopySelectStatus {
    Disabled,
    AssistantPoisoned,
    CopyCandidate,
    FallbackNeuralNoRoom,
    FallbackNeuralShortHistory,
    FallbackNeuralInvalidSuffix,
    FallbackNeuralNoMatch,
    FallbackNeuralShortMatch,
    FallbackNeuralRejectedSuffix,
};

struct CopyCandidateDecision {
    CopySelectStatus status = CopySelectStatus::Disabled;
    std::vector<int32_t> tokens;
    size_t match_source_index = 0; // Index in request history where candidate continuation begins
    bool bypass_neural_propose = false;
    ProposalTicket ticket{};
};

enum class NeuralPrepareStatus {
    Ready,
    AssistantDesynced,
    AssistantPoisoned,
    NoRoom,
};

struct NeuralProposalPlan {
    NeuralPrepareStatus status = NeuralPrepareStatus::Ready;
    int32_t depth = 0;
    size_t target_pos = 0;
    size_t assistant_kv_pos = 0;
    ProposalTicket ticket{};
};

struct NeuralAdaptiveState {
    int32_t depth = 8;
    int32_t depth_lo = 1;
    int32_t depth_hi = 15;
    uint64_t neural_rounds = 0;
    uint64_t neural_proposed = 0;
    uint64_t neural_accepted = 0;
    uint64_t neural_full_accept_streak = 0;
    uint64_t neural_low_accept_streak = 0;

    bool operator==(const NeuralAdaptiveState&) const = default;
};

struct CopySpecStats {
    uint64_t copy_rounds = 0;
    uint64_t copy_proposed = 0;
    uint64_t copy_accepted = 0;
    uint64_t copy_partial_accept_rounds = 0;
    uint64_t copy_zero_accept_rounds = 0;
    uint64_t copy_skipped_disabled = 0;
    uint64_t copy_skipped_no_room = 0;
    uint64_t copy_skipped_short_history = 0;
    uint64_t copy_skipped_invalid_suffix = 0;
    uint64_t copy_skipped_no_match = 0;
    uint64_t copy_skipped_short_match = 0;
    uint64_t copy_skipped_rejected_suffix = 0;
    uint64_t assistant_syncs = 0;
    uint64_t assistant_synced_tokens = 0;
    uint64_t assistant_desync_blocks = 0;
    uint64_t assistant_poison_events = 0;
    uint64_t assistant_poison_blocks = 0;
    uint64_t assistant_checkpoint_restores = 0;
    uint64_t assistant_reconstructions = 0;
    uint64_t assistant_sync_invariant_rejects = 0;
    uint64_t stale_completion_rejections = 0;
    uint64_t foreign_session_rejections = 0;
    uint64_t verification_payload_rejections = 0;
    uint64_t reentrant_call_rejections = 0;
};

struct PendingAssistantSync {
    size_t start_pos = 0;
    std::vector<int32_t> tokens;
    bool empty() const noexcept { return tokens.empty(); }
};

// Strictly request-local, non-copyable copy-first DFlash-2 speculative policy & assistant sync state machine.
class MuseCopySpecSession {
public:
    explicit MuseCopySpecSession(MuseCopySpecConfig cfg = {},
                                 std::span<const int32_t> stop_tokens = {})
        : session_instance_id_(next_session_instance_id()),
          cfg_(cfg) {
        cfg_.vocab_size = std::max<int32_t>(1, cfg_.vocab_size);
        cfg_.ngram_len = std::max<size_t>(1, cfg_.ngram_len);
        cfg_.max_draft_len = std::clamp<size_t>(cfg_.max_draft_len, 1, kMaxDflashDraftLen);
        cfg_.min_match = std::clamp<size_t>(cfg_.min_match, 1, cfg_.max_draft_len);
        cfg_.max_history_tokens = std::max<size_t>(cfg_.ngram_len + 1, cfg_.max_history_tokens);
        cfg_.max_rejected_per_pos = std::max<size_t>(1, cfg_.max_rejected_per_pos);
        cfg_.depth_lo = std::clamp<int32_t>(cfg_.depth_lo, 1, int32_t(kMaxDflashDraftLen));
        cfg_.depth_hi = std::clamp<int32_t>(cfg_.depth_hi, cfg_.depth_lo, int32_t(kMaxDflashDraftLen));
        cfg_.initial_neural_depth = std::clamp<int32_t>(cfg_.initial_neural_depth, cfg_.depth_lo, cfg_.depth_hi);

        neural_.depth = cfg_.initial_neural_depth;
        neural_.depth_lo = cfg_.depth_lo;
        neural_.depth_hi = cfg_.depth_hi;

        for (int32_t st : stop_tokens) {
            if (is_valid_text_token(st, cfg_.vocab_size)) {
                stop_tokens_.insert(st);
            }
        }
    }

    MuseCopySpecSession(const MuseCopySpecSession&) = delete;
    MuseCopySpecSession& operator=(const MuseCopySpecSession&) = delete;
    MuseCopySpecSession(MuseCopySpecSession&&) = delete;
    MuseCopySpecSession& operator=(MuseCopySpecSession&&) = delete;

    uint64_t session_instance_id() const noexcept { return session_instance_id_; }
    bool enabled() const noexcept { return cfg_.enabled; }
    const MuseCopySpecConfig& config() const noexcept { return cfg_; }
    const NeuralAdaptiveState& neural_state() const noexcept { return neural_; }
    const CopySpecStats& copy_stats() const noexcept { return copy_stats_; }

    size_t target_pos() const noexcept { return target_pos_; }
    size_t assistant_kv_pos() const noexcept { return assistant_kv_pos_; }
    bool assistant_poisoned() const noexcept { return assistant_poisoned_; }
    bool in_callback() const noexcept { return in_callback_; }
    bool assistant_synced() const noexcept {
        return !assistant_poisoned_ && assistant_kv_pos_ == target_pos_ && pending_sync_.empty();
    }
    uint64_t request_generation() const noexcept { return request_generation_; }
    const ProposalTicket& active_proposal() const noexcept { return active_proposal_; }
    size_t history_size() const noexcept { return history_.size(); }
    const std::vector<int32_t>& history() const noexcept { return history_; }
    const PendingAssistantSync& pending_assistant_sync() const noexcept { return pending_sync_; }

    // Full request reset (e.g. R command / new request).
    // Forbidden reentrantly while inside a sync/restore/reconstruct callback.
    // Bumps request_generation_, invalidates all outstanding tickets & retained checkpoints, and clears poison.
    void reset() noexcept {
        if (reject_if_reentrant()) return;
        history_.clear();
        rejected_at_pos_.clear();
        pending_sync_.tokens.clear();
        pending_sync_.start_pos = 0;
        target_pos_ = 0;
        assistant_kv_pos_ = 0;
        assistant_poisoned_ = false;
        clear_active_proposal();
        retained_checkpoints_.clear();
        ++request_generation_;
    }

    // Ingests prompt tokens or HostPrefixCache-restored prefix tokens into bounded request-local history.
    // Picture sentinels and out-of-vocab IDs are stored as barrier sentinel -1 so suffix lookup NEVER
    // matches across or emits a picture/OOB token!
    void reset_with_prefix(std::span<const int32_t> prefix_tokens, bool assistant_kv_restored = true) {
        if (reject_if_reentrant()) return;
        reset();
        append_sanitized_history(prefix_tokens);
        target_pos_ = prefix_tokens.size();
        if (assistant_kv_restored) {
            assistant_kv_pos_ = target_pos_;
            pending_sync_.start_pos = target_pos_;
        } else {
            assistant_kv_pos_ = 0;
            pending_sync_.start_pos = 0;
            pending_sync_.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
        }
    }

    // Rewinds sequence to `new_target_pos` (e.g. branch rollback / partial restore), clearing stale
    // rejected-suffix entries and invalidating all outstanding tickets & retained checkpoints.
    // Note: rewind() NEVER clears assistant_poisoned_ — poisoned state requires explicit precommit
    // checkpoint restore or full reset/reconstruction!
    void rewind(size_t new_target_pos, bool assistant_kv_rewound = true) noexcept {
        if (reject_if_reentrant()) return;
        if (new_target_pos > target_pos_) return;
        clear_active_proposal();
        if (new_target_pos == target_pos_) return;

        const size_t drop = target_pos_ - new_target_pos;
        if (drop >= history_.size()) {
            history_.clear();
        } else {
            history_.resize(history_.size() - drop);
        }
        target_pos_ = new_target_pos;
        if (assistant_kv_pos_ > new_target_pos && assistant_kv_rewound) {
            assistant_kv_pos_ = new_target_pos;
        }
        if (!pending_sync_.empty()) {
            if (pending_sync_.start_pos >= new_target_pos || pending_sync_.start_pos != assistant_kv_pos_) {
                pending_sync_.tokens.clear();
                pending_sync_.start_pos = assistant_kv_pos_;
            } else {
                const size_t keep = new_target_pos - pending_sync_.start_pos;
                if (keep < pending_sync_.tokens.size()) {
                    pending_sync_.tokens.resize(keep);
                }
            }
        } else {
            pending_sync_.start_pos = assistant_kv_pos_;
        }
        rejected_at_pos_.clear();
        retained_checkpoints_.clear();
        ++request_generation_;
    }

    // Appends ordinary target tokens (e.g. unspeculated decode or prefill extension).
    // Fail-closed invariants:
    //   - Forbidden reentrantly inside sync/restore/reconstruct callbacks (never mutates pending_sync_!).
    //   - Rejects (returns false without mutating state) `assistant_also_synced = true` whenever
    //     pending_sync_ is non-empty, assistant is poisoned, or assistant_kv_pos_ != target_pos_!
    //   - Invalidates any active proposal ticket on non-empty append.
    bool append_tokens(std::span<const int32_t> tokens, bool assistant_also_synced = true) {
        if (reject_if_reentrant()) return false;
        if (assistant_also_synced) {
            if (assistant_poisoned_) {
                ++copy_stats_.assistant_poison_blocks;
                return false;
            }
            if (!pending_sync_.empty() || assistant_kv_pos_ != target_pos_) {
                ++copy_stats_.assistant_sync_invariant_rejects;
                return false;
            }
        }
        if (tokens.empty()) return true;

        append_sanitized_history(tokens);
        if (!assistant_also_synced) {
            if (pending_sync_.empty()) {
                if (assistant_kv_pos_ == target_pos_) {
                    pending_sync_.start_pos = target_pos_;
                    pending_sync_.tokens.insert(pending_sync_.tokens.end(), tokens.begin(), tokens.end());
                }
            } else if (is_pending_contiguous_to_target()) {
                pending_sync_.tokens.insert(pending_sync_.tokens.end(), tokens.begin(), tokens.end());
            } else {
                pending_sync_.tokens.clear();
                pending_sync_.start_pos = assistant_kv_pos_;
            }
        }
        target_pos_ += tokens.size();
        if (assistant_also_synced) {
            assistant_kv_pos_ = target_pos_;
            pending_sync_.start_pos = target_pos_;
            retained_checkpoints_.clear();
        }
        rejected_at_pos_.clear();
        clear_active_proposal();
        return true;
    }

    // Copy-first candidate selector:
    // Issues a ProposalTicket bound to session_instance_id, request_generation, target_pos,
    // proposal_ticket, max_verified_rows, reserved output/context budget, and exact candidate payload!
    CopyCandidateDecision select_copy_candidate(const RoundBudget& budget) {
        CopyCandidateDecision dec{};
        if (reject_if_reentrant()) {
            dec.status = CopySelectStatus::AssistantPoisoned;
            return dec;
        }
        if (!cfg_.enabled) {
            ++copy_stats_.copy_skipped_disabled;
            dec.status = CopySelectStatus::Disabled;
            return dec;
        }
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            clear_active_proposal();
            dec.status = CopySelectStatus::AssistantPoisoned;
            return dec;
        }

        const size_t cap = budget.max_candidate_len(cfg_.max_draft_len);
        if (cap == 0 || cap < cfg_.min_match) {
            ++copy_stats_.copy_skipped_no_room;
            clear_active_proposal();
            dec.status = CopySelectStatus::FallbackNeuralNoRoom;
            return dec;
        }

        const size_t n = history_.size();
        if (n < cfg_.ngram_len + cfg_.min_match) {
            ++copy_stats_.copy_skipped_short_history;
            clear_active_proposal();
            dec.status = CopySelectStatus::FallbackNeuralShortHistory;
            return dec;
        }

        const size_t suffix_start = n - cfg_.ngram_len;
        for (size_t k = 0; k < cfg_.ngram_len; ++k) {
            const int32_t t = history_[suffix_start + k];
            if (!is_copyable_token(t)) {
                ++copy_stats_.copy_skipped_invalid_suffix;
                clear_active_proposal();
                dec.status = CopySelectStatus::FallbackNeuralInvalidSuffix;
                return dec;
            }
        }

        bool saw_short_match = false;
        bool saw_rejected_match = false;

        for (size_t anchor = suffix_start; anchor-- > 0; ) {
            bool match = true;
            for (size_t k = 0; k < cfg_.ngram_len; ++k) {
                if (history_[anchor + k] != history_[suffix_start + k]) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;

            const size_t cont_start = anchor + cfg_.ngram_len;
            const size_t avail = std::min(cap, n - cont_start);
            if (avail < cfg_.min_match) {
                saw_short_match = true;
                continue;
            }

            std::vector<int32_t> cand;
            cand.reserve(avail);
            for (size_t j = 0; j < avail; ++j) {
                const int32_t tok = history_[cont_start + j];
                if (!is_copyable_token(tok)) break;
                cand.push_back(tok);
            }
            if (cand.size() < cfg_.min_match) {
                saw_short_match = true;
                continue;
            }
            if (is_rejected_candidate(cand)) {
                saw_rejected_match = true;
                continue;
            }

            dec.status = CopySelectStatus::CopyCandidate;
            dec.tokens = std::move(cand);
            dec.match_source_index = cont_start;
            dec.bypass_neural_propose = true;
            dec.ticket = issue_ticket(
                ProposalKind::Copy,
                /*max_verified_rows=*/dec.tokens.size(),
                /*reserved_output_budget=*/budget.remaining_output,
                /*reserved_context_budget=*/budget.remaining_context,
                /*bound_candidate=*/std::span<const int32_t>(dec.tokens));
            return dec;
        }

        clear_active_proposal();
        if (saw_rejected_match) {
            ++copy_stats_.copy_skipped_rejected_suffix;
            dec.status = CopySelectStatus::FallbackNeuralRejectedSuffix;
        } else if (saw_short_match) {
            ++copy_stats_.copy_skipped_short_match;
            dec.status = CopySelectStatus::FallbackNeuralShortMatch;
        } else {
            ++copy_stats_.copy_skipped_no_match;
            dec.status = CopySelectStatus::FallbackNeuralNoMatch;
        }
        return dec;
    }

    // Records the verification outcome of a copy-proposed round WITHOUT mutating NeuralAdaptiveState!
    // Validates ticket identity (including session_instance_id), exact candidate token IDs & digest,
    // accepted_count <= max_verified_rows (NO silent clamping!), reserved output/context budget,
    // and explicit stop/EOS bonus semantics strictly BEFORE any state mutation.
    bool record_copy_verification(const ProposalTicket& ticket,
                                  std::span<const int32_t> proposed,
                                  size_t accepted_count,
                                  std::optional<int32_t> bonus_token) {
        if (reject_if_reentrant()) return false;
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            return false;
        }
        if (!validate_active_ticket(ticket, ProposalKind::Copy)) {
            return false;
        }
        if (!validate_verification_payload(ticket, proposed, accepted_count, bonus_token)) {
            ++copy_stats_.verification_payload_rejections;
            return false;
        }
        clear_active_proposal();

        ++copy_stats_.copy_rounds;
        copy_stats_.copy_proposed += proposed.size();
        copy_stats_.copy_accepted += accepted_count;
        if (accepted_count == 0) {
            ++copy_stats_.copy_zero_accept_rounds;
        } else if (accepted_count < proposed.size()) {
            ++copy_stats_.copy_partial_accept_rounds;
        }

        std::vector<int32_t> committed;
        committed.reserve(accepted_count + (bonus_token.has_value() ? 1u : 0u));
        for (size_t i = 0; i < accepted_count; ++i) committed.push_back(proposed[i]);
        if (bonus_token.has_value()) committed.push_back(*bonus_token);

        if (committed.empty()) {
            if (rejected_at_pos_.size() < cfg_.max_rejected_per_pos && !proposed.empty()) {
                rejected_at_pos_.emplace_back(proposed.begin(), proposed.end());
            }
            return true;
        }

        if (pending_sync_.empty()) {
            if (assistant_kv_pos_ == target_pos_) {
                pending_sync_.start_pos = target_pos_;
                pending_sync_.tokens.insert(pending_sync_.tokens.end(), committed.begin(), committed.end());
            }
        } else if (is_pending_contiguous_to_target()) {
            pending_sync_.tokens.insert(pending_sync_.tokens.end(), committed.begin(), committed.end());
        } else {
            pending_sync_.tokens.clear();
            pending_sync_.start_pos = assistant_kv_pos_;
        }
        append_sanitized_history(committed);
        target_pos_ += committed.size();
        rejected_at_pos_.clear();
        return true;
    }

    // Captures a precommit checkpoint token bound to session_instance_id, a unique monotonic
    // checkpoint_id retained by this session, request_generation, assistant_kv_pos, and target_pos.
    // Returns valid=false if inside a callback, already poisoned, or facing an unbridged desync gap.
    AssistantPrecommitCheckpoint capture_assistant_checkpoint() {
        if (in_callback_ || assistant_poisoned_ || assistant_kv_pos_ > target_pos_) return {};
        if (pending_sync_.empty()) {
            if (assistant_kv_pos_ != target_pos_) return {};
        } else if (!is_pending_contiguous_to_target()) {
            return {};
        }
        AssistantPrecommitCheckpoint ckpt{
            session_instance_id_,
            next_checkpoint_id_++,
            request_generation_,
            assistant_kv_pos_,
            target_pos_,
            true,
        };
        if (retained_checkpoints_.size() >= kMaxRetainedCheckpoints) {
            retained_checkpoints_.erase(retained_checkpoints_.begin());
        }
        retained_checkpoints_.push_back(ckpt);
        return ckpt;
    }

    // Restores physical assistant KV/taps/logits via `restore_fn(ckpt.assistant_kv_pos)` and clears
    // assistant_poisoned_ ONLY when `ckpt` belongs to this session_instance_id, matches a retained
    // checkpoint_id, matches current generation & position invariants, and `restore_fn` succeeds
    // without throwing or triggering reentrant mutations.
    bool restore_assistant_checkpoint(
        const AssistantPrecommitCheckpoint& ckpt,
        const std::function<bool(size_t restore_assistant_kv_pos)>& restore_fn) {
        if (reject_if_reentrant()) return false;
        if (!ckpt.valid || !restore_fn) return false;
        if (ckpt.session_instance_id != session_instance_id_) {
            ++copy_stats_.foreign_session_rejections;
            ++copy_stats_.stale_completion_rejections;
            return false;
        }
        if (ckpt.checkpoint_id == 0 ||
            ckpt.request_generation != request_generation_ ||
            ckpt.assistant_kv_pos != assistant_kv_pos_ ||
            ckpt.assistant_kv_pos > target_pos_ ||
            ckpt.target_pos > target_pos_ ||
            !is_retained_checkpoint(ckpt)) {
            ++copy_stats_.stale_completion_rejections;
            return false;
        }
        if (pending_sync_.empty()) {
            if (ckpt.assistant_kv_pos != target_pos_) {
                ++copy_stats_.assistant_sync_invariant_rejects;
                return false;
            }
        } else if (!is_pending_contiguous_to_target()) {
            ++copy_stats_.assistant_sync_invariant_rejects;
            return false;
        }

        const uint64_t expected_gen = request_generation_;
        const size_t expected_kv_pos = assistant_kv_pos_;
        const size_t expected_target_pos = target_pos_;
        callback_reentrancy_violation_ = false;

        bool ok = false;
        {
            CallbackGuard guard(in_callback_);
            try {
                ok = restore_fn(ckpt.assistant_kv_pos);
            } catch (...) {
                assistant_poisoned_ = true;
                ++copy_stats_.assistant_poison_events;
                throw;
            }
        }
        if (!ok || callback_reentrancy_violation_ ||
            request_generation_ != expected_gen || assistant_kv_pos_ != expected_kv_pos ||
            target_pos_ != expected_target_pos) {
            assistant_poisoned_ = true;
            ++copy_stats_.assistant_poison_events;
            return false;
        }

        assistant_poisoned_ = false;
        clear_active_proposal();
        ++copy_stats_.assistant_checkpoint_restores;
        return true;
    }

    // Explicit full assistant reconstruction to `target_pos_`:
    // Resolves BOTH poisoned state and unbridged desync gaps once `reconstruct_fn(target_pos_)` succeeds.
    bool reconstruct_assistant_state(const std::function<bool(size_t target_pos)>& reconstruct_fn) {
        if (reject_if_reentrant()) return false;
        if (!reconstruct_fn) return false;
        const uint64_t expected_gen = request_generation_;
        const size_t expected_target_pos = target_pos_;
        callback_reentrancy_violation_ = false;

        bool ok = false;
        {
            CallbackGuard guard(in_callback_);
            try {
                ok = reconstruct_fn(expected_target_pos);
            } catch (...) {
                assistant_poisoned_ = true;
                ++copy_stats_.assistant_poison_events;
                throw;
            }
        }
        if (!ok || callback_reentrancy_violation_ ||
            request_generation_ != expected_gen || target_pos_ != expected_target_pos) {
            assistant_poisoned_ = true;
            ++copy_stats_.assistant_poison_events;
            return false;
        }

        assistant_kv_pos_ = target_pos_;
        pending_sync_.tokens.clear();
        pending_sync_.start_pos = target_pos_;
        assistant_poisoned_ = false;
        clear_active_proposal();
        retained_checkpoints_.clear();
        ++copy_stats_.assistant_reconstructions;
        return true;
    }

    // Issues a ticket bound to (session_instance_id, request_generation, target_pos, proposal_ticket,
    // AssistantSync, pending_span digest & tokens) for committing [assistant_kv_pos_, target_pos_).
    ProposalTicket prepare_assistant_sync() {
        if (reject_if_reentrant()) return {};
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            return {};
        }
        if (pending_sync_.empty()) {
            if (assistant_kv_pos_ != target_pos_) {
                ++copy_stats_.assistant_sync_invariant_rejects;
            }
            return {};
        }
        if (!is_pending_contiguous_to_target()) {
            ++copy_stats_.assistant_sync_invariant_rejects;
            return {};
        }
        return issue_ticket(
            ProposalKind::AssistantSync,
            /*max_verified_rows=*/pending_sync_.tokens.size(),
            /*reserved_output_budget=*/0,
            /*reserved_context_budget=*/0,
            /*bound_candidate=*/std::span<const int32_t>(pending_sync_.tokens));
    }

    // Ticket-bound assistant KV sync/commit:
    // Rejects foreign-session/stale/mismatched tickets before invoking `commit_fn`, passes an
    // immutable owned snapshot of the pending tokens to `commit_fn`, blocks reentrant mutations,
    // and marks assistant state POISONED on callback failure/throw/reentrancy.
    bool sync_assistant_kv(
        const ProposalTicket& sync_ticket,
        const std::function<bool(size_t start_pos, std::span<const int32_t> tokens)>& commit_fn) {
        if (reject_if_reentrant()) return false;
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            return false;
        }
        if (!validate_active_ticket(sync_ticket, ProposalKind::AssistantSync)) {
            return false;
        }
        if (pending_sync_.empty() || !is_pending_contiguous_to_target() ||
            pending_sync_.tokens.size() != active_candidate_tokens_.size() ||
            compute_token_span_digest(pending_sync_.tokens) != sync_ticket.candidate_digest ||
            !std::equal(pending_sync_.tokens.begin(), pending_sync_.tokens.end(), active_candidate_tokens_.begin())) {
            ++copy_stats_.assistant_sync_invariant_rejects;
            return false;
        }
        if (!commit_fn) return false;
        clear_active_proposal();
        return execute_sync_commit(commit_fn);
    }

    // Synchronous convenience assistant KV sync/commit:
    // - Refuses reentrantly and while poisoned.
    // - When pending_sync_ is empty: returns true ONLY if assistant_kv_pos_ == target_pos_;
    //   NEVER silently promotes assistant_kv_pos_ = target_pos_ when positions differ (fails closed!).
    // - Enforces contiguous [start, start + count) spanning cleanly from assistant_kv_pos_ to target_pos_.
    // - Passes an immutable owned snapshot copy to `commit_fn` and marks POISONED on false/throw/reentrancy.
    bool sync_assistant_kv(
        const std::function<bool(size_t start_pos, std::span<const int32_t> tokens)>& commit_fn) {
        if (reject_if_reentrant()) return false;
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            return false;
        }
        if (pending_sync_.empty()) {
            if (assistant_kv_pos_ == target_pos_) {
                return true;
            }
            ++copy_stats_.assistant_sync_invariant_rejects;
            return false;
        }
        if (!is_pending_contiguous_to_target()) {
            ++copy_stats_.assistant_sync_invariant_rejects;
            return false;
        }
        if (!commit_fn) return false;
        clear_active_proposal();
        return execute_sync_commit(commit_fn);
    }

    // Gate called BEFORE running a neural DFlash-2 proposal:
    // Enforces poison & assistant KV sync invariants and binds a ProposalTicket with
    // session_instance_id, max_verified_rows, reserved_output_budget, and reserved_context_budget.
    NeuralProposalPlan prepare_neural_proposal(const RoundBudget& budget) {
        NeuralProposalPlan plan{};
        plan.target_pos = target_pos_;
        plan.assistant_kv_pos = assistant_kv_pos_;
        if (reject_if_reentrant()) {
            plan.status = NeuralPrepareStatus::AssistantPoisoned;
            return plan;
        }
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            clear_active_proposal();
            plan.status = NeuralPrepareStatus::AssistantPoisoned;
            return plan;
        }
        if (!assistant_synced()) {
            ++copy_stats_.assistant_desync_blocks;
            clear_active_proposal();
            plan.status = NeuralPrepareStatus::AssistantDesynced;
            return plan;
        }
        const size_t cap = budget.max_candidate_len(static_cast<size_t>(neural_.depth));
        if (cap == 0) {
            clear_active_proposal();
            plan.status = NeuralPrepareStatus::NoRoom;
            return plan;
        }
        plan.status = NeuralPrepareStatus::Ready;
        plan.depth = static_cast<int32_t>(cap);
        plan.ticket = issue_ticket(
            ProposalKind::Neural,
            /*max_verified_rows=*/cap,
            /*reserved_output_budget=*/budget.remaining_output,
            /*reserved_context_budget=*/budget.remaining_context,
            /*bound_candidate=*/std::span<const int32_t>{});
        return plan;
    }

    // Binds the exact neural draft candidate token IDs & 64-bit digest onto an active neural
    // ProposalTicket before verification (one-shot binding; fails closed with zero state mutation
    // on invalid/foreign/stale ticket, empty/oversized draft, or invalid token IDs).
    bool bind_neural_proposal_candidate(ProposalTicket& ticket, std::span<const int32_t> proposed) {
        if (reject_if_reentrant()) return false;
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            return false;
        }
        if (!assistant_synced()) {
            ++copy_stats_.assistant_desync_blocks;
            return false;
        }
        if (!validate_active_ticket(ticket, ProposalKind::Neural)) {
            return false;
        }
        if (active_proposal_.candidate_digest != 0 ||
            proposed.empty() ||
            proposed.size() > active_proposal_.max_verified_rows) {
            ++copy_stats_.verification_payload_rejections;
            return false;
        }
        for (int32_t tok : proposed) {
            if (!is_valid_text_token(tok, cfg_.vocab_size)) {
                ++copy_stats_.verification_payload_rejections;
                return false;
            }
        }
        const uint64_t digest = compute_token_span_digest(proposed);
        active_proposal_.expected_candidate_len = proposed.size();
        active_proposal_.candidate_digest = digest;
        active_candidate_tokens_.assign(proposed.begin(), proposed.end());
        ticket = active_proposal_;
        return true;
    }

    // Records a NEURAL DFlash-2 verification round: updates adaptive depth & neural stats ONLY,
    // without touching copy stats, and keeps assistant_kv_pos synchronized with target_pos.
    // MANDATORY BINDING: caller MUST bind exact candidate tokens via bind_neural_proposal_candidate()
    // before calling record_neural_verification(); unbound tickets (digest==0 or empty bound tokens)
    // are rejected FAIL-CLOSED with zero state mutation.
    // Validates session_instance_id, ticket binding, exact element-by-element bound token vector
    // + digest, accepted_count <= proposed.size() <= max_verified_rows (NO silent clamping!),
    // reserved output/context budget, and stop/EOS bonus rules strictly BEFORE any state mutation.
    bool record_neural_verification(const ProposalTicket& ticket,
                                    std::span<const int32_t> proposed,
                                    size_t accepted_count,
                                    std::optional<int32_t> bonus_token) {
        if (reject_if_reentrant()) return false;
        if (assistant_poisoned_) {
            ++copy_stats_.assistant_poison_blocks;
            return false;
        }
        if (!assistant_synced()) {
            ++copy_stats_.assistant_desync_blocks;
            return false;
        }
        if (!validate_active_ticket(ticket, ProposalKind::Neural)) {
            return false;
        }
        if (ticket.candidate_digest == 0 ||
            active_proposal_.candidate_digest == 0 ||
            active_proposal_.expected_candidate_len == 0 ||
            active_candidate_tokens_.empty() ||
            !validate_verification_payload(ticket, proposed, accepted_count, bonus_token)) {
            ++copy_stats_.verification_payload_rejections;
            return false;
        }
        clear_active_proposal();

        ++neural_.neural_rounds;
        neural_.neural_proposed += proposed.size();
        neural_.neural_accepted += accepted_count;

        if (!proposed.empty()) {
            if (accepted_count == proposed.size()) {
                ++neural_.neural_full_accept_streak;
                neural_.neural_low_accept_streak = 0;
                if (neural_.neural_full_accept_streak >= 2 && neural_.depth < neural_.depth_hi) {
                    neural_.depth = std::min(neural_.depth_hi, neural_.depth + 1);
                    neural_.neural_full_accept_streak = 0;
                }
            } else if (accepted_count * 2 < proposed.size()) {
                ++neural_.neural_low_accept_streak;
                neural_.neural_full_accept_streak = 0;
                if (neural_.neural_low_accept_streak >= 2 && neural_.depth > neural_.depth_lo) {
                    neural_.depth = std::max(neural_.depth_lo, neural_.depth - 1);
                    neural_.neural_low_accept_streak = 0;
                }
            } else {
                neural_.neural_full_accept_streak = 0;
                neural_.neural_low_accept_streak = 0;
            }
        }

        std::vector<int32_t> committed;
        committed.reserve(accepted_count + (bonus_token.has_value() ? 1u : 0u));
        for (size_t i = 0; i < accepted_count; ++i) committed.push_back(proposed[i]);
        if (bonus_token.has_value()) committed.push_back(*bonus_token);
        if (!committed.empty()) {
            append_sanitized_history(committed);
            target_pos_ += committed.size();
            assistant_kv_pos_ = target_pos_;
            pending_sync_.start_pos = target_pos_;
            retained_checkpoints_.clear();
            rejected_at_pos_.clear();
        }
        return true;
    }

private:
    static constexpr size_t kMaxRetainedCheckpoints = 16;

    struct CallbackGuard {
        bool& flag;
        explicit CallbackGuard(bool& f) noexcept : flag(f) { flag = true; }
        ~CallbackGuard() noexcept { flag = false; }
        CallbackGuard(const CallbackGuard&) = delete;
        CallbackGuard& operator=(const CallbackGuard&) = delete;
    };

    bool reject_if_reentrant() noexcept {
        if (!in_callback_) return false;
        ++copy_stats_.reentrant_call_rejections;
        callback_reentrancy_violation_ = true;
        assistant_poisoned_ = true;
        return true;
    }

    bool is_stop_token(int32_t tok) const noexcept {
        return stop_tokens_.find(tok) != stop_tokens_.end();
    }

    bool is_copyable_token(int32_t tok) const noexcept {
        return is_valid_text_token(tok, cfg_.vocab_size) && !is_stop_token(tok);
    }

    bool is_rejected_candidate(const std::vector<int32_t>& cand) const noexcept {
        for (const auto& rej : rejected_at_pos_) {
            if (rej == cand) return true;
        }
        return false;
    }

    bool is_pending_contiguous_to_target() const noexcept {
        if (pending_sync_.empty()) return false;
        const size_t start = pending_sync_.start_pos;
        const size_t count = pending_sync_.tokens.size();
        return start == assistant_kv_pos_ &&
               count <= std::numeric_limits<size_t>::max() - start &&
               start + count == target_pos_;
    }

    bool is_retained_checkpoint(const AssistantPrecommitCheckpoint& ckpt) const noexcept {
        for (const auto& retained : retained_checkpoints_) {
            if (retained == ckpt) return true;
        }
        return false;
    }

    void clear_active_proposal() noexcept {
        active_proposal_ = {};
        active_candidate_tokens_.clear();
    }

    ProposalTicket issue_ticket(ProposalKind kind,
                                size_t max_verified_rows,
                                size_t reserved_output_budget,
                                size_t reserved_context_budget,
                                std::span<const int32_t> bound_candidate) {
        ProposalTicket t{};
        t.session_instance_id = session_instance_id_;
        t.request_generation = request_generation_;
        t.target_pos = target_pos_;
        t.proposal_ticket = next_proposal_ticket_++;
        t.kind = kind;
        t.max_verified_rows = max_verified_rows;
        t.reserved_output_budget = reserved_output_budget;
        t.reserved_context_budget = reserved_context_budget;
        if (!bound_candidate.empty()) {
            t.expected_candidate_len = bound_candidate.size();
            t.candidate_digest = compute_token_span_digest(bound_candidate);
            active_candidate_tokens_.assign(bound_candidate.begin(), bound_candidate.end());
        } else {
            t.expected_candidate_len = 0;
            t.candidate_digest = 0;
            active_candidate_tokens_.clear();
        }
        active_proposal_ = t;
        return t;
    }

    bool validate_active_ticket(const ProposalTicket& ticket, ProposalKind expected_kind) noexcept {
        if (ticket.session_instance_id != 0 && ticket.session_instance_id != session_instance_id_) {
            ++copy_stats_.foreign_session_rejections;
            ++copy_stats_.stale_completion_rejections;
            return false;
        }
        const bool ok = ticket.valid() &&
                        ticket.session_instance_id == session_instance_id_ &&
                        ticket.kind == expected_kind &&
                        active_proposal_.valid() &&
                        ticket == active_proposal_ &&
                        ticket.request_generation == request_generation_ &&
                        ticket.target_pos == target_pos_;
        if (!ok) {
            ++copy_stats_.stale_completion_rejections;
            return false;
        }
        return true;
    }

    // Strict payload, accepted_count, budget, and EOS-bonus validator (ZERO silent clamping!).
    // Explicit EOS bonus semantics:
    //   - Accepted tokens may NEVER extend past a stop/EOS token.
    //   - A +1 bonus token is ONLY valid when no accepted token was stop/EOS, the bonus token itself
    //     is a valid text token, and total committed tokens (accepted_count + 1) fit within BOTH
    //     ticket.reserved_output_budget and ticket.reserved_context_budget.
    bool validate_verification_payload(const ProposalTicket& ticket,
                                       std::span<const int32_t> proposed,
                                       size_t accepted_count,
                                       std::optional<int32_t> bonus_token) const noexcept {
        if (proposed.empty() || proposed.size() > ticket.max_verified_rows) {
            return false;
        }
        // Mandatory candidate binding for BOTH Copy and Neural verification:
        // Never allow unbound (digest==0 / empty bound token vector) completions to pass,
        // and always verify exact element-by-element token equality in addition to digest.
        if (ticket.candidate_digest == 0 ||
            active_proposal_.candidate_digest == 0 ||
            active_proposal_.expected_candidate_len == 0 ||
            active_candidate_tokens_.empty() ||
            proposed.size() != active_proposal_.expected_candidate_len ||
            proposed.size() != active_candidate_tokens_.size() ||
            compute_token_span_digest(proposed) != active_proposal_.candidate_digest ||
            !std::equal(proposed.begin(), proposed.end(), active_candidate_tokens_.begin())) {
            return false;
        }
        for (int32_t tok : proposed) {
            if (!is_valid_text_token(tok, cfg_.vocab_size)) return false;
        }

        if (accepted_count > proposed.size() || accepted_count > ticket.max_verified_rows) {
            return false;
        }

        bool accepted_hit_stop = false;
        for (size_t i = 0; i < accepted_count; ++i) {
            if (is_stop_token(proposed[i])) {
                if (i + 1 < accepted_count) return false; // cannot accept tokens past stop/EOS
                accepted_hit_stop = true;
            }
        }

        if (bonus_token.has_value()) {
            if (accepted_hit_stop) return false; // no +1 bonus token after accepted stop/EOS
            if (!is_valid_text_token(*bonus_token, cfg_.vocab_size)) return false;
        }

        const size_t bonus_count = bonus_token.has_value() ? 1u : 0u;
        if (accepted_count > std::numeric_limits<size_t>::max() - bonus_count) return false;
        const size_t committed_count = accepted_count + bonus_count;
        if (committed_count > ticket.reserved_output_budget ||
            committed_count > ticket.reserved_context_budget) {
            return false;
        }
        return true;
    }

    bool execute_sync_commit(
        const std::function<bool(size_t start_pos, std::span<const int32_t> tokens)>& commit_fn) {
        const uint64_t expected_gen = request_generation_;
        const size_t start = pending_sync_.start_pos;
        const size_t count = pending_sync_.tokens.size();
        const size_t expected_target_pos = target_pos_;
        // Immutable owned copy passed to callback so even attempted reentrant mutations can NEVER
        // invalidate or alias the span viewed by commit_fn!
        const std::vector<int32_t> immutable_tokens_snapshot(pending_sync_.tokens.begin(),
                                                             pending_sync_.tokens.end());
        callback_reentrancy_violation_ = false;

        bool ok = false;
        {
            CallbackGuard guard(in_callback_);
            try {
                ok = commit_fn(start, std::span<const int32_t>(immutable_tokens_snapshot));
            } catch (...) {
                assistant_poisoned_ = true;
                ++copy_stats_.assistant_poison_events;
                throw;
            }
        }
        if (!ok || callback_reentrancy_violation_ || assistant_poisoned_ ||
            request_generation_ != expected_gen ||
            target_pos_ != expected_target_pos || assistant_kv_pos_ != start ||
            pending_sync_.start_pos != start || pending_sync_.tokens.size() != count ||
            count > std::numeric_limits<size_t>::max() - start || start + count != target_pos_) {
            assistant_poisoned_ = true;
            ++copy_stats_.assistant_poison_events;
            return false;
        }

        assistant_kv_pos_ = start + count;
        pending_sync_.tokens.clear();
        pending_sync_.start_pos = assistant_kv_pos_;
        retained_checkpoints_.clear();
        ++copy_stats_.assistant_syncs;
        copy_stats_.assistant_synced_tokens += count;
        return true;
    }

    void append_sanitized_history(std::span<const int32_t> tokens) {
        if (tokens.empty()) return;
        for (int32_t t : tokens) {
            // Picture sentinels and OOB tokens become barrier -1 so suffix lookup never crosses them!
            history_.push_back(is_valid_text_token(t, cfg_.vocab_size) ? t : -1);
        }
        if (history_.size() > cfg_.max_history_tokens) {
            const size_t excess = history_.size() - cfg_.max_history_tokens;
            history_.erase(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>(excess));
        }
    }

    uint64_t session_instance_id_ = 0;
    MuseCopySpecConfig cfg_{};
    std::unordered_set<int32_t> stop_tokens_;
    std::vector<int32_t> history_;
    std::vector<std::vector<int32_t>> rejected_at_pos_;
    PendingAssistantSync pending_sync_{};
    size_t target_pos_ = 0;
    size_t assistant_kv_pos_ = 0;
    bool assistant_poisoned_ = false;
    bool in_callback_ = false;
    bool callback_reentrancy_violation_ = false;
    uint64_t request_generation_ = 1;
    uint64_t next_proposal_ticket_ = 1;
    uint64_t next_checkpoint_id_ = 1;
    ProposalTicket active_proposal_{};
    std::vector<int32_t> active_candidate_tokens_;
    std::vector<AssistantPrecommitCheckpoint> retained_checkpoints_;
    NeuralAdaptiveState neural_{};
    CopySpecStats copy_stats_{};
};

} // namespace b70::muse_copy_spec
