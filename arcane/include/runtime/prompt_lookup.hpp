#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace b70 {

class RuntimePromptLookup {
public:
    // A bounded caller can allocate its indexes up front. The default keeps the
    // sparse maps for graphs that do not provide a context limit. When
    // allow_bigram_fallback is false (or ngram_n == 2, where 2-gram IS primary),
    // only one dense table is allocated (8 B/tok instead of 16 B/tok).
    void configure(int max_draft, int ngram_n = 3, int max_ctx = 0, bool allow_bigram_fallback = true) {
        if (max_ctx < 0) throw std::invalid_argument("negative lookup context");
        const int new_max_draft = std::clamp(max_draft, 0, 7);
        const int new_n = std::clamp(ngram_n, 2, 8);
        const bool new_use_bigram = allow_bigram_fallback && (new_n > 2);
        const size_t tables = new_use_bigram ? 2 : 1;
        if (max_draft > 0 && max_ctx > 0) {
            const size_t need = 2 * tables * size_t(max_ctx);
            followers_.resize(need);
            if (need < followers_.capacity()) followers_.shrink_to_fit();
        } else {
            followers_.clear();  // retain capacity across serve-time toggles
        }
        max_draft_ = new_max_draft;
        n_ = new_n;
        use_bigram_ = new_use_bigram;
        clear();
    }

    size_t followers_capacity_bytes() const noexcept { return followers_.capacity() * sizeof(int32_t); }

    void clear() noexcept {
        if (indexed_) std::fill(followers_.begin(), followers_.end(), 0);
        map3_.clear();
        map2_.clear();
        indexed_ = 0;
    }

    static uint64_t hash_ngram(const int32_t* tokens, int n) noexcept {
        uint64_t h = 0xCBF29CE484222325ull ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            uint64_t z = (h ^ static_cast<uint32_t>(tokens[i])) + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            h = z ^ (z >> 31);
        }
        return h;
    }

    void sync(const int32_t* hist, int len) {
        if (len < indexed_) clear();
        if (max_draft_ == 0 || len <= indexed_) return;
        const size_t tables = use_bigram_ ? 2 : 1;
        if (!followers_.empty() && size_t(len) > followers_.size() / (2 * tables))
            throw std::length_error("lookup history exceeds reserved context");
        // j is the follower index. Index only followers added since the previous sync.
        for (int j = std::max(2, indexed_); j < len; ++j) {
            if (use_bigram_ || n_ == 2) put(hist, 2, j);
            if (n_ > 2 && j >= n_) put(hist, n_, j);
        }
        indexed_ = len;
    }

    int propose(const int32_t* hist, int len, int32_t cur_tok, int max_out, int32_t* out) {
        sync(hist, len);
        const int cap = std::min(max_out, max_draft_);
        if (cap <= 0 || len < 1) return 0;
        auto match = [&](int n) {
            if (len < n - 1) return 0;
            int32_t query[8];
            std::copy_n(hist + (len - (n - 1)), n - 1, query);
            query[n - 1] = cur_tok;
            const int j = find(hist, n, hash_ngram(query, n));
            if (j < n || j >= len || !std::equal(query, query + n, hist + (j - n))) return 0;
            const int count = std::min(cap, len - j);
            std::copy_n(hist + j, count, out);
            return count;
        };
        if (n_ > 2) {
            const int count = match(n_);
            if (count) return count;
            return use_bigram_ ? match(2) : 0;
        }
        return match(2);
    }

private:
    // One or two half-full linear-probing tables (two when use_bigram_ is true).
    // A follower is always >= 2, so 0 marks an empty slot. The indexed prefix is
    // append-only until clear(). Recompute keys from that prefix and keep only
    // the latest follower per full hash, including the original exact-token
    // check on a query hit.
    std::vector<int32_t> followers_;
    int32_t& slot(const int32_t* hist, int n, uint64_t key) noexcept {
        const size_t count = use_bigram_ ? followers_.size() / 2 : followers_.size();
        const size_t offset = use_bigram_ ? (n == 2 ? 0 : count) : 0;
        auto* table = followers_.data() + offset;
        size_t i = key % count;
        while (table[i] && hash_ngram(hist + (table[i] - n), n) != key)
            if (++i == count) i = 0;
        return table[i];
    }

    void put(const int32_t* hist, int n, int j) {
        const auto key = hash_ngram(hist + (j - n), n);
        if (!followers_.empty()) slot(hist, n, key) = j;
        else (n == 2 ? map2_ : map3_)[key] = j;
    }

    int find(const int32_t* hist, int n, uint64_t key) {
        if (!followers_.empty()) return slot(hist, n, key);
        const auto& map = n == 2 ? map2_ : map3_;
        const auto it = map.find(key);
        return it == map.end() ? 0 : it->second;
    }

    int max_draft_ = 0;
    int n_ = 3;
    bool use_bigram_ = true;
    int indexed_ = 0;
    std::unordered_map<uint64_t, int32_t> map3_, map2_;
};

}  // namespace b70
