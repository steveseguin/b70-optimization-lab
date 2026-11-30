#pragma once
// A read prompt saved to a file and loaded back (ink_run INK_SAVE_CACHE / INK_LOAD_CACHE): the engine's state after a
// prompt (every full layer's keys and values, the windowed layers' last positions, the convolution states, the last
// logits row) and the drafter's (its three layers' cached positions and the last head-context row), so a later run
// over the same prompt, or one that continues it, starts where the first stopped. Every value is copied as it is, by
// position: a run with another context size (another step size, ring size or V row length) loads the same file.
// The file is written and read with O_DIRECT in 64 MiB pieces (no page cache; host memory 64 MiB), card copies of at
// most a piece each.
#include "dflash2.hpp"
#ifdef INK_WIDE_MULTI
#include "swa_ring_plan.hpp"
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace ink {

struct CacheHdr {
    char magic[8];
    uint64_t n_tok, n_app, kd, E, conv_n, vocab_padded, model_id;
    uint64_t eng_cnt[64]; // positions saved per application (windowed: the last ring's worth)
    uint64_t has_dr, dr_nl, dr_kd, dr_E;
    uint64_t dr_cnt[8];
};

class CacheIO {
    static constexpr size_t PIECE = 64u << 20, ALIGN = 4096;
    int fd = -1;
    bool wr;
    char *buf = nullptr;
    size_t used = 0, have = 0; // writer: bytes in buf; reader: bytes read into buf (used = consumed)
    bool eof = false;
    sycl::queue *q;
    void flush() { // writer: buf full (or the end, padded)
        q->wait();
        size_t n = (used + ALIGN - 1) / ALIGN * ALIGN;
        if (n > used) std::memset(buf + used, 0, n - used);
        for (size_t o = 0; o < n;) {
            const ssize_t r = ::write(fd, buf + o, n - o);
            if (r <= 0) throw std::runtime_error(std::string("cache file: write failed: ") + std::strerror(errno));
            o += (size_t)r;
        }
        bytes += used;
        used = 0;
    }
    void refill() { // reader: everything in buf consumed
        q->wait(); // (copies from buf to the card done)
        have = used = 0;
        while (have < PIECE && !eof) {
            const ssize_t r = ::read(fd, buf + have, PIECE - have);
            if (r < 0) throw std::runtime_error(std::string("cache file: read failed: ") + std::strerror(errno));
            if (r == 0) eof = true;
            have += (size_t)r;
            bytes += (size_t)r;
        }
        if (have == 0) throw std::runtime_error("cache file: shorter than its header says");
    }

  public:
    size_t bytes = 0;
    // card copies through another queue from here on (a split: each application's rows on its engine's card); the
    // copies queued so far finish first, so the piece buffer's bytes are where they should be
    void set_queue(sycl::queue &nq) {
        if (&nq == q) return;
        q->wait();
        q = &nq;
    }
    CacheIO(const std::string &path, bool write, sycl::queue &queue) : wr(write), q(&queue) {
        const int fl = write ? (O_WRONLY | O_CREAT | O_TRUNC) : O_RDONLY;
        fd = ::open(path.c_str(), fl | O_DIRECT, 0644);
        if (fd < 0 && errno == EINVAL) fd = ::open(path.c_str(), fl, 0644); // (a file system without O_DIRECT)
        if (fd < 0) throw std::runtime_error("cache file " + path + ": " + std::strerror(errno));
        buf = (char *)std::aligned_alloc(ALIGN, PIECE);
        if (!buf) throw std::runtime_error("cache file: no host buffer");
    }
    ~CacheIO() {
        if (buf) { q->wait(); std::free(buf); }
        if (fd >= 0) ::close(fd);
    }
    uint64_t file_size() const {
        struct stat st {};
        if (::fstat(fd, &st) != 0) throw std::runtime_error(std::string("cache file: fstat failed: ") + std::strerror(errno));
        if (!S_ISREG(st.st_mode) || st.st_size < 0) throw std::runtime_error("cache file: not a regular file");
        return (uint64_t)st.st_size;
    }
    void finish() {
        if (wr && used) flush();
        if (wr && ::fsync(fd) != 0) throw std::runtime_error(std::string("cache file: fsync failed: ") + std::strerror(errno));
    }
    // host bytes
    void put(const void *p, size_t n) {
        const char *c = (const char *)p;
        while (n) {
            const size_t k = std::min(n, PIECE - used);
            q->wait();
            std::memcpy(buf + used, c, k);
            used += k; c += k; n -= k;
            if (used == PIECE) flush();
        }
    }
    void get(void *p, size_t n) {
        char *c = (char *)p;
        while (n) {
            if (used == have) refill();
            const size_t k = std::min(n, have - used);
            std::memcpy(c, buf + used, k);
            used += k; c += k; n -= k;
        }
    }
    // card bytes: copied straight between the card and the piece buffer (the copies finish before the buffer is reused)
    void put_dev(const void *dev, size_t n) {
        const char *c = (const char *)dev;
        while (n) {
            const size_t k = std::min(n, PIECE - used);
            q->memcpy(buf + used, c, k);
            used += k; c += k; n -= k;
            if (used == PIECE) flush();
        }
    }
    void get_dev(void *dev, size_t n) {
        char *c = (char *)dev;
        while (n) {
            if (used == have) refill();
            const size_t k = std::min(n, have - used);
            q->memcpy(c, buf + used, k);
            used += k; c += k; n -= k;
        }
    }
    void skip(size_t n) {
        while (n) {
            if (used == have) refill();
            const size_t k = std::min(n, have - used);
            used += k; n -= k;
        }
    }
};

namespace cache_detail {
inline bool add_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}
inline bool mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}
#ifdef INK_WIDE_MULTI
inline void refuse_ring9_mask(int64_t mask) {
    if (mask == swa9::RING - 1) throw std::runtime_error("cache file: INK_RING9 state is not supported");
}
#endif
// positions [p0, p1) of a cache whose slot is position & mask, as runs of consecutive slots
template <class F> void runs(int64_t p0, int64_t p1, int64_t mask, F f) {
    for (int64_t p = p0; p < p1;) {
        const int64_t s = p & mask, n = std::min(p1 - p, mask - s + 1);
        f(s, n);
        p += n;
    }
}
// rows of w halfs per slot ([slot][w]), positions [p1 - cnt, p1)
#ifdef INK_WIDE_MULTI
inline void save_rows(CacheIO &io, const sycl::half *c, int64_t w, int64_t mask, int64_t cnt, int64_t p1) {
    refuse_ring9_mask(mask);
    runs(p1 - cnt, p1, mask, [&](int64_t s, int64_t n) { io.put_dev(c + s * w, sizeof(sycl::half) * (size_t)(n * w)); });
}
#else
inline void save_rows(CacheIO &io, const sycl::half *c, int64_t w, int64_t mask, int64_t cnt, int64_t p1) {
    runs(p1 - cnt, p1, mask, [&](int64_t s, int64_t n) { io.put_dev(c + s * w, sizeof(sycl::half) * (size_t)(n * w)); });
}
#endif
// the file holds cnt positions ending at p1; the cache takes the last min(cnt, room) of them
#ifdef INK_WIDE_MULTI
inline void load_rows(CacheIO &io, sycl::half *c, int64_t w, int64_t mask, int64_t cnt, int64_t room, int64_t p1) {
    refuse_ring9_mask(mask);
    const int64_t k = std::min(cnt, room);
    io.skip(sizeof(sycl::half) * (size_t)((cnt - k) * w));
    runs(p1 - k, p1, mask, [&](int64_t s, int64_t n) { io.get_dev(c + s * w, sizeof(sycl::half) * (size_t)(n * w)); });
}
#else
inline void load_rows(CacheIO &io, sycl::half *c, int64_t w, int64_t mask, int64_t cnt, int64_t room, int64_t p1) {
    const int64_t k = std::min(cnt, room);
    io.skip(sizeof(sycl::half) * (size_t)((cnt - k) * w));
    runs(p1 - k, p1, mask, [&](int64_t s, int64_t n) { io.get_dev(c + s * w, sizeof(sycl::half) * (size_t)(n * w)); });
}
#endif
// a transposed cache ([w][ld]): row by row, positions [p1 - cnt, p1)
inline void save_t(CacheIO &io, const sycl::half *c, int64_t w, int64_t ld, int64_t mask, int64_t cnt, int64_t p1) {
    for (int64_t r = 0; r < w; ++r)
        runs(p1 - cnt, p1, mask, [&](int64_t s, int64_t n) { io.put_dev(c + r * ld + s, sizeof(sycl::half) * (size_t)n); });
}
inline void load_t(CacheIO &io, sycl::half *c, int64_t w, int64_t ld, int64_t mask, int64_t cnt, int64_t room, int64_t p1) {
    const int64_t k = std::min(cnt, room);
    for (int64_t r = 0; r < w; ++r) {
        io.skip(sizeof(sycl::half) * (size_t)(cnt - k));
        runs(p1 - k, p1, mask, [&](int64_t s, int64_t n) { io.get_dev(c + r * ld + s, sizeof(sycl::half) * (size_t)n); });
    }
}
#ifdef INK_WIDE_MULTI
inline int64_t room_of(int mask, int64_t n) {
    refuse_ring9_mask(mask);
    return mask == 0x7fffffff ? n : std::min<int64_t>(n, (int64_t)mask + 1);
}
#else
inline int64_t room_of(int mask, int64_t n) { return mask == 0x7fffffff ? n : std::min<int64_t>(n, (int64_t)mask + 1); }
#endif
// the engine of a chain (e and its prev engines) that runs application a
inline Engine &owner_of(Engine &e, int a) {
    for (Engine *x = &e; x; x = x->prev) if (a >= x->a0 && a < x->a1) return *x;
    throw std::runtime_error("cache file: no engine runs application " + std::to_string(a));
}
} // namespace cache_detail

// the state after the prompt tok (n_past == tok.size()); lg_row: the logits row of its last token (default: the last
// row the last step left, a prompt's; after a check of guesses, the kept row)
inline size_t save_cache(const std::string &path, Engine &e, AnyDrafter *dr, const std::vector<int32_t> &tok, uint64_t model_id,
                         int lg_row = -1) {
    using namespace cache_detail;
    const HParams &h = e.m.hp;
#ifdef INK_WIDE_MULTI
    for (Engine *x = &e; x; x = x->prev)
        if (x->ring9_active) throw std::runtime_error("cache file: INK_RING9 state is not supported");
#endif
    if ((size_t)e.n_past != tok.size()) throw std::runtime_error("save_cache: the cache does not hold exactly the prompt");
    if (h.n_app > 64 || (dr && dr->nl() > 8)) throw std::runtime_error("save_cache: too many layers for the header");
    for (Engine *x = &e; x; x = x->prev) x->d.q.wait();
    CacheHdr hd{};
    std::memcpy(hd.magic, "INKC0001", 8);
    const int64_t n = e.n_past, kd = (int64_t)h.n_head_kv * h.head_dim;
    hd.n_tok = (uint64_t)n; hd.n_app = h.n_app; hd.kd = kd; hd.E = h.n_embd; hd.conv_n = e.conv_n;
    hd.vocab_padded = h.vocab_padded; hd.model_id = model_id;
    for (int a = 0; a < h.n_app; ++a) hd.eng_cnt[a] = (uint64_t)room_of(owner_of(e, a).kmask[a], n);
    if (dr) {
        hd.has_dr = dr->cache_tag(); hd.dr_nl = (uint64_t)dr->nl(); hd.dr_kd = (uint64_t)dr->kd(); hd.dr_E = (uint64_t)dr->E();
        for (int l = 0; l < dr->nl(); ++l) hd.dr_cnt[l] = (uint64_t)room_of(dr->kmask(l), n);
        if (!dr->ready_to_save()) throw std::runtime_error("save_cache: the drafter has no context");
    }
    CacheIO io(path, true, e.d.q);
    io.put(&hd, sizeof(hd));
    io.put(tok.data(), sizeof(int32_t) * tok.size());
    if (lg_row < 0) lg_row = e.n_logit_rows - 1;
    if (lg_row >= e.n_logit_rows) throw std::runtime_error("save_cache: no such logits row");
    io.put_dev(e.lg + (size_t)lg_row * h.vocab_padded, sizeof(float) * h.vocab_padded);
    for (int a = 0; a < h.n_app; ++a) { // (each application's convolution state from its engine: one engine, one block)
        Engine &o = owner_of(e, a);
        io.set_queue(o.d.q);
        io.put_dev(o.conv + ((size_t)o.cpar * h.n_app + a) * o.conv_n, sizeof(float) * (size_t)o.conv_n);
    }
    for (int a = 0; a < h.n_app; ++a) {
        Engine &o = owner_of(e, a);
        io.set_queue(o.d.q);
        const int64_t cnt = (int64_t)hd.eng_cnt[a];
        save_rows(io, o.Kc[a], kd, o.kmask[a], cnt, n);
        if (o.vld) save_t(io, o.Vc[a], kd, o.kvl[a], o.kmask[a], cnt, n);
        else save_rows(io, o.Vc[a], kd, o.kmask[a], cnt, n);
    }
    io.set_queue(e.d.q);
    if (dr) {
        for (int l = 0; l < dr->nl(); ++l) {
            save_rows(io, dr->Kc(l), dr->kd(), dr->kmask(l), (int64_t)hd.dr_cnt[l], n);
            save_rows(io, dr->Vc(l), dr->kd(), dr->kmask(l), (int64_t)hd.dr_cnt[l], n);
        }
        if (dr->has_rrows()) io.put_dev(dr->rrows_live(), sizeof(float) * (size_t)dr->E());
    }
    io.finish();
    return io.bytes;
}

// the tokens of a saved prompt (empty if the file is not one of this model's, or has another drafter when want_dr != 0)
inline std::vector<int32_t> cache_tokens(const std::string &path, sycl::queue &q, uint64_t model_id, uint64_t want_dr = 0,
                                         size_t max_tok = std::numeric_limits<size_t>::max()) {
    using namespace cache_detail;
    CacheIO io(path, false, q);
    const uint64_t fsz = io.file_size();
    if (fsz < sizeof(CacheHdr)) return {};
    CacheHdr hd{};
    io.get(&hd, sizeof(hd));
    if (std::memcmp(hd.magic, "INKC0001", 8) || hd.model_id != model_id) return {};
    if (want_dr && hd.has_dr != want_dr) return {};
    if (hd.n_tok > (uint64_t)max_tok) return {};
    uint64_t tok_bytes = 0, need = 0;
    if (!mul_u64(hd.n_tok, sizeof(int32_t), tok_bytes) || !add_u64(sizeof(CacheHdr), tok_bytes, need) || need > fsz) return {};
    if (hd.n_tok > (uint64_t)(std::numeric_limits<size_t>::max() / sizeof(int32_t))) return {};
    std::vector<int32_t> t((size_t)hd.n_tok);
    io.get(t.data(), sizeof(int32_t) * t.size());
    return t;
}

// loads a file whose prompt is tok or a prefix of it into a fresh engine (and drafter); returns the positions loaded.
// With the whole prompt loaded, its logits row is restored (next_token() works); else the caller feeds the rest.
// file_tok: the file's tokens (and tok may then be empty: any saved prompt is taken)
inline size_t load_cache(const std::string &path, Engine &e, AnyDrafter *dr, const std::vector<int32_t> &tok, uint64_t model_id,
                         size_t *file_bytes = nullptr, std::vector<int32_t> *file_tok = nullptr) {
    using namespace cache_detail;
    const HParams &h = e.m.hp;
#ifdef INK_WIDE_MULTI
    for (Engine *x = &e; x; x = x->prev)
        if (x->ring9_active) throw std::runtime_error("cache file: INK_RING9 state is not supported");
#endif
    for (Engine *x = &e; x; x = x->prev)
        if (x->n_past != 0) throw std::runtime_error("load_cache: the engine has read something already");
    if (h.n_app < 0 || h.n_app > 64) throw std::runtime_error("load_cache: too many layers for the header");
    if (e.cap <= 0 || e.conv_n < 0 || h.vocab_padded <= 0) throw std::runtime_error("load_cache: invalid engine geometry");
    CacheIO io(path, false, e.d.q);
    const uint64_t fsz = io.file_size();
    if (fsz < sizeof(CacheHdr)) throw std::runtime_error("load_cache: file is shorter than its header");
    CacheHdr hd{};
    io.get(&hd, sizeof(hd));
    const int64_t kd = (int64_t)h.n_head_kv * h.head_dim;
    if (std::memcmp(hd.magic, "INKC0001", 8) || hd.n_app != (uint64_t)h.n_app || hd.kd != (uint64_t)kd || hd.E != (uint64_t)h.n_embd ||
        hd.conv_n != (uint64_t)e.conv_n || hd.vocab_padded != (uint64_t)h.vocab_padded || hd.model_id != model_id)
        throw std::runtime_error("load_cache: " + path + " was saved by another model or engine");
    const bool any = file_tok && tok.empty();
    if (!any && hd.n_tok > (uint64_t)tok.size()) throw std::runtime_error("load_cache: the file's prompt is longer than this run's");
    if (hd.n_tok > (uint64_t)(e.cap - 1)) throw std::runtime_error("load_cache: the context is too small for the file");
    const int64_t n = (int64_t)hd.n_tok;
    // Validate drafter metadata, ALL engine/drafter KV counts, and full checked payload extent BEFORE any host alloc or device write.
    if (dr && !hd.has_dr) throw std::runtime_error("load_cache: the file has no drafter state (save it with INK_DRAFT, or load without)");
    if (dr && (hd.has_dr != dr->cache_tag() || hd.dr_nl != (uint64_t)dr->nl() || hd.dr_kd != (uint64_t)dr->kd() || hd.dr_E != (uint64_t)dr->E()))
        throw std::runtime_error("load_cache: the file's drafter is another one");
    if (dr) {
        if (n <= 0) throw std::runtime_error("load_cache: empty drafter cache");
        if (dr->nl() <= 0 || dr->nl() > 8 || dr->kd() <= 0 || dr->E() <= 0)
            throw std::runtime_error("load_cache: invalid drafter geometry");
    }
    uint64_t need = sizeof(CacheHdr);
    auto add_bytes = [&](uint64_t elems, uint64_t elem_sz) {
        uint64_t prod = 0;
        if (!mul_u64(elems, elem_sz, prod) || !add_u64(need, prod, need))
            throw std::runtime_error("load_cache: payload size overflow");
    };
    add_bytes(hd.n_tok, sizeof(int32_t));
    add_bytes((uint64_t)h.vocab_padded, sizeof(float));
    for (int a = 0; a < h.n_app; ++a) {
        Engine &o = owner_of(e, a);
        if (o.conv_n != e.conv_n) throw std::runtime_error("load_cache: mismatched conv_n across split engines");
        (void)room_of(o.kmask[a], n); // refuses INK_RING9 before any device write
        const int64_t eng_need = (h.swa[a] && h.n_swa > 0) ? std::min<int64_t>(n, h.n_swa) : n;
        if (hd.eng_cnt[a] < (uint64_t)eng_need || hd.eng_cnt[a] > (uint64_t)n)
            throw std::runtime_error("load_cache: invalid engine position count");
        add_bytes((uint64_t)o.conv_n, sizeof(float));
        uint64_t row_elems = 0;
        if (!mul_u64(hd.eng_cnt[a], (uint64_t)kd, row_elems))
            throw std::runtime_error("load_cache: engine KV size overflow");
        add_bytes(row_elems, 2u * sizeof(sycl::half)); // K + V
    }
    if (dr) {
        for (int l = 0; l < dr->nl(); ++l) {
            (void)room_of(dr->kmask(l), n);
            const int64_t dr_need = dr->min_cache_cnt(l, n);
            if (hd.dr_cnt[l] < (uint64_t)dr_need || hd.dr_cnt[l] > (uint64_t)n)
                throw std::runtime_error("load_cache: invalid drafter position count");
            uint64_t row_elems = 0;
            if (!mul_u64(hd.dr_cnt[l], (uint64_t)dr->kd(), row_elems))
                throw std::runtime_error("load_cache: drafter KV size overflow");
            add_bytes(row_elems, 2u * sizeof(sycl::half)); // K + V
        }
        if (dr->has_rrows()) add_bytes((uint64_t)dr->E(), sizeof(float));
    } else if (hd.has_dr) {
        if (hd.has_dr != 1u && hd.has_dr != 2u)
            throw std::runtime_error("load_cache: unrecognized on-disk drafter tag");
        if (n <= 0 || hd.dr_nl == 0 || hd.dr_nl > 8 || hd.dr_kd == 0 || hd.dr_E == 0)
            throw std::runtime_error("load_cache: invalid on-disk drafter metadata");
        for (uint64_t l = 0; l < hd.dr_nl; ++l) {
            if (hd.dr_cnt[l] == 0 || hd.dr_cnt[l] > (uint64_t)n)
                throw std::runtime_error("load_cache: invalid on-disk drafter position count");
            uint64_t row_elems = 0;
            if (!mul_u64(hd.dr_cnt[l], hd.dr_kd, row_elems))
                throw std::runtime_error("load_cache: on-disk drafter KV size overflow");
            add_bytes(row_elems, 2u * sizeof(sycl::half)); // K + V
        }
        if (hd.has_dr == 1u) add_bytes(hd.dr_E, sizeof(float)); // DSpark rrows
    }
    if (need > fsz) throw std::runtime_error("load_cache: file is shorter than its header says");

    std::vector<int32_t> ft((size_t)n);
    io.get(ft.data(), sizeof(int32_t) * (size_t)n);
    if (!any && !std::equal(ft.begin(), ft.end(), tok.begin())) throw std::runtime_error("load_cache: this run's prompt does not start with the file's");
    if (file_tok) *file_tok = ft;
    io.get_dev(e.lg, sizeof(float) * h.vocab_padded); // row 0
    for (int a = 0; a < h.n_app; ++a) { // copy 0, each application's on its engine
        Engine &o = owner_of(e, a);
        io.set_queue(o.d.q);
        io.get_dev(o.conv + (size_t)a * o.conv_n, sizeof(float) * (size_t)o.conv_n);
    }
    for (int a = 0; a < h.n_app; ++a) {
        Engine &o = owner_of(e, a);
        io.set_queue(o.d.q);
        const int64_t cnt = (int64_t)hd.eng_cnt[a], room = room_of(o.kmask[a], n);
        load_rows(io, o.Kc[a], kd, o.kmask[a], cnt, room, n);
        if (o.vld) load_t(io, o.Vc[a], kd, o.kvl[a], o.kmask[a], cnt, room, n);
        else load_rows(io, o.Vc[a], kd, o.kmask[a], cnt, room, n);
    }
    io.set_queue(e.d.q);
    if (dr) {
        for (int l = 0; l < dr->nl(); ++l) {
            const int64_t cnt = (int64_t)hd.dr_cnt[l], room = room_of(dr->kmask(l), n);
            load_rows(io, dr->Kc(l), dr->kd(), dr->kmask(l), cnt, room, n);
            load_rows(io, dr->Vc(l), dr->kd(), dr->kmask(l), cnt, room, n);
        }
        if (dr->has_rrows()) io.get_dev(dr->rrows_base(), sizeof(float) * (size_t)dr->E());
        dr->mark_restored(n > 0);
    }
    for (Engine *x = &e; x; x = x->prev) {
        x->d.q.wait();
        x->n_past = (int)n;
        x->cpar = 0;
    }
    e.n_logit_rows = 1;
    if (file_bytes) *file_bytes = io.bytes;
    return (size_t)n;
}

} // namespace ink
