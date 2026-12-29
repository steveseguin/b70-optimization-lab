// Wave-P0 Track 0B: the serve loop's command reader (`X` cancel) and live-token bookkeeping. Host only, no model.
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//       arcane/tests/test_wave_p0_cancel_cpu.cpp -o /tmp/wave_p0/test_cancel_cpu && /tmp/wave_p0/test_cancel_cpu
#include "../tools/serve_stdin_reader.hpp"

#include <chrono>
#include <cstdio>
#include <functional>
#include <sstream>
#include <streambuf>
#ifndef _WIN32
  #include <csignal>
#endif

using namespace b70::serve;
using namespace std::chrono_literals;
using Reader = ServeStdinReader;
using Ids = std::vector<int32_t>;

static int checks = 0, failures = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        ++checks;                                                            \
        if (!(c)) {                                                          \
            ++failures;                                                      \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);        \
        }                                                                    \
    } while (0)

// Ends the process when a test hangs. A join that never returns cannot report itself.
static void run(const char* name, void (*test)()) {
#ifndef _WIN32
    static const char* volatile running;
    running = name;
    std::signal(SIGALRM, [](int) {
        const char* s = running;
        size_t n = 0;
        while (s[n]) ++n;
        (void)!::write(STDERR_FILENO, "FAIL timeout in ", 16);
        (void)!::write(STDERR_FILENO, s, n);
        (void)!::write(STDERR_FILENO, "\n", 1);
        ::_exit(124);
    });
    ::alarm(60);
    test();
    ::alarm(0);
#else
    (void)name;
    test();
#endif
}
#define RUN(test) run(#test, test)

static bool eventually(const std::function<bool()>& ok) {
    const auto end = std::chrono::steady_clock::now() + 5s;
    while (!ok()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(100us);
    }
    return true;
}

// A blocking stream the test feeds piece by piece.
class FeedBuf : public std::streambuf {
public:
    void feed(const std::string& s) {
        { std::lock_guard lock(m_); pending_ += s; }
        cv_.notify_all();
    }
    void close() {
        { std::lock_guard lock(m_); closed_ = true; }
        cv_.notify_all();
    }

protected:
    int_type underflow() override {
        std::unique_lock lock(m_);
        cv_.wait(lock, [&] { return !pending_.empty() || closed_; });
        if (pending_.empty()) return traits_type::eof();
        cur_ = std::exchange(pending_, {});
        setg(cur_.data(), cur_.data(), cur_.data() + cur_.size());
        return traits_type::to_int_type(cur_[0]);
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::string pending_, cur_;
    bool closed_ = false;
};

struct Fixture {
    std::atomic<bool> cancel{false};
    FeedBuf buf;
    std::istream in{&buf};
    Reader reader{in, &cancel};
    std::string line;
    uint64_t seq = 0;
    ~Fixture() { buf.close(); }   // the reader joins after this
    bool pop() { return reader.pop(line, &seq); }
    // An idle X shows no effect; a command received behind it proves it was read.
    bool received(uint64_t n) { return eventually([&] { return reader.received() == n; }); }
};

static void test_cancel_line() {
    for (const char* s : {"X", "X ", "X   \t", "X\t"}) CHECK(Reader::is_cancel_line(s));
    for (const char* s : {"", " X", "x", "XX", "X 1", "F X", "Q"}) CHECK(!Reader::is_cancel_line(s));
}

static void test_active() {
    Fixture f;
    f.buf.feed("F 1 2 3\n");
    CHECK(f.pop() && f.line == "F 1 2 3" && f.seq == 1);
    CHECK(f.reader.active() == 1 && !f.cancel);
    f.buf.feed("X\n");
    CHECK(eventually([&] { return f.cancel.load(); }));
    CHECK(f.reader.cancel_target() == 1);
    f.reader.clear_active();
    CHECK(!f.cancel && f.reader.active() == 0);
    f.buf.feed("G2 4\n");
    CHECK(f.pop() && f.line == "G2 4" && f.seq == 2 && !f.cancel);
}

static void test_queued_before_pop() {
    Fixture f;
    f.buf.feed("F 1\nX\nF 2\n");
    CHECK(f.received(2));   // X was read, nothing popped yet
    CHECK(!f.cancel);
    CHECK(f.pop() && f.line == "F 1" && f.cancel);
    f.reader.clear_active();
    CHECK(f.pop() && f.line == "F 2" && f.seq == 2 && !f.cancel);
}

static void test_pipelined() {
    // F is running and its G2 is already queued: X covers both, and not the request after them.
    Fixture f;
    f.buf.feed("F 1\n");
    CHECK(f.pop());
    f.buf.feed("G2 8\nX\nKP 1 2\n");
    CHECK(eventually([&] { return f.cancel.load(); }));
    CHECK(f.received(3));
    f.reader.clear_active();
    CHECK(f.pop() && f.line == "G2 8" && f.cancel);
    f.reader.clear_active();
    CHECK(f.pop() && f.line == "KP 1 2" && !f.cancel);
}

static void test_idle() {
    Fixture f;
    f.buf.feed("X\nX\nF 1\n");   // before any command
    CHECK(f.pop() && f.seq == 1 && !f.cancel);
    f.reader.clear_active();
    f.buf.feed("X\nX  \nX\t\nF 2\n");   // between commands
    CHECK(f.pop() && f.line == "F 2" && f.seq == 2 && !f.cancel);
    CHECK(f.reader.cancel_target() == 1);
    f.buf.feed("X\nX\nX\n");     // several for one command
    CHECK(eventually([&] { return f.cancel.load(); }));
    f.reader.clear_active();
    f.buf.feed("F 3\n");
    CHECK(f.pop() && f.seq == 3 && !f.cancel);
}

static void test_line_endings() {
    std::atomic<bool> cancel{false};
    std::istringstream in("\r\n\nF 1\r\nX\r\nX   \t\r\nX 1\r\n  \nQ");
    Reader r(in, &cancel);
    std::string line;
    CHECK(eventually([&] { return r.received() == 4; }));
    CHECK(r.pop(line) && line == "F 1" && cancel);
    r.clear_active();
    CHECK(r.pop(line) && line == "X 1" && !cancel);   // not a cancel: the loop answers unknown_cmd
    CHECK(r.pop(line) && line == "  ");
    CHECK(r.pop(line) && line == "Q");                // no newline at the end of the input
    CHECK(!r.pop(line) && !r.pop(line));
}

static void test_eof_wakes_pop() {
    Fixture f;
    std::atomic<int> state{0};
    std::thread waiter([&] {
        std::string line;
        state = 1;
        state = f.reader.pop(line) ? 2 : 3;
    });
    CHECK(eventually([&] { return state >= 1; }));
    std::this_thread::sleep_for(5ms);
    CHECK(state == 1);
    f.buf.close();
    waiter.join();
    CHECK(state == 3);
}

#ifndef _WIN32
static void test_fd() {
    int p[2] = {-1, -1};
    const bool piped = ::pipe(p) == 0;
    CHECK(piped);
    if (!piped) return;
    auto send = [&](const std::string& s) { CHECK(::write(p[1], s.data(), s.size()) == ssize_t(s.size())); };
    std::atomic<bool> cancel{false};
    std::string line;
    {   // The writer never closes: stop() must return anyway, also from the destructor.
        Reader r(p[0], &cancel);
        send("F 1");
        send("2 3\r\nG");
        CHECK(r.pop(line) && line == "F 12 3");
        send("2 4\nX\n");
        CHECK(eventually([&] { return cancel.load(); }));
        r.clear_active();
        CHECK(r.pop(line) && line == "G2 4" && cancel);
        r.clear_active();
        send("tail without newline");
        const auto t0 = std::chrono::steady_clock::now();
        r.stop();
        r.stop();
        CHECK(std::chrono::steady_clock::now() - t0 < 1s);
        CHECK(!r.pop(line));
    }
    for (int i = 0; i < 200; ++i) Reader r(p[0], &cancel);   // stop at any point of the thread's start
    {   // A line longer than the read buffer and the pipe, then end of input.
        Reader r(p[0], &cancel);
        const std::string big = "F " + std::string(300000, '7');
        std::thread writer([&] {
            const std::string all = big + "\nQ";
            for (size_t at = 0; at < all.size();) {
                const ssize_t n = ::write(p[1], all.data() + at, all.size() - at);
                if (n <= 0) break;
                at += size_t(n);
            }
            ::close(p[1]);
        });
        CHECK(r.pop(line) && line.ends_with(big));
        CHECK(r.pop(line) && line == "Q");
        CHECK(!r.pop(line));
        writer.join();
    }
    ::close(p[0]);
    Reader closed(p[0], &cancel);   // stdin that is not open reads as ended
    CHECK(!closed.pop(line));
}
#endif

// Commands and X from one writer, a worker popping as fast as it can: whatever the timing, a command is cancelled only
// if its own X followed it.
static void test_race() {
    constexpr int kCommands = 20000;
    Fixture f;
    std::thread writer([&] {
        for (int i = 1; i <= kCommands; ++i) {
            f.buf.feed("F " + std::to_string(i) + "\n");
            if (i % 3 == 0) f.buf.feed("X\n");
        }
        f.buf.close();
    });
    uint64_t expect = 0;
    int wrong_order = 0, future = 0, missed = 0;
    while (f.pop()) {
        wrong_order += f.seq != ++expect || f.line != "F " + std::to_string(expect);
        // Cancelled means an X at or after this command: never one the writer had sent before it.
        if (f.cancel && f.reader.cancel_target() < f.seq) ++future;
        if (!f.cancel && f.reader.cancel_target() >= f.seq && !eventually([&] { return f.cancel.load(); })) ++missed;
        f.reader.clear_active();
        if (f.cancel) ++future;   // nothing is active: the flag must stay down
    }
    writer.join();
    CHECK(expect == kCommands && wrong_order == 0 && future == 0 && missed == 0);
}

static void test_live_tokens() {
    CHECK(lcp_len({}, {1}) == 0 && lcp_len({1, 2, 3}, {1, 2, 3}) == 3);
    CHECK(lcp_len({1, 2}, {1, 2, 3}) == 2 && lcp_len({1, 9, 3}, {1, 2, 3}) == 1 && lcp_len({5}, {6}) == 0);

    Ids live;
    CHECK(sync_after_prefill(live, {1, 2, 3, 4}, 0, 4) && live == Ids({1, 2, 3, 4}));
    CHECK(sync_after_prefill(live, {5, 6, 7}, 4, 6) && live == Ids({1, 2, 3, 4, 5, 6}));   // cancelled after two
    CHECK(sync_after_prefill(live, {9}, 6, 6) && live.size() == 6);                         // cancelled before any
    CHECK(!sync_after_prefill(live, {9}, 6, 8) && live.empty());    // more rows than tokens
    live = {1, 2};
    CHECK(!sync_after_prefill(live, {9}, 5, 6) && live.empty());    // the rows before it are unknown (wide commands)
    CHECK(!live_tracked(live, 6) && live_tracked(live, 0) && !live_tracked(live, -1));

    // One decode step per call: the fed token and every emitted token but the last are in the KV.
    live = {1, 2};
    const Ids out{11, 12, 13};
    CHECK(sync_after_step(live, 10, out.data(), 1, 2, 3) && live == Ids({1, 2, 10}));
    CHECK(sync_after_step(live, 11, out.data() + 1, 2, 3, 5) && live == Ids({1, 2, 10, 11, 12}));
    CHECK(live_tracked(live, 5));
    CHECK(sync_after_step(live, 13, nullptr, 0, 5, 5) && live.size() == 5);   // a step that fed nothing
    CHECK(!sync_after_step(live, 13, out.data(), 3, 5, 7) && live.empty());   // 3 tokens, 2 rows
    CHECK(sync_after_step(live, 13, out.data(), 1, 7, 8) && live.empty());    // stays unknown, not an error
    live = {1};
    CHECK(!sync_after_step(live, 2, nullptr, 0, 1, 2) && live.empty());
    live = {1, 2, 3};
    CHECK(!sync_after_step(live, 4, out.data(), 1, 3, 2) && live.empty());

    // A long run with varying acceptance matches the plain token stream at every step.
    Ids stream{100}, kv;
    int pos = 0;
    bool same = true;
    for (int step = 0; step < 500; ++step) {
        const int32_t fed = stream.back();
        const size_t commit = 1 + size_t(step * 7 % 5);
        Ids emitted;
        for (size_t i = 0; i < commit; ++i) emitted.push_back(int32_t(stream.size() * 31 + i));
        stream.insert(stream.end(), emitted.begin(), emitted.end());
        const int next = pos + int(commit);
        same = same && sync_after_step(kv, fed, emitted.data(), emitted.size(), pos, next) && live_tracked(kv, next) &&
               lcp_len(kv, stream) == size_t(next);
        pos = next;
    }
    CHECK(same && stream.size() == size_t(pos) + 1);
}

int main() {
    RUN(test_cancel_line);
    RUN(test_active);
    RUN(test_queued_before_pop);
    RUN(test_pipelined);
    RUN(test_idle);
    RUN(test_line_endings);
    RUN(test_eof_wakes_pop);
#ifndef _WIN32
    RUN(test_fd);
#endif
    RUN(test_race);
    RUN(test_live_tokens);
    std::printf("wave_p0_cancel: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
