#pragma once
// serve_stdin_reader.hpp — Wave-P0: the serve loop's command reader and its live-token bookkeeping.
// A thread reads the command pipe so an `X` line can cancel work that is still running. Host only: no SYCL, no getenv.
//
// Protocol: every non-empty line except `X` gets the next sequence number and is queued. `X` (optionally followed by
// spaces or tabs) cancels what was received before it, running or queued, and nothing received after it. An `X` that
// arrives while the worker is idle therefore names only finished commands and has no effect. With cancel=0 in @@CAP the
// worker never looks at the flag: `X` is swallowed here and changes nothing.

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <istream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <iostream>
#else
  #include <cerrno>
  #include <fcntl.h>
  #include <poll.h>
  #include <stdexcept>
  #include <unistd.h>
#endif

namespace b70::serve {

class ServeStdinReader {
public:
    struct ProcessStdin {};

    // Any stream (tests). stop() joins, so the stream must have ended, or end, by then.
    ServeStdinReader(std::istream& in, std::atomic<bool>* active_cancel) : active_cancel_(active_cancel) {
        thread_ = std::thread([this, &in] { run([&] { read_stream(in); }); });
    }

#ifndef _WIN32
    // A file descriptor (not owned). stop() wakes the thread through a pipe, so it never waits for input.
    ServeStdinReader(int fd, std::atomic<bool>* active_cancel) : active_cancel_(active_cancel) {
        if (::fcntl(fd, F_GETFD) < 0) {   // not open: the input has ended (and the pipe below could take its number)
            eof_ = true;
            return;
        }
        if (::pipe(wake_) != 0) throw std::runtime_error("serve: cannot create the reader's wakeup pipe");
        for (int end : wake_) (void)::fcntl(end, F_SETFD, FD_CLOEXEC);
        try {
            thread_ = std::thread([this, fd] { run([&] { read_fd(fd); }); });
        } catch (...) {
            close_wake();
            throw;
        }
    }
    ServeStdinReader(ProcessStdin, std::atomic<bool>* active_cancel) : ServeStdinReader(STDIN_FILENO, active_cancel) {}
#else
    ServeStdinReader(ProcessStdin, std::atomic<bool>* active_cancel) : active_cancel_(active_cancel), interrupt_(true) {
        thread_ = std::thread([this] { run([&] { read_stream(std::cin); }); });
    }
#endif

    ~ServeStdinReader() { stop(); }
    ServeStdinReader(const ServeStdinReader&) = delete;
    ServeStdinReader& operator=(const ServeStdinReader&) = delete;

    // Waits for the next command and makes it the active one. False once the input has ended and the queue is empty.
    bool pop(std::string& line, uint64_t* seq = nullptr) {
        std::unique_lock lock(m_);
        cv_.wait(lock, [&] { return !queue_.empty() || eof_; });
        if (queue_.empty()) return false;
        const uint64_t s = queue_.front().first;
        line = std::move(queue_.front().second);
        queue_.pop_front();
        active_seq_.store(s, std::memory_order_release);
        active_cancel_->store(cancel_target_seq_.load(std::memory_order_acquire) >= s, std::memory_order_release);
        if (seq) *seq = s;
        return true;
    }

    // The active command has replied.
    void clear_active() noexcept {
        std::lock_guard lock(m_);
        active_seq_.store(0, std::memory_order_release);
        active_cancel_->store(false, std::memory_order_release);
    }

    // Ends and joins the thread. Queued commands stay available to pop(). Call from one thread only.
    void stop() noexcept {
        if (!thread_.joinable()) return;
        stop_.store(true, std::memory_order_release);
#ifndef _WIN32
        if (wake_[1] >= 0) {
            const char byte = 0;
            while (::write(wake_[1], &byte, 1) < 0 && errno == EINTR) {}
        }
#else
        // Repeat: the thread may be between its stop_ check and the blocking read when the first request arrives.
        while (interrupt_ && !done_.load(std::memory_order_acquire)) {
            (void)::CancelSynchronousIo(static_cast<HANDLE>(thread_.native_handle()));
            ::Sleep(1);
        }
#endif
        thread_.join();
#ifndef _WIN32
        close_wake();
#endif
    }

    uint64_t received() const noexcept { return rx_seq_.load(std::memory_order_acquire); }
    uint64_t cancel_target() const noexcept { return cancel_target_seq_.load(std::memory_order_acquire); }
    uint64_t active() const noexcept { return active_seq_.load(std::memory_order_acquire); }

    static bool is_cancel_line(std::string_view s) noexcept {
        return !s.empty() && s.front() == 'X' && s.find_first_not_of(" \t", 1) == s.npos;
    }

private:
    template <class Read>
    void run(Read&& read) noexcept {
        try { read(); } catch (...) {}   // out of memory for a line: end the input rather than the process
        {
            std::lock_guard lock(m_);
            eof_ = true;
        }
        cv_.notify_all();
        done_.store(true, std::memory_order_release);
    }

    void on_line(std::string line) {
        while (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) return;
        {
            // pop() and clear_active() hold the same lock, so an X lands wholly before or wholly after either.
            std::lock_guard lock(m_);
            const uint64_t rx = rx_seq_.load(std::memory_order_relaxed);
            if (is_cancel_line(line)) {
                cancel_target_seq_.store(rx, std::memory_order_release);
                const uint64_t active = active_seq_.load(std::memory_order_acquire);
                // active <= rx always. Below rx, more commands were already queued behind it: X covers those too.
                if (active > 0 && active <= rx) active_cancel_->store(true, std::memory_order_release);
                return;
            }
            queue_.emplace_back(rx + 1, std::move(line));
            rx_seq_.store(rx + 1, std::memory_order_release);
        }
        cv_.notify_one();
    }

    void read_stream(std::istream& in) {
        std::string line;
        while (!stop_.load(std::memory_order_acquire) && std::getline(in, line)) on_line(std::move(line));
    }

#ifndef _WIN32
    void read_fd(int fd) {
        std::vector<char> buf(size_t(1) << 16);
        std::string partial;
        while (!stop_.load(std::memory_order_acquire)) {
            pollfd p[2] = {{fd, POLLIN, 0}, {wake_[0], POLLIN, 0}};
            if (::poll(p, 2, -1) < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (p[1].revents) return;   // stop()
            if (p[0].revents & POLLNVAL) break;
            if (!p[0].revents) continue;
            const ssize_t n = ::read(fd, buf.data(), buf.size());
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                break;
            }
            if (n == 0) break;
            std::string_view chunk(buf.data(), static_cast<size_t>(n));
            for (size_t nl; (nl = chunk.find('\n')) != chunk.npos; chunk.remove_prefix(nl + 1)) {
                partial.append(chunk.substr(0, nl));
                on_line(std::exchange(partial, {}));
            }
            partial.append(chunk);
        }
        // Like std::getline, a last line needs no newline. After stop() it would be a truncated command.
        if (!stop_.load(std::memory_order_acquire)) on_line(std::move(partial));
    }

    void close_wake() noexcept {
        for (int& end : wake_) {
            if (end >= 0) ::close(end);
            end = -1;
        }
    }
    int wake_[2] = {-1, -1};
#endif

    std::atomic<bool>* const active_cancel_;
#ifdef _WIN32
    const bool interrupt_ = false;
#endif
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::pair<uint64_t, std::string>> queue_;
    bool eof_ = false;
    std::atomic<uint64_t> rx_seq_{0};              // the last number given to a command
    std::atomic<uint64_t> cancel_target_seq_{0};   // X cancels commands up to this one
    std::atomic<uint64_t> active_seq_{0};          // 0 between commands
    std::atomic<bool> stop_{false}, done_{false};
    std::thread thread_;
};

// ---- live tokens: the ids behind KV rows [0, cur_pos) of the single sequence. Tracked while live.size() == cur_pos;
// after wide-slot commands the vector is empty and cur_pos is not, so nothing below claims a prefix.

inline size_t lcp_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    return static_cast<size_t>(std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n), b.begin()).first -
                               a.begin());
}

inline bool live_tracked(const std::vector<int32_t>& live, int pos) noexcept {
    return pos >= 0 && live.size() == static_cast<size_t>(pos);
}

// toks were fed at prev_pos and the engine now stands at pos: all of them, or the prefix a cancel left behind.
// False (and live empty) when the positions do not fit.
inline bool sync_after_prefill(std::vector<int32_t>& live, const std::vector<int32_t>& toks, int prev_pos, int pos) {
    if (!live_tracked(live, prev_pos) || pos < prev_pos || static_cast<size_t>(pos - prev_pos) > toks.size()) {
        live.clear();
        return false;
    }
    live.insert(live.end(), toks.begin(), toks.begin() + (pos - prev_pos));
    return true;
}

// One decode step fed `fed` and returned n_out tokens. All but the last are in the KV; the last is the next input.
// False when the position moved by any other amount: live no longer describes the KV and is emptied.
inline bool sync_after_step(std::vector<int32_t>& live, int32_t fed, const int32_t* out, size_t n_out, int prev_pos,
                            int pos) {
    if (!live_tracked(live, prev_pos)) {   // was not tracked before the step
        live.clear();
        return true;
    }
    if (pos == prev_pos) return true;      // nothing was fed
    if (n_out == 0 || pos < prev_pos || static_cast<size_t>(pos - prev_pos) != n_out) {
        live.clear();
        return false;
    }
    live.push_back(fed);
    live.insert(live.end(), out, out + (n_out - 1));
    return true;
}

} // namespace b70::serve
