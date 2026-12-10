// Host-only regression: no SYCL, model weights, or GPU required.
#include "xe2_host_cache.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <stdexcept>

namespace {
struct SyncSubmissionError {};
struct CompletionError {};
struct CleanupError {};

struct DeferredQueue {
    struct Copy { unsigned char* dst; const unsigned char* src; };
    std::array<Copy, 3> pending{};
    std::size_t count = 0;
    int normal_waits = 0, cleanup_waits = 0;
    bool fail_at_completion = false, fail_at_cleanup = false;

    void copy(unsigned char* dst, const unsigned char* src) {
        assert(count < pending.size());
        pending[count++] = {dst, src};
    }
    void complete() {
        for (std::size_t i = 0; i < count; ++i) *pending[i].dst = *pending[i].src;
        count = 0;
    }
    void wait_and_throw() {
        ++normal_waits;
        complete();
        if (fail_at_completion) throw CompletionError{};
    }
    void wait() {
        ++cleanup_waits;
        complete();
        if (fail_at_cleanup) throw CleanupError{};
    }
};

void exercise(bool save, int fail_before, bool completion_error, bool cleanup_error) {
    b70::PageAlignedBuffer<unsigned char> host;
    host.resize(3);
    std::array<unsigned char, 3> device{};
    auto* source = save ? device.data() : host.data();
    auto* dest = save ? host.data() : device.data();
    for (int i = 0; i < 3; ++i) {
        source[i] = static_cast<unsigned char>(11 + i);
        dest[i] = 0;
    }

    DeferredQueue q;
    q.fail_at_completion = completion_error;
    q.fail_at_cleanup = cleanup_error;
    bool saw_sync = false, saw_completion = false;
    try {
        b70::with_host_cache_copy_batch(q, [&] {
            for (int i = 0; i < 3; ++i) {
                if (i == fail_before) throw SyncSubmissionError{};
                q.copy(dest + i, source + i);
            }
        });
    } catch (const SyncSubmissionError&) {
        saw_sync = true;
    } catch (const CompletionError&) {
        saw_completion = true;
    }
    assert(saw_sync == (fail_before >= 0));
    assert(saw_completion == completion_error);
    assert(q.count == 0);
    assert(q.normal_waits == (fail_before < 0 ? 1 : 0));
    assert(q.cleanup_waits == (saw_sync || saw_completion ? 1 : 0));
    for (int i = 0; i < 3; ++i)
        assert(dest[i] == (fail_before < 0 || i < fail_before ? source[i] : 0));
}
} // namespace

int main() {
    for (bool save : {false, true}) {
        exercise(save, -1, false, false);
        for (bool cleanup_error : {false, true}) {
            for (int i = 0; i < 3; ++i) exercise(save, i, false, cleanup_error);
            exercise(save, -1, true, cleanup_error);
        }
    }
    std::puts("Qwen4 host snapshot copy batch: 18 cases passed");
}
