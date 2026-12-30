#pragma once
// Socket handles and the small ABI differences between WinSock2 and POSIX.
// The socket API is intentionally separate from regular-file descriptors.
#include <algorithm>
#include <climits>
#include <cstddef>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace arcane::voice::net {
#ifdef _WIN32
using Socket = SOCKET;
inline constexpr Socket invalid = INVALID_SOCKET;
inline constexpr int both = SD_BOTH, write_side = SD_SEND;
inline constexpr int send_flags = 0;
// WinSock shutdown(SD_BOTH) does not necessarily wake a pending WSAPoll.
// After each short wait, try the nonblocking operation to observe WSAESHUTDOWN.
// The caller still checks its original absolute I/O deadline.
inline constexpr int io_wait_ms = 100;
inline constexpr bool probe_after_timeout = true;
// WSAPoll reports POLLHUP when the peer half closes its send side. TCP still
// permits a response. A reset is reported through POLLERR or a failed send.
inline constexpr short write_errors = POLLERR | POLLNVAL;
struct Runtime {
    Runtime() {
        WSADATA data{};
        if (::WSAStartup(MAKEWORD(2, 2), &data) != 0) throw std::runtime_error("WSAStartup failed");
    }
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    ~Runtime() { ::WSACleanup(); }
};
inline void close(Socket fd) { ::closesocket(fd); }
inline int poll(WSAPOLLFD* fds, ULONG count, int ms) { return ::WSAPoll(fds, count, ms); }
inline bool interrupted() { return ::WSAGetLastError() == WSAEINTR; }
inline bool retry_io() {
    const int e = ::WSAGetLastError();
    return e == WSAEINTR || e == WSAEWOULDBLOCK;
}
inline int send(Socket fd, const void* p, size_t n, int flags) {
    return ::send(fd, static_cast<const char*>(p), static_cast<int>(std::min<size_t>(n, INT_MAX)), flags);
}
inline int recv(Socket fd, void* p, size_t n, int flags) {
    return ::recv(fd, static_cast<char*>(p), static_cast<int>(std::min<size_t>(n, INT_MAX)), flags);
}
inline bool option(Socket fd, int level, int name, int value) {
    return ::setsockopt(fd, level, name, reinterpret_cast<const char*>(&value), sizeof(value)) == 0;
}

// WSAPoll does not accept a pipe handle. Register the listener for FD_ACCEPT
// and wait for that event or an explicit stop, without closing a live socket.
class AcceptWait {
    WSAEVENT events_[2] = {WSA_INVALID_EVENT, WSA_INVALID_EVENT};
public:
    AcceptWait() = default;
    AcceptWait(const AcceptWait&) = delete;
    AcceptWait& operator=(const AcceptWait&) = delete;
    ~AcceptWait() { reset(); }
    bool start(Socket fd) {
        for (auto& event : events_) {
            event = ::WSACreateEvent();
            if (event == WSA_INVALID_EVENT) return false;
        }
        return ::WSAEventSelect(fd, events_[1], FD_ACCEPT) == 0;
    }
    bool ready(Socket fd) {
        const DWORD result = ::WSAWaitForMultipleEvents(2, events_, FALSE, WSA_INFINITE, FALSE);
        WSANETWORKEVENTS info{};
        return result == WSA_WAIT_EVENT_0 + 1 && ::WSAEnumNetworkEvents(fd, events_[1], &info) == 0;
    }
    void stop() { ::WSASetEvent(events_[0]); }
    void reset() {
        for (auto& event : events_) {
            if (event != WSA_INVALID_EVENT) ::WSACloseEvent(event);
            event = WSA_INVALID_EVENT;
        }
    }
};
#else
using Socket = int;
inline constexpr Socket invalid = -1;
inline constexpr int both = SHUT_RDWR, write_side = SHUT_WR;
inline constexpr int send_flags = MSG_NOSIGNAL;
inline constexpr int io_wait_ms = 10000;
inline constexpr bool probe_after_timeout = false;
inline constexpr short write_errors = POLLERR | POLLHUP | POLLNVAL;
using ::close;
using ::poll;
using ::send;
using ::recv;
inline bool interrupted() { return errno == EINTR; }
inline bool retry_io() { return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK; }
inline bool option(Socket fd, int level, int name, int value) {
    return ::setsockopt(fd, level, name, &value, sizeof(value)) == 0;
}
#endif
} // namespace arcane::voice::net
