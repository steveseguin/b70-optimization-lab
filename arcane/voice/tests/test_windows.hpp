#pragma once
#include "../win_file.hpp"
#include <aclapi.h>
#include <vector>

namespace voice_test {
// Use Windows ACLs, not the read-only bit exposed by _chmod.
inline void protect_token(const std::string& path, bool shared) {
    using arcane::voice::win::Handle;
    Handle token;
    if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token.fd))
        throw std::runtime_error("OpenProcessToken failed");
    DWORD len = 0;
    ::GetTokenInformation(token.fd, TokenUser, nullptr, 0, &len);
    std::vector<unsigned char> user(len);
    if (!len || !::GetTokenInformation(token.fd, TokenUser, user.data(), len, &len))
        throw std::runtime_error("GetTokenInformation failed");
    alignas(ACL) unsigned char acl_bytes[512]{};
    auto* acl = reinterpret_cast<PACL>(acl_bytes);
    BYTE everyone[SECURITY_MAX_SID_SIZE];
    len = sizeof(everyone);
    if (!::InitializeAcl(acl, sizeof(acl_bytes), ACL_REVISION) ||
        !::AddAccessAllowedAce(acl, ACL_REVISION, FILE_ALL_ACCESS, reinterpret_cast<TOKEN_USER*>(user.data())->User.Sid) ||
        (shared && (!::CreateWellKnownSid(WinWorldSid, nullptr, everyone, &len) ||
                    !::AddAccessAllowedAce(acl, ACL_REVISION, FILE_GENERIC_READ, everyone))))
        throw std::runtime_error("cannot make test ACL");
    auto name = std::filesystem::path(path).wstring();
    if (::SetNamedSecurityInfoW(name.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                                nullptr, nullptr, acl, nullptr) != ERROR_SUCCESS)
        throw std::runtime_error("cannot protect test token");
}

class Cli {
    using Handle = arcane::voice::win::Handle;
    Handle read_, process_;
    DWORD group_ = 0;
    static std::wstring quote(const std::string& arg) {
        const auto wide = std::filesystem::path(arg).wstring();
        std::wstring out = L"\"";
        size_t backslashes = 0;
        for (auto c : wide) {
            if (c == L'\\') { ++backslashes; continue; }
            if (c == L'"') backslashes = 2 * backslashes + 1;
            out.append(backslashes, L'\\');
            backslashes = 0;
            out += c;
        }
        out.append(2 * backslashes, L'\\');
        return out + L"\"";
    }
public:
    Cli(const std::string& bin, const std::vector<std::string>& args) {
        SECURITY_ATTRIBUTES attr{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        Handle write;
        if (!::CreatePipe(&read_.fd, &write.fd, &attr, 0) ||
            !::SetHandleInformation(read_.fd, HANDLE_FLAG_INHERIT, 0)) throw std::runtime_error("CreatePipe failed");
        Handle null(::CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  &attr, OPEN_EXISTING, 0, nullptr));
        if (null.fd == INVALID_HANDLE_VALUE) throw std::runtime_error("opening NUL failed");
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = si.hStdError = null.fd;
        si.hStdOutput = write.fd;
        std::wstring cmd = quote(bin);
        for (const auto& arg : args) cmd += L" " + quote(arg);
        PROCESS_INFORMATION proc{};
        if (!::CreateProcessW(std::filesystem::path(bin).c_str(), cmd.data(), nullptr, nullptr, TRUE,
                              CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &proc))
            throw std::runtime_error("CreateProcessW failed");
        ::CloseHandle(proc.hThread);
        group_ = proc.dwProcessId;
        process_.fd = proc.hProcess;
    }
    Cli(const Cli&) = delete;
    Cli& operator=(const Cli&) = delete;
    bool stop() const { return ::GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, group_) != FALSE; }
    int wait(int seconds) const {
        DWORD code = 0;
        if (::WaitForSingleObject(process_.fd, seconds * 1000) != WAIT_OBJECT_0 ||
            !::GetExitCodeProcess(process_.fd, &code)) throw std::runtime_error("CLI did not exit in time");
        return static_cast<int>(code);
    }
    ~Cli() {
        if (::WaitForSingleObject(process_.fd, 0) != WAIT_TIMEOUT) return;
        stop();
        if (::WaitForSingleObject(process_.fd, 5000) == WAIT_TIMEOUT) {
            ::TerminateProcess(process_.fd, 1);
            ::WaitForSingleObject(process_.fd, 5000);
        }
    }
    size_t read_some(char* data, DWORD n) {
        DWORD available = 0, got = 0;
        if (!::PeekNamedPipe(read_.fd, nullptr, 0, nullptr, &available, nullptr))
            throw std::runtime_error("child closed stdout before startup");
        if (!available) { ::Sleep(10); return 0; }
        if (!::ReadFile(read_.fd, data, std::min(n, available), &got, nullptr))
            throw std::runtime_error("cannot read child stdout");
        return got;
    }
};
} // namespace voice_test
