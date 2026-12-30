#pragma once
#include "win_file.hpp"
#include <aclapi.h>
#include <vector>

namespace arcane::voice::win {
// Equivalent to the POSIX regular-file/private-mode check. Inspect the DACL
// on the very handle that will be read. Reject missing or exotic ACLs rather
// than trusting the lossy permission bits returned by the Windows CRT.
inline void check_private_dacl(HANDLE file) {
    HANDLE token{};
    if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token))
        throw std::runtime_error("cannot determine current Windows user");
    Handle guard(token);
    DWORD len = 0;
    ::GetTokenInformation(token, TokenUser, nullptr, 0, &len);
    std::vector<unsigned char> user(len);
    if (!len || !::GetTokenInformation(token, TokenUser, user.data(), len, &len))
        throw std::runtime_error("cannot query Windows user");
    const auto trusted = [&](PSID sid) {
        return sid && ::IsValidSid(sid) &&
               (::EqualSid(sid, reinterpret_cast<TOKEN_USER*>(user.data())->User.Sid) ||
                ::IsWellKnownSid(sid, WinLocalSystemSid) || ::IsWellKnownSid(sid, WinBuiltinAdministratorsSid));
    };
    struct Descriptor {
        PSECURITY_DESCRIPTOR p{};
        ~Descriptor() { if (p) ::LocalFree(p); }
    } descriptor;
    PSID owner = nullptr;
    PACL dacl = nullptr;
    if (::GetSecurityInfo(file, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                          &owner, nullptr, &dacl, nullptr, &descriptor.p) != ERROR_SUCCESS ||
        !trusted(owner) || !dacl || !::IsValidAcl(dacl))
        throw std::runtime_error("--auth-token-file must be owned and protected by the current Windows user");
    for (DWORD i = 0; i < dacl->AceCount; ++i) {
        void* ace = nullptr;
        if (!::GetAce(dacl, i, &ace)) throw std::runtime_error("cannot inspect --auth-token-file access");
        const auto type = static_cast<ACE_HEADER*>(ace)->AceType;
        if (type == ACCESS_DENIED_ACE_TYPE) continue;
        if (type != ACCESS_ALLOWED_ACE_TYPE || !trusted(&static_cast<ACCESS_ALLOWED_ACE*>(ace)->SidStart))
            throw std::runtime_error("--auth-token-file may grant access only to this user, SYSTEM and Administrators");
    }
}

inline std::string read_private_file(const std::string& path) {
    Handle file;
    const uint64_t size = open_regular(file, path, true);
    check_private_dacl(file.fd);
    if (size > 64 * 1024) throw std::runtime_error("--auth-token-file too large");
    std::string data(static_cast<size_t>(size), '\0');
    pread_exact(file.fd, data.data(), data.size(), 0);
    return data;
}
} // namespace arcane::voice::win
