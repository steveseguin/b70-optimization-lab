#pragma once
// Host-only PCI BDF formatting, parsing, and ordered physical-address resolution (#332, #340, #680)
// shared by the device, engine, and CLI translation units. No SYCL or Level Zero headers required.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

// Mirror ze_pci_ext_properties_t for Level Zero headers predating this API.
struct PciExtProps {
    uint32_t stype = 0x10008u;  // ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES
    void* pNext = nullptr;
    struct { uint32_t domain, bus, device, function; } address{};
    struct { int32_t genVersion, width; int64_t maxBandwidth; } maxSpeed{};
};

inline std::string format_pci_bdf(const auto& props) {
    const auto& a = props.address;
    if (a.domain > 0xffff || a.bus > 0xff || a.device > 0x1f || a.function > 7) return {};
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", unsigned(a.domain), unsigned(a.bus),
                  unsigned(a.device), unsigned(a.function));
    return buf;
}

// Strict full PCI domain:bus:device.function parser (DDDD:BB:DD.F, 12 chars, case-insensitive hex,
// no whitespace, domain required so multi-domain systems cannot collide). Canonicalizes to lowercase
// matching format_pci_bdf(). Returns false without modifying canonical_out on any invalid input.
inline bool parse_pci_bdf(std::string_view raw, std::string& canonical_out) {
    if (raw.size() != 12 || raw[4] != ':' || raw[7] != ':' || raw[10] != '.') return false;
    auto parse_hex = [](std::string_view s, uint32_t& v) -> bool {
        uint32_t acc = 0;
        for (const char ch : s) {
            uint32_t d = 0;
            if (ch >= '0' && ch <= '9') d = uint32_t(ch - '0');
            else if (ch >= 'a' && ch <= 'f') d = 10u + uint32_t(ch - 'a');
            else if (ch >= 'A' && ch <= 'F') d = 10u + uint32_t(ch - 'A');
            else return false;
            acc = (acc << 4) | d;
        }
        v = acc;
        return true;
    };
    uint32_t dom = 0, bus = 0, dev = 0, fn = 0;
    if (!parse_hex(raw.substr(0, 4), dom) || !parse_hex(raw.substr(5, 2), bus) ||
        !parse_hex(raw.substr(8, 2), dev) || !parse_hex(raw.substr(11, 1), fn)) {
        return false;
    }
    if (dom > 0xffffu || bus > 0xffu || dev > 0x1fu || fn > 7u) return false;
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", unsigned(dom), unsigned(bus),
                  unsigned(dev), unsigned(fn));
    canonical_out.assign(buf);
    return true;
}

// Parse comma-separated ordered full PCI BDFs (--pci-cards). Preserves exact requested rank order
// and rejects empty lists, malformed/short addresses, and duplicates (case-insensitive).
// Returns "" on success and sets out; returns an error reason otherwise.
inline std::string parse_pci_cards(std::string_view csv, std::vector<std::string>& out) {
    if (csv.empty()) return "--pci-cards: empty list";
    std::vector<std::string> parsed;
    size_t at = 0;
    while (true) {
        const size_t comma = csv.find(',', at);
        const std::string_view item = csv.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at);
        std::string canonical;
        if (!parse_pci_bdf(item, canonical)) {
            return "--pci-cards: '" + std::string(item) +
                   "' is not a full PCI domain:bus:device.function address (expected DDDD:BB:DD.F)";
        }
        for (const auto& seen : parsed) {
            if (seen == canonical) {
                return "--pci-cards: PCI address " + canonical + " is listed twice";
            }
        }
        parsed.push_back(std::move(canonical));
        if (comma == std::string_view::npos) break;
        at = comma + 1;
    }
    out = std::move(parsed);
    return {};
}

// Mutual exclusivity guard (#680): --pci-cards cannot be combined with ordinal selectors.
inline std::string check_pci_ordinal_exclusivity(bool pci_cards_given, bool card_given,
                                                 bool cards_given, bool replica_cards_given) {
    if (!pci_cards_given) return {};
    if (card_given) return "--pci-cards cannot be combined with --card";
    if (cards_given) return "--pci-cards cannot be combined with --cards";
    if (replica_cards_given) return "--pci-cards cannot be combined with --replica-cards";
    return {};
}

struct ResolvedPciCards {
    std::vector<int> ordinals;      // runtime-visible queue ordinals in exact requested rank order
    std::vector<std::string> bdfs;  // canonical full BDFs in exact requested rank order
};

// Resolve requested ordered full PCI BDFs against the exact runtime-visible device enumeration
// vector `visible_bdfs` (index i == runtime ordinal i used to create queues; "" == missing PCI address).
// Never auto-reorders ranks and never silently falls back to another card.
inline std::string resolve_pci_cards(const std::vector<std::string>& requested_bdfs,
                                     const std::vector<std::string>& visible_bdfs,
                                     ResolvedPciCards& out) {
    if (requested_bdfs.empty()) return "--pci-cards: empty list";
    std::vector<std::string> canonical_req;
    canonical_req.reserve(requested_bdfs.size());
    for (const auto& raw : requested_bdfs) {
        std::string canonical;
        if (!parse_pci_bdf(raw, canonical)) {
            return "--pci-cards: '" + raw +
                   "' is not a full PCI domain:bus:device.function address (expected DDDD:BB:DD.F)";
        }
        for (const auto& seen : canonical_req) {
            if (seen == canonical) return "--pci-cards: PCI address " + canonical + " is listed twice";
        }
        canonical_req.push_back(std::move(canonical));
    }

    if (visible_bdfs.empty()) {
        return "--pci-cards: no runtime-visible GPUs enumerated";
    }

    std::unordered_map<std::string, std::vector<int>> bdf_to_ordinals;
    size_t missing_addr_count = 0;
    size_t reported_addr_count = 0;
    for (size_t idx = 0; idx < visible_bdfs.size(); ++idx) {
        if (visible_bdfs[idx].empty()) {
            ++missing_addr_count;
            continue;
        }
        std::string canonical;
        if (!parse_pci_bdf(visible_bdfs[idx], canonical)) {
            ++missing_addr_count;
            continue;
        }
        ++reported_addr_count;
        bdf_to_ordinals[canonical].push_back(static_cast<int>(idx));
    }

    auto format_visible = [&]() -> std::string {
        std::string s;
        for (size_t i = 0; i < visible_bdfs.size(); ++i) {
            if (i) s += ", ";
            s += std::to_string(i) + "=";
            std::string canonical;
            s += (!visible_bdfs[i].empty() && parse_pci_bdf(visible_bdfs[i], canonical)) ? canonical : "<missing>";
        }
        return s;
    };

    if (reported_addr_count == 0) {
        return "--pci-cards: runtime PCI BDF addresses are unavailable for all " +
               std::to_string(visible_bdfs.size()) +
               " visible GPU(s) (missing Level Zero PCI properties; refusing ordinal fallback)";
    }

    ResolvedPciCards resolved;
    resolved.ordinals.reserve(canonical_req.size());
    resolved.bdfs.reserve(canonical_req.size());
    for (const auto& req : canonical_req) {
        const auto it = bdf_to_ordinals.find(req);
        if (it == bdf_to_ordinals.end()) {
            std::string msg = "--pci-cards: PCI address " + req + " is not among runtime-visible GPUs [" +
                              format_visible() + "]";
            if (missing_addr_count > 0) {
                msg += " (" + std::to_string(missing_addr_count) + " visible device(s) reported no PCI address)";
            }
            return msg;
        }
        if (it->second.size() > 1) {
            std::string ords;
            for (size_t k = 0; k < it->second.size(); ++k) {
                if (k) ords += ",";
                ords += std::to_string(it->second[k]);
            }
            return "--pci-cards: PCI address " + req + " is ambiguous (matched multiple runtime ordinals: " + ords + ")";
        }
        resolved.ordinals.push_back(it->second.front());
        resolved.bdfs.push_back(req);
    }

    out = std::move(resolved);
    return {};
}

// Both vectors are in TP rank order. Device indices can be sparse or reordered.
inline std::string format_card_load_tag(const std::vector<int>& cards, const std::vector<std::string>& bdfs) {
    std::string tag;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) tag += ',';
        tag += std::to_string(cards[i]);
        if (i < bdfs.size() && !bdfs[i].empty()) tag += " [" + bdfs[i] + "]";
    }
    return tag;
}

// Rank-ordered receipt/log summary: "rank0=2[0000:81:00.0],rank1=0[0000:03:00.0]".
inline std::string format_pci_rank_map(const std::vector<int>& ordinals, const std::vector<std::string>& bdfs) {
    std::string out;
    for (size_t i = 0; i < ordinals.size(); ++i) {
        if (i) out += ',';
        out += "rank" + std::to_string(i) + "=" + std::to_string(ordinals[i]);
        if (i < bdfs.size() && !bdfs[i].empty()) out += "[" + bdfs[i] + "]";
    }
    return out;
}

inline std::string format_pci_bdfs_cap(const std::vector<std::string>& bdfs) {
    std::string cap;
    bool any = false;
    for (const auto& addr : bdfs) {
        cap += cap.empty() ? " pci_bdfs=" : ",";
        any |= !addr.empty();
        cap += addr.empty() ? "?" : addr;
    }
    return any ? cap : std::string{};
}

// Per-TU / per-thread rank PCI BDF recorder (#680).
// ModelGraphBase activates a sink during graph construction so DeviceContext constructors in
// the same translation unit (including dynamically-loaded PackV1 packs) record the actual
// PCI BDF of each created rank context in exact rank order without re-enumerating devices.
inline std::vector<std::string>*& active_graph_pci_bdfs_sink() noexcept {
    thread_local std::vector<std::string>* sink = nullptr;
    return sink;
}

inline void record_created_rank_pci_bdf(const std::string& bdf) {
    if (auto* sink = active_graph_pci_bdfs_sink()) {
        sink->push_back(bdf);
    }
}

// Post-load fail-closed PCI BDF confirmation (#680).
// When pci_cards_given is true, loaded_bdfs MUST be non-empty, have exact cardinality matching
// expected_bdfs, contain no empty/unparsable entries, and match exact rank order.
// Legacy ordinal launches (pci_cards_given == false) are unchanged and return "".
inline std::string verify_loaded_pci_bdfs(
    bool pci_cards_given,
    const std::vector<std::string>& expected_bdfs,
    const std::vector<std::string>& loaded_bdfs
) {
    if (!pci_cards_given) return {};
    if (expected_bdfs.empty()) {
        return "--pci-cards: internal error (empty expected PCI BDF list)";
    }
    if (loaded_bdfs.empty()) {
        return "--pci-cards: post-load PCI BDF confirmation unavailable "
               "(loaded rank contexts reported no PCI addresses; refusing unconfirmed launch)";
    }
    if (loaded_bdfs.size() != expected_bdfs.size()) {
        return "--pci-cards: post-load PCI card count mismatch (expected " +
               std::to_string(expected_bdfs.size()) + ", loaded " +
               std::to_string(loaded_bdfs.size()) + ")";
    }
    for (size_t i = 0; i < loaded_bdfs.size(); ++i) {
        std::string expected_canon;
        if (!parse_pci_bdf(expected_bdfs[i], expected_canon)) {
            return "--pci-cards: internal error (invalid expected PCI BDF '" + expected_bdfs[i] + "')";
        }
        std::string loaded_canon;
        if (loaded_bdfs[i].empty() || !parse_pci_bdf(loaded_bdfs[i], loaded_canon)) {
            return "--pci-cards: post-load PCI BDF unavailable for rank " + std::to_string(i) +
                   " (refusing unconfirmed launch)";
        }
        if (loaded_canon != expected_canon) {
            return "--pci-cards: post-load PCI card order/identity mismatch at rank " + std::to_string(i) +
                   " (expected " + expected_canon + ", loaded " + loaded_canon + ")";
        }
    }
    return {};
}

} // namespace b70
