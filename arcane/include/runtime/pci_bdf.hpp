#pragma once
// Host-only formatting shared by the device and CLI translation units.
#include <cstdint>
#include <cstdio>
#include <string>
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

} // namespace b70
