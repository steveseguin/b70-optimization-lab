// Host only. No SYCL or Level Zero runtime needed.
#include "../include/runtime/pci_bdf.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#endif

int main() {
    using namespace b70;
    PciExtProps props{};
    assert(props.stype == 0x10008u && props.pNext == nullptr);
    props.address = {0, 0x34, 0, 0};
    const auto a = format_pci_bdf(props);
    assert(a == "0000:34:00.0");
    props.address = {0xabcd, 3, 0x1f, 7};
    const auto b = format_pci_bdf(props);
    assert(b == "abcd:03:1f.7");
#ifdef ZE_PCI_PROPERTIES_EXT_NAME
    ze_pci_ext_properties_t native{};
    native.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    native.address = {0xabcd, 3, 0x1f, 7};
    assert(format_pci_bdf(native) == b && props.stype == native.stype);
    static_assert(sizeof(native) == sizeof(props));
    static_assert(offsetof(PciExtProps, address) == offsetof(ze_pci_ext_properties_t, address));
    static_assert(offsetof(PciExtProps, maxSpeed) == offsetof(ze_pci_ext_properties_t, maxSpeed));
#endif
    props.address.bus = UINT32_MAX;
    assert(format_pci_bdf(props).empty());
    assert(format_card_load_tag({0}, {a}) == "0 [0000:34:00.0]");
    assert(format_card_load_tag({0}, {}) == "0");
    assert(format_card_load_tag({3, 0, 5}, {b, "", a}) == "3 [abcd:03:1f.7],0,5 [0000:34:00.0]");
    assert(format_card_load_tag({3, 1}, {a}) == "3 [0000:34:00.0],1");
    assert(format_card_load_tag({}, {b}).empty());
    assert(format_pci_bdfs_cap({}).empty());
    assert(format_pci_bdfs_cap({"", ""}).empty());
    assert(format_pci_bdfs_cap({a}) == " pci_bdfs=0000:34:00.0");
    assert(format_pci_bdfs_cap({"", b, a}) == " pci_bdfs=?,abcd:03:1f.7,0000:34:00.0");
}
