#pragma once
// runtime/dsv41_ep_p2p_policy.hpp — DeepSeek-V4.1 expert-parallel transport policy (Issue #505).
//
// One SYCL-free resolver shared by the b70_engine host preflight (--print-dispatch and the launch) and the
// DeepSeek41Graph constructor, so both always agree on the EP transport. No GPU, SYCL or Level Zero include may
// reach this header: tools/b70_engine.cpp includes it directly (tools/analyze_arcane_tu_coupling.py --check).
//
// Precedence (highest first):
//   1. explicit CLI --p2p auto|off / --no-p2p        -> Auto or Off (b70_engine then exports B70_TP_P2P and
//                                                        B70_DSV41_EP_P2P so the graph resolves the same mode);
//   2. B70_TP_P2P=0 (p2p_enabled_base == false)      -> Off;
//   3. B70_DSV41_EP_P2P: unset / "" / auto -> Auto, 1 -> On, 0 / off -> Off, require -> Require.
// Anything else (for example the typo "of") throws std::invalid_argument; b70_engine exits 2 before loading.

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace b70::dsv41_ep {

// Require behaves like On (IPC tried on every cross-context edge) but construction fails if any edge stays staged.
enum class EpP2pMode { Auto, On, Off, Require };

inline EpP2pMode parse_ep_p2p_mode(const char* v) {
    if (!v || !*v || std::strcmp(v, "auto") == 0) return EpP2pMode::Auto;
    if (std::strcmp(v, "1") == 0) return EpP2pMode::On;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return EpP2pMode::Off;
    if (std::strcmp(v, "require") == 0) return EpP2pMode::Require;
    throw std::invalid_argument(std::string("B70_DSV41_EP_P2P must be auto, 1, 0, off or require (got '") + v + "')");
}

inline EpP2pMode ep_p2p_mode_from_env() { return parse_ep_p2p_mode(std::getenv("B70_DSV41_EP_P2P")); }

// "0" for Off on purpose: the DISPATCH line and the [dsv41_ep] logs print the canonical env spelling.
inline const char* ep_p2p_mode_name(EpP2pMode m) noexcept {
    return m == EpP2pMode::Auto ? "auto" : m == EpP2pMode::On ? "1" : m == EpP2pMode::Require ? "require" : "0";
}

// p2p_explicit: --p2p auto|off or --no-p2p was given; p2p_enabled_base: the CLI value when explicit, else
// env_flag("B70_TP_P2P", true); ep_env: getenv("B70_DSV41_EP_P2P") (may be null). The env value is parsed (and
// rejected when invalid) only when it decides the mode.
inline EpP2pMode resolve_dsv41_ep_p2p_mode(bool p2p_explicit, bool p2p_enabled_base, const char* ep_env) {
    if (p2p_explicit) return p2p_enabled_base ? EpP2pMode::Auto : EpP2pMode::Off;
    if (!p2p_enabled_base) return EpP2pMode::Off;
    return parse_ep_p2p_mode(ep_env);
}

}  // namespace b70::dsv41_ep
