#pragma once
#include <stdexcept>

namespace b70::dsv41_prompt_tiles {

inline constexpr int kTileRows = 512;
inline constexpr int kMaxRows = 2 * kTileRows;

// Dense projections and attention support 512 rows per launch. Keep both
// partitions at least 256 rows, even for an odd tail of 513. A first decline
// permits a fallback. Replaying a partial window update would corrupt its ring.
template<class Fn>
bool submit(int rows, Fn&& launch) {
    if (rows < 1 || rows > kMaxRows) return false;
    const int first = rows <= kTileRows ? rows : (rows + 1) / 2;
    if (!launch(0, first)) return false;
    if (rows != first && !launch(first, rows - first))
        throw std::logic_error("DeepSeek41: second prefill tile rejected");
    return true;
}

} // namespace b70::dsv41_prompt_tiles
