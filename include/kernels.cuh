#pragma once

namespace matmul {

enum class Kernel { naive, tiled };

// Both implementations use a tile x tile thread block. Supported tiles: 8, 16, 32.
void launch(Kernel kernel, const float* a, const float* b, float* c, int n, int tile);

} // namespace matmul
