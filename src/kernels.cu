#include "kernels.cuh"
#include "cuda_support.cuh"

#include <stdexcept>

namespace matmul {
namespace {

__global__ void naive(const float* a, const float* b, float* c, int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k)
        sum += a[row * n + k] * b[k * n + col];
    c[row * n + col] = sum;
}

template<int Tile>
__global__ void tiled(const float* a, const float* b, float* c, int n)
{
    extern __shared__ float shared[];
    float* a_tile = shared;
    float* b_tile = shared + Tile * Tile;
    int x = threadIdx.x;
    int y = threadIdx.y;
    int row = blockIdx.y * Tile + y;
    int col = blockIdx.x * Tile + x;
    float sum = 0.0f;

    for (int phase = 0; phase < (n + Tile - 1) / Tile; ++phase) {
        int a_col = phase * Tile + x;
        int b_row = phase * Tile + y;
        a_tile[y * Tile + x] = row < n && a_col < n ? a[row * n + a_col] : 0.0f;
        b_tile[y * Tile + x] = b_row < n && col < n ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < Tile; ++k)
            sum += a_tile[y * Tile + k] * b_tile[k * Tile + x];

        // Every thread must finish reading before the next phase overwrites the tile.
        __syncthreads();
    }
    if (row < n && col < n)
        c[row * n + col] = sum;
}

} // namespace

void launch(Kernel kernel, const float* a, const float* b, float* c, int n, int tile)
{
    if (tile != 8 && tile != 16 && tile != 32)
        throw std::invalid_argument("tile must be 8, 16, or 32");
    dim3 block(tile, tile);
    dim3 grid((n + tile - 1) / tile, (n + tile - 1) / tile);
    std::size_t shared_bytes = 2 * tile * tile * sizeof(float);
    if (kernel == Kernel::naive) {
        naive<<<grid, block>>>(a, b, c, n);
    } else {
        switch (tile) {
        case 8: tiled<8><<<grid, block, shared_bytes>>>(a, b, c, n); break;
        case 16: tiled<16><<<grid, block, shared_bytes>>>(a, b, c, n); break;
        case 32: tiled<32><<<grid, block, shared_bytes>>>(a, b, c, n); break;
        }
    }
    check_cuda(cudaGetLastError(), "kernel launch");
}

} // namespace matmul
