#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>
#include <cmath> // ceilf, fabs
#include <stdexcept> // std::runtime_error

// CUDA Runtime
#include <cuda_runtime.h>

#include <sstream>

// 사용자 정의 to_string 함수 (int 전용)
std::string custom_to_string(int value) 
{
    std::stringstream ss;
    ss << value;
    return ss.str();
}


// --- CUDA 오류 검사 매크로 ---
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

// --- 상수 정의 ---
const int TILE_DIM = 16; // Tiled Kernel의 타일 차원

// --- CPU 직렬 행렬 곱셈 ---
void serialMatrixMultiply(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// --- Naive CUDA Kernel (전역 메모리만 사용) ---
__global__ void naiveMatrixMultiplyKernel(const float* d_A, const float* d_B, float* d_C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float pValue = 0.0f;
        for (int k = 0; k < N; ++k) {
            pValue += d_A[row * N + k] * d_B[k * N + col];
        }
        d_C[row * N + col] = pValue;
    }
}

// --- Tiled CUDA Kernel (공유 메모리 사용) ---
__global__ void tiledMatrixMultiplyKernel(const float* d_A, const float* d_B, float* d_C, int N) {
    // 동적으로 할당된 공유 메모리 사용
    // Mds용 타일과 Nds용 타일, 총 2개의 타일 필요
    extern __shared__ float shared_tile[];
    float* Mds = shared_tile; // 첫 번째 TILE_DIM * TILE_DIM 요소
    float* Nds = &shared_tile[TILE_DIM * TILE_DIM]; // 그 다음 TILE_DIM * TILE_DIM 요소

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 결과 행렬 P의 이 스레드가 계산할 행과 열
    int row_P = by * TILE_DIM + ty;
    int col_P = bx * TILE_DIM + tx;

    float pValue = 0.0f;

    // 타일 단계(phase)를 순회
    // Width / TILE_DIM 대신 (N + TILE_DIM - 1) / TILE_DIM 또는 ceilf 사용
    for (int ph = 0; ph < (N + TILE_DIM - 1) / TILE_DIM; ++ph) {
        // Mds 타일 로드 (A의 타일)
        int global_m_row = row_P;
        int global_m_col = ph * TILE_DIM + tx;
        if (global_m_row < N && global_m_col < N) {
            Mds[ty * TILE_DIM + tx] = d_A[global_m_row * N + global_m_col];
        }
        else {
            Mds[ty * TILE_DIM + tx] = 0.0f; // 경계 밖이면 0으로 패딩
        }

        // Nds 타일 로드 (B의 타일)
        int global_n_row = ph * TILE_DIM + ty;
        int global_n_col = col_P;
        if (global_n_row < N && global_n_col < N) {
            Nds[ty * TILE_DIM + tx] = d_B[global_n_row * N + global_n_col];
        }
        else {
            Nds[ty * TILE_DIM + tx] = 0.0f; // 경계 밖이면 0으로 패딩
        }

        __syncthreads(); // 모든 스레드가 타일 로드를 마칠 때까지 대기

        // 공유 메모리의 타일을 사용하여 부분 합 계산
        for (int k = 0; k < TILE_DIM; ++k) {
            pValue += Mds[ty * TILE_DIM + k] * Nds[k * TILE_DIM + tx];
        }
        __syncthreads(); // 모든 스레드가 현재 타일 계산을 마칠 때까지 대기
    }

    // 최종 결과를 전역 메모리에 기록 (경계 검사 포함)
    if (row_P < N && col_P < N) {
        d_C[row_P * N + col_P] = pValue;
    }
}


// --- 행렬 초기화 ---
void initializeMatrix(float* matrix, int N, bool random_fill = true) {
    if (random_fill) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        for (int i = 0; i < N * N; ++i) {
            matrix[i] = dis(gen);
        }
    }
    else { // 디버깅을 위해 간단한 값으로 채우기
        for (int i = 0; i < N * N; ++i) {
            matrix[i] = static_cast<float>(i % 10);
        }
    }
}

// --- 결과 검증 ---
bool verifyResult(const float* C_cpu, const float* C_gpu, int N, float epsilon = 1e-4f) {
    for (int i = 0; i < N * N; ++i) {
        if (std::fabs(C_cpu[i] - C_gpu[i]) > epsilon) {
            std::cerr << "Verification failed at index " << i
                << ": CPU=" << C_cpu[i] << ", GPU=" << C_gpu[i]
                << ", Diff=" << std::fabs(C_cpu[i] - C_gpu[i]) << std::endl;
                return false;
        }
    }
    return true;
}

// --- 메인 함수 ---
int main() {
    const int matrixSizes[] = { 16, 64, 128, 256, 512, 1024 }; // 4x4는 너무 작아 GPU 이점이 적음
    const int numSizes = sizeof(matrixSizes) / sizeof(matrixSizes[0]);
    const int numRuns = 20;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Matrix Multiplication Performance Comparison (Serial vs. Naive vs. Tiled)\n";
    std::cout << "TILE_DIM for Tiled Kernel: " << TILE_DIM << "\n";
    std::cout << "-------------------------------------------------------------------------------------------------\n";
    std::cout << "Matrix Size | Op Type | Avg Time (ms) | GFLOPS   | Speedup vs Serial | Verification\n";
    std::cout << "-------------------------------------------------------------------------------------------------\n";

    // GPU 워밍업 (선택 사항)
    float* dummy_d;
    gpuErrchk(cudaMalloc(&dummy_d, 1024 * sizeof(float)));
    dim3 dummy_grid(1, 1, 1);
    dim3 dummy_block(1, 1, 1);
    naiveMatrixMultiplyKernel << <dummy_grid, dummy_block >> > (nullptr, nullptr, dummy_d, 1);
    gpuErrchk(cudaDeviceSynchronize());
    gpuErrchk(cudaFree(dummy_d));


    for (int s = 0; s < numSizes; ++s) {
        int N = matrixSizes[s];
        long long matrixSizeBytes = (long long)N * N * sizeof(float);
        double gflops_calc = 2.0 * (double)N * N * N / 1e9; // GFLOPs 계산 (N^3 곱셈, N^3 덧셈)

        // 호스트 메모리 할당
        float* h_A = new float[N * N];
        float* h_B = new float[N * N];
        float* h_C_cpu = new float[N * N];    // CPU 결과
        float* h_C_gpu_naive = new float[N * N]; // Naive GPU 결과
        float* h_C_gpu_tiled = new float[N * N]; // Tiled GPU 결과

        // 행렬 초기화
        initializeMatrix(h_A, N);
        initializeMatrix(h_B, N);

        // 디바이스 메모리 할당
        float* d_A, * d_B, * d_C_naive, * d_C_tiled;
        gpuErrchk(cudaMalloc(&d_A, matrixSizeBytes));
        gpuErrchk(cudaMalloc(&d_B, matrixSizeBytes));
        gpuErrchk(cudaMalloc(&d_C_naive, matrixSizeBytes));
        gpuErrchk(cudaMalloc(&d_C_tiled, matrixSizeBytes));

        // 데이터를 디바이스로 복사
        gpuErrchk(cudaMemcpy(d_A, h_A, matrixSizeBytes, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(d_B, h_B, matrixSizeBytes, cudaMemcpyHostToDevice));

        // 1. Serial CPU 실행 및 타이밍
        double total_cpu_time = 0.0;
        for (int run = 0; run < numRuns; ++run) {
            auto start_cpu = std::chrono::high_resolution_clock::now();
            serialMatrixMultiply(h_A, h_B, h_C_cpu, N);
            auto end_cpu = std::chrono::high_resolution_clock::now();
            total_cpu_time += std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();
        }
        double avg_cpu_time = total_cpu_time / numRuns;
        double cpu_gflops = (avg_cpu_time > 0) ? gflops_calc / (avg_cpu_time / 1000.0) : 0.0;
        std::cout << std::setw(11) << custom_to_string(N) + "x" + custom_to_string(N)
            << " | " << std::setw(7) << "Serial"
            << " | " << std::setw(13) << avg_cpu_time
            << " | " << std::setw(8) << cpu_gflops
            << " | " << std::setw(17) << "1.00x" // 기준
            << " | " << std::setw(12) << "N/A" << "\n";


        // 2. Naive CUDA Kernel 실행 및 타이밍
        dim3 blockDimNaive(TILE_DIM, TILE_DIM); // Naive도 TILE_DIM 사용 (일반적으로 16x16 또는 32x32)
        dim3 gridDimNaive((N + blockDimNaive.x - 1) / blockDimNaive.x,
            (N + blockDimNaive.y - 1) / blockDimNaive.y);

        cudaEvent_t start_naive, stop_naive;
        gpuErrchk(cudaEventCreate(&start_naive));
        gpuErrchk(cudaEventCreate(&stop_naive));
        float total_naive_gpu_time_ms = 0.0f;

        for (int run = 0; run < numRuns; ++run) {
            gpuErrchk(cudaEventRecord(start_naive));
            naiveMatrixMultiplyKernel << < gridDimNaive, blockDimNaive >> > (d_A, d_B, d_C_naive, N);
            gpuErrchk(cudaEventRecord(stop_naive));
            gpuErrchk(cudaEventSynchronize(stop_naive)); // 실제 동기화는 여기
            float current_run_time_ms = 0.0f;
            gpuErrchk(cudaEventElapsedTime(&current_run_time_ms, start_naive, stop_naive));
            total_naive_gpu_time_ms += current_run_time_ms;
        }
        double avg_naive_gpu_time_ms = total_naive_gpu_time_ms / numRuns;
        double naive_gflops = (avg_naive_gpu_time_ms > 0) ? gflops_calc / (avg_naive_gpu_time_ms / 1000.0) : 0.0;
        double speedup_naive = (avg_cpu_time > 0 && avg_naive_gpu_time_ms > 0) ? avg_cpu_time / avg_naive_gpu_time_ms : 0.0;

        gpuErrchk(cudaMemcpy(h_C_gpu_naive, d_C_naive, matrixSizeBytes, cudaMemcpyDeviceToHost));
        bool verified_naive = verifyResult(h_C_cpu, h_C_gpu_naive, N);
        std::cout << std::setw(11) << "" // Matrix Size 공백으로 채움
            << " | " << std::setw(7) << "Naive"
            << " | " << std::setw(13) << avg_naive_gpu_time_ms
            << " | " << std::setw(8) << naive_gflops
            << " | " << std::setw(16) << std::fixed << std::setprecision(2) << speedup_naive << "x"
            << " | " << std::setw(12) << (verified_naive ? "Passed" : "Failed") << "\n";
        gpuErrchk(cudaEventDestroy(start_naive));
        gpuErrchk(cudaEventDestroy(stop_naive));


        // 3. Tiled CUDA Kernel 실행 및 타이밍
        dim3 blockDimTiled(TILE_DIM, TILE_DIM); // Tiled 커널은 TILE_DIM x TILE_DIM 스레드 블록 사용
        dim3 gridDimTiled((N + TILE_DIM - 1) / TILE_DIM,
            (N + TILE_DIM - 1) / TILE_DIM);
        // 공유 메모리 크기: Mds용 타일 + Nds용 타일
        size_t sharedMemBytes = 2 * TILE_DIM * TILE_DIM * sizeof(float);

        cudaEvent_t start_tiled, stop_tiled;
        gpuErrchk(cudaEventCreate(&start_tiled));
        gpuErrchk(cudaEventCreate(&stop_tiled));
        float total_tiled_gpu_time_ms = 0.0f;

        for (int run = 0; run < numRuns; ++run) {
            gpuErrchk(cudaEventRecord(start_tiled));
            tiledMatrixMultiplyKernel << < gridDimTiled, blockDimTiled, sharedMemBytes >> > (d_A, d_B, d_C_tiled, N);
            gpuErrchk(cudaEventRecord(stop_tiled));
            gpuErrchk(cudaEventSynchronize(stop_tiled));
            float current_run_time_ms = 0.0f;
            gpuErrchk(cudaEventElapsedTime(&current_run_time_ms, start_tiled, stop_tiled));
            total_tiled_gpu_time_ms += current_run_time_ms;
        }
        double avg_tiled_gpu_time_ms = total_tiled_gpu_time_ms / numRuns;
        double tiled_gflops = (avg_tiled_gpu_time_ms > 0) ? gflops_calc / (avg_tiled_gpu_time_ms / 1000.0) : 0.0;
        double speedup_tiled = (avg_cpu_time > 0 && avg_tiled_gpu_time_ms > 0) ? avg_cpu_time / avg_tiled_gpu_time_ms : 0.0;

        gpuErrchk(cudaMemcpy(h_C_gpu_tiled, d_C_tiled, matrixSizeBytes, cudaMemcpyDeviceToHost));
        bool verified_tiled = verifyResult(h_C_cpu, h_C_gpu_tiled, N);
        std::cout << std::setw(11) << ""
            << " | " << std::setw(7) << "Tiled"
            << " | " << std::setw(13) << avg_tiled_gpu_time_ms
            << " | " << std::setw(8) << tiled_gflops
            << " | " << std::setw(16) << std::fixed << std::setprecision(2) << speedup_tiled << "x"
            << " | " << std::setw(12) << (verified_tiled ? "Passed" : "Failed") << "\n";
        gpuErrchk(cudaEventDestroy(start_tiled));
        gpuErrchk(cudaEventDestroy(stop_tiled));

        std::cout << "-------------------------------------------------------------------------------------------------\n";

        // 메모리 해제
        delete[] h_A;
        delete[] h_B;
        delete[] h_C_cpu;
        delete[] h_C_gpu_naive;
        delete[] h_C_gpu_tiled;

        gpuErrchk(cudaFree(d_A));
        gpuErrchk(cudaFree(d_B));
        gpuErrchk(cudaFree(d_C_naive));
        gpuErrchk(cudaFree(d_C_tiled));
    }

    return 0;
}