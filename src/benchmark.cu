#include "matmul.hpp"
#include "kernels.cuh"
#include "cuda_support.cuh"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using namespace matmul;

struct Options {
    std::vector<int> sizes{4, 16, 32, 64, 128, 256, 512, 1024};
    std::vector<int> tiles{16};
    int runs = 20;
    unsigned seed = 42;
    std::string output;
    bool verify_only = false;
};

unsigned number(const std::string& text, unsigned limit)
{
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected a non-negative integer: " + text);
    unsigned long long value = std::stoull(text);
    if (value > limit) throw std::invalid_argument("integer outside allowed range: " + text);
    return static_cast<unsigned>(value);
}

std::vector<int> numbers(const std::string& text, int limit)
{
    if (text.empty() || text.back() == ',') throw std::invalid_argument("empty list item");
    std::vector<int> values;
    std::istringstream input(text);
    std::string item;
    while (std::getline(input, item, ',')) {
        int value = static_cast<int>(number(item, limit));
        if (value == 0) throw std::invalid_argument("list values must be positive");
        values.push_back(value);
    }
    return values;
}

Options options(int argc, char** argv)
{
    Options result;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "Usage: matmul [--sizes 4,16,32,64,128,256,512,1024]\n"
                         "              [--tiles 8,16,32] [--runs 20] [--seed 42]\n"
                         "              [--output results.csv] [--verify-only]\n";
            std::exit(0);
        }
        if (key == "--verify-only") { result.verify_only = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
        std::string value = argv[++i];
        if (key == "--sizes") result.sizes = numbers(value, 8192);
        else if (key == "--tiles") result.tiles = numbers(value, 32);
        else if (key == "--runs") result.runs = static_cast<int>(number(value, 10000));
        else if (key == "--seed") result.seed = number(value, std::numeric_limits<unsigned>::max());
        else if (key == "--output") result.output = value;
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (result.runs == 0) throw std::invalid_argument("runs must be positive");
    for (int tile : result.tiles)
        if (tile != 8 && tile != 16 && tile != 32)
            throw std::invalid_argument("tiles must be 8, 16, or 32");
    if (result.verify_only) {
        result.sizes = {1, 4, 15, 16, 17, 31, 32, 33, 65};
        result.tiles = {8, 16, 32};
        result.runs = 1;
    }
    return result;
}

double milliseconds(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct GpuResult {
    double kernel_ms;
    double end_to_end_ms;
    Verification verification;
};

GpuResult measure_gpu(Kernel kernel, int n, int tile, int runs,
                      const std::vector<float>& a, const std::vector<float>& b,
                      const std::vector<float>& reference)
{
    const std::size_t bytes = a.size() * sizeof(float);
    DeviceBuffer da(bytes), db(bytes), dc(bytes);
    std::vector<float> actual(a.size());
    auto upload = [&] {
        check_cuda(cudaMemcpy(da.get(), a.data(), bytes, cudaMemcpyHostToDevice), "upload A");
        check_cuda(cudaMemcpy(db.get(), b.data(), bytes, cudaMemcpyHostToDevice), "upload B");
    };
    // Warm up this implementation with valid buffers, outside both timing regions.
    upload();
    launch(kernel, da.get(), db.get(), dc.get(), n, tile);
    check_cuda(cudaDeviceSynchronize(), "warm-up synchronization");

    Event begin, end;
    double kernel_total = 0.0;
    for (int run = 0; run < runs; ++run) {
        check_cuda(cudaEventRecord(begin.get()), "record start");
        launch(kernel, da.get(), db.get(), dc.get(), n, tile);
        check_cuda(cudaEventRecord(end.get()), "record end");
        check_cuda(cudaEventSynchronize(end.get()), "wait for kernel");
        float elapsed;
        check_cuda(cudaEventElapsedTime(&elapsed, begin.get(), end.get()), "kernel elapsed time");
        kernel_total += elapsed;
    }
    check_cuda(cudaMemcpy(actual.data(), dc.get(), bytes, cudaMemcpyDeviceToHost), "download result");
    Verification verification = verify(reference.data(), actual.data(), a.size());

    // A separate series includes H2D + kernel + D2H, but excludes allocation.
    double transfer_total = 0.0;
    for (int run = 0; run < runs; ++run) {
        auto start = Clock::now();
        upload();
        launch(kernel, da.get(), db.get(), dc.get(), n, tile);
        check_cuda(cudaMemcpy(actual.data(), dc.get(), bytes, cudaMemcpyDeviceToHost), "download result");
        transfer_total += milliseconds(start);
    }
    Verification transferred = verify(reference.data(), actual.data(), a.size());
    if (!transferred.passed) verification = transferred;
    return {kernel_total / runs, transfer_total / runs, verification};
}

void row(std::ostream& out, int n, int tile, const char* implementation, int runs,
         double compute_ms, double total_ms, double cpu_ms, const Verification& verification)
{
    double gflops = compute_ms > 0 ? 2.0 * n * n * n / (compute_ms * 1e6) : 0.0;
    out << n << ',' << tile << ',' << implementation << ',' << runs << ','
        << compute_ms << ',' << total_ms << ',' << gflops << ','
        << (compute_ms > 0 ? cpu_ms / compute_ms : 0) << ','
        << (verification.passed ? "true" : "false") << ',' << verification.max_absolute_error << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    try {
        Options config = options(argc, argv);
        cudaDeviceProp device{};
        check_cuda(cudaGetDeviceProperties(&device, 0), "query GPU");
        int runtime, driver;
        check_cuda(cudaRuntimeGetVersion(&runtime), "query runtime");
        check_cuda(cudaDriverGetVersion(&driver), "query driver");
        std::cerr << "GPU: " << device.name << "; compute capability: " << device.major << '.'
                  << device.minor << "; runtime: " << runtime << "; driver: " << driver
                  << "; seed: " << config.seed << '\n';
        for (int tile : config.tiles)
            if (tile * tile > device.maxThreadsPerBlock ||
                tile > device.maxThreadsDim[0] || tile > device.maxThreadsDim[1])
                throw std::runtime_error("tile exceeds this device's thread limits");

        std::ofstream file;
        if (!config.output.empty()) {
            file.open(config.output);
            if (!file) throw std::runtime_error("cannot open output: " + config.output);
        }
        std::ostream& out = config.output.empty() ? std::cout : file;
        out << std::fixed << std::setprecision(8)
            << "n,tile,implementation,runs,compute_ms,transfer_inclusive_ms,gflops,"
               "speedup_vs_cpu_compute,verified,max_absolute_error\n";
        bool passed = true;
        for (int n : config.sizes) {
            std::size_t count = element_count(n);
            std::vector<float> a(count), b(count), reference(count);
            initialize(a, b, config.seed);
            double total = 0.0;
            for (int run = 0; run < config.runs; ++run) {
                auto start = Clock::now();
                serial(a.data(), b.data(), reference.data(), n);
                total += milliseconds(start);
            }
            double cpu_ms = total / config.runs;
            row(out, n, 0, "serial", config.runs, cpu_ms, cpu_ms, cpu_ms, {});
            for (int tile : config.tiles) {
                for (Kernel kernel : {Kernel::naive, Kernel::tiled}) {
                    GpuResult result = measure_gpu(kernel, n, tile, config.runs, a, b, reference);
                    const char* name = kernel == Kernel::naive ? "naive" : "tiled";
                    row(out, n, tile, name, config.runs, result.kernel_ms,
                        result.end_to_end_ms, cpu_ms, result.verification);
                    if (!result.verification.passed) {
                        passed = false;
                        std::cerr << "Verification failed: N=" << n << " tile=" << tile
                                  << " kernel=" << name << " index=" << result.verification.first_failure << '\n';
                    }
                }
            }
            std::cerr << "N=" << n << " completed\n";
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing benchmark output");
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
