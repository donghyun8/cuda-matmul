#include "matmul.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

static void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

int main()
{
    try {
        const float a[] = {1, 2, 3, 4};
        const float b[] = {5, 6, 7, 8};
        const float expected[] = {19, 22, 43, 50};
        float actual[4]{};
        matmul::serial(a, b, actual, 2);
        require(matmul::verify(expected, actual, 4).passed, "known matrix product");

        // Test a non-tile-sized identity product independently of GPU execution.
        const int n = 17;
        std::vector<float> input(n * n), identity(n * n), product(n * n);
        for (int i = 0; i < n * n; ++i) input[i] = static_cast<float>(i % 13);
        for (int i = 0; i < n; ++i) identity[i * n + i] = 1;
        matmul::serial(input.data(), identity.data(), product.data(), n);
        require(matmul::verify(input.data(), product.data(), input.size()).passed, "identity product");

        float reference[] = {1000.0f, 0.0f};
        float close[] = {1000.01f, 0.00001f};
        require(matmul::verify(reference, close, 2).passed, "absolute and relative tolerance");
        close[1] = 1.0f;
        auto failure = matmul::verify(reference, close, 2);
        require(!failure.passed && failure.first_failure == 1, "first mismatch is reported");
        close[1] = std::numeric_limits<float>::quiet_NaN();
        require(!matmul::verify(reference, close, 2).passed, "NaN must fail verification");
        close[1] = std::numeric_limits<float>::infinity();
        require(!matmul::verify(reference, close, 2).passed, "infinity must fail verification");

        std::vector<float> a1(16), b1(16), a2(16), b2(16);
        matmul::initialize(a1, b1, 42);
        matmul::initialize(a2, b2, 42);
        require(a1 == a2 && b1 == b2, "fixed seed reproducibility");
        require(matmul::element_count(8192) == 67108864, "matrix size arithmetic");
        bool rejected = false;
        try { matmul::element_count(0); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "zero-size matrix rejection");
        std::cout << "CPU reference and verification checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
