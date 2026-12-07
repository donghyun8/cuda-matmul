#include "matmul.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace matmul {

std::size_t element_count(int n)
{
    if (n < 1 || n > 8192)
        throw std::invalid_argument("matrix size must be between 1 and 8192");
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
}

void initialize(std::vector<float>& a, std::vector<float>& b, unsigned seed)
{
    if (a.size() != b.size())
        throw std::invalid_argument("input matrices must have equal sizes");
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    for (float& value : a) value = distribution(generator);
    for (float& value : b) value = distribution(generator);
}

void serial(const float* a, const float* b, float* c, int n)
{
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k)
                sum += a[row * n + k] * b[k * n + col];
            c[row * n + col] = sum;
        }
    }
}

Verification verify(const float* expected, const float* actual, std::size_t count,
                    double absolute_tolerance, double relative_tolerance)
{
    Verification result;
    for (std::size_t i = 0; i < count; ++i) {
        double error = std::abs(static_cast<double>(expected[i]) - actual[i]);
        bool finite = std::isfinite(expected[i]) && std::isfinite(actual[i]);
        if (finite)
            result.max_absolute_error = std::max(result.max_absolute_error, error);
        if (!finite || error > absolute_tolerance + relative_tolerance * std::abs(expected[i])) {
            if (result.passed) result.first_failure = i;
            result.passed = false;
        }
    }
    return result;
}

} // namespace matmul
