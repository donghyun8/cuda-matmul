#pragma once

#include <cstddef>
#include <vector>

namespace matmul {

struct Verification {
    bool passed = true;
    double max_absolute_error = 0.0;
    std::size_t first_failure = 0;
};

std::size_t element_count(int n);
void initialize(std::vector<float>& a, std::vector<float>& b, unsigned seed);
void serial(const float* a, const float* b, float* c, int n);
Verification verify(const float* expected, const float* actual, std::size_t count,
                    double absolute_tolerance = 1e-4, double relative_tolerance = 1e-4);

} // namespace matmul
