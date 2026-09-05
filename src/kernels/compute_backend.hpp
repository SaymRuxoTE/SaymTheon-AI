#pragma once

#include "../core/types.hpp"

namespace saymtheon::kernels {

void matmul_q8_0(float* out, const float* x, const BlockQ8_0* w, int rows, int cols);
void rmsnorm(float* out, const float* x, const float* weight, int n, float eps);

} // namespace saymtheon::kernels
