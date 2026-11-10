#pragma once

#include "../core/types.hpp"

namespace saymtheon::kernels {

void matmul_q8_0(float* out, const float* x, const BlockQ8_0* w, int rows, int cols);
void matmul_q2_k(float* out, const float* x, const BlockQ2_K* w, int rows, int cols);
void matmul_q3_k(float* out, const float* x, const BlockQ3_K* w, int rows, int cols);
void matmul_q4_k(float* out, const float* x, const BlockQ4_K* w, int rows, int cols);
void matmul_q6_k(float* out, const float* x, const BlockQ6_K* w, int rows, int cols);

void rmsnorm(float* out, const float* x, const float* weight, int n, float eps);

} // namespace saymtheon::kernels
