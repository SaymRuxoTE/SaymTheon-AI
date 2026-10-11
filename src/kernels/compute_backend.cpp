#include "compute_backend.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#if defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace saymtheon::kernels {

static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = sign << 31;
    if (exp == 0) {
        if (mant == 0) { float z = 0.0f; std::memcpy(&z, &bits, sizeof(z)); return z; }
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 0x1Fu) {
        bits |= 0xFFu << 23; bits |= mant << 13;
        float v; std::memcpy(&v, &bits, sizeof(v)); return v;
    }
    bits |= (exp - 15u + 127u) << 23; bits |= mant << 13;
    float v; std::memcpy(&v, &bits, sizeof(v)); return v;
}

static inline float dot_q8_block(const float* x, const BlockQ8_0& b) {
    const float s = fp16_to_fp32(b.scale);
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 scale = _mm256_set1_ps(s);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int base = 0; base < 32; base += 16) {
        const __m128i q8a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.qs + base));
        const __m128i q8b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.qs + base + 8));
        const __m256i q32a = _mm256_cvtepi8_epi32(q8a);
        const __m256i q32b = _mm256_cvtepi8_epi32(q8b);
        const __m256 qfa = _mm256_mul_ps(_mm256_cvtepi32_ps(q32a), scale);
        const __m256 qfb = _mm256_mul_ps(_mm256_cvtepi32_ps(q32b), scale);
        acc0 = _mm256_fmadd_ps(qfa, _mm256_loadu_ps(x + base), acc0);
        acc1 = _mm256_fmadd_ps(qfb, _mm256_loadu_ps(x + base + 8), acc1);
    }
    const __m256 acc = _mm256_add_ps(acc0, acc1);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    float sum = 0.0f;
    for (float v : tmp) sum += v;
    return sum;
#elif defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (int i = 0; i < 32; i += 8) {
        const int8x8_t q8 = vld1_s8(b.qs + i);
        const int16x8_t q16 = vmovl_s8(q8);

        const int32x4_t qlo = vmovl_s16(vget_low_s16(q16));
        const int32x4_t qhi = vmovl_s16(vget_high_s16(q16));

        const float32x4_t flo =
            vmulq_n_f32(vcvtq_f32_s32(qlo), s);
        const float32x4_t fhi =
            vmulq_n_f32(vcvtq_f32_s32(qhi), s);

        acc = vmlaq_f32(acc, flo, vld1q_f32(x + i));
        acc = vmlaq_f32(acc, fhi, vld1q_f32(x + i + 4));
    }

    alignas(16) float tmp[4];
    vst1q_f32(tmp, acc);

    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);

#else
    float sum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        sum += x[i] * static_cast<float>(b.qs[i]) * s;
    }
    return sum;
#endif
}

void matmul_q8_0(float* out, const float* x, const BlockQ8_0* w, int rows, int cols) {
    if (!out || !x || !w || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int blocks_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const BlockQ8_0* row = w + static_cast<std::size_t>(r) * blocks_per_row;
        float sum = 0.0f;
        int b = 0;
        for (; b + 3 < blocks_per_row; b += 4) {
            sum += dot_q8_block(x + (b + 0) * 32, row[b + 0]);
            sum += dot_q8_block(x + (b + 1) * 32, row[b + 1]);
            sum += dot_q8_block(x + (b + 2) * 32, row[b + 2]);
            sum += dot_q8_block(x + (b + 3) * 32, row[b + 3]);
        }
        for (; b < blocks_per_row; ++b) sum += dot_q8_block(x + b * 32, row[b]);
        out[r] = sum;
    }
}

void rmsnorm(float* out, const float* x, const float* weight, int n, float eps) {
    if (!out || !x || !weight || n <= 0) return;

#if defined(__AVX2__) && defined(__FMA__)

    // x86: AVX2 + FMA
    __m256 ss0 = _mm256_setzero_ps();
    __m256 ss1 = _mm256_setzero_ps();
    int i = 0;

    for (; i + 15 < n; i += 16) {
        const __m256 a = _mm256_loadu_ps(x + i);
        const __m256 b = _mm256_loadu_ps(x + i + 8);

        ss0 = _mm256_fmadd_ps(a, a, ss0);
        ss1 = _mm256_fmadd_ps(b, b, ss1);
    }

    const __m256 ss = _mm256_add_ps(ss0, ss1);

    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, ss);

    float sumsq = 0.0f;
    for (float v : tmp) sumsq += v * 1.0f;

    for (; i < n; ++i) {
        sumsq += x[i] * x[i];
    }

    const float inv =
        1.0f / std::sqrt(sumsq / static_cast<float>(n) + eps);

    const __m256 invv = _mm256_set1_ps(inv);
    i = 0;

    for (; i + 7 < n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        const __m256 wv = _mm256_loadu_ps(weight + i);

        _mm256_storeu_ps(
            out + i,
            _mm256_mul_ps(_mm256_mul_ps(xv, invv), wv)
        );
    }

    for (; i < n; ++i) {
        out[i] = x[i] * inv * weight[i];
    }

#elif defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON)

    // ARM: NEON
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;

    for (; i + 3 < n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, xv, xv);
    }

    alignas(16) float tmp[4];
    vst1q_f32(tmp, acc);

    float sumsq = tmp[0] + tmp[1] + tmp[2] + tmp[3];

    for (; i < n; ++i) {
        sumsq += x[i] * x[i];
    }

    const float inv =
        1.0f / std::sqrt(sumsq / static_cast<float>(n) + eps);

    const float32x4_t invv = vdupq_n_f32(inv);
    i = 0;

    for (; i + 3 < n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        const float32x4_t wv = vld1q_f32(weight + i);

        const float32x4_t normalized = vmulq_f32(xv, invv);
        vst1q_f32(out + i, vmulq_f32(normalized, wv));
    }

    for (; i < n; ++i) {
        out[i] = x[i] * inv * weight[i];
    }

#else

    // Portable scalar fallback
    float sumsq = 0.0f;

    for (int i = 0; i < n; ++i) {
        sumsq += x[i] * x[i];
    }

    const float inv =
        1.0f / std::sqrt(sumsq / static_cast<float>(n) + eps);

    for (int i = 0; i < n; ++i) {
        out[i] = x[i] * inv * weight[i];
    }

#endif
}

} // namespace saymtheon::kernels
