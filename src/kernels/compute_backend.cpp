#include "compute_backend.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <algorithm>
#include <vector>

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


// SIMD reduction for an already dequantized 256-value block. The quantized
// decode remains format-specific; this keeps the reduction vectorized without
// relying on unaligned or aliasing-unsafe integer loads.
static inline float dot_f32_256(const float* x, const float* w) {
#if defined(__AVX2__) && defined(__FMA__)
    // x86: 8 FP32 lanes per vector, with four independent accumulators.
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 32) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(w + i),      a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(w + i + 8),  a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(w + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(w + i + 24), a3);
    }
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, sum);
    return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
           ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
#elif defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    // ARM NEON: 4 FP32 lanes per 128-bit vector. Four independent accumulators
    // expose instruction-level parallelism while keeping the code portable
    // across AArch64 and ARMv7 NEON toolchains.
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 16) {
        const float32x4_t x0 = vld1q_f32(x + i);
        const float32x4_t x1 = vld1q_f32(x + i + 4);
        const float32x4_t x2 = vld1q_f32(x + i + 8);
        const float32x4_t x3 = vld1q_f32(x + i + 12);
        const float32x4_t w0 = vld1q_f32(w + i);
        const float32x4_t w1 = vld1q_f32(w + i + 4);
        const float32x4_t w2 = vld1q_f32(w + i + 8);
        const float32x4_t w3 = vld1q_f32(w + i + 12);
#if defined(__aarch64__) || defined(__arm64__)
        a0 = vfmaq_f32(a0, x0, w0);
        a1 = vfmaq_f32(a1, x1, w1);
        a2 = vfmaq_f32(a2, x2, w2);
        a3 = vfmaq_f32(a3, x3, w3);
#else
        a0 = vmlaq_f32(a0, x0, w0);
        a1 = vmlaq_f32(a1, x1, w1);
        a2 = vmlaq_f32(a2, x2, w2);
        a3 = vmlaq_f32(a3, x3, w3);
#endif
    }
    const float32x4_t pair01 = vaddq_f32(a0, a1);
    const float32x4_t pair23 = vaddq_f32(a2, a3);
    const float32x4_t total = vaddq_f32(pair01, pair23);
    alignas(16) float tmp[4];
    vst1q_f32(tmp, total);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#else
    // Portable scalar fallback for other architectures.
    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) sum += x[i] * w[i];
    return sum;
#endif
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

#if (defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(SAYMTHEON_DISABLE_FUSED_KQUANTS)
// Keep K-quants compressed all the way through the dot product.  The previous
// implementation expanded each 256-value block into a stack float[256] and
// then re-read it for the SIMD dot.  K-quants dominate this model, so those
// stores/loads were a sizeable part of decode time on memory-bandwidth-limited
// ARM devices.
static inline void accumulate_affine_u8x16(
    float32x4_t& acc, const float* x, uint8x16_t codes, float scale, float bias) {
    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(codes));
    const uint16x8_t hi16 = vmovl_u8(vget_high_u8(codes));
    const uint32x4_t c0 = vmovl_u16(vget_low_u16(lo16));
    const uint32x4_t c1 = vmovl_u16(vget_high_u16(lo16));
    const uint32x4_t c2 = vmovl_u16(vget_low_u16(hi16));
    const uint32x4_t c3 = vmovl_u16(vget_high_u16(hi16));
    const float32x4_t b = vdupq_n_f32(bias);
    const float32x4_t w0 = vfmaq_n_f32(b, vcvtq_f32_u32(c0), scale);
    const float32x4_t w1 = vfmaq_n_f32(b, vcvtq_f32_u32(c1), scale);
    const float32x4_t w2 = vfmaq_n_f32(b, vcvtq_f32_u32(c2), scale);
    const float32x4_t w3 = vfmaq_n_f32(b, vcvtq_f32_u32(c3), scale);
    acc = vfmaq_f32(acc, vld1q_f32(x),      w0);
    acc = vfmaq_f32(acc, vld1q_f32(x + 4),  w1);
    acc = vfmaq_f32(acc, vld1q_f32(x + 8),  w2);
    acc = vfmaq_f32(acc, vld1q_f32(x + 12), w3);
}

static inline void accumulate_affine_s8x16(
    float32x4_t& acc, const float* x, int8x16_t codes, float scale) {
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(codes));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(codes));
    const int32x4_t c0 = vmovl_s16(vget_low_s16(lo16));
    const int32x4_t c1 = vmovl_s16(vget_high_s16(lo16));
    const int32x4_t c2 = vmovl_s16(vget_low_s16(hi16));
    const int32x4_t c3 = vmovl_s16(vget_high_s16(hi16));
    acc = vfmaq_f32(acc, vld1q_f32(x),      vmulq_n_f32(vcvtq_f32_s32(c0), scale));
    acc = vfmaq_f32(acc, vld1q_f32(x + 4),  vmulq_n_f32(vcvtq_f32_s32(c1), scale));
    acc = vfmaq_f32(acc, vld1q_f32(x + 8),  vmulq_n_f32(vcvtq_f32_s32(c2), scale));
    acc = vfmaq_f32(acc, vld1q_f32(x + 12), vmulq_n_f32(vcvtq_f32_s32(c3), scale));
}

static inline float reduce_f32x4(float32x4_t v) {
#if defined(__aarch64__) || defined(__arm64__)
    return vaddvq_f32(v);
#else
    const float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(vpadd_f32(pair, pair), 0);
#endif
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
struct Q8KBlock { float d; int8_t qs[256]; int16_t bsums[16]; };
static inline void quantize_q8k(const float* x, Q8KBlock* dst, int blocks) {
    for (int b = 0; b < blocks; ++b) {
        const float* src = x + b * 256; float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(src[i]));
        const float d = amax > 0.0f ? amax / 127.0f : 1.0f; const float id = 1.0f / d; dst[b].d = d;
        for (int i = 0; i < 256; ++i) { int q = static_cast<int>(std::lrint(src[i] * id)); q = std::max(-127, std::min(127, q)); dst[b].qs[i] = static_cast<int8_t>(q); }
        for (int g = 0; g < 16; ++g) { int sum = 0; for (int i = 0; i < 16; ++i) sum += dst[b].qs[g * 16 + i]; dst[b].bsums[g] = static_cast<int16_t>(sum); }
    }
}
// The same normalized activation vector is consumed by Q/K/V (and often by
// the tied LM head). Keep its Q8_K representation alive across those calls.
static inline const Q8KBlock* cached_q8k(const float* x, int blocks) {
    static const float* key = nullptr;
    static int key_blocks = 0;
    static float key_sum = 0.0f;
    static std::vector<Q8KBlock> cache;
    float sig = 0.0f;
    for (int i = 0; i < blocks * 256; i += 8) sig += x[i];
    if (key != x || key_blocks != blocks || key_sum != sig || static_cast<int>(cache.size()) != blocks) {
        cache.resize(static_cast<std::size_t>(blocks));
        quantize_q8k(x, cache.data(), blocks);
        key = x;
        key_blocks = blocks;
        key_sum = sig;
    }
    return cache.data();
}
static inline int dot_i8_16(const int8_t* a, const int8_t* b) { return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b))); }
static inline float dot_q2_q8k_block(const BlockQ2_K& block, const Q8KBlock& a) {
    const float dw = fp16_to_fp32(block.d), dm = fp16_to_fp32(block.dmin); float sum = 0.0f; int si = 0, off = 0; const uint8_t* q = block.qs;
    for (int half = 0; half < 2; ++half) {
      for (int shift = 0; shift < 8; shift += 2) {
        const uint8_t sc0 = block.scales[si++], sc1 = block.scales[si++]; int8_t c0[16], c1[16];
        for (int i = 0; i < 16; ++i) { c0[i] = static_cast<int8_t>((q[i] >> shift) & 3); c1[i] = static_cast<int8_t>((q[i + 16] >> shift) & 3); }
        sum += dw * a.d * static_cast<float>(sc0 & 15) * dot_i8_16(c0, a.qs + off);
        sum += dw * a.d * static_cast<float>(sc1 & 15) * dot_i8_16(c1, a.qs + off + 16);
        sum -= dm * a.d * static_cast<float>(sc0 >> 4) * a.bsums[off / 16]; sum -= dm * a.d * static_cast<float>(sc1 >> 4) * a.bsums[off / 16 + 1]; off += 32;
      }
      q += 32;
    }
    return sum;
}

static inline float dot_q3_q8k_block(const BlockQ3_K& block, const Q8KBlock& a) {
    uint32_t aux[4] = {}; std::memcpy(aux, block.scales, 12);
    constexpr uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux); float sum = 0.0f; int si = 0, off = 0;
    for (int n = 0; n < 2; ++n) for (int j = 0; j < 4; ++j) {
        const uint8_t bit = static_cast<uint8_t>(1u << (n * 4 + j));
        for (int half = 0; half < 2; ++half) {
            int8_t c[16]; const uint8_t* q = block.qs + n * 32 + half * 16; const uint8_t* h = block.hmask + half * 16;
            for (int i = 0; i < 16; ++i) c[i] = static_cast<int8_t>(((q[i] >> (j * 2)) & 3) - ((h[i] & bit) ? 0 : 4));
            sum += fp16_to_fp32(block.d) * a.d * static_cast<float>(scales[si++] - 32) * dot_i8_16(c, a.qs + off); off += 16;
        }
    }
    return sum;
}

static inline float dot_q6_q8k_block(const BlockQ6_K& block, const Q8KBlock& a) {
    const float d = fp16_to_fp32(block.d); float sum = 0.0f;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = block.ql + n * 64; const uint8_t* qh = block.qh + n * 32;
        for (int g = 0; g < 4; ++g) {
            const int nib = (g < 2 ? g * 32 : (g - 2) * 32); const bool hi = g >= 2;
            const int base_scale = n * 8 + (g < 2 ? g * 2 : (g - 2) * 2 + 4);
            for (int part = 0; part < 2; ++part) {
                int8_t c[16]; const uint8_t* p = ql + nib + part * 16; const uint8_t* hp = qh + part * 16;
                for (int i = 0; i < 16; ++i) { const int lo = hi ? (p[i] >> 4) : (p[i] & 15); const int top = (hp[i] >> (2 * g)) & 3; c[i] = static_cast<int8_t>((lo | (top << 4)) - 32); }
                sum += d * a.d * static_cast<float>(block.scales[base_scale + part]) * dot_i8_16(c, a.qs + n * 128 + g * 32 + part * 16);
            }
        }
    }
    return sum;
}
#endif

static inline void dequantize_q2_k_block(
    const BlockQ2_K& block,
    float* out
) {
    const float d = fp16_to_fp32(block.d);
    const float min = fp16_to_fp32(block.dmin);

    const uint8_t* q = block.qs;
    int scale_index = 0;
    int out_index = 0;

    for (int n = 0; n < 256; n += 128) {
        int shift = 0;

        for (int j = 0; j < 4; ++j) {
            uint8_t sc = block.scales[scale_index++];
            float dl = d * (sc & 0x0F);
            float ml = min * (sc >> 4);

            for (int l = 0; l < 16; ++l) {
                out[out_index++] =
                    dl * static_cast<float>((q[l] >> shift) & 0x03)
                    - ml;
            }

            sc = block.scales[scale_index++];
            dl = d * (sc & 0x0F);
            ml = min * (sc >> 4);

            for (int l = 0; l < 16; ++l) {
                out[out_index++] =
                    dl * static_cast<float>((q[l + 16] >> shift) & 0x03)
                    - ml;
            }

            shift += 2;
        }

        q += 32;
    }
}

static inline float dot_q2_k_block(
    const float* x,
    const BlockQ2_K& block
) {
#if (defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(SAYMTHEON_DISABLE_FUSED_KQUANTS)
    const float d = fp16_to_fp32(block.d);
    const float dmin = fp16_to_fp32(block.dmin);
    float32x4_t acc = vdupq_n_f32(0.0f);
    const uint8x16_t mask = vdupq_n_u8(0x03);
    const int8x16_t shifts[4] = {
        vdupq_n_s8(0), vdupq_n_s8(-2), vdupq_n_s8(-4), vdupq_n_s8(-6)
    };
    int scale_index = 0;
    int out_index = 0;
    const uint8_t* q = block.qs;
    for (int n = 0; n < 2; ++n) {
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const uint8_t sc = block.scales[scale_index++];
                const uint8x16_t packed = vld1q_u8(q + half * 16);
                const uint8x16_t codes = vandq_u8(vshlq_u8(packed, shifts[j]), mask);
                accumulate_affine_u8x16(acc, x + out_index, codes,
                                        d * static_cast<float>(sc & 0x0f),
                                        -dmin * static_cast<float>(sc >> 4));
                out_index += 16;
            }
        }
        q += 32;
    }
    return reduce_f32x4(acc);
#else
    alignas(16) float weights[256];
    dequantize_q2_k_block(block, weights);
    return dot_f32_256(x, weights);
#endif
}

static inline void dequantize_q3_k_block(const BlockQ3_K& block, float* out) {
    // GGML reference layout: hmask[32], qs[64], scales[12], fp16 d.
    const float d_all = fp16_to_fp32(block.d);
    const uint8_t* q = block.qs;
    const uint8_t* hm = block.hmask;
    uint32_t aux[4] = {};
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    std::memcpy(aux, block.scales, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

    int is = 0;
    uint8_t mask = 1;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                const int low = static_cast<int>((q[l] >> shift) & 0x03);
                const int high = (hm[l] & mask) ? 0 : 4;
                out[n + j * 32 + l] = dl * static_cast<float>(low - high);
            }
            dl = d_all * static_cast<float>(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                const int low = static_cast<int>((q[l + 16] >> shift) & 0x03);
                const int high = (hm[l + 16] & mask) ? 0 : 4;
                out[n + j * 32 + 16 + l] = dl * static_cast<float>(low - high);
            }
            shift += 2;
            mask = static_cast<uint8_t>(mask << 1);
        }
        q += 32; // hm[32] is shared by both 128-value halves; do not advance it.

    }
}

static inline float dot_q3_k_block(const float* x, const BlockQ3_K& block) {
#if (defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(SAYMTHEON_DISABLE_FUSED_KQUANTS)
    const float d = fp16_to_fp32(block.d);
    uint32_t aux[4] = {};
    std::memcpy(aux, block.scales, 12);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    float32x4_t acc = vdupq_n_f32(0.0f);
    const uint8x16_t low_mask = vdupq_n_u8(0x03);
    const int8x16_t shifts[4] = {
        vdupq_n_s8(0), vdupq_n_s8(-2), vdupq_n_s8(-4), vdupq_n_s8(-6)
    };
    const uint8_t* q = block.qs;
    const uint8_t* hm = block.hmask;
    int is = 0;
    int offset = 0;
    for (int n = 0; n < 2; ++n) {
        for (int j = 0; j < 4; ++j) {
            const uint8x16_t high_bit = vdupq_n_u8(static_cast<uint8_t>(1u << (n * 4 + j)));
            for (int half = 0; half < 2; ++half) {
                const uint8x16_t low = vandq_u8(vshlq_u8(vld1q_u8(q + half * 16), shifts[j]), low_mask);
                const uint8x16_t present = vtstq_u8(vandq_u8(vld1q_u8(hm + half * 16), high_bit), high_bit);
                const uint8x16_t subtract = vbicq_u8(vdupq_n_u8(4), present);
                const int8x16_t codes = vsubq_s8(vreinterpretq_s8_u8(low), vreinterpretq_s8_u8(subtract));
                accumulate_affine_s8x16(acc, x + offset, codes,
                                        d * static_cast<float>(scales[is] - 32));
                ++is;
                offset += 16;
            }
        }
        q += 32;
    }
    return reduce_f32x4(acc);
#else
    alignas(32) float weights[256];
    dequantize_q3_k_block(block, weights);
    return dot_f32_256(x, weights);
#endif
}

// GGML Q4_K uses eight 32-value groups.  Each group has a 6-bit scale and
// minimum packed into scales[12]; qs contains two 4-bit values per byte.
static inline void get_scale_min_k4(const uint8_t* scales, int group,
                                    uint8_t& scale, uint8_t& minimum) {
    if (group < 4) {
        scale = scales[group] & 0x3f;
        minimum = scales[group + 4] & 0x3f;
    } else {
        scale = static_cast<uint8_t>((scales[group + 4] & 0x0f) |
                                     ((scales[group - 4] >> 6) << 4));
        minimum = static_cast<uint8_t>((scales[group + 4] >> 4) |
                                       ((scales[group] >> 6) << 4));
    }
}

static inline void dequantize_q4_k_block(const BlockQ4_K& block, float* out) {
    const float d = fp16_to_fp32(block.d);
    const float dmin = fp16_to_fp32(block.dmin);
    const uint8_t* q = block.qs;
    for (int pair = 0; pair < 4; ++pair) {
        uint8_t scale0, min0, scale1, min1;
        get_scale_min_k4(block.scales, pair, scale0, min0);
        get_scale_min_k4(block.scales, pair + 4, scale1, min1);
        const float d0 = d * static_cast<float>(scale0);
        const float m0 = dmin * static_cast<float>(min0);
        const float d1 = d * static_cast<float>(scale1);
        const float m1 = dmin * static_cast<float>(min1);
        float* dst = out + pair * 64;
        for (int i = 0; i < 32; ++i) {
            dst[i] = d0 * static_cast<float>(q[i] & 0x0f) - m0;
            dst[i + 32] = d1 * static_cast<float>(q[i] >> 4) - m1;
        }
        q += 32;
    }
}

static inline float dot_q4_k_block(const float* x, const BlockQ4_K& block) {
    alignas(32) float weights[256];
    dequantize_q4_k_block(block, weights);
    return dot_f32_256(x, weights);
}

static inline void dequantize_q6_k_block(const BlockQ6_K& block, float* out) {
    // Canonical GGML Q6_K layout: 256 values per 210-byte block.
    const float d = fp16_to_fp32(block.d);
    const uint8_t* ql = block.ql;
    const uint8_t* qh = block.qh;
    const int8_t* sc = block.scales;

    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 0x03) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) - 32;

            out[n + l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            out[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            out[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            out[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

static inline float dot_q6_k_block(const float* x, const BlockQ6_K& block) {
#if (defined(__aarch64__) || defined(__arm64__) || defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(SAYMTHEON_DISABLE_FUSED_KQUANTS)
    const float d = fp16_to_fp32(block.d);
    float32x4_t acc = vdupq_n_f32(0.0f);
    const uint8x16_t low_mask = vdupq_n_u8(0x0f);
    const int8x16_t shifts[4] = {
        vdupq_n_s8(0), vdupq_n_s8(-2), vdupq_n_s8(-4), vdupq_n_s8(-6)
    };
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = block.ql + n * 64;
        const uint8_t* qh = block.qh + n * 32;
        for (int group = 0; group < 4; ++group) {
            const int nibble_offset = (group == 0 || group == 1) ? group * 32 : (group - 2) * 32;
            const bool high_nibble = group >= 2;
            const uint8x16_t packed = vld1q_u8(ql + nibble_offset);
            const uint8x16_t low = high_nibble ? vshrq_n_u8(packed, 4) : vandq_u8(packed, low_mask);
            const uint8x16_t high = vshlq_n_u8(vandq_u8(vshlq_u8(vld1q_u8(qh), shifts[group]), vdupq_n_u8(0x03)), 4);
            const int8x16_t codes = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, high)), vdupq_n_s8(32));
            const int scale_index = (group < 2 ? group * 2 : (group - 2) * 2 + 4) + n * 8;
            accumulate_affine_s8x16(acc, x + n * 128 + group * 32, codes,
                                    d * static_cast<float>(block.scales[scale_index]));
            // Each Q6 group contains 32 values; process its second 16-value half.
            const uint8x16_t packed_hi = vld1q_u8(ql + nibble_offset + 16);
            const uint8x16_t low_hi = high_nibble ? vshrq_n_u8(packed_hi, 4) : vandq_u8(packed_hi, low_mask);
            const uint8x16_t high_hi = vshlq_n_u8(vandq_u8(vshlq_u8(vld1q_u8(qh + 16), shifts[group]), vdupq_n_u8(0x03)), 4);
            const int8x16_t codes_hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low_hi, high_hi)), vdupq_n_s8(32));
            accumulate_affine_s8x16(acc, x + n * 128 + group * 32 + 16, codes_hi,
                                    d * static_cast<float>(block.scales[scale_index + 1]));
        }
    }
    return reduce_f32x4(acc);
#else
    alignas(32) float weights[256];
    dequantize_q6_k_block(block, weights);
    return dot_f32_256(x, weights);
#endif
}

void matmul_q8_0(float* out, const float* x, const BlockQ8_0* w, int rows, int cols) {
    if (!out || !x || !w || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int blocks_per_row = cols / 32;
    // Each output row is independent; parallelize across CPU cores.
    #pragma omp parallel for schedule(static) if(rows >= 64)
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

void matmul_q2_k(
    float* out,
    const float* x,
    const BlockQ2_K* w,
    int rows,
    int cols
) {
    if (!out || !x || !w ||
        rows <= 0 || cols <= 0 ||
        (cols % 256) != 0) {
        return;
    }

    const int blocks_per_row = cols / 256;

#if defined(__ARM_FEATURE_DOTPROD)
    const Q8KBlock* activations = cached_q8k(x, blocks_per_row);
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ2_K* row = w + static_cast<std::size_t>(r) * blocks_per_row;
        float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) sum += dot_q2_q8k_block(row[b], activations[b]);
        out[r] = sum;
    }
    return;
#endif

    // Each output row is independent; parallelize across CPU cores.
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ2_K* row =
            w + static_cast<std::size_t>(r) * blocks_per_row;

        float sum = 0.0f;

        for (int b = 0; b < blocks_per_row; ++b) {
            sum += dot_q2_k_block(
                x + static_cast<std::size_t>(b) * 256,
                row[b]
            );
        }

        out[r] = sum;
    }
}

void matmul_q3_k(float* out, const float* x, const BlockQ3_K* w, int rows, int cols) {
    if (!out || !x || !w || rows <= 0 || cols <= 0 || (cols % 256) != 0) return;
    const int blocks_per_row = cols / 256;
#if defined(__ARM_FEATURE_DOTPROD)
    const Q8KBlock* activations = cached_q8k(x, blocks_per_row);
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ3_K* row = w + static_cast<std::size_t>(r) * blocks_per_row; float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) sum += dot_q3_q8k_block(row[b], activations[b]);
        out[r] = sum;
    }
    return;
#endif
    // Each output row is independent; parallelize across CPU cores.
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ3_K* row = w + static_cast<std::size_t>(r) * blocks_per_row;
        float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) {
            sum += dot_q3_k_block(x + static_cast<std::size_t>(b) * 256, row[b]);
        }
        out[r] = sum;
    }
}

void matmul_q4_k(float* out, const float* x, const BlockQ4_K* w, int rows, int cols) {
    if (!out || !x || !w || rows <= 0 || cols <= 0 || (cols % 256) != 0) return;
    const int blocks_per_row = cols / 256;
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ4_K* row = w + static_cast<std::size_t>(r) * blocks_per_row;
        float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) {
            sum += dot_q4_k_block(x + static_cast<std::size_t>(b) * 256, row[b]);
        }
        out[r] = sum;
    }
}

void matmul_q6_k(float* out, const float* x, const BlockQ6_K* w, int rows, int cols) {
    if (!out || !x || !w || rows <= 0 || cols <= 0 || (cols % 256) != 0) return;
    const int blocks_per_row = cols / 256;
#if defined(__ARM_FEATURE_DOTPROD)
    const Q8KBlock* activations = cached_q8k(x, blocks_per_row);
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ6_K* row = w + static_cast<std::size_t>(r) * blocks_per_row; float sum = 0.0f;
        int b = 0;
        for (; b + 3 < blocks_per_row; b += 4) {
            sum += dot_q6_q8k_block(row[b + 0], activations[b + 0]);
            sum += dot_q6_q8k_block(row[b + 1], activations[b + 1]);
            sum += dot_q6_q8k_block(row[b + 2], activations[b + 2]);
            sum += dot_q6_q8k_block(row[b + 3], activations[b + 3]);
        }
        for (; b < blocks_per_row; ++b) sum += dot_q6_q8k_block(row[b], activations[b]);
        out[r] = sum;
    }
    return;
#endif
    // Each output row is independent; parallelize across CPU cores.
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const BlockQ6_K* row = w + static_cast<std::size_t>(r) * blocks_per_row;
        float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) {
            sum += dot_q6_k_block(x + static_cast<std::size_t>(b) * 256, row[b]);
        }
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
