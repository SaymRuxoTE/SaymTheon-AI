#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace saymtheon::cache {

// Convert IEEE-754 binary32 to IEEE-754 binary16 using round-to-nearest-even.
// This is used for KV-cache storage to halve the cache footprint.
inline uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        uint32_t payload = mant >> 13;
        if (payload == 0) payload = 1; // preserve NaN rather than turn it into infinity
        return static_cast<uint16_t>(sign | 0x7C00u | payload);
    }

    const int half_exp = static_cast<int>(exp) - 127 + 15;

    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow to infinity
    }

    if (half_exp <= 0) {
        if (half_exp < -10) {
            return static_cast<uint16_t>(sign); // too small even for a half subnormal
        }

        mant |= 0x800000u;
        const unsigned shift = static_cast<unsigned>(14 - half_exp);
        uint32_t rounded = mant >> shift;
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t remainder = mant & mask;
        const uint32_t halfway = 1u << (shift - 1u);

        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1u) != 0u)) {
            ++rounded;
        }

        return static_cast<uint16_t>(sign | rounded);
    }

    uint32_t rounded = (static_cast<uint32_t>(half_exp) << 10) | (mant >> 13);
    const uint32_t remainder = mant & 0x1FFFu;

    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (rounded & 1u) != 0u)) {
        ++rounded;
    }

    return static_cast<uint16_t>(sign | rounded);
}

class KVCache {
    uint16_t* keys_{nullptr};
    uint16_t* values_{nullptr};
    int n_layers_{0};
    int max_seq_{0};
    int kv_dim_{0};

public:
    KVCache() = default;

    KVCache(uint16_t* keys, uint16_t* values, int n_layers, int max_seq, int kv_dim)
        : keys_(keys), values_(values), n_layers_(n_layers), max_seq_(max_seq), kv_dim_(kv_dim) {}

    bool valid() const {
        return keys_ && values_ && n_layers_ > 0 && max_seq_ > 0 && kv_dim_ > 0;
    }

    void reset() {
        // Generation starts at position 0 and attention only reads [0..pos].
        // Old entries beyond the current position are therefore unreachable.
    }

    uint16_t* key(int layer, int pos) { return keys_ + index(layer, pos); }
    uint16_t* value(int layer, int pos) { return values_ + index(layer, pos); }
    const uint16_t* key(int layer, int pos) const { return keys_ + index(layer, pos); }
    const uint16_t* value(int layer, int pos) const { return values_ + index(layer, pos); }

    std::size_t bytes() const {
        return 2ull * static_cast<std::size_t>(n_layers_) * max_seq_ * kv_dim_ * sizeof(uint16_t);
    }

private:
    std::size_t index(int layer, int pos) const {
        return (static_cast<std::size_t>(layer) * max_seq_ + pos) * kv_dim_;
    }
};

} // namespace saymtheon::cache

using KVCache = saymtheon::cache::KVCache;
