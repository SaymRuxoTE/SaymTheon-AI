#pragma once

#include <cstddef>

namespace saymtheon::cache {

class KVCache {
    float* keys_{nullptr};
    float* values_{nullptr};
    int n_layers_{0};
    int max_seq_{0};
    int kv_dim_{0};

public:
    KVCache() = default;

    KVCache(float* keys, float* values, int n_layers, int max_seq, int kv_dim)
        : keys_(keys), values_(values), n_layers_(n_layers), max_seq_(max_seq), kv_dim_(kv_dim) {}

    bool valid() const {
        return keys_ && values_ && n_layers_ > 0 && max_seq_ > 0 && kv_dim_ > 0;
    }

    void reset() {
        // Generation starts at position 0 and attention only reads [0..pos].
        // Old entries beyond the current position are therefore unreachable.
    }

    float* key(int layer, int pos) { return keys_ + index(layer, pos); }
    float* value(int layer, int pos) { return values_ + index(layer, pos); }
    const float* key(int layer, int pos) const { return keys_ + index(layer, pos); }
    const float* value(int layer, int pos) const { return values_ + index(layer, pos); }

    std::size_t bytes() const {
        return 2ull * static_cast<std::size_t>(n_layers_) * max_seq_ * kv_dim_ * sizeof(float);
    }

private:
    std::size_t index(int layer, int pos) const {
        return (static_cast<std::size_t>(layer) * max_seq_ + pos) * kv_dim_;
    }
};

} // namespace saymtheon::cache

using KVCache = saymtheon::cache::KVCache;
