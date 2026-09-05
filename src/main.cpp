#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <new>
#include <cstdlib>
#include <cctype>
#include <chrono>

#include "runtime/generation_context.hpp"
#include "core/types.hpp"
#include "kernels/compute_backend.hpp"
#include "cache/kv_cache.hpp"

using saymtheon::kernels::matmul_q8_0;
using saymtheon::kernels::rmsnorm;

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// ============================================================================
// SaymTheon - GGUF Q8_0 CPU inference runtime
// ============================================================================


// ============================================================================
// 1. ARENA
// ============================================================================

class Arena {
    std::byte* buf_{nullptr};
    std::size_t cap_{0};
    std::size_t off_{0};

public:
    explicit Arena(std::size_t cap)
        : cap_(cap) {
        if (cap_ == 0) {
            throw std::bad_alloc();
        }

        buf_ = static_cast<std::byte*>(
            ::operator new[](cap_, std::align_val_t{32}));

        // The arena is intentionally left uninitialized. Every runtime buffer
        // is either filled by a tensor load, written by a kernel, or explicitly
        // reset before use. Zeroing the entire arena would add startup cost
        // proportional to the model's full memory footprint.
    }

    ~Arena() {
        if (buf_) {
            ::operator delete[](buf_, std::align_val_t{32});
        }
    }

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void* alloc(std::size_t bytes, std::size_t alignment = 32) {
        if (!buf_ || alignment == 0 || (alignment & (alignment - 1)) != 0) {
            return nullptr;
        }

        const auto base = reinterpret_cast<std::uintptr_t>(buf_);

        if (off_ > cap_) {
            return nullptr;
        }

        const auto cur = base + off_;
        const std::size_t mask = alignment - 1;
        const std::size_t pad = (alignment - (cur & mask)) & mask;

        if (pad > cap_ - off_) {
            return nullptr;
        }

        if (bytes > cap_ - off_ - pad) {
            return nullptr;
        }

        off_ += pad;
        void* p = buf_ + off_;
        off_ += bytes;

        return p;
    }

    template<class T>
    T* alloc_array(std::size_t n, std::size_t alignment = 32) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return nullptr;
        }
        return static_cast<T*>(alloc(n * sizeof(T), alignment));
    }

    std::size_t used() const { return off_; }
    std::size_t capacity() const { return cap_; }
    std::size_t remaining() const { return cap_ >= off_ ? cap_ - off_ : 0; }
};


// ============================================================================
// 2. Q8_0 + MATH
// ============================================================================

static_assert(sizeof(BlockQ8_0) == 34, "Unexpected Q8_0 block size");

static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;

    uint32_t bits = sign << 31;

    if (exp == 0) {
        if (mant == 0) {
            float z = 0.0f;
            std::memcpy(&z, &bits, sizeof(z));
            return z;
        }
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }

    if (exp == 0x1Fu) {
        bits |= 0xFFu << 23;
        bits |= mant << 13;
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    bits |= (exp - 15u + 127u) << 23;
    bits |= mant << 13;

    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

static void print_stats(const char* label, const float* v, int n) {
    if (!v || n <= 0) return;

    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    double sum_sq = 0.0;
    int nan_count = 0;
    int inf_count = 0;

    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        if (std::isnan(x)) { ++nan_count; continue; }
        if (std::isinf(x)) { ++inf_count; continue; }
        min_v = std::min(min_v, x);
        max_v = std::max(max_v, x);
        sum += static_cast<double>(x);
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }

    const int finite_n = n - nan_count - inf_count;
    const double mean = finite_n > 0 ? sum / finite_n : 0.0;
    const double rms = finite_n > 0 ? std::sqrt(sum_sq / finite_n) : 0.0;

    std::cerr << "[DEBUG] " << label
        << " min=" << min_v << " max=" << max_v << " mean=" << mean
        << " rms=" << rms << " NaN=" << nan_count << " Inf=" << inf_count << "\n";
}

static inline float silu_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

class RoPECache {
    int max_seq_{0};
    int rope_dim_{0};
    std::vector<float> cos_;
    std::vector<float> sin_;

public:
    bool init(int max_seq, int head_dim, int rope_dim, float rope_theta) {
        if (max_seq <= 0 || head_dim <= 0 || (head_dim % 2) != 0 ||
            !(rope_theta > 0.0f) || !std::isfinite(rope_theta)) return false;

        rope_dim_ = (rope_dim > 0) ? std::min(rope_dim, head_dim) : head_dim;
        if ((rope_dim_ % 2) != 0) return false;

        max_seq_ = max_seq;
        const int half = rope_dim_ / 2;
        const std::size_t count = static_cast<std::size_t>(max_seq_) * half;
        cos_.resize(count);
        sin_.resize(count);

        for (int pos = 0; pos < max_seq_; ++pos) {
            for (int i = 0; i < half; ++i) {
                const float exponent = static_cast<float>(2 * i) / static_cast<float>(rope_dim_);
                const float inv_freq = 1.0f / std::pow(rope_theta, exponent);
                const float angle = static_cast<float>(pos) * inv_freq;
                const std::size_t idx = static_cast<std::size_t>(pos) * half + i;
                cos_[idx] = std::cos(angle);
                sin_[idx] = std::sin(angle);
            }
        }
        return true;
    }

    int rope_dim() const { return rope_dim_; }

    void apply(float* q, float* k, int pos, int n_heads, int n_kv_heads, int head_dim) const {
        if (!q || !k || pos < 0 || pos >= max_seq_ || n_heads <= 0 ||
            n_kv_heads <= 0 || head_dim <= 0 || rope_dim_ <= 0) return;

        const int half = rope_dim_ / 2;
        const std::size_t row = static_cast<std::size_t>(pos) * half;

        for (int i = 0; i < half; ++i) {
            const float c = cos_[row + i];
            const float sn = sin_[row + i];
            const int d = i * 2;

            for (int h = 0; h < n_heads; ++h) {
                float* p = q + h * head_dim;
                const float a = p[d];
                const float b = p[d + 1];
                p[d]     = a * c - b * sn;
                p[d + 1] = a * sn + b * c;
            }

            for (int h = 0; h < n_kv_heads; ++h) {
                float* p = k + h * head_dim;
                const float a = p[d];
                const float b = p[d + 1];
                p[d]     = a * c - b * sn;
                p[d + 1] = a * sn + b * c;
            }
        }
    }
};

static void softmax(float* x, int n) {
    if (!x || n <= 0) return;

    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }

    if (sum > 0.0f && std::isfinite(sum)) {
        const float inv = 1.0f / sum;
        for (int i = 0; i < n; ++i) x[i] *= inv;
    }
}


// ============================================================================
// 3. GGUF
// ============================================================================

enum : uint32_t {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_BF16 = 30,
    GGML_TYPE_Q8_0 = 8
};

struct GGUFHeader {
    uint32_t magic{};
    uint32_t version{};
    uint64_t tensor_count{};
    uint64_t kv_count{};
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims{};
    uint64_t dims[4]{1, 1, 1, 1};
    uint32_t type{};
    uint64_t offset{};
};

class GGUFReader {
    std::string path_;

    bool read_u32(std::ifstream& f, uint32_t& v) {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v)));
    }

    bool read_u64(std::ifstream& f, uint64_t& v) {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(v)));
    }

    std::string read_string(std::ifstream& f) {
        uint64_t n = 0;
        if (!read_u64(f, n) || n > (1ull << 30)) {
            return {};
        }

        std::string s(static_cast<std::size_t>(n), '\0');
        if (n && !f.read(s.data(), static_cast<std::streamsize>(n))) {
            return {};
        }
        return s;
    }

    static bool is_suffix(const std::string& key, const std::string& suffix) {
        if (suffix.size() > key.size()) return false;
        return key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    static bool is_int_type(uint32_t type) {
        return type == 4 || type == 5 || type == 10 || type == 11;
    }

    bool read_int(std::ifstream& f, uint32_t type, int64_t& out) {
        switch (type) {
        case 4: {
            uint32_t v;
            if (!read_u32(f, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case 5: {
            uint32_t v;
            if (!read_u32(f, v)) return false;
            out = static_cast<int64_t>(static_cast<int32_t>(v));
            return true;
        }
        case 10: {
            uint64_t v;
            if (!read_u64(f, v)) return false;
            if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case 11: {
            uint64_t v;
            if (!read_u64(f, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        default:
            return false;
        }
    }

    bool skip_value(std::ifstream& f, uint32_t type) {
        uint64_t n = 0;

        switch (type) {
        case 0: case 1: case 7:
            return static_cast<bool>(f.seekg(1, std::ios::cur));
        case 2: case 3:
            return static_cast<bool>(f.seekg(2, std::ios::cur));
        case 4: case 5: case 6:
            return static_cast<bool>(f.seekg(4, std::ios::cur));
        case 10: case 11: case 12:
            return static_cast<bool>(f.seekg(8, std::ios::cur));
        case 8:
            if (!read_u64(f, n)) return false;
            if (n > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) return false;
            return static_cast<bool>(f.seekg(static_cast<std::streamoff>(n), std::ios::cur));
        case 9: {
            uint32_t elem_type = 0;
            if (!read_u32(f, elem_type)) return false;
            if (!read_u64(f, n)) return false;
            if (n > (1ull << 30)) return false;
            for (uint64_t i = 0; i < n; ++i) {
                if (!skip_value(f, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
        }
    }

public:
    uint32_t alignment = 32;
    uint64_t data_offset = 0;
    uint32_t version = 0;

    std::vector<std::string> vocab;
    std::vector<std::string> merges;
    std::vector<TensorInfo> tensors;

    uint32_t bos_id = std::numeric_limits<uint32_t>::max();
    uint32_t eos_id = std::numeric_limits<uint32_t>::max();

    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-5f;
    int64_t rope_dim = -1;
    bool add_space_prefix = false;

    std::string architecture;
    std::string tokenizer_model;
    std::string tokenizer_pre;
    std::string chat_template;
    bool add_bos_token = false;

    int64_t n_layers = -1;
    int64_t n_embd = -1;
    int64_t n_ff = -1;
    int64_t n_heads = -1;
    int64_t n_kv_heads = -1;
    int64_t n_ctx_train = -1;

    bool load(const std::string& filename) {
        path_ = filename;

        std::ifstream f(filename, std::ios::binary);
        if (!f) return false;

        GGUFHeader h{};
        if (!f.read(reinterpret_cast<char*>(&h), sizeof(h))) return false;

        if (h.magic != 0x46554747u) return false;

        if (h.version < 2 || h.version > 3) {
            std::cerr << "[GGUF] Desteklenmeyen GGUF version: " << h.version << "\n";
            return false;
        }

        version = h.version;

        for (uint64_t i = 0; i < h.kv_count; ++i) {
            const std::string key = read_string(f);
            if (key.empty() && f.fail()) return false;

            uint32_t type = 0;
            if (!read_u32(f, type)) return false;

            if (key == "general.alignment" && type == 4) {
                if (!read_u32(f, alignment)) return false;
                if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
                    std::cerr << "[GGUF] Gecersiz alignment: " << alignment << "\n";
                    return false;
                }
            } else if (key == "general.architecture" && type == 8) {
                architecture = read_string(f);
                if (architecture.empty()) return false;
            } else if (key == "tokenizer.ggml.model" && type == 8) {
                tokenizer_model = read_string(f);
            } else if (key == "tokenizer.ggml.pre" && type == 8) {
                tokenizer_pre = read_string(f);
            } else if (key == "tokenizer.chat_template" && type == 8) {
                chat_template = read_string(f);
            } else if (key == "tokenizer.ggml.add_bos_token" && type == 7) {
                uint8_t v = 0;
                if (!f.read(reinterpret_cast<char*>(&v), sizeof(v))) return false;
                add_bos_token = (v != 0);
            } else if (key == "tokenizer.ggml.tokens" && type == 9) {
                uint32_t elem_type = 0;
                uint64_t n = 0;
                if (!read_u32(f, elem_type) || !read_u64(f, n)) return false;
                if (elem_type != 8 || n > (1ull << 30)) return false;

                vocab.reserve(static_cast<std::size_t>(n));
                for (uint64_t j = 0; j < n; ++j) {
                    vocab.push_back(read_string(f));
                    if (f.fail()) return false;
                }
            } else if (key == "tokenizer.ggml.merges" && type == 9) {
                uint32_t elem_type = 0;
                uint64_t n = 0;
                if (!read_u32(f, elem_type) || !read_u64(f, n)) return false;
                if (elem_type != 8 || n > (1ull << 30)) return false;

                merges.reserve(static_cast<std::size_t>(n));
                for (uint64_t j = 0; j < n; ++j) {
                    merges.push_back(read_string(f));
                    if (f.fail()) return false;
                }
            } else if (key == "tokenizer.ggml.bos_token_id" && is_int_type(type)) {
                int64_t v = -1;
                if (!read_int(f, type, v)) return false;
                if (v >= 0 && v <= std::numeric_limits<uint32_t>::max()) {
                    bos_id = static_cast<uint32_t>(v);
                }
            } else if (key == "tokenizer.ggml.eos_token_id" && is_int_type(type)) {
                int64_t v = -1;
                if (!read_int(f, type, v)) return false;
                if (v >= 0 && v <= std::numeric_limits<uint32_t>::max()) {
                    eos_id = static_cast<uint32_t>(v);
                }
            } else if (key == "llama.rope.freq_base" && type == 6) {
                uint32_t bits = 0;
                if (!read_u32(f, bits)) return false;
                std::memcpy(&rope_theta, &bits, sizeof(bits));
            } else if (key == "llama.attention.layer_norm_rms_epsilon" && type == 6) {
                uint32_t bits = 0;
                if (!read_u32(f, bits)) return false;
                std::memcpy(&rms_norm_eps, &bits, sizeof(bits));
            } else if (key == "llama.rope.dimension_count" && is_int_type(type)) {
                if (!read_int(f, type, rope_dim)) return false;
            } else if (key == "tokenizer.ggml.add_space_prefix" && type == 7) {
                uint8_t v = 0;
                if (!f.read(reinterpret_cast<char*>(&v), sizeof(v))) return false;
                add_space_prefix = (v != 0);
            } else if (is_suffix(key, ".block_count") && is_int_type(type)) {
                if (!read_int(f, type, n_layers)) return false;
            } else if (is_suffix(key, ".embedding_length") && is_int_type(type)) {
                if (!read_int(f, type, n_embd)) return false;
            } else if (is_suffix(key, ".feed_forward_length") && is_int_type(type)) {
                if (!read_int(f, type, n_ff)) return false;
            } else if (is_suffix(key, ".attention.head_count_kv") && is_int_type(type)) {
                if (!read_int(f, type, n_kv_heads)) return false;
            } else if (is_suffix(key, ".attention.head_count") && is_int_type(type)) {
                if (!read_int(f, type, n_heads)) return false;
            } else if (is_suffix(key, ".context_length") && is_int_type(type)) {
                if (!read_int(f, type, n_ctx_train)) return false;
            } else {
                if (!skip_value(f, type)) return false;
            }
        }

        tensors.reserve(static_cast<std::size_t>(h.tensor_count));

        for (uint64_t i = 0; i < h.tensor_count; ++i) {
            TensorInfo t;
            t.name = read_string(f);
            if (t.name.empty()) return false;

            if (!read_u32(f, t.n_dims)) return false;
            if (t.n_dims == 0 || t.n_dims > 4) return false;

            for (uint32_t d = 0; d < 4; ++d) t.dims[d] = 1;

            for (uint32_t d = 0; d < t.n_dims; ++d) {
                if (!read_u64(f, t.dims[d])) return false;
                if (t.dims[d] == 0) return false;
            }

            if (!read_u32(f, t.type) || !read_u64(f, t.offset)) return false;

            tensors.push_back(std::move(t));
        }

        const auto pos = f.tellg();
        if (pos < 0) return false;

        const uint64_t header_end = static_cast<uint64_t>(pos);
        data_offset = (header_end + alignment - 1) / alignment * alignment;

        return !vocab.empty() && !tensors.empty();
    }

    const TensorInfo* find(const std::string& name) const {
        for (const auto& t : tensors) {
            if (t.name == name) return &t;
        }
        return nullptr;
    }

    static uint64_t element_count(const TensorInfo& t) {
        uint64_t n = 1;
        for (uint32_t i = 0; i < t.n_dims; ++i) {
            if (t.dims[i] == 0 || n > std::numeric_limits<uint64_t>::max() / t.dims[i]) {
                return 0;
            }
            n *= t.dims[i];
        }
        return n;
    }

    static bool q8_byte_size(uint64_t dim0, uint64_t dim1, uint64_t& bytes) {
        if (dim0 == 0 || dim1 == 0 || (dim0 % 32) != 0) return false;

        const uint64_t blocks_per_row = dim0 / 32;
        if (blocks_per_row > std::numeric_limits<uint64_t>::max() / dim1) return false;

        const uint64_t blocks = blocks_per_row * dim1;
        if (blocks > std::numeric_limits<uint64_t>::max() / sizeof(BlockQ8_0)) return false;

        bytes = blocks * sizeof(BlockQ8_0);
        return true;
    }

    bool read_tensor(const std::string& name, void* dst, std::size_t bytes) const {
        if (!dst) return false;

        const TensorInfo* t = find(name);
        if (!t) return false;

        std::ifstream f(path_, std::ios::binary);
        if (!f) return false;

        if (t->offset > std::numeric_limits<uint64_t>::max() - data_offset) return false;

        const uint64_t absolute = data_offset + t->offset;
        if (absolute > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) return false;

        f.seekg(static_cast<std::streamoff>(absolute), std::ios::beg);
        if (!f) return false;

        if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) return false;

        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));

        return static_cast<std::size_t>(f.gcount()) == bytes;
    }

    bool validate_q8(const std::string& name, uint64_t dim0, uint64_t dim1) const {
        const TensorInfo* t = find(name);
        if (!t) {
            std::cerr << "[GGUF] Eksik tensor: " << name << "\n";
            return false;
        }

        if (t->type != GGML_TYPE_Q8_0) {
            std::cerr << "[GGUF] Yanlis tensor type: " << name << " type=" << t->type
                       << " (Q8_0=8 bekleniyor)\n";
            return false;
        }

        if (t->n_dims != 2 || t->dims[0] != dim0 || t->dims[1] != dim1) {
            std::cerr << "[GGUF] Shape uyusmazligi: " << name << " = ["
                       << t->dims[0] << "," << t->dims[1] << "] beklenen ["
                       << dim0 << "," << dim1 << "]\n";
            return false;
        }

        uint64_t bytes = 0;
        if (!q8_byte_size(dim0, dim1, bytes)) {
            std::cerr << "[GGUF] Gecersiz Q8_0 boyutu: " << name << "\n";
            return false;
        }

        return true;
    }

    bool validate_f32(const std::string& name, uint64_t dim0) const {
        const TensorInfo* t = find(name);
        if (!t) {
            std::cerr << "[GGUF] Eksik tensor: " << name << "\n";
            return false;
        }

        if (t->type != GGML_TYPE_F32) {
            std::cerr << "[GGUF] " << name << " F32 degil, type=" << t->type << "\n";
            return false;
        }

        if (t->n_dims != 1 || t->dims[0] != dim0) {
            std::cerr << "[GGUF] Shape uyusmazligi: " << name << "\n";
            return false;
        }

        return true;
    }
};


// ============================================================================
// 4. MODEL CONFIG
// ============================================================================

static bool validate_model_config(const ModelConfig& cfg, int vocab) {
    if (cfg.n_layers <= 0 || cfg.hidden <= 0 || cfg.hidden_ff <= 0 ||
        cfg.n_heads <= 0 || cfg.n_kv_heads <= 0 || cfg.max_seq <= 0 || vocab <= 0) {
        std::cerr << "[CONFIG] Gecersiz model boyutlari.\n";
        return false;
    }

    if (cfg.hidden % cfg.n_heads != 0) {
        std::cerr << "[CONFIG] hidden=" << cfg.hidden << " n_heads=" << cfg.n_heads
                   << " tam bolunmuyor.\n";
        return false;
    }

    if (cfg.n_heads % cfg.n_kv_heads != 0) {
        std::cerr << "[CONFIG] n_heads=" << cfg.n_heads << " n_kv_heads=" << cfg.n_kv_heads
                   << " GQA grup orani tam sayi degil.\n";
        return false;
    }

    if (cfg.head_dim <= 0 || cfg.kv_dim <= 0) {
        std::cerr << "[CONFIG] head_dim/kv_dim gecersiz.\n";
        return false;
    }

    if ((cfg.hidden % 32) != 0 || (cfg.hidden_ff % 32) != 0 || (cfg.kv_dim % 32) != 0) {
        std::cerr << "[CONFIG] Q8_0 icin gerekli boyutlar 32'nin kati olmali.\n";
        return false;
    }

    if (!(cfg.rope_theta > 0.0f) || !std::isfinite(cfg.rope_theta)) {
        std::cerr << "[CONFIG] rope_theta gecersiz.\n";
        return false;
    }

    return true;
}

static ModelConfig model_config_from_gguf(const GGUFReader& gguf) {
    ModelConfig cfg;

    if (!gguf.architecture.empty()) cfg.architecture = gguf.architecture;
    if (gguf.n_layers > 0) cfg.n_layers = static_cast<int>(gguf.n_layers);
    if (gguf.n_embd > 0) cfg.hidden = static_cast<int>(gguf.n_embd);
    if (gguf.n_ff > 0) cfg.hidden_ff = static_cast<int>(gguf.n_ff);
    if (gguf.n_heads > 0) cfg.n_heads = static_cast<int>(gguf.n_heads);
    if (gguf.n_kv_heads > 0) cfg.n_kv_heads = static_cast<int>(gguf.n_kv_heads);
    if (gguf.n_ctx_train > 0) cfg.ctx_train = static_cast<int>(gguf.n_ctx_train);

    cfg.rope_theta = gguf.rope_theta;
    cfg.derive();

    if (cfg.ctx_train > 0) {
        // Keep the default memory footprint conservative for edge-class systems.
        // Users can explicitly raise it with --ctx when RAM allows it.
        constexpr int DEFAULT_CONTEXT_CAP = 2048;
        cfg.max_seq = std::min(cfg.ctx_train, DEFAULT_CONTEXT_CAP);
    }

    return cfg;
}

static void print_model_config(const ModelConfig& cfg, int vocab, const std::string& backend,
                                bool tied_embeddings, const GGUFReader& gguf) {
    std::cout
        << "SaymTheon Runtime\n"
        << "-----------------------------\n"
        << "GGUF version : " << gguf.version << "\n"
        << "Architecture : " << cfg.architecture << "\n"
        << "Tokenizer    : " << (gguf.tokenizer_model.empty() ? "unknown" : gguf.tokenizer_model) << "\n"
        << "Hidden       : " << cfg.hidden << "\n"
        << "Layers       : " << cfg.n_layers << "\n"
        << "Heads        : " << cfg.n_heads << "\n"
        << "KV Heads     : " << cfg.n_kv_heads << "\n"
        << "Head Dim     : " << cfg.head_dim << "\n"
        << "KV Dim       : " << cfg.kv_dim << "\n"
        << "FFN          : " << cfg.hidden_ff << "\n"
        << "Vocab        : " << vocab << "\n"
        << "Context      : " << cfg.max_seq;

    if (cfg.ctx_train > 0) std::cout << " (train=" << cfg.ctx_train << ")";

    std::cout
        << "\n"
        << "RoPE theta   : " << cfg.rope_theta << "\n"
        << "RoPE dim     : " << (gguf.rope_dim > 0 ? gguf.rope_dim : cfg.head_dim) << "\n"
        << "RMS eps      : " << std::setprecision(9) << gguf.rms_norm_eps << "\n"
        << "Quantization : Q8_0\n"
        << "LM Head      : " << (tied_embeddings ? "tied token_embd.weight" : "output.weight") << "\n"
        << "Backend      : " << backend << "\n"
        << "-----------------------------\n";
}


// ============================================================================
// 5. TOKENIZER
// ============================================================================

class Tokenizer {
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_rank_;
    std::string pre_type_;

    static std::string bytes_to_unicode(const std::string& s) {
        std::vector<int> byte_to_cp(256, -1);
        std::vector<int> direct;

        for (int c = '!'; c <= '~'; ++c) direct.push_back(c);
        for (int c = 0xA1; c <= 0xAC; ++c) direct.push_back(c);
        for (int c = 0xAE; c <= 0xFF; ++c) direct.push_back(c);

        int extra = 0;
        for (int c = 0; c < 256; ++c) {
            if (std::find(direct.begin(), direct.end(), c) == direct.end()) {
                byte_to_cp[c] = 256 + extra++;
            } else {
                byte_to_cp[c] = c;
            }
        }

        std::string out;
        for (unsigned char c : s) {
            const uint32_t cp = static_cast<uint32_t>(byte_to_cp[c]);

            if (cp <= 0x7F) {
                out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FF) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }

        return out;
    }

    // Decode the GPT-2/SmolLM byte-level BPE representation back to raw UTF-8.
    // The vocabulary stores bytes using the same byte->unicode mapping as
    // bytes_to_unicode(). Printing the token string directly therefore exposes
    // the intermediate BPE representation instead of the actual text.
    static std::string unicode_to_bytes(const std::string& s) {
        auto append_utf8 = [](std::string& out, uint32_t cp) {
            if (cp <= 0x7Fu) {
                out.push_back(static_cast<char>(cp));
            } else if (cp <= 0x7FFu) {
                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else if (cp <= 0xFFFFu) {
                out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
                out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };

        // Build the inverse of bytes_to_unicode(): codepoint -> original byte.
        int cp_to_byte[512];
        std::fill(std::begin(cp_to_byte), std::end(cp_to_byte), -1);

        std::vector<int> direct;
        direct.reserve(256);
        for (int c = '!'; c <= '~'; ++c) direct.push_back(c);
        for (int c = 0xA1; c <= 0xAC; ++c) direct.push_back(c);
        for (int c = 0xAE; c <= 0xFF; ++c) direct.push_back(c);

        int extra = 0;
        for (int c = 0; c < 256; ++c) {
            const int cp = std::find(direct.begin(), direct.end(), c) != direct.end()
                               ? c
                               : 256 + extra++;
            cp_to_byte[cp] = c;
        }

        std::string out;
        for (std::size_t i = 0; i < s.size();) {
            const uint32_t cp = utf8_cp(s, i);
            const std::size_t len = utf8_len(s, i);
            if (len == 0) break;

            if (cp < 512 && cp_to_byte[cp] >= 0) {
                out.push_back(static_cast<char>(cp_to_byte[cp]));
            } else {
                // Special/control tokens such as <unk> are not part of the
                // byte-level mapping. Preserve them verbatim.
                append_utf8(out, cp);
            }
            i += len;
        }

        return out;
    }

    static std::vector<std::string> split_utf8_codepoints(const std::string& s) {
        std::vector<std::string> out;

        for (std::size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            std::size_t n = 1;

            if ((c & 0x80) == 0) n = 1;
            else if ((c & 0xE0) == 0xC0) n = 2;
            else if ((c & 0xF0) == 0xE0) n = 3;
            else if ((c & 0xF8) == 0xF0) n = 4;

            if (i + n > s.size()) n = 1;

            out.push_back(s.substr(i, n));
            i += n;
        }

        return out;
    }

    static std::string pair_key(const std::string& a, const std::string& b) {
        return a + '\x01' + b;
    }

    static uint32_t utf8_cp(const std::string& s, std::size_t i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c & 0x80) == 0) return c;
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size())
            return ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i+1]) & 0x3Fu);
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size())
            return ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i+1]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i+2]) & 0x3Fu);
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size())
            return ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i+1]) & 0x3Fu) << 12) | ((static_cast<unsigned char>(s[i+2]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i+3]) & 0x3Fu);
        return 0xFFFDu;
    }

    static std::size_t utf8_len(const std::string& s, std::size_t i) {
        if (i >= s.size()) return 0;
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c & 0x80) == 0) return 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) return 2;
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) return 3;
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) return 4;
        return 1;
    }

    static bool ascii_letter(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }

    static bool ascii_digit(uint32_t cp) {
        return cp >= '0' && cp <= '9';
    }

    // SmolLM uses the GPT-2 BPE vocabulary with the SmolLM pre-tokenizer.
    // llama.cpp's current definition is effectively:
    //   [0m\p{N}
    //   's|'t|'re|'ve|'m|'ll|'d | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+ | \s+(?!\S)
    // We implement the same token boundaries without pulling a heavyweight
    // Unicode-regex dependency into the runtime. The important details are:
    //   * digits are isolated
    //   * contractions are isolated
    //   * a single leading ASCII space belongs to a lexical token
    //   * punctuation is kept together
    //   * trailing whitespace is kept as its own piece
    static std::vector<std::string> smollm_pretokenize(const std::string& text) {
        std::vector<std::string> out;
        auto emit = [&](std::size_t a, std::size_t b) {
            if (b > a) out.emplace_back(text.substr(a, b - a));
        };

        auto is_space = [&](uint32_t c) {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        };
        auto is_ascii_letter = [&](uint32_t c) {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        };
        auto is_ascii_digit = [&](uint32_t c) {
            return c >= '0' && c <= '9';
        };
        auto is_unicode_letterish = [&](uint32_t c) {
            // For UTF-8 text, treating non-ASCII codepoints as lexical
            // characters is the correct fallback for the BPE boundary.
            return c >= 0x80u;
        };

        std::size_t i = 0;
        while (i < text.size()) {
            const std::size_t begin = i;
            uint32_t cp = utf8_cp(text, i);

            // \s+(?!\S): whitespace that reaches the end of the input.
            if (is_space(cp)) {
                std::size_t j = i;
                while (j < text.size() && is_space(utf8_cp(text, j))) {
                    j += utf8_len(text, j);
                }
                if (j == text.size()) {
                    emit(begin, j);
                    break;
                }

                // Newline/tab runs are separate whitespace pieces.
                if (cp == '\n' || cp == '\r' || cp == '\t') {
                    emit(begin, j);
                    i = j;
                    continue;
                }

                // Exactly one leading space belongs to the next lexical token.
                i += 1;
                cp = utf8_cp(text, i);
            }

            // Contractions are explicit BPE pre-token boundaries.
            if (cp == '\'' && i + 1 < text.size()) {
                static const char* suffixes[] = {"'s", "'t", "'m", "'d", "'l", "'r", "'v"};
                bool contraction = false;
                std::size_t clen = 0;
                for (const char* suf : suffixes) {
                    const std::size_t n = std::strlen(suf);
                    if (i + n <= text.size() &&
                        (text.compare(i, n, suf) == 0 ||
                         (std::tolower(static_cast<unsigned char>(text[i + 1])) ==
                          static_cast<unsigned char>(suf[1])) && text[i] == '\'')) {
                        if (std::strcmp(suf, "'r") == 0 || std::strcmp(suf, "'v") == 0) {
                            if (i + 3 <= text.size() &&
                                std::tolower(static_cast<unsigned char>(text[i+2])) == 'e') {
                                clen = 3;
                            }
                        } else if (std::strcmp(suf, "'l") == 0) {
                            if (i + 3 <= text.size() &&
                                std::tolower(static_cast<unsigned char>(text[i+2])) == 'l') {
                                clen = 3;
                            }
                        } else {
                            clen = 2;
                        }
                        if (clen) { contraction = true; break; }
                    }
                }
                if (contraction) {
                    emit(begin, i + clen);
                    i += clen;
                    continue;
                }
            }

            if (is_ascii_digit(cp)) {
                emit(begin, i + 1);
                i += 1;
                continue;
            }

            // Lexical word: optional leading space + letters/non-ASCII chars.
            if (is_ascii_letter(cp) || is_unicode_letterish(cp)) {
                i += utf8_len(text, i);
                while (i < text.size()) {
                    const uint32_t c = utf8_cp(text, i);
                    if (is_ascii_letter(c) || is_unicode_letterish(c)) {
                        i += utf8_len(text, i);
                    } else {
                        break;
                    }
                }
                emit(begin, i);
                continue;
            }

            // Punctuation/symbol run, optionally carrying the leading space.
            i += utf8_len(text, i);
            while (i < text.size()) {
                const uint32_t c = utf8_cp(text, i);
                if (is_space(c) || is_ascii_letter(c) || is_ascii_digit(c) ||
                    is_unicode_letterish(c)) break;
                i += utf8_len(text, i);
            }
            emit(begin, i);
        }
        return out;
    }

public:
    explicit Tokenizer(const GGUFReader& gguf)
        : id_to_token_(gguf.vocab), pre_type_(gguf.tokenizer_pre) {

        token_to_id_.reserve(id_to_token_.size() * 2);
        for (uint32_t i = 0; i < id_to_token_.size(); ++i) {
            token_to_id_[id_to_token_[i]] = i;
        }

        merge_rank_.reserve(gguf.merges.size() * 2);
        for (int i = 0; i < static_cast<int>(gguf.merges.size()); ++i) {
            const auto& m = gguf.merges[i];
            const auto p = m.find(' ');
            if (p != std::string::npos) {
                merge_rank_[pair_key(m.substr(0, p), m.substr(p + 1))] = i;
            }
        }
    }

    std::size_t vocab_size() const { return id_to_token_.size(); }

    // Encode ordinary text with the model's BPE rules, but preserve GGUF
    // special tokens (e.g. <|im_start|>, <|im_end|>) as single vocabulary IDs.
    // Without this, a ChatML prompt gets split into ordinary characters and
    // the instruction-tuned model effectively sees garbage instead of roles.
    std::vector<uint32_t> encode(const std::string& input) const {
        std::vector<uint32_t> ids;
        if (input.empty()) return ids;

        auto encode_plain = [&](const std::string& text) {
            if (text.empty()) return;

            const std::vector<std::string> words =
                (pre_type_ == "smollm") ? smollm_pretokenize(text)
                                         : std::vector<std::string>{text};

            for (const auto& word : words) {
                const std::string mapped = bytes_to_unicode(word);
                auto symbols = split_utf8_codepoints(mapped);

                while (symbols.size() > 1) {
                    int best_rank = std::numeric_limits<int>::max();
                    std::size_t best = symbols.size();

                    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                        auto it = merge_rank_.find(pair_key(symbols[i], symbols[i + 1]));
                        if (it != merge_rank_.end() && it->second < best_rank) {
                            best_rank = it->second;
                            best = i;
                        }
                    }

                    if (best == symbols.size()) break;

                    symbols[best] += symbols[best + 1];
                    symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best + 1));
                }

                for (const auto& sym : symbols) {
                    auto it = token_to_id_.find(sym);
                    if (it != token_to_id_.end()) {
                        ids.push_back(it->second);
                        continue;
                    }

                    for (const auto& cp : split_utf8_codepoints(sym)) {
                        auto jt = token_to_id_.find(cp);
                        if (jt != token_to_id_.end()) ids.push_back(jt->second);
                    }
                }
            }
        };

        // Match vocabulary entries that look like special control tokens.
        // Prefer the longest match so a longer control token wins if prefixes
        // overlap. This is deliberately vocabulary-driven instead of hardcoding
        // only ChatML token names.
        std::vector<std::pair<std::string, uint32_t>> specials;
        specials.reserve(id_to_token_.size());
        for (uint32_t id = 0; id < id_to_token_.size(); ++id) {
            const std::string& tok = id_to_token_[id];
            if (tok.size() >= 4 && tok.rfind("<|", 0) == 0 &&
                tok.size() >= 4 && tok.compare(tok.size() - 2, 2, "|>") == 0) {
                specials.emplace_back(tok, id);
            }
        }
        std::sort(specials.begin(), specials.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        std::size_t cursor = 0;
        std::size_t plain_begin = 0;
        while (cursor < input.size()) {
            bool matched = false;
            for (const auto& sp : specials) {
                const std::string& tok = sp.first;
                if (cursor + tok.size() <= input.size() &&
                    input.compare(cursor, tok.size(), tok) == 0) {
                    encode_plain(input.substr(plain_begin, cursor - plain_begin));
                    ids.push_back(sp.second);
                    cursor += tok.size();
                    plain_begin = cursor;
                    matched = true;
                    break;
                }
            }
            if (!matched) ++cursor;
        }

        encode_plain(input.substr(plain_begin));
        return ids;
    }

    const std::string& token(uint32_t id) const {
        static const std::string empty;
        if (id >= id_to_token_.size()) return empty;
        return id_to_token_[id];
    }

    std::string decode(uint32_t id) const {
        const std::string& piece = token(id);
        if (piece.empty()) return {};
        return unicode_to_bytes(piece);
    }
};

// Render the common ChatML template used by SmolLM instruction-tuned GGUFs.
// We intentionally only do this when GGUF actually contains a chat template,
// so plain/base models keep their original text-completion behaviour.
static std::string make_chat_prompt(const GGUFReader& gguf, const std::string& user_text) {
    if (gguf.chat_template.empty()) return user_text;

    const std::string& t = gguf.chat_template;

    // Exact SmolLM2-135M-Instruct template from the model metadata:
    // {% for message in messages %}
    //   {% if loop.first and messages[0]['role'] != 'system' %}
    //     <|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n
    //   ... each message ... <|im_end|>\n
    // {% endfor %}
    // {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}
    if (t.find("<|im_start|>") != std::string::npos &&
        t.find("<|im_end|>") != std::string::npos) {
        return "<|im_start|>system\n"
               "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
               "<|im_end|>\n"
               "<|im_start|>user\n"
               + user_text +
               "<|im_end|>\n"
               "<|im_start|>assistant\n";
    }

    if (t.find("[INST]") != std::string::npos) {
        return "[INST] " + user_text + " [/INST]";
    }

    return user_text;
}


// ============================================================================
// 6. KV CACHE
// ============================================================================

// KVCache moved to cache/kv_cache.hpp.


// ============================================================================
// 7. TENSOR LOADING
// ============================================================================

static bool load_q8_tensor(const GGUFReader& gguf, const std::string& name,
                            BlockQ8_0* dst, uint64_t dim0, uint64_t dim1) {
    if (!dst || !gguf.validate_q8(name, dim0, dim1)) return false;

    uint64_t bytes = 0;
    if (!GGUFReader::q8_byte_size(dim0, dim1, bytes)) return false;

    return gguf.read_tensor(name, dst, static_cast<std::size_t>(bytes));
}

static bool load_f32_tensor(const GGUFReader& gguf, const std::string& name,
                             float* dst, uint64_t n) {
    if (!dst || !gguf.validate_f32(name, n)) return false;

    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) return false;

    return gguf.read_tensor(name, dst, static_cast<std::size_t>(n * sizeof(float)));
}

static bool load_embedding_row(const BlockQ8_0* emb, uint32_t token_id, int hidden, float* out) {
    if (!emb || !out || hidden <= 0 || (hidden % 32) != 0) return false;

    const std::size_t blocks_per_row = static_cast<std::size_t>(hidden / 32);
    const BlockQ8_0* row = emb + static_cast<std::size_t>(token_id) * blocks_per_row;

    for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const float s = fp16_to_fp32(row[b].scale);
        for (int i = 0; i < 32; ++i) {
            out[b * 32 + i] = static_cast<float>(row[b].qs[i]) * s;
        }
    }

    return true;
}


// ============================================================================
// 8. TRANSFORMER FORWARD
// ============================================================================

static bool forward_token(
    const Layer* layers, int n_layers, int hidden, int hidden_ff,
    int n_heads, int n_kv_heads, int head_dim, int kv_dim,
    int max_seq, int pos, int rope_dim, float rope_theta, float rms_eps,
    const RoPECache& rope_cache,

    float* x, float* norm_x, float* q, float* k, float* v,
    float* attn_out, float* gate, float* up, float* logits,

    KVCache& kv_cache, float* att_scores,

    const BlockQ8_0* lm_head, int vocab,
    const float* output_norm, bool debug_inference) {

    if (!layers || !x || !norm_x || !q || !k || !v || !attn_out || !gate ||
        !up || !logits || !att_scores || !lm_head || !output_norm) {
        return false;
    }

    if (pos < 0 || pos >= max_seq || n_heads <= 0 || n_kv_heads <= 0 ||
        n_heads % n_kv_heads != 0) {
        return false;
    }

    const int group = n_heads / n_kv_heads;

    for (int l = 0; l < n_layers; ++l) {

        rmsnorm(norm_x, x, layers[l].attn_norm, hidden, rms_eps);

        matmul_q8_0(q, norm_x, layers[l].q, hidden, hidden);
        matmul_q8_0(k, norm_x, layers[l].k, kv_dim, hidden);
        matmul_q8_0(v, norm_x, layers[l].v, kv_dim, hidden);

        rope_cache.apply(q, k, pos, n_heads, n_kv_heads, head_dim);

        if (debug_inference) {
            std::cerr << "[DEBUG][ROPE] pos=" << pos << " theta=" << rope_theta
                      << " q0=" << q[0] << " q1=" << q[1]
                      << " k0=" << k[0] << " k1=" << k[1] << "\n";
        }

        float* kcache = kv_cache.key(l, pos);
        float* vcache = kv_cache.value(l, pos);

        std::memcpy(kcache, k, static_cast<std::size_t>(kv_dim) * sizeof(float));
        std::memcpy(vcache, v, static_cast<std::size_t>(kv_dim) * sizeof(float));

        if (debug_inference) {
            std::cerr << "[DEBUG][KV-WRITE] layer=" << l << " pos=" << pos
                      << " k0=" << kcache[0] << " v0=" << vcache[0] << "\n";
        }

        std::fill(attn_out, attn_out + hidden, 0.0f);

        for (int h = 0; h < n_heads; ++h) {
            const int kv_h = h / group;
            float* scores = att_scores + h * max_seq;

            for (int t = 0; t <= pos; ++t) {
                const float* kp = kv_cache.key(l, t) + kv_h * head_dim;

                if (debug_inference && l < 2 && pos < 2 && h < 2 && t < 2) {
                    std::cerr << "[DEBUG][KV-READ] layer=" << l << " pos=" << pos
                              << " t=" << t << " head=" << h << " kv_h=" << kv_h
                              << " k0=" << kp[0] << " k1=" << kp[1] << "\n";
                }

                float score = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    score += q[h * head_dim + i] * kp[i];
                }

                scores[t] = score / std::sqrt(static_cast<float>(head_dim));
            }

            softmax(scores, pos + 1);

            float* out_h = attn_out + h * head_dim;

            for (int t = 0; t <= pos; ++t) {
                const float* vp = kv_cache.value(l, t) + kv_h * head_dim;

                if (debug_inference && l < 2 && pos < 2 && h < 2 && t < 2) {
                    std::cerr << "[DEBUG][KV-READ-V] layer=" << l << " pos=" << pos
                              << " t=" << t << " head=" << h << " kv_h=" << kv_h
                              << " v0=" << vp[0] << " v1=" << vp[1] << "\n";
                }

                const float p = scores[t];
                for (int i = 0; i < head_dim; ++i) {
                    out_h[i] += p * vp[i];
                }
            }
        }

        matmul_q8_0(norm_x, attn_out, layers[l].out, hidden, hidden);

        for (int i = 0; i < hidden; ++i) x[i] += norm_x[i];

        rmsnorm(norm_x, x, layers[l].ffn_norm, hidden, rms_eps);

        matmul_q8_0(gate, norm_x, layers[l].gate, hidden_ff, hidden);
        matmul_q8_0(up, norm_x, layers[l].up, hidden_ff, hidden);

        for (int i = 0; i < hidden_ff; ++i) {
            gate[i] = silu_scalar(gate[i]) * up[i];
        }

        matmul_q8_0(norm_x, gate, layers[l].down, hidden, hidden_ff);

        for (int i = 0; i < hidden; ++i) x[i] += norm_x[i];

        if (debug_inference) {
            std::string label = "layer " + std::to_string(l) + " output";
            print_stats(label.c_str(), x, hidden);
        }
    }

    rmsnorm(norm_x, x, output_norm, hidden, rms_eps);

    matmul_q8_0(logits, norm_x, lm_head, vocab, hidden);

    if (debug_inference) {
        uint64_t raw_hash = 1469598103934665603ULL;
        int max_id = 0;
        float max_logit = -std::numeric_limits<float>::infinity();

        for (int i = 0; i < vocab; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &logits[i], sizeof(bits));

            for (int byte = 0; byte < 4; ++byte) {
                raw_hash ^= static_cast<uint8_t>(bits >> (byte * 8));
                raw_hash *= 1099511628211ULL;
            }

            if (std::isfinite(logits[i]) && logits[i] > max_logit) {
                max_logit = logits[i];
                max_id = i;
            }
        }

        std::cerr << std::setprecision(9)
            << "[DEBUG][RAW-LOGITS] pos=" << pos
            << " hash=0x" << std::hex << raw_hash << std::dec
            << " max_id=" << max_id << " max_logit=" << max_logit << " first=";

        const int first_count = std::min(vocab, 4);
        for (int i = 0; i < first_count; ++i) {
            std::cerr << (i == 0 ? "" : ",") << logits[i];
        }
        std::cerr << "\n";

        print_stats("final norm", norm_x, hidden);
        print_stats("logits", logits, vocab);
    }

    return true;
}


// ============================================================================
// 9. SAMPLER
// ============================================================================

static bool would_repeat_ngram(
    const std::vector<uint32_t>& history,
    uint32_t candidate,
    int n,
    int repeat_last_n)
{
    if (n <= 1 || history.size() + 1 < static_cast<std::size_t>(n)) {
        return false;
    }

    const std::size_t start =
        history.size() > static_cast<std::size_t>(repeat_last_n)
            ? history.size() - static_cast<std::size_t>(repeat_last_n)
            : 0;

    std::vector<uint32_t> test;
    test.reserve(static_cast<std::size_t>(n));

    for (std::size_t i = history.size() - static_cast<std::size_t>(n - 1);
         i < history.size(); ++i) {
        test.push_back(history[i]);
    }

    test.push_back(candidate);

    for (std::size_t i = start;
         i + static_cast<std::size_t>(n) <= history.size();
         ++i) {

        bool match = true;

        for (int j = 0; j < n; ++j) {
            if (history[i + static_cast<std::size_t>(j)] !=
                test[static_cast<std::size_t>(j)]) {
                match = false;
                break;
            }
        }

        if (match) {
            return true;
        }
    }

    return false;
}

static uint32_t sample_greedy(const float* logits, int n,
                              const std::vector<uint32_t>& history,
                              const std::vector<uint32_t>& banned,
                              int repeat_last_n) {
    float best = -std::numeric_limits<float>::infinity();
    uint32_t id = 0;

    for (int i = 0; i < n; ++i) {
        bool skip = false;
        for (uint32_t b : banned) {
            if (b == static_cast<uint32_t>(i)) { skip = true; break; }
        }
        if (skip) continue;

        // Block repeated trigrams in the recent generation history.
        if (would_repeat_ngram(history, static_cast<uint32_t>(i), 3, repeat_last_n)) {
            continue;
        }

        const float v = logits[i];
        if (std::isfinite(v) && v > best) {
            best = v;
            id = static_cast<uint32_t>(i);
        }
    }

    // If blocking removed every candidate, fall back to normal greedy selection.
    if (best == -std::numeric_limits<float>::infinity()) {
        for (int i = 0; i < n; ++i) {
            bool skip = false;
            for (uint32_t b : banned) {
                if (b == static_cast<uint32_t>(i)) { skip = true; break; }
            }
            if (skip) continue;
            const float v = logits[i];
            if (std::isfinite(v) && v > best) {
                best = v;
                id = static_cast<uint32_t>(i);
            }
        }
    }
    return id;
}

struct SamplerConfig {
    // Deterministic-by-default: correctness comes before sampling noise.
    // Use --temperature 0.8 (or similar) when you want stochastic generation.
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float repeat_penalty = 1.12f;
    int repeat_last_n = 64;
    uint64_t seed = 0;
};


class Sampler {
    std::mt19937 rng_;
    SamplerConfig cfg_;

public:
    explicit Sampler(const SamplerConfig& cfg)
        : rng_(cfg.seed != 0
                   ? static_cast<std::mt19937::result_type>(cfg.seed)
                   : static_cast<std::mt19937::result_type>(std::random_device{}())),
          cfg_(cfg) {}

    void reset() {
        rng_.seed(cfg_.seed != 0
                       ? static_cast<std::mt19937::result_type>(cfg_.seed)
                       : static_cast<std::mt19937::result_type>(std::random_device{}()));
    }

    const SamplerConfig& config() const { return cfg_; }

    uint32_t sample(const float* logits, int n, const std::vector<uint32_t>& history,
                     const std::vector<uint32_t>& banned) {
        if (!logits || n <= 0) return 0;

        // Greedy decoding is the default correctness/benchmark path.
        // Do not copy the entire vocabulary just to mask a few banned IDs.
        if (cfg_.temperature <= 0.0f) {
            return sample_greedy(logits, n, history, banned, cfg_.repeat_last_n);
        }

        std::vector<float> work(logits, logits + n);

        if (cfg_.repeat_penalty != 1.0f && cfg_.repeat_penalty > 0.0f && !history.empty()) {
            const int start = std::max(0, static_cast<int>(history.size()) -
                                              std::max(0, cfg_.repeat_last_n));

            for (int i = start; i < static_cast<int>(history.size()); ++i) {
                const uint32_t tok = history[static_cast<std::size_t>(i)];
                if (tok >= static_cast<uint32_t>(n)) continue;

                float& l = work[tok];
                l = (l > 0.0f) ? l / cfg_.repeat_penalty : l * cfg_.repeat_penalty;
            }
        }

        for (int i = 0; i < n; ++i) {
            if (would_repeat_ngram(history, static_cast<uint32_t>(i), 3, cfg_.repeat_last_n)) {
                work[i] = -std::numeric_limits<float>::infinity();
            }
        }

        for (uint32_t b : banned) {
            if (b < static_cast<uint32_t>(n)) {
                work[b] = -std::numeric_limits<float>::infinity();
            }
        }

        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(static_cast<std::size_t>(n));

        for (int i = 0; i < n; ++i) {
            const float v = work[i];
            if (!std::isfinite(v)) continue;
            cand.emplace_back(v / cfg_.temperature, static_cast<uint32_t>(i));
        }

        if (cand.empty()) return 0;

        const std::size_t k = cfg_.top_k > 0
            ? std::min(static_cast<std::size_t>(cfg_.top_k), cand.size())
            : cand.size();

        std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(k),
                           cand.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });

        cand.resize(k);

        const float mx = cand.front().first;
        double sum = 0.0;
        std::vector<double> probs(cand.size());

        for (std::size_t i = 0; i < cand.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(cand[i].first - mx));
            sum += probs[i];
        }

        if (sum <= 0.0 || !std::isfinite(sum)) {
            return cand.front().second;
        }

        for (auto& p : probs) p /= sum;

        std::size_t cutoff = probs.size();

        if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
            double cumulative = 0.0;
            for (std::size_t i = 0; i < probs.size(); ++i) {
                cumulative += probs[i];
                if (cumulative >= static_cast<double>(cfg_.top_p)) {
                    cutoff = i + 1;
                    break;
                }
            }
        }

        cutoff = std::max<std::size_t>(1, cutoff);

        double renorm = 0.0;
        for (std::size_t i = 0; i < cutoff; ++i) renorm += probs[i];

        std::uniform_real_distribution<double> dist(0.0, renorm);
        const double r = dist(rng_);

        double acc = 0.0;
        for (std::size_t i = 0; i < cutoff; ++i) {
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }

        return cand[cutoff - 1].second;
    }
};


// ============================================================================
// 10. CLI
// ============================================================================

struct CliArgs {
    std::string model_path = "model.gguf";
    std::string prompt;
    bool has_prompt = false;
    int max_tokens = 0;
    int ctx_override = 0;
    SamplerConfig sampler;
    bool inspect_only = false;
    bool benchmark = false;
    bool debug_inference = false;
    bool dump_tokens = false;
};

static void print_usage(const char* argv0) {
    std::cout
        << "Kullanim: " << argv0 << " [model.gguf] [secenekler]\n\n"
        << "  --prompt \"metin\"       Tek seferlik uretim\n"
        << "  --max-tokens N          Maksimum yeni token (0=otomatik)\n"
        << "  --ctx N                 Context penceresi\n"
        << "  --temperature F         Sampling sicakligi\n"
        << "  --top-k N               Top-K\n"
        << "  --top-p F               Top-P\n"
        << "  --repeat-penalty F      Tekrar cezasi\n"
        << "  --seed N                RNG seed\n"
        << "  --inspect                Model bilgisini goster\n"
        << "  --benchmark              Prefill/decode hizini olc\n"
        << "  --debug-inference       Inference/token istatistiklerini goster\n"
        << "  --dump-tokens           Prompt token ID/piece listesini goster\n"
        << "  --help                   Yardim\n";
}

static bool parse_int(const char* text, int& out) {
    if (!text || *text == '\0') return false;
    char* end = nullptr;
    const long v = std::strtol(text, &end, 10);
    if (!end || *end != '\0' || v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

static bool parse_float(const char* text, float& out) {
    if (!text || *text == '\0') return false;
    char* end = nullptr;
    const float v = std::strtof(text, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static bool parse_u64(const char* text, uint64_t& out) {
    if (!text || *text == '\0') return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(text, &end, 10);
    if (!end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_args(int argc, char** argv, CliArgs& out) {
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];

        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "[HATA] " << flag << " icin deger eksik.\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--prompt") {
            const char* v = next("--prompt");
            if (!v) return false;
            out.prompt = v;
            out.has_prompt = true;
        } else if (a == "--max-tokens") {
            const char* v = next("--max-tokens");
            if (!v || !parse_int(v, out.max_tokens)) return false;
        } else if (a == "--ctx") {
            const char* v = next("--ctx");
            if (!v || !parse_int(v, out.ctx_override)) return false;
        } else if (a == "--temperature") {
            const char* v = next("--temperature");
            if (!v || !parse_float(v, out.sampler.temperature)) return false;
        } else if (a == "--top-k") {
            const char* v = next("--top-k");
            if (!v || !parse_int(v, out.sampler.top_k)) return false;
        } else if (a == "--top-p") {
            const char* v = next("--top-p");
            if (!v || !parse_float(v, out.sampler.top_p)) return false;
        } else if (a == "--repeat-penalty") {
            const char* v = next("--repeat-penalty");
            if (!v || !parse_float(v, out.sampler.repeat_penalty)) return false;
        } else if (a == "--seed") {
            const char* v = next("--seed");
            if (!v || !parse_u64(v, out.sampler.seed)) return false;
        } else if (a == "--inspect") {
            out.inspect_only = true;
        } else if (a == "--benchmark") {
            out.benchmark = true;
        } else if (a == "--debug-inference") {
            out.debug_inference = true;
        } else if (a == "--dump-tokens") {
            out.dump_tokens = true;
        } else if (!a.empty() && a[0] == '-') {
            std::cerr << "[UYARI] Bilinmeyen secenek: " << a << "\n";
        } else {
            positional.push_back(a);
        }
    }

    if (!positional.empty()) out.model_path = positional.front();

    if (out.max_tokens < 0 || out.ctx_override < 0 || out.sampler.top_k < 0 ||
        out.sampler.top_p < 0.0f || out.sampler.repeat_penalty <= 0.0f) {
        std::cerr << "[HATA] Gecersiz CLI degeri.\n";
        return false;
    }

    return true;
}


// ============================================================================
// 11. MAIN
// ============================================================================

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    CliArgs args;
    if (!parse_args(argc, argv, args)) return 1;

    std::cout
        << "===========================================================\n"
        << " SAYMTHEON EDGE-AI - GGUF Q8_0 / CPU\n"
        << "===========================================================\n";

    const std::string backend =
#if defined(__AVX2__) && defined(__FMA__)
        "AVX2 + FMA";
#elif defined(__AVX2__)
        "AVX2 (no FMA)";
#else
        "Scalar";
#endif

    std::cout << "[CPU] " << backend << "\n";

    const std::string& model_path = args.model_path;
    GGUFReader gguf;

    if (!gguf.load(model_path)) {
        std::cerr << "[HATA] GGUF okunamadi: " << model_path << "\n";
        return 1;
    }

    std::cout
        << "[GGUF] version=" << gguf.version << " vocab=" << gguf.vocab.size()
        << " tensors=" << gguf.tensors.size() << " rope_theta=" << gguf.rope_theta
        << " tokenizer_pre=" << (gguf.tokenizer_pre.empty() ? "unknown" : gguf.tokenizer_pre)
        << " add_bos=" << (gguf.add_bos_token ? "true" : "false")
        << " chat_template=" << (gguf.chat_template.empty() ? "none" : "present") << "\n";

    Tokenizer tokenizer(gguf);
    const int vocab = static_cast<int>(tokenizer.vocab_size());

    if (vocab <= 0) {
        std::cerr << "[HATA] Vocab bos.\n";
        return 1;
    }

    std::cout
        << "[TOKENIZER] model=" << (gguf.tokenizer_model.empty() ? "unknown" : gguf.tokenizer_model)
        << " vocab=" << tokenizer.vocab_size() << " merges=" << gguf.merges.size()
        << " pre=" << (gguf.tokenizer_pre.empty() ? "unknown" : gguf.tokenizer_pre)
        << " add_bos=" << (gguf.add_bos_token ? "true" : "false") << "\n";

    if (!gguf.merges.empty() && gguf.tokenizer_model != "gpt2") {
        std::cout << "[TOKENIZER] Byte-level BPE uygulamasi kullaniliyor.\n";
    }

    ModelConfig mcfg = model_config_from_gguf(gguf);
    mcfg.vocab_size = vocab;

    if (args.ctx_override > 0) {
        if (mcfg.ctx_train > 0 && args.ctx_override > mcfg.ctx_train) {
            std::cerr << "[UYARI] --ctx " << args.ctx_override
                       << " model training context " << mcfg.ctx_train
                       << " degerini asiyor.\n";
        }
        mcfg.max_seq = args.ctx_override;
    }

    mcfg.derive();

    if (!validate_model_config(mcfg, vocab)) return 1;

    const int N_LAYERS = mcfg.n_layers;
    const int HIDDEN = mcfg.hidden;
    const int FFN = mcfg.hidden_ff;
    const int HEADS = mcfg.n_heads;
    const int KV_HEADS = mcfg.n_kv_heads;
    const int HEAD_DIM = mcfg.head_dim;
    const int KV_DIM = mcfg.kv_dim;
    const int MAX_SEQ = mcfg.max_seq;

    RoPECache rope_cache;
    if (!rope_cache.init(MAX_SEQ, HEAD_DIM,
                         static_cast<int>(gguf.rope_dim > 0 ? gguf.rope_dim : HEAD_DIM),
                         gguf.rope_theta)) {
        std::cerr << "[HATA] RoPE cache olusturulamadi.\n";
        return 1;
    }

    const TensorInfo* output_weight = gguf.find("output.weight");
    bool tied_embeddings = false;

    if (output_weight) {
        if (output_weight->type != GGML_TYPE_Q8_0 || output_weight->n_dims != 2 ||
            output_weight->dims[0] != static_cast<uint64_t>(HIDDEN) ||
            output_weight->dims[1] != static_cast<uint64_t>(vocab)) {
            std::cerr << "[HATA] output.weight bulundu ancak beklenen Q8_0 ["
                       << HIDDEN << "," << vocab << "] shape'inde degil.\n";
            return 1;
        }
    } else {
        tied_embeddings = true;
    }

    print_model_config(mcfg, vocab, backend, tied_embeddings, gguf);

    if (args.inspect_only) return 0;

    if (!gguf.find("token_embd.weight") || !gguf.find("output_norm.weight")) {
        std::cerr << "[HATA] Gerekli embedding/output tensorleri yok.\n";
        return 1;
    }

    if (!gguf.validate_q8("token_embd.weight", HIDDEN, vocab)) {
        std::cerr << "[HATA] token_embd.weight uyumsuz.\n";
        return 1;
    }

    if (!gguf.validate_f32("output_norm.weight", HIDDEN)) {
        std::cerr << "[HATA] output_norm.weight uyumsuz.\n";
        return 1;
    }

    for (int l = 0; l < N_LAYERS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";

        if (!gguf.validate_f32(p + "attn_norm.weight", HIDDEN) ||
            !gguf.validate_q8(p + "attn_q.weight", HIDDEN, HIDDEN) ||
            !gguf.validate_q8(p + "attn_k.weight", HIDDEN, KV_DIM) ||
            !gguf.validate_q8(p + "attn_v.weight", HIDDEN, KV_DIM) ||
            !gguf.validate_q8(p + "attn_output.weight", HIDDEN, HIDDEN) ||
            !gguf.validate_f32(p + "ffn_norm.weight", HIDDEN) ||
            !gguf.validate_q8(p + "ffn_gate.weight", HIDDEN, FFN) ||
            !gguf.validate_q8(p + "ffn_up.weight", HIDDEN, FFN) ||
            !gguf.validate_q8(p + "ffn_down.weight", FFN, HIDDEN)) {
            std::cerr << "[HATA] Layer " << l << " tensor validation basarisiz.\n";
            return 1;
        }
    }

    uint64_t embedding_bytes_u64 = 0;
    if (!GGUFReader::q8_byte_size(HIDDEN, vocab, embedding_bytes_u64)) {
        std::cerr << "[HATA] Embedding memory hesaplanamadi.\n";
        return 1;
    }

    std::size_t weight_bytes = static_cast<std::size_t>(embedding_bytes_u64);

    auto add_bytes = [&](uint64_t bytes) -> bool {
        if (bytes > std::numeric_limits<std::size_t>::max() - weight_bytes) return false;
        weight_bytes += static_cast<std::size_t>(bytes);
        return true;
    };

    const uint64_t norm_layer_bytes = 2ull * HIDDEN * sizeof(float);
    const uint64_t q_out_bytes = 2ull * (static_cast<uint64_t>(HIDDEN) / 32ull) * HIDDEN * sizeof(BlockQ8_0);
    const uint64_t kv_bytes = 2ull * (static_cast<uint64_t>(HIDDEN) / 32ull) * KV_DIM * sizeof(BlockQ8_0);
    const uint64_t ffn_up_gate_bytes = 2ull * (static_cast<uint64_t>(HIDDEN) / 32ull) * FFN * sizeof(BlockQ8_0);
    const uint64_t down_bytes = (static_cast<uint64_t>(FFN) / 32ull) * HIDDEN * sizeof(BlockQ8_0);

    const uint64_t per_layer_bytes =
        norm_layer_bytes + q_out_bytes + kv_bytes + ffn_up_gate_bytes + down_bytes;

    if (per_layer_bytes > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(N_LAYERS)) {
        std::cerr << "[HATA] Weight memory overflow.\n";
        return 1;
    }

    if (!add_bytes(per_layer_bytes * static_cast<uint64_t>(N_LAYERS))) {
        std::cerr << "[HATA] Weight memory overflow.\n";
        return 1;
    }

    if (!add_bytes(static_cast<uint64_t>(HIDDEN) * sizeof(float))) return 1;

    if (!tied_embeddings) {
        uint64_t lm_head_bytes = 0;
        if (!GGUFReader::q8_byte_size(HIDDEN, vocab, lm_head_bytes)) {
            std::cerr << "[HATA] LM head memory hesaplanamadi.\n";
            return 1;
        }
        if (!add_bytes(lm_head_bytes)) {
            std::cerr << "[HATA] LM head memory overflow.\n";
            return 1;
        }
    }

    const std::size_t kv_cache_elements =
        static_cast<std::size_t>(N_LAYERS) * MAX_SEQ * KV_DIM;

    const std::size_t kv_cache_bytes = 2ull * kv_cache_elements * sizeof(float);

    const std::size_t scratch_bytes =
        static_cast<std::size_t>(HEADS) * MAX_SEQ * sizeof(float) +
        static_cast<std::size_t>(8) * (static_cast<std::size_t>(HIDDEN) + static_cast<std::size_t>(FFN)) * sizeof(float) +
        static_cast<std::size_t>(vocab) * sizeof(float);

    if (weight_bytes > std::numeric_limits<std::size_t>::max() - kv_cache_bytes ||
        weight_bytes + kv_cache_bytes > std::numeric_limits<std::size_t>::max() - scratch_bytes) {
        std::cerr << "[HATA] Toplam arena boyutu overflow.\n";
        return 1;
    }

    const std::size_t raw_bytes = weight_bytes + kv_cache_bytes + scratch_bytes;

    if (raw_bytes > std::numeric_limits<std::size_t>::max() / 115ull * 100ull) {
        std::cerr << "[HATA] Arena boyutu overflow.\n";
        return 1;
    }

    std::size_t arena_bytes = (raw_bytes * 115ull) / 100ull;

    constexpr std::size_t MB = 1024ull * 1024ull;
    arena_bytes = ((arena_bytes / MB) + 1) * MB;

    std::cout
        << "[MEMORY] tahmini gereksinim: " << arena_bytes / (1024.0 * 1024.0) << " MB\n"
        << "         weights=" << weight_bytes / (1024.0 * 1024.0) << " MB\n"
        << "         kv_cache=" << kv_cache_bytes / (1024.0 * 1024.0) << " MB\n"
        << "         scratch=" << scratch_bytes / (1024.0 * 1024.0) << " MB\n";

    Arena arena(arena_bytes);

    const std::size_t emb_blocks = (static_cast<std::size_t>(HIDDEN) / 32) * vocab;
    BlockQ8_0* embedding = arena.alloc_array<BlockQ8_0>(emb_blocks);

    if (!embedding || !gguf.read_tensor("token_embd.weight", embedding, emb_blocks * sizeof(BlockQ8_0))) {
        std::cerr << "[HATA] token_embd.weight okunamadi.\n";
        return 1;
    }

    std::vector<Layer> layers(N_LAYERS);

    const std::size_t q_blocks = (static_cast<std::size_t>(HIDDEN) / 32) * HIDDEN;
    const std::size_t kv_blocks = (static_cast<std::size_t>(HIDDEN) / 32) * KV_DIM;
    const std::size_t ffn_gate_blocks = (static_cast<std::size_t>(HIDDEN) / 32) * FFN;
    const std::size_t ffn_down_blocks = (static_cast<std::size_t>(FFN) / 32) * HIDDEN;

    for (int l = 0; l < N_LAYERS; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";

        layers[l].attn_norm = arena.alloc_array<float>(HIDDEN);
        layers[l].q = arena.alloc_array<BlockQ8_0>(q_blocks);
        layers[l].k = arena.alloc_array<BlockQ8_0>(kv_blocks);
        layers[l].v = arena.alloc_array<BlockQ8_0>(kv_blocks);
        layers[l].out = arena.alloc_array<BlockQ8_0>(q_blocks);

        layers[l].ffn_norm = arena.alloc_array<float>(HIDDEN);
        layers[l].gate = arena.alloc_array<BlockQ8_0>(ffn_gate_blocks);
        layers[l].up = arena.alloc_array<BlockQ8_0>(ffn_gate_blocks);
        layers[l].down = arena.alloc_array<BlockQ8_0>(ffn_down_blocks);

        if (!layers[l].attn_norm || !layers[l].q || !layers[l].k || !layers[l].v ||
            !layers[l].out || !layers[l].ffn_norm || !layers[l].gate || !layers[l].up ||
            !layers[l].down) {
            std::cerr << "[HATA] Arena yetersiz, layer " << l << ".\n";
            return 1;
        }

        if (!load_f32_tensor(gguf, p + "attn_norm.weight", layers[l].attn_norm, HIDDEN) ||
            !load_q8_tensor(gguf, p + "attn_q.weight", layers[l].q, HIDDEN, HIDDEN) ||
            !load_q8_tensor(gguf, p + "attn_k.weight", layers[l].k, HIDDEN, KV_DIM) ||
            !load_q8_tensor(gguf, p + "attn_v.weight", layers[l].v, HIDDEN, KV_DIM) ||
            !load_q8_tensor(gguf, p + "attn_output.weight", layers[l].out, HIDDEN, HIDDEN) ||
            !load_f32_tensor(gguf, p + "ffn_norm.weight", layers[l].ffn_norm, HIDDEN) ||
            !load_q8_tensor(gguf, p + "ffn_gate.weight", layers[l].gate, HIDDEN, FFN) ||
            !load_q8_tensor(gguf, p + "ffn_up.weight", layers[l].up, HIDDEN, FFN) ||
            !load_q8_tensor(gguf, p + "ffn_down.weight", layers[l].down, FFN, HIDDEN)) {
            std::cerr << "[HATA] Layer " << l << " verisi okunamadi.\n";
            return 1;
        }
    }

    float* output_norm = arena.alloc_array<float>(HIDDEN);

    if (!output_norm || !load_f32_tensor(gguf, "output_norm.weight", output_norm, HIDDEN)) {
        std::cerr << "[HATA] output_norm okunamadi.\n";
        return 1;
    }

    BlockQ8_0* lm_head = nullptr;

    if (tied_embeddings) {
        lm_head = embedding;
        std::cout << "[LM HEAD] token_embd.weight paylasiliyor (tied embeddings).\n";
    } else {
        const std::size_t lm_head_blocks = (static_cast<std::size_t>(HIDDEN) / 32) * vocab;
        lm_head = arena.alloc_array<BlockQ8_0>(lm_head_blocks);

        if (!lm_head || !load_q8_tensor(gguf, "output.weight", lm_head, HIDDEN, vocab)) {
            std::cerr << "[HATA] output.weight okunamadi.\n";
            return 1;
        }

        std::cout << "[LM HEAD] output.weight yuklendi.\n";
    }

    float* x = arena.alloc_array<float>(HIDDEN);
    float* norm = arena.alloc_array<float>(HIDDEN);
    float* q = arena.alloc_array<float>(HIDDEN);
    float* k = arena.alloc_array<float>(KV_DIM);
    float* v = arena.alloc_array<float>(KV_DIM);
    float* attn = arena.alloc_array<float>(HIDDEN);
    float* gate = arena.alloc_array<float>(FFN);
    float* up = arena.alloc_array<float>(FFN);
    float* logits = arena.alloc_array<float>(vocab);

    float* key_storage = arena.alloc_array<float>(kv_cache_elements);
    float* value_storage = arena.alloc_array<float>(kv_cache_elements);

    float* scores = arena.alloc_array<float>(static_cast<std::size_t>(HEADS) * MAX_SEQ);

    KVCache kv_cache(key_storage, value_storage, N_LAYERS, MAX_SEQ, KV_DIM);

    if (!x || !norm || !q || !k || !v || !attn || !gate || !up || !logits ||
        !kv_cache.valid() || !scores) {
        std::cerr << "[HATA] Runtime arena allocation basarisiz.\n";
        return 1;
    }

    std::cout
        << "[SISTEM] Model dogrulandi ve yuklendi.\n"
        << "[SISTEM] Arena=" << arena.used() / (1024.0 * 1024.0) << " MB / "
        << arena.capacity() / (1024.0 * 1024.0) << " MB\n";

    const uint32_t bos =
        gguf.bos_id < static_cast<uint32_t>(vocab) ? gguf.bos_id : std::numeric_limits<uint32_t>::max();

    const uint32_t eos =
        gguf.eos_id < static_cast<uint32_t>(vocab) ? gguf.eos_id : std::numeric_limits<uint32_t>::max();

    Sampler sampler(args.sampler);
    const auto& sc = sampler.config();

    std::cout
        << "[SAMPLER] temperature=" << sc.temperature << " top_k=" << sc.top_k
        << " top_p=" << sc.top_p << " repeat_penalty=" << sc.repeat_penalty
        << " seed=" << sc.seed << "\n";

    // Adaptive generation policy:
    // Short prompts use a smaller decode budget; heavier prompts get more room.
    // Explicit --max-tokens always overrides this policy.
    auto choose_generation_budget = [](int prompt_tokens, int max_seq) -> int {
        if (prompt_tokens <= 0 || max_seq <= prompt_tokens) return 0;

        int budget = 32;
        if (prompt_tokens > 512) {
            budget = 128;
        } else if (prompt_tokens > 256) {
            budget = 96;
        } else if (prompt_tokens > 64) {
            budget = 64;
        }

        return std::min(budget, max_seq - prompt_tokens);
    };

    auto generate = [&](const std::string& input, int max_new_tokens) {
        sampler.reset();

        GenerationContext gen_ctx;
        gen_ctx.reset();

        if (args.debug_inference) {
            std::cerr << "[DEBUG][GEN-BEGIN] input_len=" << input.size()
                      << " max_new_tokens=" << max_new_tokens << "\n";
        }

        const std::string model_input = make_chat_prompt(gguf, input);

        if (args.debug_inference && model_input != input) {
            std::cerr << "[DEBUG][CHAT] GGUF chat template algilandi; ChatML promptu kullaniliyor.\n";
        }

        auto prompt = tokenizer.encode(model_input);

        if (args.debug_inference || args.dump_tokens) {
            std::cerr << "[TOKENIZER] prompt_tokens=" << prompt.size() << "\n";
            for (std::size_t i = 0; i < prompt.size(); ++i) {
                const uint32_t id = prompt[i];
                std::cerr << "  [" << i << "] id=" << id
                          << " piece=" << std::quoted(tokenizer.token(id))
                          << " decoded=" << std::quoted(tokenizer.decode(id)) << "\n";
            }
        }

        if (prompt.empty()) {
            std::cerr << "[HATA] Input tokenizer tarafinda bos token dizisine donustu.\n";
            return;
        }

        if (args.debug_inference) {
            std::cerr << "[DEBUG] prompt_tokens=" << prompt.size() << " ids=";
            const std::size_t limit = std::min<std::size_t>(prompt.size(), 32);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i) std::cerr << ',';
                std::cerr << prompt[i];
            }
            if (prompt.size() > limit) std::cerr << ",...";
            std::cerr << "\n";
        }

        std::vector<uint32_t> sequence;

        // Chat templates such as SmolLM2 already begin with the BOS token
        // (<|im_start|>). Never prepend the same token a second time.
        const bool use_bos = gguf.add_bos_token &&
                             bos != std::numeric_limits<uint32_t>::max() &&
                             (prompt.empty() || prompt.front() != bos);

        sequence.reserve(prompt.size() + (use_bos ? 1 : 0));

        if (use_bos) sequence.push_back(bos);

        sequence.insert(sequence.end(), prompt.begin(), prompt.end());

        if (sequence.empty()) {
            std::cerr << "[HATA] Sequence bos.\n";
            return;
        }

        if (static_cast<int>(sequence.size()) > MAX_SEQ) {
            sequence.resize(static_cast<std::size_t>(MAX_SEQ));
            std::cerr << "[UYARI] Prompt " << MAX_SEQ << " token'a kirpildi.\n";
        }

        kv_cache.reset();

        std::fill(x, x + HIDDEN, 0.0f);
        std::fill(logits, logits + vocab, 0.0f);

        gen_ctx.prompt_tokens = static_cast<int>(sequence.size());

        std::cout << "EDGE-AI > " << std::flush;

        bool prefill_ok = true;
        const auto prefill_begin = std::chrono::steady_clock::now();

        for (int pos = 0; pos < static_cast<int>(sequence.size()); ++pos) {
            const uint32_t tok = sequence[static_cast<std::size_t>(pos)];

            if (tok >= static_cast<uint32_t>(vocab)) {
                std::cerr << "\n[HATA] Gecersiz token id=" << tok << "\n";
                prefill_ok = false;
                break;
            }

            if (!load_embedding_row(embedding, tok, HIDDEN, x)) {
                std::cerr << "\n[HATA] Embedding token=" << tok << " okunamadi.\n";
                prefill_ok = false;
                break;
            }

            if (args.debug_inference && pos < 3) {
                std::string label = "embedding pos " + std::to_string(pos);
                print_stats(label.c_str(), x, HIDDEN);
            }

            if (!forward_token(layers.data(), N_LAYERS, HIDDEN, FFN, HEADS, KV_HEADS,
                                HEAD_DIM, KV_DIM, MAX_SEQ, pos,
                                static_cast<int>(gguf.rope_dim > 0 ? gguf.rope_dim : HEAD_DIM),
                                gguf.rope_theta, gguf.rms_norm_eps, rope_cache,
                                x, norm, q, k, v, attn, gate, up, logits,
                                kv_cache, scores, lm_head, vocab, output_norm,
                                args.debug_inference)) {
                std::cerr << "\n[HATA] Prefill forward basarisiz, pos=" << pos << "\n";
                prefill_ok = false;
                break;
            }

            gen_ctx.position = pos;
            gen_ctx.history.push_back(tok);
        }

        if (args.debug_inference) {
            std::cerr << "[DEBUG][GEN-FIRST] prefill_ok=" << (prefill_ok ? "true" : "false")
                      << " prompt_tokens=" << sequence.size() << "\n";
        }

        const auto prefill_end = std::chrono::steady_clock::now();
        const double prefill_ms =
            std::chrono::duration<double, std::milli>(prefill_end - prefill_begin).count();

        if (!prefill_ok) {
            if (args.benchmark) {
                std::cerr << "[BENCH] prefill failed after " << prefill_ms << " ms\n";
            }
            std::cout << "\n";
            return;
        }

        const int prompt_tokens = static_cast<int>(sequence.size());

        // max_new_tokens == 0 means automatic adaptive generation.
        // Any positive value is an explicit user override.
        const int requested_new =
            max_new_tokens > 0
                ? max_new_tokens
                : choose_generation_budget(prompt_tokens, MAX_SEQ);

        if (max_new_tokens <= 0) {
            std::cerr << "[GEN-POLICY] prompt=" << prompt_tokens
                      << " -> budget=" << requested_new << " new tokens";
            if (prompt_tokens > 512) {
                std::cerr << " (heavy)";
            } else if (prompt_tokens > 256) {
                std::cerr << " (large)";
            } else if (prompt_tokens > 64) {
                std::cerr << " (medium)";
            } else {
                std::cerr << " (short)";
            }
            std::cerr << "\n";
        }

        // Generation is allowed to extend beyond the initial 32/64/128
        // budget when the model has not emitted EOS yet. This prevents
        // otherwise valid answers from being cut off mid-sentence.
        int generation_limit = std::min(
            MAX_SEQ,
            prompt_tokens + requested_new
        );

        if (generation_limit <= prompt_tokens) {
            std::cout << "\n";
            return;
        }

        const auto decode_begin = std::chrono::steady_clock::now();

        for (int pos = prompt_tokens; pos < MAX_SEQ; ++pos) {
            // Initial adaptive budget is a soft boundary.
            // If EOS has not arrived, extend in 32-token chunks.
            if (pos >= generation_limit) {
                const int extension = 32;
                const int next_limit = std::min(MAX_SEQ, generation_limit + extension);

                if (next_limit == generation_limit) {
                    break;
                }

                generation_limit = next_limit;

                if (args.debug_inference) {
                    std::cerr << "[GEN-POLICY] extending generation -> "
                              << (generation_limit - prompt_tokens)
                              << " new tokens\n";
                }
            }
            std::vector<uint32_t> banned;

            if (bos != std::numeric_limits<uint32_t>::max()) {
                banned.push_back(bos);
            }

            if (args.debug_inference) {
                std::vector<std::pair<float, uint32_t>> debug_top;
                debug_top.reserve(static_cast<std::size_t>(vocab));

                for (int i = 0; i < vocab; ++i) {
                    if (std::isfinite(logits[i])) {
                        debug_top.emplace_back(logits[i], static_cast<uint32_t>(i));
                    }
                }

                std::partial_sort(
                    debug_top.begin(),
                    debug_top.begin() + std::min<std::size_t>(10, debug_top.size()),
                    debug_top.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });

                std::cerr << "[DEBUG][TOP-LOGITS] pos=" << pos << "\n";

                for (std::size_t i = 0; i < std::min<std::size_t>(10, debug_top.size()); ++i) {
                    const uint32_t id = debug_top[i].second;
                    std::cerr << "  #" << i << " id=" << id << " logit=" << debug_top[i].first
                              << " token=\"" << tokenizer.token(id) << "\"\n";
                }

                if (eos != std::numeric_limits<uint32_t>::max()) {
                    std::cerr << "[DEBUG][DETERMINISM] pos=" << pos << " eos=" << eos
                              << " eos_logit=" << logits[eos] << "\n";
                }
            }

            const float raw_probe0 = vocab > 0 ? logits[0] : 0.0f;
            const float raw_probe_eos = (eos < static_cast<uint32_t>(vocab)) ? logits[eos] : 0.0f;

            const uint32_t next = sampler.sample(logits, vocab, gen_ctx.history, banned);

            if (args.debug_inference) {
                const bool raw_unchanged =
                    (vocab == 0 || logits[0] == raw_probe0) &&
                    (eos >= static_cast<uint32_t>(vocab) || logits[eos] == raw_probe_eos);
                std::cerr << "[DEBUG][SAMPLER-RAW-INVARIANT] "
                          << (raw_unchanged ? "PASS" : "FAIL") << "\n";
                std::cerr << "[DEBUG][SAMPLER-RESULT] pos=" << pos << " next=" << next
                          << " token=\"" << tokenizer.token(next) << "\"\n";
            }

            if (eos != std::numeric_limits<uint32_t>::max() && next == eos) {
                gen_ctx.finished = true;
                break;
            }

            // Decode the vocabulary token from byte-level BPE representation
            // to real UTF-8 before printing. Do not print tokenizer.token()
            // directly: tokens may contain GPT-2/SmolLM byte-unicode markers
            // such as Ġ/Ċ and encoded non-ASCII bytes.
            const std::string piece = tokenizer.decode(next);
            std::cout << piece << std::flush;

            gen_ctx.history.push_back(next);
            ++gen_ctx.generated_tokens;

            const int next_pos = pos;

            if (!load_embedding_row(embedding, next, HIDDEN, x)) {
                std::cerr << "\n[HATA] Decode embedding okunamadi, token=" << next << "\n";
                gen_ctx.finished = true;
                break;
            }

            if (args.debug_inference && next_pos < 3) {
                std::string label = "embedding pos " + std::to_string(next_pos);
                print_stats(label.c_str(), x, HIDDEN);
            }

            // The sampled token occupies next_pos. Its forward pass produces
            // the logits used by the following sampling step.
            if (!forward_token(layers.data(), N_LAYERS, HIDDEN, FFN, HEADS, KV_HEADS,
                                HEAD_DIM, KV_DIM, MAX_SEQ, next_pos,
                                static_cast<int>(gguf.rope_dim > 0 ? gguf.rope_dim : HEAD_DIM),
                                gguf.rope_theta, gguf.rms_norm_eps, rope_cache,
                                x, norm, q, k, v, attn, gate, up, logits,
                                kv_cache, scores, lm_head, vocab, output_norm,
                                args.debug_inference)) {
                std::cerr << "\n[HATA] Decode forward basarisiz, pos=" << next_pos << "\n";
                gen_ctx.finished = true;
                break;
            }

            gen_ctx.position = next_pos;
        }

        const auto decode_end = std::chrono::steady_clock::now();
        const double decode_ms =
            std::chrono::duration<double, std::milli>(decode_end - decode_begin).count();

        if (args.debug_inference) {
            std::cerr << "[DEBUG][GEN-END] generated_tokens=" << gen_ctx.generated_tokens
                      << " finished=" << (gen_ctx.finished ? "true" : "false")
                      << " position=" << gen_ctx.position << "\n";
        }

        if (args.benchmark) {
            const double prefill_tps = prefill_ms > 0.0
                ? (1000.0 * static_cast<double>(sequence.size()) / prefill_ms)
                : 0.0;
            const double decode_tps = decode_ms > 0.0
                ? (1000.0 * static_cast<double>(gen_ctx.generated_tokens) / decode_ms)
                : 0.0;

            std::cerr << std::fixed << std::setprecision(2)
                      << "[BENCH] prompt=" << sequence.size()
                      << " tokens, prefill=" << prefill_ms << " ms (" << prefill_tps << " tok/s)\n"
                      << "[BENCH] generated=" << gen_ctx.generated_tokens
                      << " tokens, decode=" << decode_ms << " ms (" << decode_tps << " tok/s)\n"
                      << "[BENCH] peak arena=" << arena.used() / (1024.0 * 1024.0) << " MB\n";
        }

        std::cout << "\n";
    };

    if (args.benchmark) {
        const std::string benchmark_prompt = args.has_prompt
            ? args.prompt
            : "Explain edge AI in one short sentence.";
        // Benchmark uses the same adaptive generation policy as normal inference
        // unless --max-tokens is explicitly supplied.
        generate(benchmark_prompt, args.max_tokens);
        return 0;
    }

    if (args.has_prompt) {
        generate(args.prompt, args.max_tokens);
        return 0;
    }

    std::string input;

    while (true) {
        std::cout << "\nKullanici > " << std::flush;

        if (!std::getline(std::cin, input)) break;

        if (input == "/exit" || input == "/quit") break;

        if (input.empty()) continue;

        generate(input, args.max_tokens);
    }

    return 0;
}