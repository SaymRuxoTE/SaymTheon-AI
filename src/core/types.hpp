#pragma once

#include <cstdint>
#include <string>

#pragma pack(push, 1)

struct BlockQ8_0 {
    uint16_t scale;
    int8_t qs[32];
};

struct BlockQ2_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[16];
    uint8_t qs[64];
};

// GGML Q4_K: 256 values in a 144-byte super-block.
// Kept separate from the existing K-quant blocks so mixed-quantized GGUFs
// can be dispatched without changing the established Q2/Q3/Q6 layouts.
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

// GGML Q3_K: 256 values in a 110-byte super-block.
struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};

// GGML Q6_K: 256 values in a 210-byte super-block.
struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34,
              "Unexpected Q8_0 block size");

static_assert(sizeof(BlockQ2_K) == 84,
              "Unexpected Q2_K block size");

static_assert(sizeof(BlockQ4_K) == 144,
              "Unexpected Q4_K block size");

static_assert(sizeof(BlockQ3_K) == 110,
              "Unexpected Q3_K block size");

static_assert(sizeof(BlockQ6_K) == 210,
              "Unexpected Q6_K block size");

struct ModelConfig {
    std::string architecture = "llama";

    int n_layers   = 30;
    int hidden     = 576;
    int hidden_ff  = 1536;
    int n_heads    = 9;
    int n_kv_heads = 3;

    int head_dim = 0;
    int kv_dim   = 0;

    int max_seq  = 128;
    int ctx_train = 0;

    float rope_theta = 10000.0f;
    int vocab_size = 0;

    void derive() {
        head_dim = n_heads > 0 ? hidden / n_heads : 0;
        kv_dim = n_kv_heads * head_dim;
    }
};

struct Layer {
    float* attn_norm{};
    BlockQ8_0* q{};
    BlockQ8_0* k{};
    BlockQ8_0* v{};
    BlockQ8_0* out{};

    float* ffn_norm{};

    BlockQ8_0* gate{};
    BlockQ8_0* up{};
    BlockQ8_0* down{};

        // Q2_K weight pointers
    BlockQ2_K* q_q2k{};
    BlockQ2_K* k_q2k{};
    BlockQ2_K* v_q2k{};
    BlockQ2_K* out_q2k{};

    BlockQ2_K* gate_q2k{};
    BlockQ2_K* up_q2k{};
    BlockQ2_K* down_q2k{};

    // Q3_K weight pointers for mixed-quantization GGUFs.
    BlockQ3_K* q_q3k{};
    BlockQ3_K* k_q3k{};
    BlockQ3_K* v_q3k{};
    BlockQ3_K* out_q3k{};
    BlockQ3_K* gate_q3k{};
    BlockQ3_K* up_q3k{};
    BlockQ3_K* down_q3k{};

    // Q6_K weight pointers for mixed-quantization GGUFs.
    BlockQ6_K* q_q6k{};
    BlockQ6_K* k_q6k{};
    BlockQ6_K* v_q6k{};
    BlockQ6_K* out_q6k{};
    BlockQ6_K* gate_q6k{};
    BlockQ6_K* up_q6k{};
    BlockQ6_K* down_q6k{};

    BlockQ4_K* q_q4k{};
    BlockQ4_K* k_q4k{};
    BlockQ4_K* v_q4k{};
    BlockQ4_K* out_q4k{};
    BlockQ4_K* gate_q4k{};
    BlockQ4_K* up_q4k{};
    BlockQ4_K* down_q4k{};
};
