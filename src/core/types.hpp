#pragma once

#include <cstdint>
#include <string>

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t scale;
    int8_t qs[32];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34,
              "Unexpected Q8_0 block size");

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
};