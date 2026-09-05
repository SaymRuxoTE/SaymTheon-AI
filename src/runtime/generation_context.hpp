#pragma once

#include <cstdint>
#include <vector>

struct GenerationContext {
    std::vector<uint32_t> history;

    int position = 0;
    int prompt_tokens = 0;
    int generated_tokens = 0;

    bool finished = false;

    void reset() {
        history.clear();
        position = 0;
        prompt_tokens = 0;
        generated_tokens = 0;
        finished = false;
    }
};