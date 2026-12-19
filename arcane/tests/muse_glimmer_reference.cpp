// Optional, standalone llama.cpp CPU comparison. Never linked into Arcane.
// Input: prompt length, generated length, prompt IDs, then Arcane's generated IDs.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3 || (std::strcmp(argv[2], "on") && std::strcmp(argv[2], "off"))) {
        std::cerr << "Usage: muse-ref MODEL.gguf on|off < reference-input\n";
        return 1;
    }
    int n, m;
    if (!(std::cin >> n >> m) || n < 1 || m < 1 || n > 1024 || m > 1024 - n) return 2;
    constexpr int vocab = 202048;
    std::vector<llama_token> ids(n + m);
    for (auto& id : ids) {
        if (!(std::cin >> id) || id < 0 || id >= vocab) return 3;
    }

    llama_backend_init();
    auto params = llama_model_default_params();
    // The reference lacks the inkling2 alias. It never tokenizes the input.
    llama_model_kv_override pre[2]{};
    pre[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::strcpy(pre[0].key, "tokenizer.ggml.pre");
    std::strcpy(pre[0].val_str, "gpt-4o");
    params.kv_overrides = pre;
    params.n_gpu_layers = 0;
    params.use_extra_bufts = false;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto* model = llama_model_load_from_file(argv[1], params);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != vocab) return 4;
    auto c = llama_context_default_params();
    c.flash_attn_type = !std::strcmp(argv[2], "on") ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                                   : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    c.n_ctx = c.n_batch = 1024;
    c.n_ubatch = 512;
    c.n_threads = c.n_threads_batch = 8;
    auto* ctx = llama_init_from_model(model, c);
    if (!ctx) return 5;
    auto batch = llama_batch_init(n + m - 1, 0, 1);
    batch.n_tokens = n + m - 1;
    for (int i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = ids[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i >= n - 1;
    }
    if (llama_decode(ctx, batch) != 0) return 6;
    const float* logits = llama_get_logits(ctx);
    if (!logits) return 7;
    int agreement = 0, first = -1, top5 = 0;
    for (int i = 0; i < m; ++i) {
        const float* row = logits + i * vocab;
        if (!std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); })) return 8;
        const int best = int(std::max_element(row, row + vocab) - row);
        const int actual = ids[n + i];
        if (best == actual) ++agreement;
        else if (first < 0) first = i;
        const int rank = 1 + std::count_if(row, row + vocab, [&](float x) { return x > row[actual]; });
        top5 += rank <= 5;
        std::printf("REFERENCE %d %d %d %d %.5f\n", i, best, actual, rank, row[best] - row[actual]);
    }
    std::printf("TEACHER_FORCED n=%d top1=%d top5=%d first_mismatch=%d\n", m, agreement, top5, first);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
