// Minimal upstream-only reproducer of the original CPU chunk-equivalence gate.
// Run: upstream_chunk_repro models/model.gguf
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: upstream_chunk_repro MODEL");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model) throw std::runtime_error("model load");
        const auto *vocab = llama_model_get_vocab(model.get());
        std::string text = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
                           "trained by Hugging Face<|im_end|>\n<|im_start|>user\n";
        for (int i = 0; i < 8; ++i)
            text += "You are a careful assistant. Give a brief factual answer. ";
        text += " What is a cache?<|im_end|>\n<|im_start|>assistant\n";
        int n = -llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, true, true);
        if (n != 132) throw std::runtime_error("fixture must contain 132 tokens");
        std::vector<llama_token> tokens(n);
        if (llama_tokenize(vocab, text.data(), int(text.size()), tokens.data(), n, true, true) != n)
            throw std::runtime_error("tokenize");
        auto run = [&](int chunk) {
            auto cp = llama_context_default_params();
            cp.n_ctx = 6144;
            cp.n_batch = cp.n_ubatch = 128;
            cp.n_seq_max = 12;
            cp.n_threads = cp.n_threads_batch = 4;
            cp.kv_unified = true;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                llama_init_from_model(model.get(), cp), llama_free);
            if (!ctx) throw std::runtime_error("context creation");
            std::vector<float> scores;
            for (int pos = 0; pos < n;) {
                int count = std::min(chunk, n - pos);
                auto batch = llama_batch_init(count, 0, 1);
                batch.n_tokens = count;
                for (int i = 0; i < count; ++i) {
                    batch.token[i] = tokens[pos + i];
                    batch.pos[i] = pos + i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i] = pos + i == n - 1;
                }
                int status = llama_decode(ctx.get(), batch);
                llama_batch_free(batch);
                if (status != 0) throw std::runtime_error("decode failed");
                pos += count;
                if (pos == n) {
                    auto *logits = llama_get_logits_ith(ctx.get(), count - 1);
                    if (!logits) throw std::runtime_error("missing final logits");
                    scores.assign(logits, logits + llama_vocab_n_tokens(vocab));
                }
            }
            return scores;
        };
        auto a = run(32), b = run(1);
        double error = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                throw std::runtime_error("nonfinite logits");
            error = std::max(error, std::abs(double(a[i]) - b[i]));
        }
        std::cout.precision(12);
        std::cout << "{\"prompt_tokens\":132,\"max_abs\":" << error
                  << ",\"tolerance\":0.001,\"pass\":" << (error < 1e-3 ? "true" : "false") << "}\n";
        return error < 1e-3 ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
