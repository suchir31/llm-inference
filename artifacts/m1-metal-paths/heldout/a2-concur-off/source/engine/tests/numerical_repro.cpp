// Direct pinned llama.cpp API control. No cluster scheduler, cache, or router.
// Usage: numerical_repro MODEL [GPU_LAYERS=0] [UBATCH=128] [FLASH=-1]
//                         [THREADS=4] [KV_F32=0]
// JSONL stdout; upstream diagnostics on stderr. Exit 1 = numerical gate failed;
// exit 2 = invalid configuration/runtime error. Never stop at a tolerance failure.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;
using Scores = std::vector<float>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
constexpr double tolerance = 1e-3;

static void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

static Tokens tokenize(const llama_vocab *vocab, const std::string &text) {
    int n = -llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, true, true);
    require(n > 0, "token count");
    Tokens tokens(n);
    n = llama_tokenize(vocab, text.data(), int(text.size()), tokens.data(), n, true, true);
    require(n > 0, "tokenize");
    tokens.resize(n);
    return tokens;
}

static std::string chat(const std::string &user) {
    return "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
           "<|im_end|>\n<|im_start|>user\n" + user +
           "<|im_end|>\n<|im_start|>assistant\n";
}

struct Batch {
    llama_batch value;
    explicit Batch(int n) : value(llama_batch_init(n, 0, 1)) { value.n_tokens = n; }
    ~Batch() { llama_batch_free(value); }
    Batch(const Batch &) = delete;
    Batch &operator=(const Batch &) = delete;
};

// Evaluate an explicit range. With a second sequence the batch contains distinct
// token streams and requests two sparse output rows to exercise index mapping.
static std::vector<Scores> feed(llama_context *ctx, const Tokens &tokens, int chunk,
                                int begin, int end, int seq = 0,
                                const Tokens *second = nullptr) {
    std::vector<Scores> result(second ? 2 : 1);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int pos = begin; pos < end;) {
        int n = std::min(chunk, end - pos);
        Batch batch(n * int(result.size()));
        for (size_t s = 0; s < result.size(); ++s)
            for (int j = 0; j < n; ++j) {
                int i = int(s) * n + j;
                batch.value.token[i] = (s ? *second : tokens).at(pos + j);
                batch.value.pos[i] = pos + j;
                batch.value.n_seq_id[i] = 1;
                batch.value.seq_id[i][0] = seq + int(s);
                batch.value.logits[i] = pos + j + 1 == end;
            }
        require(llama_decode(ctx, batch.value) == 0, "decode failed");
        pos += n;
        if (pos == end)
            for (size_t s = 0; s < result.size(); ++s) {
                auto *logits = llama_get_logits_ith(ctx, int(s + 1) * n - 1);
                require(logits != nullptr, "missing sparse output row");
                result[s].assign(logits, logits + vocab);
                // Negative indices address compact output rows in reverse order.
                auto *reverse = llama_get_logits_ith(ctx, int(s) - int(result.size()));
                require(reverse && std::equal(logits, logits + vocab, reverse),
                        "positive/negative logits indexing mismatch");
            }
    }
    return result;
}

static std::vector<int> top(const Scores &scores, int k) {
    std::vector<int> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    ids.resize(k);
    return ids;
}

struct Metrics {
    double max_abs = 0, max_relative = 0, mean_abs = 0, cosine = 0, top5_overlap = 0;
    bool next_token_equal = false;
};

static Metrics compare(const Scores &a, const Scores &b) {
    require(!a.empty() && a.size() == b.size(), "logits size mismatch");
    Metrics m;
    double aa = 0, bb = 0, ab = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite logits");
        double error = std::abs(double(a[i]) - b[i]);
        m.max_abs = std::max(m.max_abs, error);
        m.max_relative = std::max(m.max_relative, error / std::max(1e-6, std::abs(double(a[i]))));
        m.mean_abs += error / a.size();
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
        ab += double(a[i]) * b[i];
    }
    require(aa > 0 && bb > 0, "zero norm logits");
    m.cosine = ab / std::sqrt(aa * bb);
    auto at = top(a, 5), bt = top(b, 5);
    for (int t : at)
        m.top5_overlap += std::find(bt.begin(), bt.end(), t) != bt.end() ? .2 : 0;
    m.next_token_equal = at[0] == bt[0];
    return m;
}

int main(int argc, char **argv) {
    try {
        require(argc >= 2 && argc <= 7, "usage: numerical_repro MODEL [GPU] [UBATCH] [FLASH] [THREADS] [KV_F32]");
        int gpu = argc > 2 ? std::stoi(argv[2]) : 0;
        int ubatch = argc > 3 ? std::stoi(argv[3]) : 128;
        int flash = argc > 4 ? std::stoi(argv[4]) : -1;
        int threads = argc > 5 ? std::stoi(argv[5]) : 4;
        int kv_f32 = argc > 6 ? std::stoi(argv[6]) : 0;
        require(gpu >= 0 && ubatch >= 1 && ubatch <= 128 && flash >= -1 && flash <= 1 &&
                    threads >= 1 && threads <= 10 && (kv_f32 == 0 || kv_f32 == 1), "invalid parameters");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = gpu;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        require(bool(model), "model load");
        const auto *vocab = llama_model_get_vocab(model.get());
        auto cp = llama_context_default_params();
        cp.n_ctx = 6144; // Original strict fixture: (8 slots + 4 saved) * 512.
        cp.n_batch = 128;
        cp.n_ubatch = ubatch;
        cp.n_seq_max = 12;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.kv_unified = true;
        cp.flash_attn_type = static_cast<llama_flash_attn_type>(flash);
        if (kv_f32) cp.type_k = cp.type_v = GGML_TYPE_F32;
        auto context = [&] {
            Context ctx(llama_init_from_model(model.get(), cp), llama_free);
            require(bool(ctx), "context creation");
            require(llama_get_causal_attn(ctx.get()), "causal attention required");
            return ctx;
        };
        auto ctx = context();
        auto clear = [&] { llama_memory_clear(llama_get_memory(ctx.get()), true); };
        auto remove = [&](int seq, int start = -1) {
            require(llama_memory_seq_rm(llama_get_memory(ctx.get()), seq, start, -1), "sequence removal");
        };
        std::cout << std::setprecision(12) << std::boolalpha;
        std::cout << "{\"type\":\"config\",\"gpu_layers_requested\":" << gpu
                  << ",\"ubatch_actual\":" << llama_n_ubatch(ctx.get())
                  << ",\"batch_actual\":" << llama_n_batch(ctx.get())
                  << ",\"ctx_actual\":" << llama_n_ctx(ctx.get())
                  << ",\"seq_max\":12,\"kv_unified\":true,\"causal\":true,\"flash_requested\":" << flash
                  << ",\"threads\":" << threads << ",\"kv_f32\":" << bool(kv_f32)
                  << ",\"tolerance\":" << tolerance << "}\n";
        std::string original;
        for (int i = 0; i < 8; ++i)
            original += "You are a careful assistant. Give a brief factual answer. ";
        original += " What is a cache?";
        std::string varied;
        for (int i = 0; i < 12; ++i)
            varied += "Request " + std::to_string(i) + ": memory, queues, scheduling and cancellation. ";
        std::vector<std::pair<std::string, std::string>> fixtures{
            {"original132", original}, {"short", "Explain caching briefly."}, {"varied", varied}};
        int rows = 0, failures = 0, shape_failures = 0;
        double worst = 0;
        for (const auto &[name, text] : fixtures) {
            auto tokens = tokenize(vocab, chat(text));
            if (name == "original132") require(tokens.size() == 132, "original fixture changed");
            require(tokens.size() < 512, "fixture too long");
            auto other = tokens;
            std::reverse(other.begin(), other.end()); // Deliberately distinct mask-isolation control.
            int length = int(tokens.size());
            std::cout << "{\"type\":\"fixture\",\"name\":\"" << name << "\",\"tokens\":[";
            for (size_t i = 0; i < tokens.size(); ++i)
                std::cout << (i ? "," : "") << tokens[i];
            std::cout << "],\"second_sequence\":\"reversed_token_ids\"}\n";
            clear();
            auto reference = feed(ctx.get(), tokens, 32, 0, length)[0];
            clear();
            auto other_reference = feed(ctx.get(), other, 32, 0, length)[0];
            auto record = [&](const std::string &scenario, int chunk, const Scores &actual,
                              const Scores &ref, const Scores &same_shape) {
                auto m = compare(ref, actual), control = compare(same_shape, actual);
                bool pass = m.max_abs < tolerance;
                ++rows;
                failures += !pass;
                shape_failures += !(control.max_abs < tolerance);
                worst = std::max(worst, m.max_abs);
                std::cout << "{\"type\":\"comparison\",\"fixture\":\"" << name
                          << "\",\"scenario\":\"" << scenario << "\",\"chunk\":" << chunk
                          << ",\"prompt_tokens\":" << length << ",\"reference_chunk\":32"
                          << ",\"max_abs\":" << m.max_abs << ",\"max_relative\":" << m.max_relative
                          << ",\"mean_abs\":" << m.mean_abs << ",\"cosine\":" << m.cosine
                          << ",\"top5_overlap\":" << m.top5_overlap
                          << ",\"next_token_equal\":" << m.next_token_equal
                          << ",\"same_chunk_max_abs\":" << control.max_abs
                          << ",\"pass\":" << pass << "}\n" << std::flush;
            };
            for (int chunk : {1, 2, 4, 8, 16, 32, 64}) {
                ctx = context(); // Fresh context control, not merely erased metadata.
                auto cold = feed(ctx.get(), tokens, chunk, 0, length)[0];
                record("fresh_cache_miss", chunk, cold, reference, cold);
                clear();
                record("clear_replay", chunk, feed(ctx.get(), tokens, chunk, 0, length)[0], reference, cold);
                // Copy a full saved prompt, then replay its final token (adapter convention).
                llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 8, 0, length);
                remove(0);
                llama_memory_seq_cp(llama_get_memory(ctx.get()), 8, 0, 0, length - 1);
                record("full_prefix_copy_replay", chunk,
                       feed(ctx.get(), tokens, chunk, length - 1, length)[0], reference, cold);
                remove(0);
                llama_memory_seq_cp(llama_get_memory(ctx.get()), 8, 0, 0, length / 2);
                record("partial_prefix_copy", chunk,
                       feed(ctx.get(), tokens, chunk, length / 2, length)[0], reference, cold);
                remove(8);
                remove(0, length - 1);
                // Compare to the preceding copy result's cold origin, exposing any shape effects.
                record("truncate_final_replay", chunk,
                       feed(ctx.get(), tokens, chunk, length - 1, length)[0], reference, cold);
                clear();
                auto other_cold = feed(ctx.get(), other, chunk, 0, length)[0];
                clear();
                auto parallel = feed(ctx.get(), tokens, chunk, 0, length, 0, &other);
                record("concurrent_primary", chunk, parallel[0], reference, cold);
                record("concurrent_distinct", chunk, parallel[1], other_reference, other_cold);
                clear();
                feed(ctx.get(), other, chunk, 0, length / 2);
                remove(0); // Cancellation at an iteration boundary, then reuse with different tokens.
                record("cancel_id_reuse", chunk,
                       feed(ctx.get(), tokens, chunk, 0, length)[0], reference, cold);
            }
        }
        std::cout << "{\"type\":\"summary\",\"comparisons\":" << rows
                  << ",\"failures\":" << failures << ",\"same_chunk_failures\":" << shape_failures
                  << ",\"worst_max_abs\":" << worst << ",\"pass\":" << (failures == 0) << "}\n";
        return failures ? 1 : 0;
    } catch (const std::exception &e) {
        std::cerr << "numerical_repro: " << e.what() << '\n';
        return 2;
    }
}
