// M1 kernel-path diagnostic (2026-12-22, branch diag/m1-kernel-paths). Diagnostic only: the
// strict M1 test and upstream_chunk_repro are unchanged. Same 132-token fixture and context
// parameters as upstream_chunk_repro (n_ctx 6144, n_batch = n_ubatch = 128, 12 sequences,
// unified KV, flash attention auto), CPU only by default.
//
// Environment (2026-12-23, Metal diagnosis; unset = previous behavior):
//   M1_GPU_LAYERS=N   n_gpu_layers (default 0)
//   M1_FLASH=auto|on|off  flash attention type (default auto)
//
//   m1_kernel_diag MODEL compare REF CHUNKS THREADS REPS   e.g. compare 32 1 4 1 / compare 1 2,8,16,32,128 4 1
//   m1_kernel_diag MODEL trace A B THREADS                 first diverging tensor, chunk A vs chunk B
//
// Output: JSON lines. compare: per chunk max_abs vs REF logits, pass (< 1e-3), prefill ms and
// tokens/s of each run. trace: per tensor (graph order, name/op/occurrence) the max abs
// difference over all prompt positions of per-token rows, first nonzero and first > 1e-3.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Trace {
    int n_tokens = 0, pos0 = 0;                       // current ubatch
    std::map<std::string, int> occ;                   // per-decode occurrence counter
    std::vector<std::string> order;                   // graph order of keys (first decode)
    std::map<std::string, std::map<int, std::vector<float>>> rows;  // key -> position -> row
    static bool cb(ggml_tensor *t, bool ask, void *data) {
        auto &s = *static_cast<Trace *>(data);
        bool want = t->type == GGML_TYPE_F32 && t->name[0] && t->ne[2] == 1 && t->ne[3] == 1 &&
                    t->ne[1] == s.n_tokens && ggml_is_contiguous(t);
        if (ask) return want;
        if (!want) return true;
        std::string base = std::string(t->name) + "|" + ggml_op_name(t->op);
        std::string key = base + "#" + std::to_string(s.occ[base]++);
        if (!s.rows.count(key)) s.order.push_back(key);
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        for (int r = 0; r < t->ne[1]; ++r)
            s.rows[key][s.pos0 + r].assign(buf.begin() + r * t->ne[0], buf.begin() + (r + 1) * t->ne[0]);
        return true;
    }
};

static llama_model *g_model;
static std::vector<llama_token> g_tokens;

static std::vector<float> run(int chunk, int threads, double &ms, Trace *trace) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 6144; cp.n_batch = cp.n_ubatch = 128; cp.n_seq_max = 12;
    cp.n_threads = cp.n_threads_batch = threads; cp.kv_unified = true;
    if (const char *f = std::getenv("M1_FLASH")) {
        std::string v = f;
        cp.flash_attn_type = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    if (trace) { cp.cb_eval = Trace::cb; cp.cb_eval_user_data = trace; }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(g_model, cp), llama_free);
    if (!ctx) throw std::runtime_error("context creation");
    const int n = int(g_tokens.size());
    std::vector<float> scores;
    auto t0 = std::chrono::steady_clock::now();
    for (int pos = 0; pos < n;) {
        int count = std::min(chunk, n - pos);
        auto batch = llama_batch_init(count, 0, 1);
        batch.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            batch.token[i] = g_tokens[pos + i]; batch.pos[i] = pos + i;
            batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = pos + i == n - 1;
        }
        if (trace) { trace->n_tokens = count; trace->pos0 = pos; trace->occ.clear(); }
        int status = llama_decode(ctx.get(), batch);
        llama_batch_free(batch);
        if (status != 0) throw std::runtime_error("decode failed");
        pos += count;
        if (pos == n) {
            auto *logits = llama_get_logits_ith(ctx.get(), count - 1);
            scores.assign(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(g_model)));
        }
    }
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return scores;
}

static double maxabs(const std::vector<float> &a, const std::vector<float> &b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite");
        e = std::max(e, std::abs(double(a[i]) - b[i]));
    }
    return e;
}

static std::vector<int> parse(const std::string &s) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) v.push_back(std::stoi(x));
    return v;
}

int main(int argc, char **argv) {
    try {
        if (argc < 3) throw std::runtime_error("usage: see header");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = std::getenv("M1_GPU_LAYERS") ? std::atoi(std::getenv("M1_GPU_LAYERS")) : 0;
        g_model = llama_model_load_from_file(argv[1], mp);
        if (!g_model) throw std::runtime_error("model load");
        const auto *vocab = llama_model_get_vocab(g_model);
        std::string text = "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
                           "trained by Hugging Face<|im_end|>\n<|im_start|>user\n";
        for (int i = 0; i < 8; ++i) text += "You are a careful assistant. Give a brief factual answer. ";
        text += " What is a cache?<|im_end|>\n<|im_start|>assistant\n";
        int n = -llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, true, true);
        if (n != 132) throw std::runtime_error("fixture must contain 132 tokens");
        g_tokens.resize(n);
        llama_tokenize(vocab, text.data(), int(text.size()), g_tokens.data(), n, true, true);
        std::cout << "{\"type\":\"system_info\",\"info\":\"" << llama_print_system_info() << "\"}\n";
        std::cout.precision(12);
        std::string mode = argv[2];
        if (mode == "compare") {
            int ref = std::stoi(argv[3]); auto chunks = parse(argv[4]);
            int threads = std::stoi(argv[5]), reps = std::stoi(argv[6]);
            for (int r = 0; r < reps; ++r) {
                double ms_ref; auto a = run(ref, threads, ms_ref, nullptr);
                for (int c : chunks) {
                    double ms; auto b = run(c, threads, ms, nullptr);
                    double e = maxabs(a, b);
                    std::cout << "{\"type\":\"compare\",\"rep\":" << r << ",\"ref_chunk\":" << ref << ",\"chunk\":" << c
                              << ",\"threads\":" << threads << ",\"max_abs\":" << e << ",\"pass\":" << (e < 1e-3 ? "true" : "false")
                              << ",\"ref_ms\":" << ms_ref << ",\"ms\":" << ms << ",\"tok_s\":" << n / (ms / 1000) << "}\n";
                }
            }
        } else if (mode == "trace") {
            int ca = std::stoi(argv[3]), cb = std::stoi(argv[4]), threads = std::stoi(argv[5]);
            Trace ta, tb; double ms;
            auto la = run(ca, threads, ms, &ta); auto lb = run(cb, threads, ms, &tb);
            std::cout << "{\"type\":\"trace_logits\",\"max_abs\":" << maxabs(la, lb) << "}\n";
            bool first0 = false, first3 = false;
            for (auto &key : ta.order) {
                if (!tb.rows.count(key)) continue;
                double e = 0; int worst = -1, npos = 0;
                for (auto &[p, ra] : ta.rows[key]) {
                    auto it = tb.rows[key].find(p);
                    if (it == tb.rows[key].end() || it->second.size() != ra.size()) continue;
                    ++npos;
                    for (size_t i = 0; i < ra.size(); ++i) {
                        double d = std::abs(double(ra[i]) - it->second[i]);
                        if (d > e) { e = d; worst = p; }
                    }
                }
                if (!npos) continue;
                std::string tag = (!first0 && e > 0) ? "first_nonzero" : (!first3 && e > 1e-3) ? "first_above_1e-3" : "";
                if (!first0 && e > 0) first0 = true;
                if (!first3 && e > 1e-3) { first3 = true; if (tag.empty()) tag = "first_above_1e-3"; }
                if (e > 1e-3 && tag == "first_nonzero") tag = "first_nonzero_and_above_1e-3";
                std::cout << "{\"type\":\"trace\",\"key\":\"" << key << "\",\"positions\":" << npos << ",\"max_abs\":" << e
                          << ",\"worst_pos\":" << worst << (tag.empty() ? "" : ",\"tag\":\"" + tag + "\"") << "}\n";
            }
        } else throw std::runtime_error("mode");
        llama_model_free(g_model);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
