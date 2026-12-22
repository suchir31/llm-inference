#include "cluster/backend.hpp"
#include "llama.h"
#include <atomic>
#include <limits>
namespace cluster {
class LlamaBackend final : public Backend {
    struct ModelDelete {
        void operator()(llama_model *p) const {
            llama_model_free(p);
        }
    };
    struct ContextDelete {
        void operator()(llama_context *p) const {
            llama_free(p);
        }
    };
    std::unique_ptr<llama_model, ModelDelete> model;
    std::unique_ptr<llama_context, ContextDelete> ctx;
    const llama_vocab *vocab;
    struct Saved {
        int seq;
        std::vector<Token> tokens;
        std::string ns;
        uint64_t age;
    };
    std::atomic<bool> poisoned{false};
    bool capturing = false;
    std::map<int, std::vector<float>> score_snapshots;
    std::vector<Saved> saved;
    std::map<int, Token> next;
    int slots;
    int retained; // whole prompts kept in cache sequences slots..slots+retained-1
    bool cache;
    uint64_t age = 0;

  public:
    LlamaBackend(const std::string &path, int slots_, int context, int budget, int gpu,
                 bool caching, int retained_)
        : slots(slots_), retained(retained_), cache(caching) {
        if (retained < 1 || retained > 16)
            throw std::invalid_argument("retained");
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = gpu;
        model.reset(llama_model_load_from_file(path.c_str(), mp));
        if (!model)
            throw std::runtime_error("model_load");
        vocab = llama_model_get_vocab(model.get());
        auto cp = llama_context_default_params();
        cp.n_ctx = (slots + retained) * context;
        cp.n_batch = budget;
        cp.n_ubatch = budget;
        cp.n_seq_max = slots + retained;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        cp.kv_unified = true;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx)
            throw std::runtime_error("context_create");
    }
    std::string name() const override {
        return "llama";
    }
    void capture_scores(bool enabled) override {
        capturing = enabled;
        if (!enabled)
            score_snapshots.clear();
    }
    std::vector<float> scores(int id) const override {
        return score_snapshots.at(id);
    }
    bool healthy() const override {
        return !poisoned;
    }
    bool valid_token(Token t) const override {
        return t >= 0 && t < llama_vocab_n_tokens(vocab);
    }
    std::string
    chat(const std::vector<std::pair<std::string, std::string>> &messages) const override {
        auto tmpl = llama_model_chat_template(model.get(), nullptr);
        if (!tmpl)
            throw std::runtime_error("missing_chat_template");
        // The C template API recognizes ChatML but does not evaluate Jinja's
        // conditional default-system branch. Match the pinned SmolLM2 template.
        static const std::string default_system =
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
        if (std::string(tmpl).find(default_system) == std::string::npos)
            throw std::runtime_error("unsupported_model_template");
        std::vector<llama_chat_message> m;
        if (!messages.empty() && messages.front().first != "system")
            m.push_back({"system", default_system.c_str()});
        for (auto &[role, text] : messages)
            m.push_back({role.c_str(), text.c_str()});
        int n = llama_chat_apply_template(tmpl, m.data(), m.size(), true, nullptr, 0);
        if (n < 0)
            throw std::runtime_error("unsupported_chat_template");
        std::string out(n, '\0');
        if (llama_chat_apply_template(tmpl, m.data(), m.size(), true, out.data(), n) < 0)
            throw std::runtime_error("chat_template");
        return out;
    }
    std::vector<CacheHint> hints() const override {
        std::vector<CacheHint> h;
        for (auto &s : saved)
            for (size_t n = 16; n <= s.tokens.size() && h.size() < 256; n += 16) {
                std::vector<Token> p(s.tokens.begin(), s.tokens.begin() + n);
                h.push_back({s.ns, prefix_hash(s.ns, p), n});
            }
        return h;
    }
    std::vector<Token> tokenize(const std::string &text) override {
        int n = -llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, true, true);
        if (n <= 0)
            throw std::runtime_error("tokenize");
        std::vector<Token> t(n);
        n = llama_tokenize(vocab, text.data(), int(text.size()), t.data(), n, true, true);
        if (n < 0)
            throw std::runtime_error("tokenize");
        t.resize(n);
        return t;
    }
    size_t begin(int id, const std::vector<Token> &prompt, const std::string &ns) override {
        if (poisoned)
            throw std::runtime_error("backend_quarantined");
        release(id);
        Saved *best = nullptr;
        size_t nbest = 0;
        if (cache)
            for (auto &s : saved)
                if (s.ns == ns) {
                    size_t n = 0;
                    while (n < s.tokens.size() && n + 1 < prompt.size() && s.tokens[n] == prompt[n])
                        ++n;
                    if (n > nbest) {
                        nbest = n;
                        best = &s;
                    }
                }
        if (best) {
            llama_memory_seq_cp(llama_get_memory(ctx.get()), best->seq, id, 0, int(nbest));
            best->age = ++age;
        }
        return nbest;
    }
    void evaluate(const std::vector<Input> &inputs) override {
        // The pinned API retains llama_batch for explicit per-token logits indexing.
        auto batch = llama_batch_init(int(inputs.size()), 0, 1);
        struct Guard {
            llama_batch &b;
            ~Guard() {
                llama_batch_free(b);
            }
        } guard{batch};
        batch.n_tokens = int(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto &x = inputs[i];
            batch.token[i] = x.token;
            batch.pos[i] = x.pos;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = x.seq;
            batch.logits[i] = x.logits;
        }
        if (llama_decode(ctx.get(), batch) != 0) {
            poisoned = true;
            throw std::runtime_error("llama_decode_failed_context_quarantined");
        }
        for (size_t i = 0; i < inputs.size(); ++i)
            if (inputs[i].logits) {
                auto *l = llama_get_logits_ith(ctx.get(), int(i));
                if (!l)
                    throw std::runtime_error("logits_missing");
                if (capturing)
                    score_snapshots[inputs[i].seq] =
                        std::vector<float>(l, l + llama_vocab_n_tokens(vocab));
                next[inputs[i].seq] =
                    Token(std::max_element(l, l + llama_vocab_n_tokens(vocab)) - l);
            }
    }
    Token sample(int id) override {
        return next.at(id);
    }
    std::string piece(Token t) override {
        std::string out(256, '\0');
        int n = llama_token_to_piece(vocab, t, out.data(), int(out.size()), 0, true);
        if (n < 0) {
            out.resize(-n);
            n = llama_token_to_piece(vocab, t, out.data(), int(out.size()), 0, true);
        }
        if (n < 0)
            throw std::runtime_error("piece");
        out.resize(n);
        return out;
    }
    bool eos(Token t) const override {
        return llama_vocab_is_eog(vocab, t);
    }
    void retain(int id, const std::vector<Token> &prompt, const std::string &ns) override {
        if (!cache)
            return;
        for (auto &s : saved)
            if (s.ns == ns && s.tokens == prompt) {
                s.age = ++age;
                return;
            }
        int cache_id = slots + int(saved.size());
        if (int(saved.size()) == retained) {
            auto it = std::min_element(saved.begin(), saved.end(),
                                       [](auto &a, auto &b) { return a.age < b.age; });
            cache_id = it->seq;
            llama_memory_seq_rm(llama_get_memory(ctx.get()), cache_id, -1, -1);
            saved.erase(it);
        }
        llama_memory_seq_cp(llama_get_memory(ctx.get()), id, cache_id, 0, int(prompt.size()));
        saved.push_back({cache_id, prompt, ns, ++age});
    }
    void release(int id) override {
        if (ctx && !llama_memory_seq_rm(llama_get_memory(ctx.get()), id, -1, -1))
            poisoned = true; // Failed cleanup quarantines the context, including during shutdown.
        next.erase(id);
        score_snapshots.erase(id);
    }
};
std::unique_ptr<Backend> make_llama(const std::string &path, int slots, int context, int budget,
                                    int gpu, bool cache, int retained) {
    return std::make_unique<LlamaBackend>(path, slots, context, budget, gpu, cache, retained);
}
} // namespace cluster
