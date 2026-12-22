#pragma once
#include "cache.hpp"
#include <memory>
namespace cluster {
struct CacheHint {
    std::string ns;
    uint64_t hash;
    size_t tokens;
};
struct Input {
    int seq;
    Token token;
    int pos;
    bool logits;
};
class Backend {
  public:
    virtual ~Backend() = default;
    virtual std::vector<Token> tokenize(const std::string &text) = 0;
    virtual size_t begin(int seq, const std::vector<Token> &prompt, const std::string &ns) = 0;
    virtual void evaluate(const std::vector<Input> &batch) = 0;
    virtual Token sample(int seq) = 0;
    virtual std::string piece(Token token) = 0;
    virtual bool eos(Token) const {
        return false;
    }
    virtual void capture_scores(bool) {}
    virtual std::vector<float> scores(int) const {
        return {};
    }
    virtual bool healthy() const {
        return true;
    }
    virtual bool valid_token(Token t) const {
        return t >= 0 && t <= 1000000;
    }
    virtual void retain(int, const std::vector<Token> &, const std::string &) {}
    virtual void release(int seq) = 0;
    virtual std::string name() const = 0;
    virtual std::vector<CacheHint> hints() const {
        return {};
    }
    virtual std::string
    chat(const std::vector<std::pair<std::string, std::string>> &messages) const {
        std::string p;
        for (auto &[role, text] : messages)
            p += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
        return p + "<|im_start|>assistant\n";
    }
};
class ReferenceBackend : public Backend {
  public:
    PagedCache cache;
    std::map<int, PagedCache::Sequence> seqs;
    std::map<int, Vec> logits;
    bool fail = false;
    int fail_after = -1;
    explicit ReferenceBackend(size_t blocks = 512, size_t block_size = 16, bool enabled = true)
        : cache(blocks, block_size) {
        cache.enabled = enabled;
    }
    std::string name() const override {
        return "reference";
    }
    std::vector<CacheHint> hints() const override {
        std::vector<CacheHint> h;
        for (auto &e : cache.entries) {
            if (h.size() == 256)
                break;
            h.push_back({e.ns, e.hash, e.prefix.size()});
        }
        return h;
    }
    std::vector<Token> tokenize(const std::string &s) override {
        std::vector<Token> t{1};
        for (unsigned char c : s)
            t.push_back(c + 2);
        return t;
    }
    size_t begin(int id, const std::vector<Token> &p, const std::string &ns) override {
        return cache.acquire(seqs[id], ns, p);
    }
    // Fixed-weight, single-layer, single-head decoder: residual + RMSNorm +
    // feed-forward residual + 8-way output projection. This is a numerical
    // reference model, not a pretrained language model.
    static Vec readout(Vec hidden, Token token, int pos) {
        double rms = 1e-6;
        for (size_t j = 0; j < 8; ++j) {
            hidden[j] += std::sin(token * .013 + pos * .021 + j * .17);
            rms += hidden[j] * hidden[j] / 8.;
        }
        for (auto &x : hidden)
            x /= std::sqrt(rms);
        Vec ff{};
        for (size_t j = 0; j < 8; ++j) {
            for (size_t k = 0; k < 8; ++k)
                ff[j] += hidden[k] * std::sin((j + 1) * (k + 1) * .1);
            ff[j] = std::tanh(ff[j]);
        }
        for (size_t j = 0; j < 8; ++j)
            hidden[j] += ff[j];
        Vec out{};
        for (size_t j = 0; j < 8; ++j)
            for (size_t k = 0; k < 8; ++k)
                out[j] += hidden[k] * std::cos((j + 1) * (k + 1) * .13);
        return out;
    }
    void evaluate(const std::vector<Input> &batch) override {
        if (fail)
            throw std::runtime_error("injected backend failure");
        int computed = 0;
        for (auto &i : batch) {
            if (fail_after >= 0 && computed++ == fail_after)
                throw std::runtime_error("partial backend failure");
            auto &s = seqs.at(i.seq);
            if (i.pos != int(s.tokens.size()))
                throw std::logic_error("position");
            auto kv = project(i.token, i.pos);
            cache.append(s, i.token, kv);
            if (i.logits)
                logits[i.seq] = readout(cache.attend(s, kv.k), i.token, i.pos);
        }
        // Publish all complete blocks only after the entire batch succeeds.
        for (auto &i : batch)
            cache.publish(seqs.at(i.seq));
    }
    Token sample(int id) override {
        auto &l = logits.at(id);
        return 65 + Token(std::max_element(l.begin(), l.end()) - l.begin());
    }
    std::string piece(Token t) override {
        return std::string(1, char(t));
    }
    void release(int id) override {
        auto it = seqs.find(id);
        if (it != seqs.end()) {
            cache.release(it->second);
            seqs.erase(it);
        }
        logits.erase(id);
    }
};
class FakeBackend : public ReferenceBackend {
  public:
    using ReferenceBackend::ReferenceBackend;
    std::string name() const override {
        return "fake";
    }
    Token sample(int id) override {
        return 65 + seqs.at(id).tokens.size() % 26;
    }
};
std::unique_ptr<Backend> make_llama(const std::string &path, int slots, int context, int budget,
                                    int gpu_layers, bool cache, int retained = 4);
} // namespace cluster
