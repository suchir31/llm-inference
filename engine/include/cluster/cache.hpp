#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace cluster {
using Token = int32_t;
using Vec = std::array<double, 8>;
struct KV {
    Vec k{}, v{};
};
inline KV project(Token t, size_t pos) {
    KV x;
    for (size_t j = 0; j < 8; ++j) {
        x.k[j] = std::sin(t * .013 + pos * .021 + j * .17);
        x.v[j] = std::cos(t * .019 + pos * .011 + j * .23);
    }
    return x;
}
inline Vec attention(const Vec &q, const std::vector<KV> &kv) {
    if (kv.empty())
        throw std::invalid_argument("empty attention");
    std::vector<double> scores;
    double max = -1e300;
    for (auto &x : kv) {
        double s = 0;
        for (size_t j = 0; j < 8; ++j)
            s += q[j] * x.k[j] / std::sqrt(8.);
        scores.push_back(s);
        max = std::max(max, s);
    }
    Vec out{};
    double z = 0;
    for (size_t i = 0; i < kv.size(); ++i) {
        double w = std::exp(scores[i] - max);
        z += w;
        for (size_t j = 0; j < 8; ++j)
            out[j] += w * kv[i].v[j];
    }
    for (auto &x : out)
        x /= z;
    return out;
}
// Hashes are lookup hints only: every match compares namespace and complete token prefix.
inline uint64_t prefix_hash(const std::string &ns, const std::vector<Token> &tokens) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : ns) {
        h ^= c;
        h *= 1099511628211ull;
    }
    for (auto t : tokens)
        for (int b = 0; b < 4; ++b) {
            h ^= (uint32_t(t) >> (8 * b)) & 255;
            h *= 1099511628211ull;
        }
    return h;
}
class PagedCache {
  public:
    struct Block {
        std::vector<KV> kv;
        size_t refs = 0;
    };
    struct Sequence {
        std::vector<size_t> table;
        std::vector<Token> tokens;
        std::string ns;
    };
    struct Entry {
        std::string ns;
        std::vector<Token> prefix;
        size_t block;
        uint64_t hash, age;
    };
    const size_t block_size;
    std::vector<Block> blocks;
    std::vector<Entry> entries;
    uint64_t clock = 0;
    bool collide = false, enabled = true;
    explicit PagedCache(size_t count = 256, size_t size = 16) : block_size(size), blocks(count) {
        if (!count || !size)
            throw std::invalid_argument("cache capacity");
        for (auto &b : blocks)
            b.kv.reserve(size);
    }
    uint64_t hash(const std::string &ns, const std::vector<Token> &t) const {
        return collide ? 0 : prefix_hash(ns, t);
    }
    size_t allocate() {
        for (size_t i = 0; i < blocks.size(); ++i)
            if (!blocks[i].refs) {
                blocks[i].refs = 1;
                blocks[i].kv.clear();
                return i;
            }
        auto victim = entries.end();
        for (auto it = entries.begin(); it != entries.end(); ++it)
            if (blocks[it->block].refs == 1 && (victim == entries.end() || it->age < victim->age))
                victim = it;
        if (victim == entries.end())
            throw std::runtime_error("kv_exhausted");
        size_t id = victim->block;
        entries.erase(victim);
        blocks[id].kv.clear();
        return id;
    }
    size_t acquire(Sequence &s, const std::string &ns, const std::vector<Token> &prompt) {
        if (!s.table.empty())
            throw std::logic_error("sequence not empty");
        s.ns = ns;
        if (!enabled)
            return 0;
        // Leave the last token to recompute logits, including exact full-prefix hits.
        for (size_t n = block_size; n < prompt.size(); n += block_size) {
            std::vector<Token> p(prompt.begin(), prompt.begin() + n);
            auto h = hash(ns, p);
            auto it = std::find_if(entries.begin(), entries.end(), [&](auto &e) {
                return e.hash == h && e.ns == ns && e.prefix == p;
            });
            if (it == entries.end())
                break;
            ++blocks[it->block].refs;
            it->age = ++clock;
            s.table.push_back(it->block);
            s.tokens = std::move(p);
        }
        return s.tokens.size();
    }
    void append(Sequence &s, Token token, const KV &computed) {
        if (s.tokens.size() % block_size == 0)
            s.table.push_back(allocate());
        auto &b = blocks[s.table.back()];
        if (b.refs != 1)
            throw std::logic_error("mutable shared block");
        b.kv.push_back(computed);
        s.tokens.push_back(token);
    }
    void publish(Sequence &s) {
        if (!enabled)
            return;
        for (size_t n = block_size; n <= s.tokens.size(); n += block_size) {
            std::vector<Token> prefix(s.tokens.begin(), s.tokens.begin() + n);
            auto h = hash(s.ns, prefix);
            auto it = std::find_if(entries.begin(), entries.end(), [&](auto &e) {
                return e.hash == h && e.ns == s.ns && e.prefix == prefix;
            });
            if (it != entries.end()) {
                it->age = ++clock;
                continue;
            }
            size_t id = s.table[n / block_size - 1];
            ++blocks[id].refs;
            entries.push_back({s.ns, std::move(prefix), id, h, ++clock});
        }
    }
    Vec attend(const Sequence &s, const Vec &q) const {
        // Physical block-table traversal, no contiguous KV copy.
        double max = -1e300, z = 0;
        Vec out{};
        for (auto id : s.table)
            for (auto &x : blocks.at(id).kv) {
                double v = 0;
                for (size_t j = 0; j < 8; ++j)
                    v += q[j] * x.k[j] / std::sqrt(8.);
                max = std::max(max, v);
            }
        for (auto id : s.table)
            for (auto &x : blocks.at(id).kv) {
                double v = 0;
                for (size_t j = 0; j < 8; ++j)
                    v += q[j] * x.k[j] / std::sqrt(8.);
                double w = std::exp(v - max);
                z += w;
                for (size_t j = 0; j < 8; ++j)
                    out[j] += w * x.v[j];
            }
        if (!z)
            throw std::logic_error("empty attention");
        for (auto &x : out)
            x /= z;
        return out;
    }
    void release(Sequence &s) {
        for (auto id : s.table) {
            if (!blocks[id].refs)
                throw std::logic_error("double release");
            --blocks[id].refs;
        }
        s.table.clear();
        s.tokens.clear();
    }
    size_t used() const {
        return std::count_if(blocks.begin(), blocks.end(), [](auto &b) { return b.refs != 0; });
    }
    void check(const std::vector<const Sequence *> &sequences) const {
        std::vector<size_t> counts(blocks.size());
        for (auto &e : entries) {
            ++counts.at(e.block);
            if (blocks[e.block].kv.size() != block_size)
                throw std::logic_error("partial published");
        }
        for (auto *s : sequences) {
            if (s->table.size() != (s->tokens.size() + block_size - 1) / block_size)
                throw std::logic_error("table length");
            for (auto id : s->table)
                ++counts.at(id);
        }
        for (size_t i = 0; i < blocks.size(); ++i)
            if (counts[i] != blocks[i].refs)
                throw std::logic_error("reference invariant");
    }
};
} // namespace cluster
