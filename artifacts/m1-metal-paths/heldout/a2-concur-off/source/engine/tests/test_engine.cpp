#include "cluster/scheduler.hpp"
#include <iostream>
#include <map>
#include <set>
#include <random>
#include <thread>
using namespace cluster;
static int passed = 0, failed = 0;
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x))                                                                                  \
            throw std::runtime_error(std::string("check: ") + #x);                                 \
    } while (0)
static void test(const char *name, const std::function<void()> &fn) {
    try {
        fn();
        ++passed;
        std::cout << "PASS " << name << "\n";
    } catch (const std::exception &e) {
        ++failed;
        std::cerr << "FAIL " << name << ": " << e.what() << "\n";
    }
}
static std::vector<Event> drain(std::shared_ptr<Request> r) {
    std::vector<Event> out;
    while (auto e = r->next(std::chrono::milliseconds(0)))
        out.push_back(*e);
    return out;
}
static std::string output(Backend &b, int chunk, bool parallel = false) {
    Config c;
    c.chunk = chunk;
    Scheduler s(b, c);
    auto a = s.submit("A stable inference fixture.", "model/tenant", 8);
    auto x = parallel ? s.submit("Unrelated prompt.", "model/tenant", 3) : nullptr;
    for (int i = 0; i < 1000 && !a->done; ++i)
        s.tick();
    CHECK(a->done);
    std::string text;
    for (auto &e : drain(a)) {
        CHECK(e.type != "error");
        text += e.text;
    }
    return text;
}
// P3: records how many tokens each sequence contributed to each evaluated batch.
struct RecordingBackend : FakeBackend {
    std::vector<std::map<int, size_t>> batches;
    void evaluate(const std::vector<Input> &batch) override {
        std::map<int, size_t> m;
        for (auto &i : batch)
            m[i.seq]++;
        batches.push_back(m);
        FakeBackend::evaluate(batch);
    }
};
// Starts d long-running decoders, then one long prompt (301 tokens); returns the long
// prompt's prefill chunk sizes and checks every step's batch stays within budget.
static std::vector<size_t> chunks_with_decoders(size_t d, size_t chunk, size_t budget, bool whole) {
    RecordingBackend b;
    Config c;
    c.chunk = chunk;
    c.budget = budget;
    c.whole_chunks = whole;
    Scheduler s(b, c);
    std::vector<std::shared_ptr<Request>> dec;
    for (size_t i = 0; i < d; ++i)
        dec.push_back(s.submit(std::string(1, char('a' + i)), "m/d" + std::to_string(i), 500));
    for (int i = 0; i < 3; ++i)
        s.tick();
    std::set<int> decoders;
    for (auto &kv : b.seqs)
        decoders.insert(kv.first);
    CHECK(decoders.size() == d);
    b.batches.clear();
    auto r = s.submit(std::string(300, 'z'), "m/long", 2);
    std::vector<size_t> out;
    for (int i = 0; i < 50 && !r->done; ++i) {
        s.tick();
        for (auto &r2 : dec)
            drain(r2);
    }
    CHECK(r->done);
    for (auto &m : b.batches) {
        size_t total = 0, decode = 0;
        for (auto &kv : m) {
            total += kv.second;
            if (decoders.count(kv.first)) {
                CHECK(kv.second == 1);
                ++decode;
            } else if (out.size() < 3 || kv.second > 1)
                out.push_back(kv.second);
        }
        CHECK(total <= budget);
        CHECK(decode == d); // decoders are never displaced by prefill
        if (out.size() >= 3 && out[0] + out[1] + out[2] >= 301)
            break;
    }
    for (auto &x : dec)
        x->cancel = true;
    s.tick();
    return out;
}
int main(int argc, char **argv) {
    test("whole_chunks_config_requires_chunk_plus_slots", [] {
        FakeBackend b;
        Config c;
        c.chunk = 128;
        c.budget = 135;
        c.whole_chunks = true;
        bool threw = false;
        try {
            Scheduler s(b, c);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw);
        c.budget = 136;
        Scheduler ok(b, c);
    });
    test("whole_chunks_full_128_with_0_to_7_decoders", [] {
        for (size_t d = 0; d <= 7; ++d) {
            auto got = chunks_with_decoders(d, 128, 136, true);
            CHECK(got.size() >= 3);
            CHECK(got[0] == 128 && got[1] == 128 && got[2] == 45);
        }
    });
    test("legacy_chunk128_budget128_shrinks_with_decoders", [] {
        // Documents the legacy behaviour P3 fixes: chunk = 128 - d when d sequences decode.
        for (size_t d = 0; d <= 7; ++d) {
            auto got = chunks_with_decoders(d, 128, 128, false);
            CHECK(!got.empty() && got[0] == 128 - d);
        }
    });
    test("legacy_chunk32_unchanged", [] {
        for (size_t d = 0; d <= 7; ++d) {
            auto got = chunks_with_decoders(d, 32, 128, false);
            CHECK(got.size() >= 3 && got[0] == 32 && got[1] == 32 && got[2] == 32);
        }
    });
    test("whole_chunks_multiple_prefills_no_partial_no_starvation", [] {
        RecordingBackend b;
        Config c;
        c.chunk = 128;
        c.budget = 136;
        c.whole_chunks = true;
        Scheduler s(b, c);
        std::vector<std::shared_ptr<Request>> rs;
        for (int i = 0; i < 3; ++i) // three long-running decoders
            rs.push_back(s.submit(std::string(1, char('a' + i)), "m/d" + std::to_string(i), 60));
        s.tick();
        s.tick();
        b.batches.clear();
        for (int i = 0; i < 5; ++i) // five prompts of 301 tokens arrive together
            rs.push_back(s.submit(std::string(300, char('k' + i)), "m/p" + std::to_string(i), 3));
        std::map<int, size_t> remaining;
        std::map<int, size_t> waiting; // consecutive steps a started prefill went unserved
        size_t max_wait = 0;
        for (int step = 0; step < 400; ++step) {
            std::set<int> before;
            for (auto &kv : b.seqs)
                before.insert(kv.first);
            s.tick();
            for (auto &r : rs)
                drain(r);
            if (b.batches.empty())
                continue;
            auto &m = b.batches.back();
            size_t total = 0;
            for (auto &kv : m)
                total += kv.second;
            CHECK(total <= 136);
            for (auto &kv : m) {
                if (kv.second == 1 && (!remaining.count(kv.first) || !remaining[kv.first]))
                    continue; // decode token (original decoder, or a prompt past prefill)
                if (!remaining.count(kv.first))
                    remaining[kv.first] = 301;
                CHECK(kv.second == std::min<size_t>(128, remaining[kv.first]));
                remaining[kv.first] -= kv.second;
            }
            for (auto &kv : remaining)
                if (kv.second > 0) {
                    waiting[kv.first] = m.count(kv.first) ? 0 : waiting[kv.first] + 1;
                    max_wait = std::max(max_wait, waiting[kv.first]);
                }
            bool all = true;
            for (auto &r : rs)
                all = all && r->done;
            if (all)
                break;
        }
        for (auto &r : rs)
            CHECK(r->done);
        CHECK(remaining.size() == 5);
        for (auto &kv : remaining)
            CHECK(kv.second == 0);
        CHECK(max_wait <= 8); // rotation serves every started prefill within one slot cycle
        CHECK(b.seqs.empty());
    });
    test("single_no_duplicate_first_token", [] {
        FakeBackend b;
        Scheduler s(b);
        auto r = s.submit("abc", "m/t", 3);
        for (int i = 0; i < 10; ++i)
            s.tick();
        auto e = drain(r);
        CHECK(e.size() == 4);
        CHECK(e[0].text == "E");
        CHECK(e[1].text == "F");
        CHECK(e[2].text == "G");
        CHECK(e[3].reason == "length");
        CHECK(b.seqs.empty());
    });
    test("mixed_requests_budget_fairness", [] {
        FakeBackend b;
        Config c;
        c.slots = 4;
        c.budget = 4;
        c.chunk = 2;
        Scheduler s(b, c);
        std::vector<std::shared_ptr<Request>> rs;
        for (int i = 0; i < 20; ++i)
            rs.push_back(s.submit(std::string(i * 5 + 1, 'a'), "m/t", i % 9 + 1));
        for (int i = 0; i < 2000; ++i)
            s.tick();
        CHECK(s.max_batch <= 4);
        for (auto r : rs) {
            CHECK(r->done);
            auto es = drain(r);
            CHECK(es.back().type == "done");
            CHECK(es.size() == r->max_tokens + 1);
        }
        CHECK(b.seqs.empty());
    });
    test("cancel_queued_and_active", [] {
        FakeBackend b;
        Config c;
        c.slots = 1;
        c.chunk = 1;
        Scheduler s(b, c);
        auto a = s.submit("abcdef", "m/t", 20);
        auto q = s.submit("queued", "m/t", 20);
        q->cancel = true;
        s.tick();
        a->cancel = true;
        s.tick();
        CHECK(drain(q).back().reason == "cancelled");
        CHECK(drain(a).back().reason == "cancelled");
        CHECK(b.seqs.empty());
    });
    test("deadline", [] {
        FakeBackend b;
        Scheduler s(b);
        auto r = s.submit("abc", "m/t", 5, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        s.tick();
        CHECK(drain(r).back().reason == "deadline");
    });
    test("oversized_context", [] {
        FakeBackend b;
        Config c;
        c.context = 10;
        Scheduler s(b, c);
        auto r = s.submit("123456789", "m/t", 2);
        s.tick();
        CHECK(drain(r).back().reason == "context_limit");
    });
    test("queue_overflow", [] {
        FakeBackend b;
        Config c;
        c.queue = 1;
        Scheduler s(b, c);
        s.submit("a", "m/t", 1);
        bool threw = false;
        try {
            s.submit("b", "m/t", 1);
        } catch (...) {
            threw = true;
        }
        CHECK(threw);
    });
    test("backend_failure_reclaims", [] {
        FakeBackend b;
        Scheduler s(b);
        auto r = s.submit("abc", "m/t", 3);
        b.fail = true;
        s.tick();
        CHECK(drain(r).back().type == "error");
        CHECK(b.seqs.empty());
        b.fail = false;
        CHECK(!output(b, 2).empty());
    });
    test("slow_consumer_bounded", [] {
        FakeBackend b;
        Scheduler s(b);
        auto r = s.submit("abc", "m/t", 200);
        for (int i = 0; i < 300; ++i)
            s.tick();
        CHECK(r->done);
        CHECK(r->events.size() <= 64);
        CHECK(r->terminal->reason == "cancelled");
        CHECK(b.seqs.empty());
    });
    test("graceful_shutdown", [] {
        FakeBackend b;
        Scheduler s(b);
        auto r = s.submit("abc", "m/t", 20);
        s.tick();
        s.shutdown();
        CHECK(r->done);
        CHECK(b.seqs.empty());
        bool threw = false;
        try {
            s.submit("a", "m/t", 1);
        } catch (...) {
            threw = true;
        }
        CHECK(threw);
    });
    test("allocation_release_partial", [] {
        PagedCache c(4, 4);
        PagedCache::Sequence s;
        c.acquire(s, "m/t", {1});
        c.append(s, 1, project(1, 0));
        c.publish(s);
        CHECK(c.entries.empty());
        c.check({&s});
        c.release(s);
        CHECK(c.used() == 0);
    });
    test("shared_refcounts_full_hit", [] {
        PagedCache c(4, 2);
        PagedCache::Sequence a, b;
        c.acquire(a, "m/t", {1, 2, 3});
        for (int i = 1; i <= 2; ++i)
            c.append(a, i, project(i, i - 1));
        c.publish(a);
        CHECK(c.blocks[a.table[0]].refs == 2);
        CHECK(c.acquire(b, "m/t", {1, 2, 3}) == 2);
        CHECK(c.blocks[a.table[0]].refs == 3);
        c.check({&a, &b});
        c.release(a);
        c.release(b);
        c.check({});
        CHECK(c.used() == 1);
    });
    test("exact_boundary_replays_last_block", [] {
        PagedCache c(4, 2);
        PagedCache::Sequence a, b;
        c.acquire(a, "m/t", {1, 2});
        c.append(a, 1, project(1, 0));
        c.append(a, 2, project(2, 1));
        c.publish(a);
        c.release(a);
        CHECK(c.acquire(b, "m/t", {1, 2}) == 0);
    });
    test("namespace_collision_isolation", [] {
        PagedCache c(8, 2);
        c.collide = true;
        PagedCache::Sequence a;
        c.acquire(a, "model/tenant", {1, 2, 3});
        c.append(a, 1, project(1, 0));
        c.append(a, 2, project(2, 1));
        c.publish(a);
        c.release(a);
        for (auto ns : {"other/tenant", "model/other", "model/tenant"}) {
            PagedCache::Sequence b;
            CHECK(c.acquire(b, ns, {9, 2, 3}) == 0);
            c.release(b);
        }
        for (auto ns : {"other/tenant", "model/other"}) {
            PagedCache::Sequence b;
            CHECK(c.acquire(b, ns, {1, 2, 3}) == 0);
        }
    });
    test("lru_pinned_exhaustion", [] {
        PagedCache c(2, 1);
        PagedCache::Sequence a, b;
        c.acquire(a, "a", {1});
        c.append(a, 1, project(1, 0));
        c.publish(a);
        c.acquire(b, "b", {2});
        c.append(b, 2, project(2, 0));
        c.publish(b);
        bool threw = false;
        try {
            c.allocate();
        } catch (...) {
            threw = true;
        }
        CHECK(threw);
        c.release(a);
        auto id = c.allocate();
        CHECK(id != b.table[0]);
        --c.blocks[id].refs;
        c.check({&b});
        c.release(b);
    });
    test("eviction_order", [] {
        PagedCache c(2, 1);
        for (int t : {1, 2}) {
            PagedCache::Sequence s;
            c.acquire(s, "m", {t});
            c.append(s, t, project(t, 0));
            c.publish(s);
            c.release(s);
        }
        PagedCache::Sequence hit;
        CHECK(c.acquire(hit, "m", {1, 3}) == 1);
        c.release(hit);
        auto id = c.allocate();
        --c.blocks[id].refs;
        CHECK(c.entries.size() == 1);
        CHECK(c.entries[0].prefix[0] == 1);
        c.check({});
    });
    test("randomized_cache_invariants", [] {
        std::mt19937 rng(42);
        PagedCache c(32, 4);
        std::vector<PagedCache::Sequence> seq(8);
        for (int k = 0; k < 3000; ++k) {
            auto &s = seq[rng() % 8];
            if (rng() % 3 == 0)
                c.release(s);
            else {
                if (s.ns.empty())
                    s.ns = "m/" + std::to_string(rng() % 3);
                try {
                    c.append(s, rng() % 256, project(k, s.tokens.size()));
                    c.publish(s);
                } catch (const std::runtime_error &) {
                    c.release(s);
                }
            }
            std::vector<const PagedCache::Sequence *> refs;
            for (auto &s : seq)
                refs.push_back(&s);
            c.check(refs);
        }
        for (auto &s : seq)
            c.release(s);
        c.check({});
    });
    test("paged_contiguous_causal_fragmentation", [] {
        std::mt19937 rng(21);
        PagedCache c(64, 4);
        PagedCache::Sequence junk, s;
        c.acquire(junk, "junk", {1});
        for (int i = 0; i < 11; ++i)
            c.append(junk, i, project(i, i));
        c.acquire(s, "m", {1});
        std::vector<KV> contiguous;
        for (int i = 0; i < 85; ++i) {
            Token t = rng() % 1000;
            auto kv = project(t, i);
            c.append(s, t, kv);
            contiguous.push_back(kv);
            auto a = c.attend(s, kv.k), b = attention(kv.k, contiguous);
            for (int j = 0; j < 8; ++j)
                CHECK(std::abs(a[j] - b[j]) < 1e-12);
            if (i == 5)
                c.release(junk);
        }
        c.release(s);
    });
    test("cached_uncached_logits_partial_full", [] {
        for (int n : {16, 17, 32, 33, 65}) {
            ReferenceBackend b;
            std::vector<Token> prompt(n);
            for (int i = 0; i < n; ++i)
                prompt[i] = i + 1;
            auto run = [&](int id) {
                size_t hit = b.begin(id, prompt, "m/t");
                std::vector<Input> in;
                for (size_t j = hit; j < prompt.size(); ++j)
                    in.push_back({id, prompt[j], int(j), j + 1 == prompt.size()});
                b.evaluate(in);
                return b.logits.at(id);
            };
            auto x = run(0);
            b.release(0);
            auto y = run(1);
            for (int j = 0; j < 8; ++j)
                CHECK(std::abs(x[j] - y[j]) < 1e-12);
            b.release(1);
        }
    });
    test("batched_chunk_equivalence", [] {
        ReferenceBackend a, b, c;
        CHECK(output(a, 1) == output(b, 7, true));
        CHECK(output(a, 1) == output(c, 32));
    });
    test("randomized_scheduler_whole_chunks", [] {
        std::mt19937 rng(11);
        FakeBackend b;
        Config c;
        c.chunk = 128;
        c.budget = 136;
        c.whole_chunks = true;
        Scheduler s(b, c);
        std::vector<std::shared_ptr<Request>> rs;
        for (int i = 0; i < 1000; ++i) {
            if (i % 3 == 0) {
                try {
                    rs.push_back(s.submit(std::string(rng() % 400 + 1, char('a' + rng() % 26)),
                                          "m/t", rng() % 30 + 1));
                } catch (...) {
                }
            }
            if (!rs.empty() && rng() % 4 == 0)
                rs[rng() % rs.size()]->cancel = true;
            s.tick();
            for (auto r : rs)
                drain(r);
        }
        for (int i = 0; i < 2000; ++i) {
            s.tick();
            for (auto r : rs)
                drain(r);
        }
        CHECK(s.max_batch <= 136);
        CHECK(!s.active);
        CHECK(!s.queued);
        CHECK(b.seqs.empty());
        b.cache.check({});
    });
    test("randomized_scheduler", [] {
        std::mt19937 rng(7);
        FakeBackend b;
        Scheduler s(b);
        std::vector<std::shared_ptr<Request>> rs;
        for (int i = 0; i < 1000; ++i) {
            if (i % 3 == 0) {
                try {
                    rs.push_back(s.submit(std::string(rng() % 80 + 1, 'x'), "m/t", rng() % 30 + 1));
                } catch (...) {
                }
            }
            if (!rs.empty() && rng() % 4 == 0)
                rs[rng() % rs.size()]->cancel = true;
            s.tick();
            for (auto r : rs)
                drain(r);
        }
        for (int i = 0; i < 1000; ++i) {
            s.tick();
            for (auto r : rs)
                drain(r);
        }
        CHECK(!s.active);
        CHECK(!s.queued);
        CHECK(b.seqs.empty());
        b.cache.check({});
    });
    test("partial_failure_does_not_publish", [] {
        FakeBackend b;
        b.fail_after = 16;
        Config c;
        c.chunk = 32;
        Scheduler s(b, c);
        auto r = s.submit(std::string(40, 'x'), "m/t", 4);
        s.tick();
        CHECK(drain(r).back().type == "error");
        CHECK(b.cache.entries.empty());
        CHECK(b.seqs.empty());
        b.cache.check({});
        b.fail_after = -1;
        CHECK(!output(b, 16).empty());
    });
    test("concurrent_submit_cancel_stream", [] {
        FakeBackend b;
        Scheduler s(b);
        std::atomic<bool> running{true};
        std::thread owner([&] {
            while (running) {
                s.tick();
                std::this_thread::yield();
            }
        });
        std::vector<std::thread> clients;
        std::atomic<int> done{0};
        for (int k = 0; k < 4; ++k)
            clients.emplace_back([&, k] {
                for (int n = 0; n < 50; ++n) {
                    std::shared_ptr<Request> r;
                    while (!r) {
                        try {
                            r = s.submit("concurrent fixture " + std::to_string(k), "m/t", 5);
                        } catch (...) {
                            std::this_thread::yield();
                        }
                    }
                    if (n % 3 == 0)
                        r->cancel = true;
                    for (;;) {
                        auto e = r->next();
                        if (e && e->type != "token") {
                            ++done;
                            break;
                        }
                    }
                }
            });
        for (auto &t : clients)
            t.join();
        running = false;
        owner.join();
        s.shutdown();
        CHECK(done == 200);
        CHECK(b.seqs.empty());
        b.cache.check({});
    });
#ifdef WITH_LLAMA
    if (argc > 1)
        test("real_model_batch_chunks_prefix", [&] {
            auto b = make_llama(argv[1], 8, 512, 128, 0, true);
            auto x = output(*b, 16);
            CHECK(!x.empty());
            CHECK(x == output(*b, 7, true));
            auto uncached = make_llama(argv[1], 8, 512, 128, 0, false);
            CHECK(x == output(*uncached, 32));
            std::cout << "REAL_OUTPUT " << x << "\n";
        });
    if (argc > 1)
        test("real_logits_template_and_prefix", [&] {
            auto b = make_llama(argv[1], 8, 512, 128, 0, true);
            b->capture_scores(true);
            auto rendered = b->chat({{"user", "Hello"}});
            CHECK(rendered.find(
                      "<|im_start|>system\nYou are a helpful AI assistant named SmolLM") == 0);
            auto explicit_system = b->chat({{"system", "Explicit."}, {"user", "Hello"}});
            CHECK(explicit_system.find("trained by Hugging Face") == std::string::npos);
            std::string prompt;
            for (int i = 0; i < 8; ++i)
                prompt += "You are a careful assistant. Give a brief factual answer. ";
            prompt += " What is a cache?";
            auto tokens = b->tokenize(b->chat({{"user", prompt}}));
            CHECK(tokens.size() == 132);
            auto run = [&](int chunk, bool parallel, bool retain, const std::string &ns) {
                size_t pos = b->begin(0, tokens, ns);
                if (parallel)
                    CHECK(b->begin(1, tokens, ns) == pos);
                while (pos < tokens.size()) {
                    std::vector<Input> in;
                    size_t n = std::min(size_t(chunk), tokens.size() - pos);
                    for (int seq = 0; seq < (parallel ? 2 : 1); ++seq)
                        for (size_t j = 0; j < n; ++j)
                            in.push_back(
                                {seq, tokens[pos + j], int(pos + j), pos + j + 1 == tokens.size()});
                    b->evaluate(in);
                    pos += n;
                }
                auto scores = b->scores(0);
                if (retain)
                    b->retain(0, tokens, ns);
                b->release(0);
                if (parallel)
                    b->release(1);
                return scores;
            };
            auto a = run(32, false, true, "m/t"), cached = run(7, false, false, "m/t"),
                 batched = run(32, true, false, "m/new"), single = run(1, false, false, "m/other");
            for (auto *compared : {&cached, &batched, &single}) {
                double max_error = 0;
                for (size_t i = 0; i < a.size(); ++i)
                    max_error = std::max(max_error, double(std::abs(a[i] - (*compared)[i])));
                std::cout << "REAL_LOGITS_MAX_ABS " << max_error << "\n";
                CHECK(max_error < 1e-3);
            }
        });
#endif
    std::cout << passed << " passed, " << failed << " failed\n";
    return failed ? 1 : 0;
}
