#pragma once
#include "backend.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
namespace cluster {
using Clock = std::chrono::steady_clock;
enum class State { queued, prefill, decode, finished, cancelled, failed };
struct Event {
    std::string type, text, reason;
    size_t prompt = 0, completion = 0, reused = 0;
    double queue_ms = 0;
};
struct Request {
    std::string prompt, ns;
    std::vector<Token> input_tokens;
    size_t max_tokens;
    Clock::time_point deadline, created = Clock::now();
    std::atomic<bool> cancel{false};
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    std::optional<Event> terminal;
    bool emit(Event e) {
        std::lock_guard lock(mutex);
        if (events.size() >= 64) {
            cancel = true;
            return false;
        }
        events.push_back(std::move(e));
        cv.notify_one();
        return true;
    }
    void finish(Event e) {
        std::lock_guard lock(mutex);
        terminal = std::move(e);
        done = true;
        cv.notify_all();
    }
    std::optional<Event> next(std::chrono::milliseconds wait = std::chrono::milliseconds(100)) {
        std::unique_lock lock(mutex);
        cv.wait_for(lock, wait, [&] { return !events.empty() || done; });
        if (!events.empty()) {
            auto e = events.front();
            events.pop_front();
            return e;
        }
        if (terminal) {
            auto e = terminal;
            terminal.reset();
            return e;
        }
        return {};
    }
};
struct Config {
    size_t slots = 8, queue = 32, context = 2048, budget = 128, chunk = 32;
    // P3 (2026-12-22): when true, a prefill is scheduled only if its whole next chunk
    // (min(chunk, remaining prompt)) fits in the step's remaining budget; otherwise it waits
    // for a later step. Requires budget >= chunk + slots so the first prefill always fits next
    // to a full set of decoders. When false (legacy, default), a prefill takes whatever budget
    // is left, so chunk sizes vary with the number of decoders (kept for P0.2/P1 baselines).
    bool whole_chunks = false;
};
class Scheduler {
    struct Sequence {
        std::shared_ptr<Request> req;
        std::vector<Token> tokens;
        size_t pos = 0, generated = 0, reused = 0;
        int id;
        Token next = 0;
        State state = State::prefill;
        double queue_ms = 0;
    };
    Backend &backend_;
    Config cfg_;
    std::mutex mutex_;
    std::condition_variable work_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::vector<Sequence> active_;
    size_t cursor_ = 0;
    void finish(Sequence &s, const std::string &reason, bool error = false) {
        backend_.release(s.id);
        s.state =
            reason == "cancelled" ? State::cancelled : (error ? State::failed : State::finished);
        s.req->finish({error ? "error" : "done", "", reason, s.tokens.size(), s.generated, s.reused,
                       s.queue_ms});
        completed++;
    }

  public:
    std::atomic<size_t> active{0}, queued{0}, completed{0}, reused{0}, batches{0}, tokens{0},
        max_batch{0};
    std::atomic<bool> draining{false};
    Scheduler(Backend &b, Config cfg = {}) : backend_(b), cfg_(cfg) {
        if (!cfg.slots || !cfg.queue || !cfg.context || cfg.budget < cfg.slots || !cfg.chunk)
            throw std::invalid_argument("scheduler configuration");
        if (cfg.whole_chunks && cfg.budget < cfg.chunk + cfg.slots)
            throw std::invalid_argument("whole_chunks requires budget >= chunk + slots");
    }
    ~Scheduler() {
        shutdown();
    }
    std::shared_ptr<Request> submit(std::string prompt, std::string ns, size_t max_tokens,
                                    int timeout_ms = 30000) {
        if (prompt.empty() || prompt.size() > 65536 || ns.size() > 256 || !max_tokens ||
            max_tokens > cfg_.context || timeout_ms < 1 || timeout_ms > 300000)
            throw std::invalid_argument("invalid request bounds");
        auto r = std::make_shared<Request>();
        r->prompt = std::move(prompt);
        r->ns = std::move(ns);
        r->max_tokens = max_tokens;
        r->deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        std::lock_guard lock(mutex_);
        if (draining || pending_.size() >= cfg_.queue)
            throw std::runtime_error("overloaded");
        pending_.push_back(r);
        queued = pending_.size();
        work_cv_.notify_one();
        return r;
    }
    std::shared_ptr<Request> submit_tokens(std::vector<Token> input, std::string ns,
                                           size_t max_tokens, int timeout_ms = 30000) {
        if (input.empty() || input.size() > cfg_.context)
            throw std::invalid_argument("context_limit");
        // Enqueue atomically with tokens already assigned.
        auto r = std::make_shared<Request>();
        r->input_tokens = std::move(input);
        r->ns = std::move(ns);
        r->max_tokens = max_tokens;
        r->deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        if (r->ns.size() > 256 || !max_tokens || max_tokens > cfg_.context || timeout_ms < 1 ||
            timeout_ms > 300000)
            throw std::invalid_argument("invalid request bounds");
        std::lock_guard lock(mutex_);
        if (draining || pending_.size() >= cfg_.queue)
            throw std::runtime_error("overloaded");
        pending_.push_back(r);
        queued = pending_.size();
        work_cv_.notify_one();
        return r;
    }
    // Owner thread only. Returns immediately when there is work; otherwise blocks until a
    // submission, drain/shutdown, or `max` elapses (bounds cancellation/deadline/status latency).
    void wait_for_work(std::chrono::milliseconds max) {
        std::unique_lock lock(mutex_);
        if (!active_.empty() || !pending_.empty() || draining)
            return;
        work_cv_.wait_for(lock, max, [&] { return !pending_.empty() || draining.load(); });
    }
    // Measured head-of-line wait: age of the oldest request not yet admitted (0 if none).
    double pending_age_ms() {
        std::lock_guard lock(mutex_);
        if (pending_.empty())
            return 0;
        return std::chrono::duration<double, std::milli>(Clock::now() - pending_.front()->created).count();
    }
    void tick() {
        // Only the owner thread calls tick/shutdown; submit and cancellation may run concurrently.
        {
            std::lock_guard lock(mutex_);
            for (auto it = pending_.begin(); it != pending_.end();) {
                auto &r = *it;
                if (r->cancel || Clock::now() >= r->deadline) {
                    r->finish({"error", "", r->cancel ? "cancelled" : "deadline"});
                    it = pending_.erase(it);
                    completed++;
                } else
                    ++it;
            }
            while (active_.size() < cfg_.slots && !pending_.empty()) {
                auto r = pending_.front();
                pending_.pop_front();
                int id = 0;
                while (std::any_of(active_.begin(), active_.end(),
                                   [&](auto &s) { return s.id == id; }))
                    ++id;
                try {
                    auto t =
                        r->input_tokens.empty() ? backend_.tokenize(r->prompt) : r->input_tokens;
                    if (t.empty() || t.size() + r->max_tokens > cfg_.context)
                        throw std::runtime_error("context_limit");
                    size_t hit = backend_.begin(id, t, r->ns);
                    if (hit >= t.size())
                        throw std::logic_error("missing logits replay");
                    active_.push_back(
                        {r, std::move(t), hit, 0, hit, id, 0, State::prefill,
                         std::chrono::duration<double, std::milli>(Clock::now() - r->created)
                             .count()});
                    reused += hit;
                } catch (const std::exception &e) {
                    backend_.release(id);
                    r->finish({"error", "", e.what()});
                    completed++;
                }
            }
            queued = pending_.size();
        }
        for (auto &s : active_)
            if (s.req->cancel || Clock::now() >= s.req->deadline)
                finish(s, s.req->cancel ? "cancelled" : "deadline", true);
        std::vector<Input> batch;
        std::vector<size_t> counts(active_.size());
        // Decode gets one token per round. Rotating prefill gives bounded service even under
        // saturation.
        for (size_t k = 0; k < active_.size(); ++k) {
            size_t i = (cursor_ + k) % active_.size();
            auto &s = active_[i];
            if (s.state == State::decode && batch.size() < cfg_.budget) {
                batch.push_back({s.id, s.next, int(s.pos), true});
                counts[i] = 1;
            }
        }
        for (size_t k = 0; k < active_.size(); ++k) {
            size_t i = (cursor_ + k) % active_.size();
            auto &s = active_[i];
            if (s.state != State::prefill)
                continue;
            size_t want = std::min(cfg_.chunk, s.tokens.size() - s.pos);
            size_t room = cfg_.budget - batch.size();
            if (cfg_.whole_chunks && want > room)
                continue; // whole chunk does not fit this step; rotation gives it priority later
            size_t n = std::min(want, room);
            counts[i] = n;
            for (size_t j = 0; j < n; ++j)
                batch.push_back(
                    {s.id, s.tokens[s.pos + j], int(s.pos + j), s.pos + j + 1 == s.tokens.size()});
        }
        if (!active_.empty())
            cursor_ = (cursor_ + 1) % active_.size();
        if (!batch.empty()) {
            batches++;
            tokens += batch.size();
            max_batch = std::max(max_batch.load(), batch.size());
            try {
                backend_.evaluate(batch);
                for (size_t i = 0; i < active_.size(); ++i) {
                    auto &s = active_[i];
                    if (!counts[i])
                        continue;
                    s.pos += counts[i];
                    if (s.state == State::prefill && s.pos < s.tokens.size())
                        continue;
                    if (s.state == State::prefill)
                        backend_.retain(s.id, s.tokens, s.req->ns);
                    s.state = State::decode;
                    s.next = backend_.sample(s.id);
                    if (backend_.eos(s.next)) {
                        finish(s, "stop");
                        continue;
                    }
                    ++s.generated;
                    s.req->emit({"token", backend_.piece(s.next), "", s.tokens.size(), s.generated,
                                 s.reused, s.queue_ms});
                    if (s.generated >= s.req->max_tokens)
                        finish(s, "length");
                }
            } catch (const std::exception &e) {
                for (auto &s : active_)
                    if (s.state == State::prefill || s.state == State::decode)
                        finish(s, e.what(), true);
            }
        }
        std::erase_if(active_, [](auto &s) {
            return s.state == State::finished || s.state == State::failed ||
                   s.state == State::cancelled;
        });
        active = active_.size();
    }
    void shutdown() {
        draining = true;
        work_cv_.notify_all();
        std::lock_guard lock(mutex_);
        for (auto &r : pending_)
            r->finish({"error", "", "shutdown"});
        pending_.clear();
        queued = 0;
        for (auto &s : active_)
            finish(s, "shutdown", true);
        active_.clear();
        active = 0;
    }
};
} // namespace cluster
