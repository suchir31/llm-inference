#include <cstdlib>
#include "cluster/scheduler.hpp"
#include "httplib.h"
#include "json.hpp"
#include <csignal>
#include <iostream>
#include <random>
#include <thread>
using namespace cluster;
using json = nlohmann::json;
static volatile std::sig_atomic_t stopping = 0;
static void stop_signal(int) {
    stopping = 1;
}
static std::string hex(const std::string &s) {
    static const char *digits = "0123456789abcdef";
    std::string out;
    for (unsigned char c : s) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}
int main(int argc, char **argv) {
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 == argc)
                throw std::invalid_argument("flags need values");
            args[argv[i]] = argv[i + 1];
        }
        auto get = [&](std::string key, std::string value) {
            return args.count(key) ? args[key] : value;
        };
        const std::vector<std::string> allowed = {
            "--backend",    "--port",  "--bind",    "--model",  "--fingerprint",
            "--slots",      "--queue", "--context", "--budget", "--chunk",
            "--gpu-layers", "--cache", "--tick-ms", "--whole-chunks", "--retained"};
        for (auto &[k, v] : args)
            if (std::find(allowed.begin(), allowed.end(), k) == allowed.end())
                throw std::invalid_argument("unknown flag " + k);
        auto number = [&](std::string k, int d, int hi) {
            int n = std::stoi(get(k, std::to_string(d)));
            if (n < 1 || n > hi)
                throw std::invalid_argument(k);
            return n;
        };
        Config cfg;
        cfg.slots = number("--slots", 8, 64);
        cfg.queue = number("--queue", 32, 1024);
        cfg.context = number("--context", 2048, 8192);
        cfg.budget = number("--budget", 128, 4096);
        cfg.chunk = number("--chunk", 32, 4096);
        // P3 opt-in (default off until reviewed): schedule prefill only in whole chunks.
        std::string whole = get("--whole-chunks", "off");
        if (whole != "on" && whole != "off")
            throw std::invalid_argument("--whole-chunks");
        cfg.whole_chunks = whole == "on";
        // Whole prompts the llama adapter keeps cached (default 4; 8 only after the numerical check).
        const int retained = number("--retained", 4, 16);
        int port = number("--port", 9001, 65535), delay = std::stoi(get("--tick-ms", "0"));
        if (delay < 0 || delay > 1000)
            throw std::invalid_argument("tick delay");
        bool caching = get("--cache", "on") == "on";
        std::string kind = get("--backend", "fake");
        std::string fingerprint = get("--fingerprint", kind + "-v1");
        if (fingerprint.size() > 128)
            throw std::invalid_argument("fingerprint");
        std::unique_ptr<Backend> backend;
        if (kind == "fake")
            backend = std::make_unique<FakeBackend>((cfg.slots + 4) * ((cfg.context + 15) / 16), 16,
                                                    caching);
        else if (kind == "reference")
            backend = std::make_unique<ReferenceBackend>(
                (cfg.slots + 4) * ((cfg.context + 15) / 16), 16, caching);
#ifdef WITH_LLAMA
        else if (kind == "llama") {
            if (!args.count("--fingerprint"))
                throw std::invalid_argument("llama requires model checksum fingerprint");
            backend = make_llama(get("--model", "models/model.gguf"), cfg.slots, cfg.context,
                                 cfg.budget, std::stoi(get("--gpu-layers", "0")), caching,
                                 retained);
        }
#endif
        else
            throw std::invalid_argument("backend unavailable");
        Scheduler scheduler(*backend, cfg);
        auto warm = scheduler.submit("Hello", "__warmup", 1);
        for (int i = 0; i < 100; ++i) {
            scheduler.tick();
            if (warm->done)
                break;
        }
        auto warmed = warm->next();
        if (!warmed || warmed->type == "error")
            throw std::runtime_error("warmup failed");
        std::random_device rd;
        std::string generation = std::to_string(rd()) + "-" + std::to_string(rd());
        httplib::Server server;
        // Each streaming /generate holds one thread for its whole stream: size the pool to
        // the slots plus headroom for health, metrics and tokenize (16 for the default 8 slots).
        const size_t http_threads = std::max<size_t>(16, cfg.slots + 8);
        server.new_task_queue = [http_threads] { return new httplib::ThreadPool(http_threads, 64); };
        server.set_payload_max_length(131072);
        server.set_read_timeout(5);
        server.set_write_timeout(2);
        server.set_keep_alive_max_count(20);
        std::mutex snapshot_mutex;
        json snapshot;
        std::atomic<int> streams{0};
        auto update = [&] {
            json hints = json::array();
            for (auto &h : backend->hints())
                hints.push_back(
                    {{"namespace", h.ns}, {"hash", std::to_string(h.hash)}, {"tokens", h.tokens}});
            json s = {{"generation", generation},
                      {"fingerprint", fingerprint},
                      {"backend", kind},
                      {"chunk", cfg.chunk},
                      {"budget", cfg.budget},
                      {"whole_chunks", cfg.whole_chunks},
                      {"serving_config", "c" + std::to_string(cfg.chunk) + "-b" +
                                             std::to_string(cfg.budget) + "-w" +
                                             (cfg.whole_chunks ? "1" : "0") +
                                             (retained == 4 ? "" : "-r" + std::to_string(retained))},
                      {"retained", retained},
                      {"ready", !scheduler.draining},
                      {"active", scheduler.active.load()},
                      {"queued", scheduler.queued.load()},
                      {"queue_ms", scheduler.pending_age_ms()},  // measured head-of-line wait
                      {"capacity_tokens", cfg.slots * cfg.context},
                      {"available_tokens", (cfg.slots - scheduler.active.load()) * cfg.context},
                      {"context", cfg.context},
                      {"hints", hints}};
            std::lock_guard lock(snapshot_mutex);
            snapshot = std::move(s);
        };
        update();
        server.Get("/healthz", [&](const auto &, auto &res) {
            std::lock_guard lock(snapshot_mutex);
            res.set_content(snapshot.dump(), "application/json");
        });
        server.Get("/readyz", [&](const auto &, auto &res) {
            res.status = scheduler.draining ? 503 : 200;
            res.set_content("{}", "application/json");
        });
        server.Get("/metrics", [&](const auto &, auto &res) {
            std::string m;
            auto add = [&](std::string name, size_t value) {
                m += "cluster_worker_" + name + " " + std::to_string(value) + "\n";
            };
            add("active", scheduler.active);
            add("queued", scheduler.queued);
            add("completed_total", scheduler.completed);
            add("reused_tokens_total", scheduler.reused);
            add("batch_tokens_total", scheduler.tokens);
            add("batches_total", scheduler.batches);
            add("max_batch_tokens", scheduler.max_batch);
            res.set_content(m, "text/plain; version=0.0.4");
        });
        server.Post("/drain", [&](const auto &, auto &res) {
            scheduler.draining = true;
            res.set_content("{\"draining\":true}", "application/json");
        });
        server.Post("/tokenize", [&](const auto &req, auto &res) {
            try {
                auto body = json::parse(req.body);
                std::vector<std::pair<std::string, std::string>> messages;
                for (auto &m : body.at("messages"))
                    messages.emplace_back(m.at("role").template get<std::string>(),
                                          m.at("content").template get<std::string>());
                if (messages.empty() || messages.size() > 128)
                    throw std::invalid_argument("messages");
                auto tokens = backend->tokenize(backend->chat(messages));
                if (tokens.size() > cfg.context)
                    throw std::invalid_argument("context_limit");
                res.set_content(json{{"tokens", tokens}, {"fingerprint", fingerprint}}.dump(),
                                "application/json");
            } catch (const std::exception &) {
                res.status = 400;
                res.set_content("{\"error\":\"invalid_prompt\"}", "application/json");
            }
        });
        server.Post("/generate", [&](const auto &req, auto &res) {
            try {
                auto body = json::parse(req.body);
                if (body.at("fingerprint") != fingerprint) {
                    res.status = 409;
                    res.set_content("{\"error\":\"incompatible_model\"}", "application/json");
                    return;
                }
                auto tenant = body.value("tenant", std::string("default"));
                if (tenant.size() > 64)
                    throw std::invalid_argument("tenant");
                auto input = body.at("tokens").template get<std::vector<Token>>();
                for (auto t : input)
                    if (!backend->valid_token(t))
                        throw std::invalid_argument("token");
                if (streams.fetch_add(1) >= 12) {
                    --streams;
                    res.status = 429;
                    res.set_content("{\"error\":\"connection_limit\"}", "application/json");
                    return;
                }
                std::shared_ptr<Request> r;
                try {
                    r = scheduler.submit_tokens(std::move(input), fingerprint + "/" + tenant,
                                                body.at("max_tokens").template get<size_t>(),
                                                body.value("timeout_ms", 30000));
                } catch (...) {
                    --streams;
                    throw;
                }
                res.set_header("X-Worker-Generation", generation);
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [r](size_t, httplib::DataSink &sink) {
                        auto e = r->next();
                        if (!e) {
                            if (!sink.is_writable()) {
                                r->cancel = true;
                                return false;
                            }
                            return true;
                        }
                        json data = {{"type", e->type},
                                     {"text_hex", hex(e->text)},
                                     {"reason", e->reason},
                                     {"prompt_tokens", e->prompt},
                                     {"completion_tokens", e->completion},
                                     {"reused_tokens", e->reused},
                                     {"queue_ms", e->queue_ms}};
                        auto line = "data: " + data.dump() + "\n\n";
                        if (!sink.write(line.data(), line.size())) {
                            r->cancel = true;
                            return false;
                        }
                        if (e->type != "token") {
                            sink.done();
                            return false;
                        }
                        return true;
                    },
                    [r, &streams](bool) {
                        r->cancel = true;
                        --streams;
                    });
            } catch (const std::invalid_argument &) {
                res.status = 400;
                res.set_content("{\"error\":\"invalid_request\"}", "application/json");
            } catch (const json::exception &) {
                res.status = 400;
                res.set_content("{\"error\":\"invalid_request\"}", "application/json");
            } catch (const std::exception &) {
                res.status = 429;
                res.set_header("Retry-After", "1");
                res.set_content("{\"error\":\"overloaded\"}", "application/json");
            }
        });
        std::signal(SIGINT, stop_signal);
        std::signal(SIGTERM, stop_signal);
        if (!server.bind_to_port(get("--bind", "127.0.0.1"), port))
            throw std::runtime_error("bind failed");
        std::atomic<bool> run{true};
        std::thread engine([&] {
            auto drain_at = Clock::time_point::max();
#ifdef CLUSTER_DIAG
            // P1.5 diagnostic build only: per-component loop timing and variants.
            auto envi = [](const char *k, long d) { auto v = std::getenv(k); return v ? std::atol(v) : d; };
            const long diag_sleep_us = envi("DIAG_SLEEP_US", -1) /* -1: production wait_for_work */, diag_update_ms = envi("DIAG_UPDATE_MS", 0);
            double t_tick = 0, t_update = 0, t_sleep = 0, t_tick_busy = 0;
            long n = 0, n_busy = 0;
            auto last_print = Clock::now(), last_update = Clock::now();
#endif
            auto next_step = Clock::now();
            while (run) {
#ifdef CLUSTER_DIAG
                auto t0 = Clock::now();
                bool busy = scheduler.active.load() > 0;
#endif
                if (stopping) {
                    scheduler.draining = true;
                    if (drain_at == Clock::time_point::max())
                        drain_at = Clock::now() + std::chrono::seconds(5);
                }
                scheduler.tick();
#ifdef CLUSTER_DIAG
                auto t1 = Clock::now();
#endif
                if (!backend->healthy())
                    scheduler.draining = true;
#ifdef CLUSTER_DIAG
                if (diag_update_ms == 0 || Clock::now() - last_update >= std::chrono::milliseconds(diag_update_ms)) {
                    update();
                    last_update = Clock::now();
                }
                auto t2 = Clock::now();
#else
                update();
#endif
                if (stopping &&
                    ((!scheduler.active && !scheduler.queued) || Clock::now() > drain_at)) {
                    server.stop();
                    break;
                }
#ifdef CLUSTER_DIAG
                if (delay)
                    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                else if (diag_sleep_us > 0)
                    std::this_thread::sleep_for(std::chrono::microseconds(diag_sleep_us));
                else if (diag_sleep_us < 0)
                    scheduler.wait_for_work(std::chrono::milliseconds(50));
                auto t3 = Clock::now();
                auto us = [](auto d) { return std::chrono::duration<double, std::micro>(d).count(); };
                t_tick += us(t1 - t0); t_update += us(t2 - t1); t_sleep += us(t3 - t2); ++n;
                if (busy) { t_tick_busy += us(t3 - t0); ++n_busy; }
                if (t3 - last_print > std::chrono::seconds(2) && n_busy) {
                    std::cerr << json{{"event", "diag"}, {"loops", n}, {"busy_loops", n_busy},
                                      {"tick_us", t_tick / n}, {"update_us", t_update / n},
                                      {"sleep_us", t_sleep / n}, {"busy_loop_us", t_tick_busy / n_busy}}.dump() << "\n";
                    t_tick = t_update = t_sleep = t_tick_busy = 0; n = n_busy = 0; last_print = t3;
                }
#else
                // No sleep while sequences are active or queued (a 1 ms sleep cost ~4 ms per
                // step on macOS, P1.5); block on the scheduler's condition variable when idle.
                if (delay) {
                    // --tick-ms paces steps on a fixed clock (step k starts at t0 + k*delay),
                    // so step work and timer overshoot do not stretch the period. If more than
                    // one period behind (idle, or a slow step), resync instead of bursting.
                    const auto period = std::chrono::milliseconds(delay);
                    next_step += period;
                    if (next_step + period < Clock::now())
                        next_step = Clock::now();
                    std::this_thread::sleep_until(next_step);
                } else
                    scheduler.wait_for_work(std::chrono::milliseconds(50));
#endif
            }
            scheduler.shutdown();
        });
        std::cerr << json{{"event", "ready"},
                          {"port", port},
                          {"backend", kind},
                          {"generation", generation}}
                         .dump()
                  << "\n";
        server.listen_after_bind();
        run = false;
        engine.join();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "worker: " << e.what() << "\n";
        return 1;
    }
}
