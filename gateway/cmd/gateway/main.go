package main

import (
	"context"
	"flag"
	"llmcluster/gateway/internal/api"
	"llmcluster/gateway/internal/routing"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

func main() {
	addr := flag.String("listen", "127.0.0.1:8080", "listen address")
	workers := flag.String("workers", "http://127.0.0.1:9001,http://127.0.0.1:9002,http://127.0.0.1:9003", "static workers")
	policy := flag.String("policy", "prefix-load", "routing policy")
	fingerprint := flag.String("fingerprint", "fake-v1", "model identity")
	model := flag.String("model", "cluster-model", "public model name")
	rate := flag.Float64("prefill-rate", 2, "measured prefill tokens/ms")
	penalty := flag.Float64("load-penalty", 5, "load penalty ms")
	servingConfig := flag.String("serving-config", "", "required worker serving_config (e.g. c128-b136-w1); empty disables the check")
	workerSlots := flag.Int("worker-slots", 8, "slots per worker (must match the workers' --slots)")
	maxActive := flag.Int("max-active", 0, "max concurrently streaming requests; 0 = workers x worker-slots")
	maxQueue := flag.Int("max-queue", 16, "max requests waiting for an active slot before 429")
	tenantLimit := flag.Int("tenant-limit", 8, "max admitted requests per tenant")
	workersFile := flag.String("workers-file", "", "optional reloadable membership file (overrides -workers)")
	flag.Parse()
	if *rate <= 0 || *penalty < 0 {
		log.Fatal("invalid routing calibration")
	}
	var membership routing.Membership
	urls, err := routing.ParseWorkers(strings.ReplaceAll(*workers, ",", "\n"))
	if err != nil {
		log.Fatal(err)
	}
	membership = routing.Static(urls)
	if *workersFile != "" {
		membership = routing.File{Path: *workersFile}
		if urls, err = membership.List(); err != nil {
			log.Fatal(err)
		}
	}
	r, err := routing.New(urls, *policy, *fingerprint)
	if err != nil {
		log.Fatal(err)
	}
	r.ServingConfig = *servingConfig
	r.Rate = *rate
	r.LoadPenalty = *penalty
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	r.Probe(ctx)
	go r.Run(ctx)
	if *workersFile != "" {
		go r.Watch(ctx, membership, time.Second, func(e error) { log.Printf("membership unchanged: %v", e) })
	}
	limits := api.SlotLimits(len(urls), *workerSlots)
	if *maxActive > 0 {
		limits.MaxActive = *maxActive
	}
	limits.MaxQueue, limits.TenantLimit = *maxQueue, *tenantLimit
	if err := limits.Validate(); err != nil {
		log.Fatal(err)
	}
	log.Printf("admission limits: max-active %d, max-queue %d, tenant-limit %d (workers %d x slots %d)",
		limits.MaxActive, limits.MaxQueue, limits.TenantLimit, len(urls), limits.WorkerSlots)
	a := api.NewWithLimits(r, *model, limits)
	server := &http.Server{Addr: *addr, Handler: a.Handler(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 10 * time.Second, IdleTimeout: 30 * time.Second, MaxHeaderBytes: 16384}
	go func() {
		<-ctx.Done()
		c, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		server.Shutdown(c)
	}()
	log.Printf("gateway listen=%s policy=%s", *addr, *policy)
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
