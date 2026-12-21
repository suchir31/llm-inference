package main

import (
	"context"
	"flag"
	"llmcluster/gateway/internal/api"
	"llmcluster/gateway/internal/routing"
	"log"
	"net/http"
	"net/url"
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
	flag.Parse()
	if *rate <= 0 || *penalty < 0 {
		log.Fatal("invalid routing calibration")
	}
	urls := strings.Split(*workers, ",")
	for _, v := range urls {
		u, e := url.Parse(v)
		if e != nil || u.Scheme != "http" || u.Host == "" {
			log.Fatal("invalid worker URL")
		}
	}
	r, err := routing.New(urls, *policy, *fingerprint)
	if err != nil {
		log.Fatal(err)
	}
	r.Rate = *rate
	r.LoadPenalty = *penalty
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	r.Probe(ctx)
	go r.Run(ctx)
	a := api.New(r, *model)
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
