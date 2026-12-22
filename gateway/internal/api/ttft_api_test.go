package api

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"llmcluster/gateway/internal/routing"
)

func ttftService(t *testing.T, servers ...*httptest.Server) (*Server, *routing.Router) {
	t.Helper()
	urls := []string{}
	for _, s := range servers {
		urls = append(urls, s.URL)
	}
	r, err := routing.New(urls, "ttft-aware", "m")
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range urls {
		r.Update(u, routing.Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 1000, Context: 2048}, nil)
	}
	return New(r, "cluster-model"), r
}

func assertClean(t *testing.T, r *routing.Router) {
	t.Helper()
	if n := r.Reservations(); n != 0 {
		t.Fatalf("leaked %d reservations", n)
	}
	for _, w := range r.Snapshot() {
		if w.Inflight != 0 {
			t.Fatalf("leaked inflight on %s", w.URL)
		}
	}
}

func TestTTFTRetryBeforeOutputCleansUp(t *testing.T) {
	var a, b atomic.Int32
	bad, good := worker(t, "before", &a), worker(t, "ok", &b)
	defer bad.Close()
	defer good.Close()
	s, r := ttftService(t, bad, good)
	for i := 0; i < 4; i++ {
		if w := call(s, valid); w.Code != 200 {
			t.Fatal(w.Code, w.Body)
		}
	}
	if b.Load() != 4 {
		t.Fatalf("good worker served %d", b.Load())
	}
	assertClean(t, r)
}

func TestTTFTNoRetryAfterOutputCleansUp(t *testing.T) {
	var a atomic.Int32
	bad := worker(t, "after", &a)
	defer bad.Close()
	s, r := ttftService(t, bad)
	w := call(s, strings.Replace(valid, `"max_tokens":2`, `"max_tokens":2,"stream":true`, 1))
	if !strings.Contains(w.Body.String(), "stream_interrupted") || a.Load() != 1 {
		t.Fatal(a.Load(), w.Body)
	}
	assertClean(t, r)
}

func TestTTFTStaleGenerationHeaderFencedAndCleansUp(t *testing.T) {
	var n atomic.Int32
	stale := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path == "/tokenize" {
			w.Write([]byte(`{"tokens":[1,2,3],"fingerprint":"m"}`))
			return
		}
		n.Add(1)
		w.Header().Set("X-Worker-Generation", "old")
		w.Write([]byte("data: {\"type\":\"token\",\"text_hex\":\"4869\"}\n\n"))
	}))
	defer stale.Close()
	s, r := ttftService(t, stale)
	if w := call(s, valid); w.Code == 200 {
		t.Fatal("stale-generation worker output accepted")
	}
	assertClean(t, r)
}

func TestTTFTSuccessObservesAndCleansUp(t *testing.T) {
	var a atomic.Int32
	ok := worker(t, "ok", &a)
	defer ok.Close()
	s, r := ttftService(t, ok)
	for i := 0; i < 10; i++ {
		if w := call(s, valid); w.Code != 200 {
			t.Fatal(w.Code)
		}
	}
	assertClean(t, r)
}
