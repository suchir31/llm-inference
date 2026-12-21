package api

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"llmcluster/gateway/internal/routing"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const valid = `{"model":"cluster-model","messages":[{"role":"user","content":"Hello 世界"}],"max_tokens":2}`

func worker(t *testing.T, mode string, count *atomic.Int32) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		switch r.URL.Path {
		case "/tokenize":
			io.WriteString(w, `{"tokens":[1,2,3],"fingerprint":"m"}`)
		case "/generate":
			count.Add(1)
			w.Header().Set("X-Worker-Generation", "g")
			w.Header().Set("Content-Type", "text/event-stream")
			if mode == "before" {
				return
			}
			if mode == "deadline" {
				select {
				case <-r.Context().Done():
				case <-time.After(time.Second):
				}
				return
			}
			if mode == "context" {
				io.WriteString(w, "data: {\"type\":\"error\",\"reason\":\"context_limit\"}\n\n")
				return
			}
			io.WriteString(w, "data: {\"type\":\"token\",\"text_hex\":\"4869\"}\n\n")
			http.NewResponseController(w).Flush()
			if mode == "after" {
				return
			}
			io.WriteString(w, "data: {\"type\":\"done\",\"reason\":\"length\",\"prompt_tokens\":3,\"completion_tokens\":2}\n\n")
		}
	}))
}
func service(t *testing.T, servers ...*httptest.Server) *Server {
	t.Helper()
	urls := []string{}
	for _, s := range servers {
		urls = append(urls, s.URL)
	}
	r, _ := routing.New(urls, "round-robin", "m")
	for _, u := range urls {
		r.Update(u, routing.Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 1000, Context: 2048}, nil)
	}
	return New(r, "cluster-model")
}
func call(s *Server, body string) *httptest.ResponseRecorder {
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, r)
	return w
}
func TestValidation(t *testing.T) {
	var n atomic.Int32
	b := worker(t, "ok", &n)
	defer b.Close()
	s := service(t, b)
	for _, body := range []string{`{`, valid + ` {}`, strings.Replace(valid, `"max_tokens":2`, `"max_tokens":0`, 1), strings.Replace(valid, `"user"`, `"tool"`, 1), strings.Replace(valid, `Hello 世界`, ``, 1), strings.Replace(valid, `"max_tokens":2`, `"max_tokens":2,"top_p":1`, 1), strings.Replace(valid, `cluster-model`, `unknown`, 1), strings.Replace(valid, `"max_tokens":2`, `"max_tokens":2,"temperature":0.5`, 1)} {
		if w := call(s, body); w.Code != 400 {
			t.Fatalf("%s: %d %s", body, w.Code, w.Body)
		}
	}
	if n.Load() != 0 {
		t.Fatal("invalid request reached worker")
	}
}
func TestNonStreamingUsageUnicode(t *testing.T) {
	var n atomic.Int32
	b := worker(t, "ok", &n)
	defer b.Close()
	w := call(service(t, b), valid)
	if w.Code != 200 {
		t.Fatal(w.Body)
	}
	var v map[string]any
	json.Unmarshal(w.Body.Bytes(), &v)
	if v["object"] != "chat.completion" || v["usage"].(map[string]any)["total_tokens"] != float64(5) {
		t.Fatal(v)
	}
}
func TestSSEFramingFinish(t *testing.T) {
	var n atomic.Int32
	b := worker(t, "ok", &n)
	defer b.Close()
	w := call(service(t, b), strings.Replace(valid, `"max_tokens":2`, `"max_tokens":2,"stream":true`, 1))
	if w.Header().Get("Content-Type") != "text/event-stream" || !strings.HasSuffix(w.Body.String(), "data: [DONE]\n\n") || !strings.Contains(w.Body.String(), `"finish_reason":"length"`) {
		t.Fatal(w.Body)
	}
}
func TestRetryBeforeOutput(t *testing.T) {
	var a, b atomic.Int32
	bad := worker(t, "before", &a)
	defer bad.Close()
	good := worker(t, "ok", &b)
	defer good.Close()
	s := service(t, bad, good)
	w := call(s, valid)
	if w.Code != 200 || a.Load() != 1 || b.Load() != 1 {
		t.Fatal(w.Code, a.Load(), b.Load(), w.Body)
	}
}
func TestNoRetryAfterOutput(t *testing.T) {
	var a, b atomic.Int32
	bad := worker(t, "after", &a)
	defer bad.Close()
	good := worker(t, "ok", &b)
	defer good.Close()
	s := service(t, bad, good)
	w := call(s, strings.Replace(valid, `"max_tokens":2`, `"max_tokens":2,"stream":true`, 1))
	if !strings.Contains(w.Body.String(), "stream_interrupted") || strings.Contains(w.Body.String(), "[DONE]") || b.Load() != 0 {
		t.Fatal(a.Load(), b.Load(), w.Body)
	}
}
func TestContextLimit(t *testing.T) {
	var n atomic.Int32
	b := worker(t, "context", &n)
	defer b.Close()
	w := call(service(t, b), valid)
	if w.Code != 400 || n.Load() != 1 {
		t.Fatal(w.Code, n.Load())
	}
}
func TestAllDown(t *testing.T) {
	s := service(t)
	if w := call(s, valid); w.Code != 503 {
		t.Fatal(w.Code)
	}
}
func TestAdmissionBounds(t *testing.T) {
	s := service(t)
	ctx := context.Background()
	for i := 0; i < 8; i++ {
		if !s.admit(ctx, "tenant") {
			t.Fatal("early rejection")
		}
	}
	if s.admit(ctx, "tenant") {
		t.Fatal("tenant overflow")
	}
	for i := 0; i < 8; i++ {
		<-s.active
		s.releaseTenant("tenant")
	}
	s.active = make(chan struct{}, 1)
	s.waiting = make(chan struct{}, 1)
	s.active <- struct{}{}
	s.waiting <- struct{}{}
	if s.admit(ctx, "new") {
		t.Fatal("queue overflow")
	}
	if len(s.tenants) != 0 {
		t.Fatal("tenant leak")
	}
}
func TestDeadlineAndClientCancellation(t *testing.T) {
	var n atomic.Int32
	b := worker(t, "deadline", &n)
	defer b.Close()
	s := service(t, b)
	s.Timeout = 20 * time.Millisecond
	w := call(s, valid)
	if w.Code != 504 && w.Code != 503 {
		t.Fatal(w.Code)
	}
	if len(s.active) != 0 {
		t.Fatal("admission leak")
	}
}
func TestHealthModelsMetrics(t *testing.T) {
	s := service(t)
	for _, p := range []string{"/healthz", "/v1/models", "/metrics"} {
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest("GET", p, nil))
		if w.Code != 200 {
			t.Fatal(p)
		}
	}
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, httptest.NewRequest("GET", "/readyz", nil))
	if w.Code != 503 {
		t.Fatal(w.Code)
	}
}
func TestOversizedBody(t *testing.T) {
	s := service(t)
	body := fmt.Sprintf(`{"model":"cluster-model","messages":[{"role":"user","content":"%s"}],"max_tokens":2}`, strings.Repeat("x", 70000))
	if call(s, body).Code != 400 {
		t.Fatal("body bound")
	}
}
