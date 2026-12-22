package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"llmcluster/gateway/internal/routing"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}
type Request struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	Stream      bool      `json:"stream"`
	MaxTokens   int       `json:"max_tokens"`
	Temperature *float64  `json:"temperature,omitempty"`
}
type Event struct {
	Type       string  `json:"type"`
	Hex        string  `json:"text_hex"`
	Reason     string  `json:"reason"`
	Prompt     int     `json:"prompt_tokens"`
	Completion int     `json:"completion_tokens"`
	Reused     int     `json:"reused_tokens"`
	QueueMS    float64 `json:"queue_ms"`
}
type Server struct {
	Router                                                               *routing.Router
	Model                                                                string
	Client                                                               *http.Client
	Timeout                                                              time.Duration
	active, waiting                                                      chan struct{}
	tenantLimit                                                          int
	mu                                                                   sync.Mutex
	tenants                                                              map[string]int
	requests, rejections, retries, interruptions, completed, reused, ids atomic.Uint64
}

// Limits bounds gateway admission. MaxActive requests stream concurrently; up to
// MaxQueue more wait for a slot; beyond that, requests are rejected (429). A tenant may
// hold at most TenantLimit admitted (active or waiting) requests.
type Limits struct {
	MaxActive, MaxQueue, TenantLimit int
	// WorkerSlots sizes per-worker HTTP connection reuse (one connection per slot).
	WorkerSlots int
}

// LegacyLimits are the values that were hard-coded before 2026-12-22.
var LegacyLimits = Limits{MaxActive: 24, MaxQueue: 16, TenantLimit: 8, WorkerSlots: 8}

// SlotLimits sets MaxActive to the cluster's total worker slots, so the gateway never
// holds back requests that the workers could run; queue and tenant limits keep the
// legacy values.
func SlotLimits(workers, slotsPerWorker int) Limits {
	l := LegacyLimits
	l.MaxActive = workers * slotsPerWorker
	l.WorkerSlots = slotsPerWorker
	return l
}

func (l Limits) Validate() error {
	if l.MaxActive < 1 || l.MaxQueue < 0 || l.TenantLimit < 1 || l.WorkerSlots < 1 {
		return fmt.Errorf("invalid admission limits %+v", l)
	}
	return nil
}

// New keeps the legacy limits (used by tests and older callers).
func New(r *routing.Router, model string) *Server {
	return NewWithLimits(r, model, LegacyLimits)
}

func NewWithLimits(r *routing.Router, model string, l Limits) *Server {
	perHost := max(16, 2*l.WorkerSlots)
	transport := &http.Transport{MaxIdleConns: max(64, 2*(l.MaxActive+l.MaxQueue)), MaxIdleConnsPerHost: perHost,
		ResponseHeaderTimeout: 5 * time.Second}
	return &Server{Router: r, Model: model, Timeout: 30 * time.Second, Client: &http.Client{Transport: transport},
		active: make(chan struct{}, l.MaxActive), waiting: make(chan struct{}, l.MaxQueue),
		tenantLimit: l.TenantLimit, tenants: map[string]int{}}
}
func (s *Server) Handler() http.Handler {
	m := http.NewServeMux()
	m.HandleFunc("POST /v1/chat/completions", s.chat)
	m.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"object": "list", "data": []any{map[string]any{"id": s.Model, "object": "model", "owned_by": "local"}}})
	})
	m.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) { writeJSON(w, 200, map[string]bool{"ok": true}) })
	m.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		if !s.Router.Ready() {
			writeError(w, 503, "unavailable", "no ready workers")
			return
		}
		writeJSON(w, 200, map[string]bool{"ready": true})
	})
	m.HandleFunc("GET /metrics", s.metrics)
	return m
}
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}
func writeError(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"error": map[string]string{"type": "request_error", "code": code, "message": msg}})
}
func (s *Server) admit(ctx context.Context, tenant string) bool {
	s.mu.Lock()
	if s.tenants[tenant] >= s.tenantLimit {
		s.mu.Unlock()
		return false
	}
	s.tenants[tenant]++
	s.mu.Unlock()
	ok := false
	defer func() {
		if !ok {
			s.releaseTenant(tenant)
		}
	}()
	select {
	case s.active <- struct{}{}:
		ok = true
		return true
	default:
	}
	select {
	case s.waiting <- struct{}{}:
		defer func() { <-s.waiting }()
	default:
		return false
	}
	select {
	case s.active <- struct{}{}:
		ok = true
		return true
	case <-ctx.Done():
		return false
	}
}
func (s *Server) releaseTenant(t string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tenants[t]--
	if s.tenants[t] == 0 {
		delete(s.tenants, t)
	}
}
func validate(q Request, model string) error {
	if q.Model != model {
		return errors.New("unsupported model")
	}
	if q.MaxTokens < 1 || q.MaxTokens > 8192 {
		return errors.New("max_tokens must be between 1 and 8192")
	}
	if len(q.Messages) == 0 || len(q.Messages) > 128 {
		return errors.New("messages must contain 1 to 128 entries")
	}
	if q.Temperature != nil && *q.Temperature != 0 {
		return errors.New("only greedy temperature=0 is supported")
	}
	for _, m := range q.Messages {
		if m.Role != "system" && m.Role != "user" && m.Role != "assistant" {
			return errors.New("unsupported message role")
		}
		if m.Content == "" || !utf8.ValidString(m.Content) {
			return errors.New("content must be nonempty UTF-8")
		}
	}
	return nil
}
func (s *Server) tokenize(ctx context.Context, q Request) ([]int32, error) {
	body, _ := json.Marshal(map[string]any{"messages": q.Messages})
	excluded := map[string]bool{}
	for attempt := 0; attempt < 2; attempt++ {
		choice := routing.Choice{}
		for _, candidate := range s.Router.Snapshot() {
			if candidate.Healthy && candidate.Status.Ready && time.Since(candidate.Seen) < 2*s.Router.TTL && !excluded[candidate.URL] {
				choice.URL = candidate.URL
				break
			}
		}
		if choice.URL == "" {
			return nil, routing.ErrUnavailable
		}
		excluded[choice.URL] = true
		req, _ := http.NewRequestWithContext(ctx, "POST", choice.URL+"/tokenize", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		res, err := s.Client.Do(req)
		if err != nil {
			continue
		}
		var tokenized struct {
			Tokens      []int32 `json:"tokens"`
			Fingerprint string  `json:"fingerprint"`
		}
		err = json.NewDecoder(io.LimitReader(res.Body, 131072)).Decode(&tokenized)
		res.Body.Close()
		if res.StatusCode == 400 {
			return nil, errors.New("invalid prompt or context limit")
		}
		if err == nil && res.StatusCode == 200 && tokenized.Fingerprint == s.Router.Fingerprint && len(tokenized.Tokens) > 0 {
			return tokenized.Tokens, nil
		}
	}
	return nil, errors.New("tokenizer unavailable")
}
func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	s.requests.Add(1)
	r.Body = http.MaxBytesReader(w, r.Body, 65536)
	defer r.Body.Close()
	var q Request
	rawBody, readErr := io.ReadAll(r.Body)
	if readErr != nil || !utf8.Valid(rawBody) {
		writeError(w, 400, "invalid_request", "body must be bounded UTF-8 JSON")
		return
	}
	decoder := json.NewDecoder(bytes.NewReader(rawBody))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&q); err != nil {
		writeError(w, 400, "invalid_request", "invalid JSON or unsupported parameter")
		return
	}
	var extra any
	if decoder.Decode(&extra) != io.EOF {
		writeError(w, 400, "invalid_request", "expected one JSON object")
		return
	}
	if err := validate(q, s.Model); err != nil {
		writeError(w, 400, "invalid_request", err.Error())
		return
	}
	tenant := r.Header.Get("X-Tenant-ID")
	if tenant == "" {
		tenant = "default"
	}
	if len(tenant) > 64 || !utf8.ValidString(tenant) {
		writeError(w, 400, "invalid_tenant", "invalid tenant")
		return
	}
	timeout := s.Timeout
	if h := r.Header.Get("X-Timeout-Ms"); h != "" {
		ms, err := strconv.Atoi(h)
		if err != nil || ms < 1 || ms > 300000 {
			writeError(w, 400, "invalid_timeout", "timeout out of range")
			return
		}
		timeout = time.Duration(ms) * time.Millisecond
	}
	ctx, cancel := context.WithTimeout(r.Context(), timeout)
	defer cancel()
	if !s.admit(ctx, tenant) {
		s.rejections.Add(1)
		w.Header().Set("Retry-After", "1")
		writeError(w, 429, "overloaded", "admission queue or tenant limit reached")
		return
	}
	defer func() { <-s.active; s.releaseTenant(tenant) }()
	if !s.Router.Ready() {
		writeError(w, 503, "unavailable", "no ready workers")
		return
	}
	tokens, err := s.tokenize(ctx, q)
	if err != nil {
		status := 503
		if ctx.Err() != nil {
			status = 504
		}
		if strings.Contains(err.Error(), "context limit") {
			status = 400
		}
		writeError(w, status, "tokenization_failed", err.Error())
		return
	}
	id := fmt.Sprintf("chatcmpl-%d-%d", time.Now().UnixNano(), s.ids.Add(1))
	w.Header().Set("X-Request-ID", id)
	excluded := map[string]bool{}
	started := false
	lastStatus := 502
	lastCode := "worker_failed"
	for attempt := 0; attempt < 2; attempt++ {
		choice, err := s.Router.Choose(tokens, s.Router.Fingerprint+"/"+tenant, excluded)
		if err != nil {
			lastStatus = 503
			lastCode = "unavailable"
			break
		}
		excluded[choice.URL] = true
		deadline, _ := ctx.Deadline()
		remaining := time.Until(deadline).Milliseconds()
		if remaining < 1 {
			s.Router.Finish(choice)
			lastStatus = 504
			lastCode = "deadline"
			break
		}
		body, _ := json.Marshal(map[string]any{"request_id": id, "attempt": attempt, "fingerprint": s.Router.Fingerprint, "tenant": tenant, "tokens": tokens, "max_tokens": q.MaxTokens, "timeout_ms": remaining})
		req, _ := http.NewRequestWithContext(ctx, "POST", choice.URL+"/generate", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		dispatched := time.Now()
		var ttftMS float64
		res, err := s.Client.Do(req)
		if err != nil {
			s.Router.Finish(choice)
			if attempt == 0 {
				s.retries.Add(1)
			}
			continue
		}
		if res.StatusCode != 200 || res.Header.Get("X-Worker-Generation") != choice.Generation {
			lastStatus = res.StatusCode
			if lastStatus == 200 {
				lastStatus = 502
			}
			res.Body.Close()
			s.Router.Finish(choice)
			if lastStatus == 400 {
				lastCode = "invalid_request"
				break
			}
			if attempt == 0 {
				s.retries.Add(1)
			}
			continue
		}
		scanner := bufio.NewScanner(res.Body)
		scanner.Buffer(make([]byte, 4096), 65536)
		var text strings.Builder
		var pending []byte
		success := false
		terminal := Event{}
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			var e Event
			if json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &e) != nil {
				lastCode = "invalid_worker_event"
				break
			}
			if e.Type == "error" {
				lastCode = e.Reason
				if e.Reason == "context_limit" {
					lastStatus = 400
				}
				if e.Reason == "deadline" {
					lastStatus = 504
				}
				break
			}
			if e.Type == "done" {
				terminal = e
				success = true
				break
			}
			if e.Type != "token" {
				lastCode = "invalid_worker_event"
				break
			}
			if ttftMS == 0 {
				ttftMS = float64(time.Since(dispatched).Microseconds()) / 1000
				s.Router.FirstToken(choice)
			}
			raw, err := hex.DecodeString(e.Hex)
			if err != nil {
				lastCode = "invalid_worker_event"
				break
			}
			text.Write(raw)
			if q.Stream {
				pending = append(pending, raw...)
				n := 0
				for n < len(pending) {
					if !utf8.FullRune(pending[n:]) {
						break
					}
					_, size := utf8.DecodeRune(pending[n:])
					n += size
				}
				if n > 0 {
					if !started {
						w.Header().Set("Content-Type", "text/event-stream")
						w.Header().Set("Cache-Control", "no-cache")
						w.Header().Set("X-Accel-Buffering", "no")
						started = true
					}
					if !sendSSE(w, chunk(id, s.Model, string(pending[:n]), nil)) {
						cancel()
						break
					}
					pending = append([]byte(nil), pending[n:]...)
				}
			}
		}
		res.Body.Close()
		s.Router.Finish(choice)
		if success {
			if ttftMS > 0 {
				s.Router.Observe(choice, ttftMS, terminal.QueueMS)
			}
			s.completed.Add(1)
			s.reused.Add(uint64(terminal.Reused))
			usage := map[string]int{"prompt_tokens": terminal.Prompt, "completion_tokens": terminal.Completion, "total_tokens": terminal.Prompt + terminal.Completion}
			if q.Stream {
				if !started {
					w.Header().Set("Content-Type", "text/event-stream")
					w.Header().Set("Cache-Control", "no-cache")
					started = true
				}
				if len(pending) > 0 {
					sendSSE(w, chunk(id, s.Model, string(pending), nil))
				}
				v := chunk(id, s.Model, "", terminal.Reason)
				v["usage"] = usage
				v["x_cluster"] = map[string]any{"reused_tokens": terminal.Reused, "queue_ms": terminal.QueueMS}
				sendSSE(w, v)
				io.WriteString(w, "data: [DONE]\n\n")
				http.NewResponseController(w).Flush()
			} else {
				w.Header().Set("X-Reused-Tokens", strconv.Itoa(terminal.Reused))
				w.Header().Set("X-Queue-Ms", strconv.FormatFloat(terminal.QueueMS, 'f', 3, 64))
				writeJSON(w, 200, map[string]any{"id": id, "object": "chat.completion", "model": s.Model, "choices": []any{map[string]any{"index": 0, "message": Message{"assistant", text.String()}, "finish_reason": terminal.Reason}}, "usage": usage})
			}
			return
		}
		if started {
			s.interruptions.Add(1)
			sendSSE(w, map[string]any{"error": map[string]string{"code": "stream_interrupted", "message": "worker stream ended before completion"}})
			return
		}
		if ctx.Err() != nil {
			lastStatus = 504
			lastCode = "deadline"
			break
		}
		if lastStatus == 400 {
			break
		}
		if attempt == 0 {
			s.retries.Add(1)
		}
	}
	if ctx.Err() != nil {
		lastStatus = 504
		lastCode = "deadline"
	}
	if lastStatus == 429 {
		w.Header().Set("Retry-After", "1")
	}
	writeError(w, lastStatus, lastCode, "request could not complete")
}
func chunk(id, model, text string, reason any) map[string]any {
	return map[string]any{"id": id, "object": "chat.completion.chunk", "model": model, "choices": []any{map[string]any{"index": 0, "delta": map[string]string{"content": text}, "finish_reason": reason}}}
}
func sendSSE(w http.ResponseWriter, v any) bool {
	http.NewResponseController(w).SetWriteDeadline(time.Now().Add(2 * time.Second))
	b, err := json.Marshal(v)
	if err != nil {
		return false
	}
	if _, err = fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
		return false
	}
	return http.NewResponseController(w).Flush() == nil
}
func (s *Server) metrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	for _, worker := range s.Router.Snapshot() {
		healthy := 0
		if worker.Healthy && worker.Status.Ready && time.Since(worker.Seen) < 2*s.Router.TTL {
			healthy = 1
		}
		fmt.Fprintf(w, "cluster_gateway_worker_healthy{worker=%q} %d\n", worker.URL, healthy)
	}
	fmt.Fprintf(w, "cluster_gateway_requests_total %d\ncluster_gateway_rejections_total %d\ncluster_gateway_retries_total %d\ncluster_gateway_interrupted_streams_total %d\ncluster_gateway_completed_total %d\ncluster_gateway_reused_tokens_total %d\ncluster_gateway_active %d\ncluster_gateway_queued %d\n", s.requests.Load(), s.rejections.Load(), s.retries.Load(), s.interruptions.Load(), s.completed.Load(), s.reused.Load(), len(s.active), len(s.waiting))
}
