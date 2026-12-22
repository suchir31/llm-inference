package api

import (
	"context"
	"fmt"
	"io"
	"llmcluster/gateway/internal/routing"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSlotLimitsDefaultsAndValidation(t *testing.T) {
	l := SlotLimits(4, 8)
	if l.MaxActive != 32 || l.MaxQueue != 16 || l.TenantLimit != 8 || l.WorkerSlots != 8 {
		t.Fatalf("unexpected slot limits %+v", l)
	}
	if LegacyLimits.MaxActive != 24 {
		t.Fatal("legacy limits changed")
	}
	for _, bad := range []Limits{{0, 16, 8, 8}, {8, -1, 8, 8}, {8, 16, 0, 8}, {8, 16, 8, 0}} {
		if bad.Validate() == nil {
			t.Fatalf("accepted %+v", bad)
		}
	}
}

func TestConfiguredLimitsEnforced(t *testing.T) {
	r, _ := routing.New([]string{"a"}, "round-robin", "m")
	s := NewWithLimits(r, "cluster-model", Limits{MaxActive: 2, MaxQueue: 1, TenantLimit: 3, WorkerSlots: 2})
	ctx := context.Background()
	if !s.admit(ctx, "a") || !s.admit(ctx, "b") {
		t.Fatal("rejected within max-active")
	}
	waited := make(chan bool)
	go func() { waited <- s.admit(ctx, "c") }() // queues: active full, queue has room
	time.Sleep(50 * time.Millisecond)
	if s.admit(ctx, "d") {
		t.Fatal("admitted beyond max-active + max-queue")
	}
	<-s.active // a finishes
	s.releaseTenant("a")
	if !<-waited {
		t.Fatal("queued request not admitted after a slot freed")
	}
	// Tenant limit 3 counts admitted requests of one tenant.
	big := NewWithLimits(r, "cluster-model", Limits{MaxActive: 10, MaxQueue: 0, TenantLimit: 3, WorkerSlots: 2})
	for i := 0; i < 3; i++ {
		if !big.admit(ctx, "t") {
			t.Fatal("rejected within tenant limit")
		}
	}
	if big.admit(ctx, "t") {
		t.Fatal("tenant limit not enforced")
	}
}

// 4 workers x 8 slots: with SlotLimits all 32 streams reach the workers at once; the legacy
// limits hold the gateway at 24 (the bottleneck found on 2026-12-22).
func TestConcurrentStreamsReachWorkers(t *testing.T) {
	for _, tc := range []struct {
		name   string
		limits Limits
		want   int32
	}{{"slot-limits", SlotLimits(4, 8), 32}, {"legacy", LegacyLimits, 24}} {
		t.Run(tc.name, func(t *testing.T) {
			var cur, peak atomic.Int32
			release := make(chan struct{})
			var servers []*httptest.Server
			for i := 0; i < 4; i++ {
				servers = append(servers, httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					io.Copy(io.Discard, r.Body)
					if r.URL.Path == "/tokenize" {
						io.WriteString(w, `{"tokens":[1,2,3],"fingerprint":"m"}`)
						return
					}
					n := cur.Add(1)
					for {
						p := peak.Load()
						if n <= p || peak.CompareAndSwap(p, n) {
							break
						}
					}
					w.Header().Set("X-Worker-Generation", "g")
					w.Header().Set("Content-Type", "text/event-stream")
					io.WriteString(w, "data: {\"type\":\"token\",\"text_hex\":\"4869\"}\n\n")
					http.NewResponseController(w).Flush()
					<-release
					io.WriteString(w, "data: {\"type\":\"done\",\"reason\":\"length\",\"prompt_tokens\":3,\"completion_tokens\":1}\n\n")
					cur.Add(-1)
				})))
			}
			defer func() {
				for _, s := range servers {
					s.Close()
				}
			}()
			urls := []string{}
			for _, s := range servers {
				urls = append(urls, s.URL)
			}
			r, _ := routing.New(urls, "least-loaded", "m")
			for _, u := range urls {
				r.Update(u, routing.Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 1 << 20, Context: 2048}, nil)
			}
			gw := httptest.NewServer(NewWithLimits(r, "cluster-model", tc.limits).Handler())
			defer gw.Close()
			var wg sync.WaitGroup
			for i := 0; i < 32; i++ {
				wg.Add(1)
				go func(i int) {
					defer wg.Done()
					body := strings.Replace(valid, `"max_tokens":2`, `"max_tokens":2,"stream":true`, 1)
					req, _ := http.NewRequest("POST", gw.URL+"/v1/chat/completions", strings.NewReader(body))
					req.Header.Set("Content-Type", "application/json")
					req.Header.Set("X-Tenant-ID", fmt.Sprintf("t%d", i%16))
					if resp, err := http.DefaultClient.Do(req); err == nil {
						io.Copy(io.Discard, resp.Body)
						resp.Body.Close()
					}
				}(i)
			}
			deadline := time.Now().Add(3 * time.Second)
			for peak.Load() < tc.want && time.Now().Before(deadline) {
				time.Sleep(10 * time.Millisecond)
			}
			time.Sleep(100 * time.Millisecond) // would exceed want if the limit leaked
			got := peak.Load()
			close(release)
			wg.Wait()
			if got != tc.want {
				t.Fatalf("peak concurrent streams at workers = %d, want %d", got, tc.want)
			}
		})
	}
}
