package routing

import (
	"sync"
	"testing"
)

func toks(n int) []int32 {
	t := make([]int32, n)
	for i := range t {
		t[i] = int32(i + 1)
	}
	return t
}

func TestTTFTPrefersIdleAndCachedWorkers(t *testing.T) {
	r := setup(t, "ttft-aware")
	r.Update("a", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096, Active: 4, QueueMS: 50}, nil)
	c, _ := r.Choose(toks(100), "m/t", nil)
	if c.URL == "a" {
		t.Fatal("chose busy worker")
	}
	r.Finish(c)
	// worker c advertises a 96-token cached prefix: fewer uncached tokens wins.
	hashes := Hashes("m/t", toks(100))
	var h Hint
	for k, v := range hashes {
		if v == 96 {
			h = Hint{Namespace: "m/t", Hash: k, Tokens: 96}
		}
	}
	r.Update("c", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096, Hints: []Hint{h}}, nil)
	c, _ = r.Choose(toks(100), "m/t", nil)
	if c.URL != "c" || c.Uncached != 4 || c.Reused != 96 {
		t.Fatalf("got %+v", c)
	}
	r.Finish(c)
}

func TestReservationsSteerAndReleaseOnce(t *testing.T) {
	r := setup(t, "ttft-aware")
	first, _ := r.Choose(toks(1000), "m/t", nil)
	second, _ := r.Choose(toks(1000), "m/t", nil)
	if first.URL == second.URL {
		t.Fatal("reservation did not steer second request away")
	}
	if len(r.res) != 2 {
		t.Fatalf("want 2 reservations, got %d", len(r.res))
	}
	r.FirstToken(first)
	r.FirstToken(first)
	r.Finish(first)
	if len(r.res) != 1 {
		t.Fatalf("double release changed count: %d", len(r.res))
	}
	r.Finish(second)
	if len(r.res) != 0 || r.workers[0].Inflight+r.workers[1].Inflight+r.workers[2].Inflight != 0 {
		t.Fatal("leaked reservation or inflight")
	}
}

func TestObserveLearnsAfterMinSamplesAndClamps(t *testing.T) {
	r := setup(t, "ttft-aware")
	for i := 0; i < MinSamples; i++ {
		c, _ := r.Choose(toks(100), "m/t", []map[string]bool{{"b": true, "c": true}}[0])
		r.FirstToken(c)
		r.Observe(c, 100, 0) // 1 ms/token, within clamp of 4x prior
		r.Finish(c)
	}
	e := r.est["a"]
	// TTFT splits into intercept + rate×tokens; the total must match observations.
	if got := e.base + 100*e.prefillRate(100); e.samples[bucket(100)] != MinSamples || got < 90 || got > 110 {
		t.Fatalf("point %v samples %d", got, e.samples[bucket(100)])
	}
	if e.prefillRate(10) != PriorMSPerTk {
		t.Fatal("unsampled bucket must use prior")
	}
	c, _ := r.Choose(toks(100), "m/t", map[string]bool{"b": true, "c": true})
	r.Observe(c, 1e6, 0)
	if e.rate[bucket(100)] > PriorMSPerTk*4 {
		t.Fatal("sample not clamped")
	}
	r.Finish(c)
}

func TestStaleGenerationDiscardedAndReset(t *testing.T) {
	r := setup(t, "ttft-aware")
	c, _ := r.Choose(toks(100), "m/t", map[string]bool{"b": true, "c": true})
	r.Update("a", Status{Generation: "g2", Fingerprint: "m", Ready: true, Available: 4096}, nil)
	if len(r.res) != 0 {
		t.Fatal("generation change must drop reservations")
	}
	r.Observe(c, 100, 0)
	if e := r.est["a"]; e != nil && e.samples[bucket(100)] != 0 {
		t.Fatal("stale-generation observation applied")
	}
	r.Finish(c)
}

func TestFallbackWhenHintsStale(t *testing.T) {
	r := setup(t, "ttft-aware")
	r.mu.Lock()
	r.workers[1].Seen = r.workers[1].Seen.Add(-r.TTL - 1)
	r.mu.Unlock()
	c, err := r.Choose(toks(50), "m/t", nil)
	if err != nil || !c.Prediction.Fallback || c.PredictedMS != 0 || r.Fallbacks != 1 {
		t.Fatalf("want fallback, got %+v err %v", c, err)
	}
	r.Observe(c, 100, 0) // fallback choices carry no prediction; rate still learnable
	r.Finish(c)
}

func TestConcurrentChooseFinishNoLeaks(t *testing.T) {
	r := setup(t, "ttft-aware")
	var wg sync.WaitGroup
	for i := 0; i < 64; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			c, err := r.Choose(toks(20+i), "m/t", nil)
			if err != nil {
				t.Error(err)
				return
			}
			if i%2 == 0 {
				r.FirstToken(c)
				r.Observe(c, 30, 1)
			}
			r.Finish(c)
		}(i)
	}
	wg.Wait()
	if len(r.res) != 0 {
		t.Fatalf("leaked %d reservations", len(r.res))
	}
	for _, w := range r.workers {
		if w.Inflight != 0 {
			t.Fatal("leaked inflight")
		}
	}
}

func TestUnknownPolicyStillRejected(t *testing.T) {
	if _, err := New([]string{"a"}, "ttft", "m"); err == nil {
		t.Fatal("expected error")
	}
}

func TestMarginDoesNotFeedBackIntoError(t *testing.T) {
	r := setup(t, "ttft-aware")
	ex := map[string]bool{"b": true, "c": true}
	for i := 0; i < 40; i++ {
		c, _ := r.Choose(toks(200), "m/t", ex)
		if c.PredictedMS != c.Prediction.PointMS {
			t.Fatal("observed prediction must be the point estimate")
		}
		r.Observe(c, 60, 1) // true TTFT constant at 60 ms
		r.Finish(c)
	}
	c, _ := r.Choose(toks(200), "m/t", ex)
	if c.Prediction.PointMS < 40 || c.Prediction.PointMS > 80 {
		t.Fatalf("point estimate diverged: %+v", c.Prediction)
	}
	r.Finish(c)
}
