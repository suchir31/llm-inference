package routing

import (
	"errors"
	"testing"
	"time"
)

func setup(t *testing.T, policy string) *Router {
	t.Helper()
	r, e := New([]string{"a", "b", "c"}, policy, "m")
	if e != nil {
		t.Fatal(e)
	}
	for _, u := range []string{"a", "b", "c"} {
		r.Update(u, Status{Generation: "g", Fingerprint: "m", Ready: true, Capacity: 4096, Available: 4096, Context: 2048}, nil)
	}
	return r
}
func choose(t *testing.T, r *Router, p []int32) Choice {
	t.Helper()
	c, e := r.Choose(p, "m/t", nil)
	if e != nil {
		t.Fatal(e)
	}
	r.Release(c.URL)
	return c
}
func TestRoundRobin(t *testing.T) {
	r := setup(t, "round-robin")
	for _, u := range []string{"a", "b", "c", "a"} {
		if got := choose(t, r, nil).URL; got != u {
			t.Fatalf("got %s want %s", got, u)
		}
	}
}
func TestPrefixAndLoad(t *testing.T) {
	p := make([]int32, 110)
	for i := range p {
		p[i] = int32(i)
	}
	hashes := Hashes("m/t", p)
	hint := func(n int) Hint {
		for h, k := range hashes {
			if k == n {
				return Hint{"m/t", h, n}
			}
		}
		panic("hash")
	}
	for _, policy := range []string{"prefix-only", "prefix-load"} {
		r := setup(t, policy)
		r.Update("a", Status{Generation: "g", Fingerprint: "m", Ready: true, QueueMS: 40, Active: 8, Available: 4096, Hints: []Hint{hint(80)}}, nil)
		r.Update("b", Status{Generation: "g", Fingerprint: "m", Ready: true, QueueMS: 2, Available: 4096, Hints: []Hint{hint(32)}}, nil)
		r.Update("c", Status{Fingerprint: "other", Ready: true}, nil)
		want := "a"
		if policy == "prefix-load" {
			want = "b"
		}
		if got := choose(t, r, p).URL; got != want {
			t.Fatalf("%s: %s want %s", policy, got, want)
		}
	}
}
func TestLeastLoaded(t *testing.T) {
	r := setup(t, "least-loaded")
	r.workers[0].Status.Active = 10
	r.workers[1].Status.Queued = 2
	if choose(t, r, nil).URL != "c" {
		t.Fatal("load")
	}
}
func TestStaleHints(t *testing.T) {
	r := setup(t, "prefix-only")
	p := make([]int32, 32)
	for h, n := range Hashes("m/t", p) {
		r.workers[0].Status.Hints = append(r.workers[0].Status.Hints, Hint{"m/t", h, n})
	}
	for i := range r.workers {
		r.workers[i].Seen = time.Now().Add(-4 * time.Second)
	}
	r.workers[0].Status.Active = 8
	if choose(t, r, p).URL != "b" {
		t.Fatal("stale prefix used")
	}
}
func TestGenerationInvalidates(t *testing.T) {
	r := setup(t, "prefix-only")
	r.workers[0].Status.Hints = []Hint{{"m/t", "1", 16}}
	r.Update("a", Status{Generation: "new", Fingerprint: "m", Ready: true}, nil)
	if len(r.workers[0].Status.Hints) != 0 {
		t.Fatal("stale generation")
	}
}
func TestUnavailableAndHealthThreshold(t *testing.T) {
	r := setup(t, "round-robin")
	for _, u := range []string{"a", "b", "c"} {
		for i := 0; i < 3; i++ {
			r.Update(u, Status{}, errors.New("down"))
		}
	}
	if r.Ready() {
		t.Fatal("ready")
	}
	if _, e := r.Choose(nil, "", nil); e == nil {
		t.Fatal("selected dead worker")
	}
	r.Update("a", Status{Generation: "new", Fingerprint: "m", Ready: true}, nil)
	if !r.Ready() {
		t.Fatal("not recovered")
	}
}
func TestNamespaceAndChainedHash(t *testing.T) {
	p := make([]int32, 32)
	a := Hashes("m/t", p)
	b := Hashes("m/other", p)
	p[0] = 1
	c := Hashes("m/t", p)
	for h := range a {
		if b[h] != 0 || c[h] != 0 {
			t.Fatal("invalid prefix match")
		}
	}
}
func TestExclusionAndDraining(t *testing.T) {
	r := setup(t, "round-robin")
	r.workers[0].Status.Ready = false
	c, e := r.Choose(nil, "", map[string]bool{"b": true})
	if e != nil || c.URL != "c" {
		t.Fatal(c, e)
	}
}

func TestServingConfigMismatchIneligible(t *testing.T) {
	r, e := New([]string{"a", "b"}, "round-robin", "m")
	if e != nil {
		t.Fatal(e)
	}
	r.ServingConfig = "c128-b136-w1"
	r.Update("a", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096, ServingConfig: "c32-b128-w0"}, nil)
	r.Update("b", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096, ServingConfig: "c128-b136-w1"}, nil)
	for i := 0; i < 4; i++ {
		if got := choose(t, r, nil).URL; got != "b" {
			t.Fatalf("mismatched worker chosen: %s", got)
		}
	}
	r.Update("b", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096, ServingConfig: "c32-b128-w0"}, nil)
	if _, err := r.Choose(nil, "m/t", nil); err == nil {
		t.Fatal("expected no eligible worker when every config mismatches")
	}
	// Check disabled: any config is eligible (backwards compatible default).
	r.ServingConfig = ""
	r.Update("a", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096, ServingConfig: "c32-b128-w0"}, nil)
	if _, err := r.Choose(nil, "m/t", nil); err != nil {
		t.Fatalf("check disabled but no worker: %v", err)
	}
}
