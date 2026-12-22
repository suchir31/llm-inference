package routing

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"hash/fnv"
	"math"
	"net/http"
	"strconv"
	"sync"
	"time"
)

type Hint struct {
	Namespace string `json:"namespace"`
	Hash      string `json:"hash"`
	Tokens    int    `json:"tokens"`
}
type Status struct {
	Generation  string  `json:"generation"`
	Fingerprint string  `json:"fingerprint"`
	Ready       bool    `json:"ready"`
	Active      int     `json:"active"`
	Queued      int     `json:"queued"`
	QueueMS     float64 `json:"queue_ms"`
	Capacity    int     `json:"capacity_tokens"`
	Available   int     `json:"available_tokens"`
	Context     int     `json:"context"`
	Hints       []Hint  `json:"hints"`
	// Serving configuration that affects numerics (chunk, budget, whole-chunk policy).
	ServingConfig string `json:"serving_config"`
}
type Worker struct {
	URL      string
	Status   Status
	Seen     time.Time
	Healthy  bool
	Failures int
	Inflight int
}
type Choice struct {
	URL, Generation string
	Reused          int
	Cost            float64
	// ttft-aware only (zero otherwise)
	ID                       uint64
	Uncached, ActiveAtChoice int
	PredictedMS              float64
	Prediction               Prediction
}
type Router struct {
	mu                  sync.Mutex
	workers             []Worker
	rr                  uint64
	Policy, Fingerprint string
	// ServingConfig, when non-empty, must equal each worker's reported serving_config;
	// mismatched workers are ineligible (P3: configurations are not numerically equivalent).
	ServingConfig     string
	TTL               time.Duration
	Rate, LoadPenalty float64
	Client            *http.Client
	// ttft-aware state
	est                         map[string]*estimate
	res                         map[uint64]reservation
	nextID                      uint64
	Fallbacks, ReservationLeaks uint64
}

var ErrUnavailable = errors.New("no healthy compatible workers")

func New(urls []string, policy, fingerprint string) (*Router, error) {
	if policy != "round-robin" && policy != "least-loaded" && policy != "prefix-only" && policy != "prefix-load" && policy != "ttft-aware" {
		return nil, errors.New("unknown routing policy")
	}
	r := &Router{Policy: policy, Fingerprint: fingerprint, TTL: 3 * time.Second, Rate: 2, LoadPenalty: 5, Client: &http.Client{Timeout: 500 * time.Millisecond}}
	for _, u := range urls {
		r.workers = append(r.workers, Worker{URL: u})
	}
	return r, nil
}
func Hashes(ns string, tokens []int32) map[string]int {
	h := fnv.New64a()
	h.Write([]byte(ns))
	out := map[string]int{}
	var b [4]byte
	for i, t := range tokens {
		binary.LittleEndian.PutUint32(b[:], uint32(t))
		h.Write(b[:])
		if (i+1)%16 == 0 {
			out[strconv.FormatUint(h.Sum64(), 10)] = i + 1
		}
	}
	return out
}
func (r *Router) Update(url string, s Status, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.workers {
		w := &r.workers[i]
		if w.URL != url {
			continue
		}
		if err != nil {
			w.Failures++
			if w.Failures >= 3 {
				w.Healthy = false
			}
			return
		}
		if s.Generation != w.Status.Generation {
			w.Status.Hints = nil
			if w.Status.Generation != "" {
				r.resetWorker(url)
			}
		}
		w.Status = s
		w.Seen = time.Now()
		w.Failures = 0
		w.Healthy = s.Ready && s.Fingerprint == r.Fingerprint && r.configOK(s)
	}
}
func (r *Router) Probe(ctx context.Context) {
	r.mu.Lock()
	urls := make([]string, len(r.workers))
	for i, w := range r.workers {
		urls[i] = w.URL
	}
	r.mu.Unlock()
	var wg sync.WaitGroup
	for _, u := range urls {
		wg.Add(1)
		go func(u string) {
			defer wg.Done()
			req, _ := http.NewRequestWithContext(ctx, "GET", u+"/healthz", nil)
			res, err := r.Client.Do(req)
			var s Status
			if err == nil {
				defer res.Body.Close()
				if res.StatusCode != 200 {
					err = errors.New("health status")
				} else {
					err = json.NewDecoder(http.MaxBytesReader(nil, res.Body, 262144)).Decode(&s)
				}
			}
			r.Update(u, s, err)
		}(u)
	}
	wg.Wait()
}
func (r *Router) Run(ctx context.Context) {
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			r.Probe(ctx)
		}
	}
}
func (r *Router) Choose(tokens []int32, ns string, excluded map[string]bool) (Choice, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := time.Now()
	hashes := Hashes(ns, tokens)
	eligible := []int{}
	for i, w := range r.workers {
		if w.Healthy && w.Status.Ready && w.Status.Fingerprint == r.Fingerprint && r.configOK(w.Status) && now.Sub(w.Seen) < 2*r.TTL && !excluded[w.URL] {
			eligible = append(eligible, i)
		}
	}
	if len(eligible) == 0 {
		return Choice{}, ErrUnavailable
	}
	useHints := true
	for _, i := range eligible {
		if now.Sub(r.workers[i].Seen) > r.TTL {
			useHints = false
		}
	}
	selected := -1
	best := math.Inf(1)
	reuse := 0
	if r.Policy == "ttft-aware" {
		hits, freshMap := map[int]int{}, map[int]bool{}
		for _, i := range eligible {
			w := r.workers[i]
			fresh := useHints && now.Sub(w.Seen) <= r.TTL
			freshMap[i] = fresh
			hit := 0
			if fresh {
				for _, h := range w.Status.Hints {
					if h.Namespace == ns && hashes[h.Hash] == h.Tokens && h.Tokens > hit {
						hit = h.Tokens
					}
				}
			}
			if hit >= len(tokens) && len(tokens) > 0 {
				hit = len(tokens) - 1
			}
			hits[i] = hit
		}
		sel, p := r.chooseTTFT(eligible, tokens, hits, freshMap)
		w := &r.workers[sel]
		w.Inflight++
		r.nextID++
		c := Choice{URL: w.URL, Generation: w.Status.Generation, Reused: hits[sel], Cost: p.TotalMS, ID: r.nextID,
			Uncached: p.Uncached, ActiveAtChoice: w.Status.Active, PredictedMS: p.PointMS, Prediction: p}
		if p.Fallback {
			c.PredictedMS = 0
		}
		r.res[c.ID] = reservation{url: w.URL, generation: w.Status.Generation, tokens: p.Uncached, at: now}
		return c, nil
	}
	if r.Policy == "round-robin" {
		selected = eligible[int(r.rr%uint64(len(eligible)))]
		r.rr++
	} else {
		for _, i := range eligible {
			w := r.workers[i]
			hit := 0
			fresh := useHints && now.Sub(w.Seen) <= r.TTL
			if fresh {
				for _, h := range w.Status.Hints {
					if h.Namespace == ns && hashes[h.Hash] == h.Tokens && h.Tokens > hit {
						hit = h.Tokens
					}
				}
			}
			if hit >= len(tokens) && len(tokens) > 0 {
				hit = len(tokens) - 1
			}
			load := float64(w.Status.Active + w.Status.Queued + w.Inflight)
			cost := load
			if r.Policy == "prefix-only" && fresh {
				cost = -float64(hit) + load*.0001
			}
			if r.Policy == "prefix-load" && fresh {
				cost = w.Status.QueueMS + float64(len(tokens)-hit)/r.Rate + math.Min(1000, load*r.LoadPenalty)
				if w.Status.Available < len(tokens) {
					cost += r.LoadPenalty
				}
			}
			// Expired cache hints use the same least-load cost for every candidate.
			if cost < best {
				best = cost
				selected = i
				reuse = hit
			}
		}
	}
	w := &r.workers[selected]
	w.Inflight++
	return Choice{URL: w.URL, Generation: w.Status.Generation, Reused: reuse, Cost: best}, nil
}
func (r *Router) Release(url string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.workers {
		if r.workers[i].URL == url && r.workers[i].Inflight > 0 {
			r.workers[i].Inflight--
		}
	}
}
func (r *Router) Ready() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.workers {
		if w.Healthy && w.Status.Ready && time.Since(w.Seen) < 2*r.TTL {
			return true
		}
	}
	return false
}
func (r *Router) Snapshot() []Worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := append([]Worker(nil), r.workers...)
	for i := range out {
		out[i].Status.Hints = append([]Hint(nil), out[i].Status.Hints...)
	}
	return out
}

func (r *Router) configOK(s Status) bool {
	return r.ServingConfig == "" || s.ServingConfig == r.ServingConfig
}
